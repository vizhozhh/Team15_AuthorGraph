"""Phase 7a: build the Author and Organization nodes and the 14 relation tables as CSV for Neo4j.

Undirected relations are stored once, with source < target. Every edge keeps `evidence`, the arXiv
ids it comes from (at most MAX_EVIDENCE), so any edge can be traced back to its papers.

Output: edges/authors.csv, edges/organizations.csv, edges/<RELATION>.csv, data/eval_items/edge_*.jsonl,
        results/phase_7_edges.md
"""
import json
from collections import Counter, defaultdict
from itertools import combinations

import numpy as np
import pandas as pd

from common import DATA, EDGES, RESULTS, write_jsonl, write_text_atomic

MAX_AUTHORS = 50       # hyper-authored papers would create huge cliques
FREQUENT_MIN_PAPERS = 3
FREQUENT_MIN_YEARS = 2
CO_CITED_MIN = 2
ORG_PAIR_EVIDENCE = 3  # papers kept per person on a same-organisation edge: there are hundreds of thousands of them
MAX_EVIDENCE = 20


def pair(a, b):
    return (a, b) if a < b else (b, a)


def evidence(papers):
    return ";".join(sorted(set(papers))[:MAX_EVIDENCE])


def load():
    m = pd.read_parquet(DATA / "mentions.parquet").merge(pd.read_parquet(DATA / "author_clusters.parquet"), on="mention_id")
    orgs = pd.read_parquet(DATA / "mention_orgs.parquet")
    # pandas reads missing strings as NaN, which is truthy: turn them into None
    m, orgs = (t.astype(object).where(t.notna(), None) for t in (m, orgs))
    return (m, pd.read_parquet(DATA / "papers.parquet"), orgs,
            pd.read_parquet(DATA / "author_keywords.parquet"), pd.read_parquet(DATA / "citation_links.parquet"))


def collaboration_edges(mentions, orgs):
    """COAUTHOR_WITH, FREQUENT_COAUTHOR, FIRST_WITH_LAST, CROSS_ORG_COAUTHOR, INTERNATIONAL_COAUTHOR."""
    tops, countries = defaultdict(set), defaultdict(set)
    for o in orgs.itertuples(index=False):
        tops[o.mention_id].add(o.top_ror)
        if o.country:
            countries[o.mention_id].add(o.country)

    co, first_last = defaultdict(lambda: {"papers": [], "years": [], "frac": 0.0}), defaultdict(list)
    cross, intl = defaultdict(lambda: {"papers": [], "pairs": set()}), defaultdict(lambda: {"papers": [], "pairs": set()})
    collaborations = defaultdict(set)
    for aid, group in mentions.groupby("arxiv_id"):
        rows = list(group.sort_values("position").itertuples(index=False))
        if len(rows) > MAX_AUTHORS or len(rows) < 2:
            continue
        year = rows[0].year
        for x, y in combinations(rows, 2):
            if x.author_id == y.author_id:
                continue
            key = pair(x.author_id, y.author_id)
            co[key]["papers"].append(aid)
            co[key]["years"].append(year)
            co[key]["frac"] += 1 / (len(rows) - 1)
            tx, ty = tops[x.mention_id], tops[y.mention_id]
            if tx and ty and not tx & ty:
                cross[key]["papers"].append(aid)
                cross[key]["pairs"] |= {"|".join(sorted((a, b))) for a in tx for b in ty}
                for a in tx:
                    for b in ty:
                        collaborations[pair(a, b)].add(aid)
            cx, cy = countries[x.mention_id], countries[y.mention_id]
            if cx and cy and not cx & cy:
                intl[key]["papers"].append(aid)
                intl[key]["pairs"] |= {"|".join(sorted((a, b))) for a in cx for b in cy}
        if rows[0].author_id != rows[-1].author_id:
            first_last[(rows[0].author_id, rows[-1].author_id)].append(aid)

    tables = {}
    tables["COAUTHOR_WITH"] = pd.DataFrame(
        [{"source": a, "target": b, "weight": len(v["papers"]), "fractionalWeight": round(v["frac"], 4),
          "firstYear": min(v["years"]), "lastYear": max(v["years"]), "evidence": evidence(v["papers"])}
         for (a, b), v in co.items()])
    tables["FREQUENT_COAUTHOR"] = pd.DataFrame(
        [{"source": a, "target": b, "weight": len(v["papers"]), "nYears": len(set(v["years"])), "evidence": evidence(v["papers"])}
         for (a, b), v in co.items() if len(v["papers"]) >= FREQUENT_MIN_PAPERS and len(set(v["years"])) >= FREQUENT_MIN_YEARS])
    tables["FIRST_WITH_LAST"] = pd.DataFrame(
        [{"source": a, "target": b, "weight": len(v), "evidence": evidence(v)} for (a, b), v in first_last.items()])
    tables["CROSS_ORG_COAUTHOR"] = pd.DataFrame(
        [{"source": a, "target": b, "weight": len(v["papers"]), "orgPairs": ";".join(sorted(v["pairs"])), "evidence": evidence(v["papers"])}
         for (a, b), v in cross.items()])
    tables["INTERNATIONAL_COAUTHOR"] = pd.DataFrame(
        [{"source": a, "target": b, "weight": len(v["papers"]), "countryPairs": ";".join(sorted(v["pairs"])), "evidence": evidence(v["papers"])}
         for (a, b), v in intl.items()])
    tables["COLLABORATES_WITH"] = pd.DataFrame(
        [{"source": a, "target": b, "weight": len(v), "evidence": evidence(v)} for (a, b), v in collaborations.items()])
    return tables


def affiliation_edges(mentions, orgs):
    """AFFILIATED_WITH: one edge per author and organisation, the most specific unit the paper names."""
    joined = orgs.merge(mentions[["mention_id", "author_id"]], on="mention_id")
    latest = joined.groupby("author_id")["year"].max().to_dict()
    rows = []
    for (author, ror), g in joined.groupby(["author_id", "ror"]):
        rows.append({"source": author, "target": ror, "weight": g["arxiv_id"].nunique(),
                     "firstYear": int(g["year"].min()), "lastYear": int(g["year"].max()),
                     "isLatest": int(g["year"].max()) == latest[author],
                     "sources": ";".join(sorted(set(g["source"]))), "evidence": evidence(g["arxiv_id"])})
    return pd.DataFrame(rows)


def part_of_edges(organizations):
    linked = organizations[organizations["part_of"].notna()]
    return pd.DataFrame({"source": linked["ror"], "target": linked["part_of"]})


def organization_table(organizations, affiliated):
    direct = affiliated.groupby("target")["source"].nunique() if len(affiliated) else pd.Series(dtype=int)
    table = organizations.rename(columns={"ror": "rorId", "top_ror": "topRor"}).drop(columns=["part_of"])
    table["isTopLevel"] = table["rorId"] == table["topRor"]
    table["nAuthors"] = table["rorId"].map(direct).fillna(0).astype(int)
    return table


def same_org_edges(mentions, orgs):
    """COLLEAGUE_OF when the years two people were seen at a unit overlap, FORMER_SAME_ORG when they do not.

    Years come only from these 5000 papers, so FORMER_SAME_ORG means no evidence of the same period, not proof
    that they were never there together. One edge per author pair and organisation.
    """
    joined = orgs.merge(mentions[["mention_id", "author_id"]], on="mention_id")
    table = joined.groupby(["ror", "org_name", "author_id"]).agg(
        first=("year", "min"), last=("year", "max"), papers=("arxiv_id", lambda s: sorted(set(s)))).reset_index()
    colleagues, former = [], []
    for (ror, name), group in table.groupby(["ror", "org_name"]):
        members = list(group.itertuples(index=False))
        for x, y in combinations(members, 2):
            a, b = pair(x.author_id, y.author_id)
            overlap = min(x.last, y.last) - max(x.first, y.first) + 1
            row = {"source": a, "target": b, "rorId": ror, "orgName": name,
                   "evidence": evidence(x.papers[:ORG_PAIR_EVIDENCE] + y.papers[:ORG_PAIR_EVIDENCE])}
            if overlap > 0:
                colleagues.append({**row, "overlapYears": overlap})
            else:
                former.append({**row, "gapYears": 1 - overlap})
    columns = ["source", "target", "rorId", "orgName", "evidence"]
    return (pd.DataFrame(colleagues, columns=columns + ["overlapYears"]),
            pd.DataFrame(former, columns=columns + ["gapYears"]))


def citation_edges(mentions, links):
    """CITES, SELF_CITES, MUTUAL_CITES, CO_CITED."""
    authors_by_paper = mentions.groupby("arxiv_id")["author_id"].apply(lambda s: sorted(set(s))).to_dict()
    cites, self_cites = defaultdict(list), defaultdict(list)
    sources = defaultdict(Counter)
    per_paper = defaultdict(list)  # citing paper -> list of (work, cited authors)
    for link in links.itertuples(index=False):
        cited = json.loads(link.cited_authors)
        citing = authors_by_paper.get(link.arxiv_id, [])
        if link.self_only:
            for a in cited:
                self_cites[a].append(link.arxiv_id)
            continue
        per_paper[link.arxiv_id].append((link.work, sorted(set(cited))))
        for a in citing:
            for b in set(cited):
                if a == b:
                    self_cites[a].append(link.arxiv_id)
                else:
                    cites[(a, b)].append(link.arxiv_id)
                    sources[(a, b)][link.source] += 1

    tables = {}
    tables["CITES"] = pd.DataFrame(
        [{"source": a, "target": b, "weight": len(v), "citationSource": "+".join(sorted(sources[(a, b)])), "evidence": evidence(v)}
         for (a, b), v in cites.items()])
    tables["SELF_CITES"] = pd.DataFrame(
        [{"source": a, "target": a, "weight": len(v), "evidence": evidence(v)} for a, v in self_cites.items()])
    mutual = []
    for (a, b), v in cites.items():
        if a < b and (b, a) in cites:
            mutual.append({"source": a, "target": b, "weightAB": len(v), "weightBA": len(cites[(b, a)]),
                           "evidence": evidence(v + cites[(b, a)])})
    tables["MUTUAL_CITES"] = pd.DataFrame(mutual)

    tables["CO_CITED"] = co_cited_edges(per_paper)
    return tables


def co_cited_edges(per_paper):
    """Two authors of DIFFERENT cited works inside one citing paper, in at least CO_CITED_MIN papers.

    Tens of millions of raw pairs: they are kept as integers in numpy arrays, not as Python tuples.
    """
    everyone = sorted({a for works in per_paper.values() for _, cited in works for a in cited})
    index = {a: i for i, a in enumerate(everyone)}
    n = len(everyone)
    keys, owners = [], []
    papers = list(per_paper)
    for number, aid in enumerate(papers):
        pairs = set()
        for (_, a1), (_, a2) in combinations(per_paper[aid], 2):
            for x in a1:
                ix = index[x]
                for y in a2:
                    iy = index[y]
                    if ix != iy:
                        pairs.add(ix * n + iy if ix < iy else iy * n + ix)
        if pairs:
            keys.append(np.fromiter(pairs, dtype=np.int64, count=len(pairs)))
            owners.append(np.full(len(pairs), number, dtype=np.int32))
    columns = ["source", "target", "weight", "evidence"]
    if not keys:
        return pd.DataFrame(columns=columns)
    keys, owners = np.concatenate(keys), np.concatenate(owners)
    order = np.argsort(keys, kind="stable")
    keys, owners = keys[order], owners[order]
    starts = np.flatnonzero(np.r_[True, keys[1:] != keys[:-1]])
    ends = np.r_[starts[1:], len(keys)]
    rows = []
    for start, end in zip(starts[ends - starts >= CO_CITED_MIN], ends[ends - starts >= CO_CITED_MIN]):
        key = int(keys[start])
        rows.append({"source": everyone[key // n], "target": everyone[key % n], "weight": int(end - start),
                     "evidence": evidence(papers[i] for i in owners[start:min(end, start + MAX_EVIDENCE)])})
    return pd.DataFrame(rows, columns=columns)


def keywords_of_authors(mentions, keywords):
    """Author -> the keywords written in their papers, kept as a property of the Author node."""
    joined = keywords.merge(mentions[["arxiv_id", "author_id"]].drop_duplicates(), on="arxiv_id")
    return joined.groupby("author_id")["keyword"].apply(lambda s: ";".join(sorted(set(s)))).to_dict()


def author_table(mentions, orgs, topics):
    orgs_by_author = orgs.merge(mentions[["mention_id", "author_id"]], on="mention_id").groupby("author_id")
    org_names = orgs_by_author["org_name"].apply(lambda s: ";".join(sorted(set(s)))).to_dict()
    countries = orgs_by_author["country"].apply(lambda s: ";".join(sorted(set(x for x in s if x)))).to_dict()
    rows = []
    for author, g in mentions.groupby("author_id"):
        names = g["name"].value_counts()
        orcids = sorted(set(x for x in g["orcid"] if x))
        rows.append({"authorId": author, "name": max(names.index, key=lambda n: (names[n], len(n))),
                     "nameVariants": ";".join(sorted(names.index)), "orcids": ";".join(orcids),
                     "emails": ";".join(sorted(set(x for x in g["email"] if x))),
                     "orgs": org_names.get(author, ""), "countries": countries.get(author, ""),
                     "topics": topics.get(author, ""), "nPapers": g["arxiv_id"].nunique(),
                     "firstYear": int(g["year"].min()), "lastYear": int(g["year"].max())})
    return pd.DataFrame(rows)


def eval_items(tables, authors, organizations):
    names = {**authors.set_index("authorId")["name"].to_dict(), **organizations.set_index("rorId")["name"].to_dict()}
    links = lambda ev: " ".join(f"https://arxiv.org/abs/{a}" for a in ev.split(";")[:3])
    questions = {
        "AFFILIATED_WITH": ("edge_affiliated", "Theo bài ở evidence, tác giả A làm việc tại tổ chức B? (1 = đúng, 0 = sai)", None),
        "CITES": ("edge_cites", "Bài ở evidence của tác giả A có trích dẫn một công trình của tác giả B? (1 = đúng, 0 = sai)", None),
        "SELF_CITES": ("edge_self_cites", "Bài ở evidence có trích dẫn một công trình khác của chính tác giả này? (1 = đúng, 0 = sai)", None),
    }
    for rel, (layer, question, extra_col) in questions.items():
        items = []
        for row in tables[rel].to_dict("records"):
            extra = row.get(extra_col, "") if extra_col else ""
            items.append({"id": f"{row['source']}|{row['target']}|{extra}"[:200], "author_a": names[row["source"]],
                          "author_b": names[row["target"]], "extra": extra, "links": links(row.get("evidence", "")),
                          "question": question.format(extra=extra)})
        write_jsonl(DATA / "eval_items" / f"{layer}.jsonl", items)


def main():
    EDGES.mkdir(parents=True, exist_ok=True)
    mentions, papers, orgs, keywords, links = load()
    tables = collaboration_edges(mentions, orgs)
    tables["COLLEAGUE_OF"], tables["FORMER_SAME_ORG"] = same_org_edges(mentions, orgs)
    organizations = pd.read_parquet(DATA / "organizations.parquet")
    tables["AFFILIATED_WITH"] = affiliation_edges(mentions, orgs)
    tables["PART_OF"] = part_of_edges(organizations)
    org_nodes = organization_table(organizations, tables["AFFILIATED_WITH"])
    tables.update(citation_edges(mentions, links))
    authors = author_table(mentions, orgs, keywords_of_authors(mentions, keywords))

    authors.to_csv(EDGES / "authors.csv", index=False, encoding="utf-8")
    org_nodes.to_csv(EDGES / "organizations.csv", index=False, encoding="utf-8")
    for rel, table in tables.items():
        table.to_csv(EDGES / f"{rel}.csv", index=False, encoding="utf-8")
    eval_items(tables, authors, org_nodes)

    total = sum(len(t) for t in tables.values())
    order = ["COAUTHOR_WITH", "FREQUENT_COAUTHOR", "FIRST_WITH_LAST", "COLLEAGUE_OF", "FORMER_SAME_ORG", "CROSS_ORG_COAUTHOR", "INTERNATIONAL_COAUTHOR",
             "CITES", "SELF_CITES", "MUTUAL_CITES", "CO_CITED",
             "AFFILIATED_WITH", "PART_OF", "COLLABORATES_WITH"]
    lines = [
        "# Phase 7: bảng cạnh", "",
        f"- Node Author: {len(authors)}", f"- Node Organization: {len(org_nodes)}", f"- Tổng cạnh: {total}", "",
        "| Quan hệ | Số cạnh |", "|---|---|",
        *[f"| {rel} | {len(tables[rel])} |" for rel in order], "",
    ]
    write_text_atomic(RESULTS / "phase_7_edges.md", "\n".join(lines))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
