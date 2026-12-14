"""Export the 5000-paper dataset for topic 31 into data/dataset/.

papers_5000.json  one paper per element, everything nested
papers_5000.csv   one paper per row, each author type in its own column
authors.csv       one resolved person per row
authorships.csv   one author slot of one paper per row
references.csv    one cited work of one paper per row
ref_authors.csv   one author of one cited work per row, neither deduplicated nor counted

Output also: results/dataset_report.md
"""
import csv
import json
from collections import Counter, defaultdict

import pandas as pd

from common import DATA, RAW, RESULTS, read_jsonl, write_text_atomic
from fulltext import load_fulltext
from names import compatible_with_evidence

OUT = DATA / "dataset"
AUTHOR_COLUMNS = {"sole_author": "sole_author", "first_author": "first_author",
                  "last_author": "last_author", "coauthors": "coauthor"}
REFERENCE_FIELDS = ["arxiv_id", "ref_index", "title", "year", "doi", "source", "authors"]
REF_AUTHOR_FIELDS = ["arxiv_id", "ref_index", "name", "orcid", "openalex_id", "author_id", "role_in_ref"]


def short_id(url):
    return url.rsplit("/", 1)[-1] if url else None


def clean(value):
    """None instead of NaN, so JSON and CSV stay clean."""
    return None if value is None or value != value else value


def role(position, n):
    if n == 1:
        return "sole_author"
    return "first_author" if position == 0 else "last_author" if position == n - 1 else "coauthor"


def write_csv(path, rows, fields):
    with path.open("w", newline="", encoding="utf-8-sig") as f:  # BOM: Excel reads accented names correctly
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def write_record(f, record, first):
    """One paper of the JSON array, multi-line. Its closing brace alone on a line lets common.iter_records read it back."""
    if not first:
        f.write(",\n")
    f.write(json.dumps(record, ensure_ascii=False, indent=1))


def display(author):
    """Name plus the strongest identifier, as shown in the per-paper CSV."""
    identifier = author["orcid"] or author["email"]
    return f"{author['name']} ({identifier})" if identifier else author["name"]


def load_orgs():
    table = pd.read_parquet(DATA / "mention_orgs.parquet")
    table = table.astype(object).where(table.notna(), None)
    orgs = defaultdict(list)
    for o in table.itertuples(index=False):
        orgs[o.mention_id].append({"ror": o.ror, "name": o.org_name, "country": o.country,
                                   "top_ror": o.top_ror, "top_name": o.top_name, "source": o.source})
    return orgs


class AuthorLookup:
    """Map a cited author to a person in the dataset: by ORCID, else OpenAlex ID with a name check."""

    def __init__(self, mentions):
        self.by_orcid, self.by_oa, self.names = {}, defaultdict(set), defaultdict(set)
        for m in mentions.itertuples(index=False):
            self.names[m.author_id].add(m.name)
            for orcid in (m.orcid, m.assigned_orcid):
                if orcid:
                    self.by_orcid.setdefault(orcid, m.author_id)
            if m.oa_id:
                self.by_oa[m.oa_id].add(m.author_id)

    def find(self, name, orcid, oa_id):
        candidates = [self.by_orcid[orcid]] if orcid in self.by_orcid else sorted(self.by_oa.get(oa_id, ()))
        for author in candidates:
            if any(compatible_with_evidence(name, n) for n in self.names[author]):
                return author
        return None


def references_of(paper, work, refs, lookup):
    """Cited works from OpenAlex; for a paper OpenAlex has none of, from its PDF."""
    out = []
    for url in (work or {}).get("referenced_works") or []:
        rid = short_id(url)
        r = refs.get(rid)
        if not r or not r["found"]:
            out.append({"title": None, "year": None, "doi": None, "source": "openalex_unresolved", "authors": []})
            continue
        authors = []
        n = len(r["authors"])
        for i, a in enumerate(r["authors"]):
            authors.append({"name": a["name"], "orcid": a.get("orcid"), "openalex_id": a.get("id"),
                            "author_id": lookup.find(a["name"], a.get("orcid"), a.get("id")),
                            "role_in_ref": role(i, n)})
        out.append({"title": r["title"], "year": r["year"], "doi": (r.get("doi") or "").removeprefix("https://doi.org/") or None,
                    "source": "openalex", "authors": authors})
    if not out and paper.has_html:
        for ref in load_fulltext(paper.arxiv_id)["references"]:
            n = len(ref["authors"])
            out.append({"title": ref["title"], "year": ref["year"], "doi": ref["doi"], "source": "html",
                        "authors": [{"name": a, "orcid": None, "openalex_id": None, "author_id": None,
                                     "role_in_ref": role(i, n)} for i, a in enumerate(ref["authors"])]})
    return out


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    papers = pd.read_parquet(DATA / "papers.parquet")
    mentions = pd.read_parquet(DATA / "mentions.parquet").merge(pd.read_parquet(DATA / "author_clusters.parquet"), on="mention_id")
    mentions = mentions.astype(object).where(mentions.notna(), None)
    identity = pd.read_parquet(DATA / "author_identity.parquet")
    id_info = identity.set_index("author_id").to_dict("index")
    orgs = load_orgs()
    venue_path = DATA / "venue_confirmed.csv"
    venue = {}
    if venue_path.exists():
        venue = {r["arxiv_id"]: r for r in csv.DictReader(venue_path.open(encoding="utf-8-sig"))}
    # Only the reference list: whole OpenAlex records would not fit in memory next to the rest
    works = {}
    with (RAW / "openalex_works.jsonl").open(encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            works[r["arxiv_id"]] = {"referenced_works": (r["work"] or {}).get("referenced_works")}
    refs = {r["id"]: r for r in read_jsonl(RAW / "openalex_refs.jsonl")}
    lookup = AuthorLookup(mentions)

    by_paper = defaultdict(list)
    for m in mentions.itertuples(index=False):
        by_paper[m.arxiv_id].append(m)

    # Written paper by paper: the file passes 400 MB and building it in memory ran out of RAM
    paper_rows, authorship_rows = [], []
    sources, conf = Counter(), Counter()
    with_refs = n_references = n_ref_authors = 0
    json_tmp, ref_tmp, ra_tmp = OUT / "papers_5000.json.tmp", OUT / "references.csv.tmp", OUT / "ref_authors.csv.tmp"
    json_file = json_tmp.open("w", encoding="utf-8")
    ref_file = ref_tmp.open("w", newline="", encoding="utf-8-sig")
    ra_file = ra_tmp.open("w", newline="", encoding="utf-8-sig")
    ref_writer = csv.DictWriter(ref_file, fieldnames=REFERENCE_FIELDS)
    ra_writer = csv.DictWriter(ra_file, fieldnames=REF_AUTHOR_FIELDS)
    ref_writer.writeheader()
    ra_writer.writeheader()
    json_file.write("[\n")
    for number, p in enumerate(papers.itertuples(index=False)):
        aid = p.arxiv_id
        authors = []
        for m in sorted(by_paper[aid], key=lambda x: x.position):
            info = id_info[m.author_id]
            org_list = orgs.get(m.mention_id, [])
            authors.append({
                "author_id": m.author_id, "identity_key": info["identity_key"], "id_source": info["id_source"],
                "name": m.name, "position": m.position, "role": m.role, "orcid": m.orcid, "raw_orcid": m.raw_orcid,
                "tex_orcid": m.tex_orcid, "openalex_id": m.oa_id, "email": m.email, "email_method": m.email_method,
                "is_corresponding": bool(m.is_corresponding),
                "organizations": [{k: o[k] for k in ("ror", "name", "country", "top_name")} for o in org_list],
                "raw_affiliations": json.loads(m.raw_affiliations),
            })
            authorship_rows.append({
                "arxiv_id": aid, "year": p.year, "position": m.position, "role": m.role, "author_id": m.author_id,
                "name_in_paper": m.name, "orcid": m.orcid, "raw_orcid": m.raw_orcid, "tex_orcid": m.tex_orcid,
                "openalex_id": m.oa_id, "email": m.email, "email_method": m.email_method,
                "is_corresponding": bool(m.is_corresponding),
                "organizations": "; ".join(o["name"] for o in org_list), "ror_ids": ";".join(o["ror"] for o in org_list),
                "countries": ";".join(sorted({o["country"] for o in org_list if o["country"]})),
                "raw_affiliations": " | ".join(json.loads(m.raw_affiliations)),
            })
        work = works.get(aid) if p.has_openalex else None
        references = references_of(p, work, refs, lookup)
        ref_authors = []
        for i, ref in enumerate(references):
            ref["ref_index"] = i
            ref_writer.writerow({"arxiv_id": aid, "ref_index": i, "title": ref["title"], "year": ref["year"], "doi": ref["doi"],
                                 "source": ref["source"], "authors": "; ".join(a["name"] for a in ref["authors"])})
            sources[ref["source"]] += 1
            for a in ref["authors"]:
                ref_authors.append({**a, "ref_index": i})
                ra_writer.writerow({"arxiv_id": aid, "ref_index": i, "name": a["name"], "orcid": a["orcid"],
                                    "openalex_id": a["openalex_id"], "author_id": a["author_id"], "role_in_ref": a["role_in_ref"]})
        v = venue.get(aid, {})
        record = {
            "arxiv_id": aid, "title": p.title, "abstract": p.abstract, "published": p.published, "year": p.year,
            "primary_category": p.primary_category, "categories": p.categories.split(), "tier": p.tier,
            "comment": clean(p.comment), "journal_ref": clean(p.journal_ref), "doi": clean(p.doi), "url": p.url,
            "venue_confirmed": v.get("venue_confirmed"), "venue_detail": v.get("detail") or None,
            "has_openalex": bool(p.has_openalex), "openalex_rejected": bool(p.openalex_rejected),
            "has_html": bool(p.has_html), "authors": authors, "references": references, "ref_authors": ref_authors,
        }
        write_record(json_file, record, number == 0)
        n_references += len(references)
        n_ref_authors += len(ref_authors)
        with_refs += any(r["source"] in ("openalex", "html") for r in references)
        conf[record["venue_confirmed"]] += 1
        row = {k: record[k] for k in ("arxiv_id", "title", "abstract", "published", "year", "primary_category", "tier", "doi", "url",
                                      "venue_confirmed", "has_openalex", "has_html")}
        row["categories"] = p.categories
        row["n_authors"] = len(authors)
        row["n_references"] = len(references)
        for column, kind in AUTHOR_COLUMNS.items():
            row[column] = "; ".join(display(a) for a in authors if a["role"] == kind)
        row["corresponding_authors"] = "; ".join(display(a) for a in authors if a["is_corresponding"])
        paper_rows.append(row)

    json_file.write("\n]\n")
    for f in (json_file, ref_file, ra_file):
        f.close()
    json_tmp.replace(OUT / "papers_5000.json")
    ref_tmp.replace(OUT / "references.csv")
    ra_tmp.replace(OUT / "ref_authors.csv")
    write_csv(OUT / "papers_5000.csv", paper_rows, list(paper_rows[0]))
    write_csv(OUT / "authorships.csv", authorship_rows, list(authorship_rows[0]))

    joined = defaultdict(list)
    for m in mentions.itertuples(index=False):
        joined[m.author_id].append(m)
    author_rows = []
    for author_id, ms in joined.items():
        info = id_info[author_id]
        names = Counter(m.name for m in ms)
        history = defaultdict(list)
        countries = set()
        for m in ms:
            for o in orgs.get(m.mention_id, []):
                history[o["name"]].append(m.year)
                if o["country"]:
                    countries.add(o["country"])
        author_rows.append({
            "author_id": author_id, "identity_key": info["identity_key"], "id_source": info["id_source"],
            "orcids": info["orcids"], "openalex_ids": info["openalex_ids"],
            "name": max(names, key=lambda n: (names[n], len(n))), "name_variants": info["name_variants"],
            "emails": info["emails"],
            "org_history": "; ".join(f"{name} ({min(y)}-{max(y)})" for name, y in sorted(history.items(), key=lambda kv: min(kv[1]))),
            "countries": ";".join(sorted(countries)), "flags": info["flags"], "n_papers": len({m.arxiv_id for m in ms}),
            "first_year": min(m.year for m in ms), "last_year": max(m.year for m in ms),
        })
    write_csv(OUT / "authors.csv", author_rows, list(author_rows[0]))

    a = pd.DataFrame(author_rows)
    au = pd.DataFrame(authorship_rows)
    lines = [
        "# Bộ dữ liệu 5000 bài", "",
        f"- Bài: {len(paper_rows)}; lượt tác giả: {len(au)}; tác giả: {len(a)}; lượt tham khảo: {n_references}; "
        f"lượt tác giả trong tham khảo: {n_ref_authors}",
        f"- Bài có HTML: {papers['has_html'].sum()}; có OpenAlex: {papers['has_openalex'].sum()}; bài có references: {with_refs}", "",
        "| Tier | Số bài |", "|---|---|", *[f"| {k} | {v} |" for k, v in papers["tier"].value_counts().items()], "",
        "| Xác nhận venue | Số bài |", "|---|---|", *[f"| {k} | {v} |" for k, v in conf.most_common()], "",
        "| Năm | Số bài |", "|---|---|", *[f"| {k} | {v} |" for k, v in papers["year"].value_counts().sort_index().items()], "",
        "| Căn cứ định danh | Số tác giả | Tỉ lệ |", "|---|---|---|",
        *[f"| {k} | {v} | {v / len(a):.1%} |" for k, v in a["id_source"].value_counts().items()], "",
        f"- Lượt tác giả có email: {au['email'].notna().mean():.1%}; có tổ chức: {(au['ror_ids'] != '').mean():.1%}",
        f"- Tác giả có ≥ 2 bài: {(a['n_papers'] >= 2).sum()}; cờ `multi_orcid`: {a['flags'].str.contains('multi_orcid').sum()}; "
        f"cờ `review`: {a['flags'].str.contains('review').sum()}",
        f"- Nguồn tham khảo: {dict(sources)}", "",
    ]
    write_text_atomic(RESULTS / "dataset_report.md", "\n".join(lines))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
