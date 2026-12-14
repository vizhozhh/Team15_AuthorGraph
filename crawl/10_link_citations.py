"""Phase 6c: link each paper's references to the authors in the graph.

Sources are combined, because neither is complete (20/100 pilot papers had no references on OpenAlex):
  openalex   referenced_works from OpenAlex, with the authors of each cited work
  html       references from the ar5iv page, split by GROBID, resolved to a known work by arXiv id, DOI, or a
             title at least 0.92 similar with matching first-author surname and plausible year
  html_name  references that stay unresolved only count for SELF_CITES, when a citing author's
             name fits a name in that reference (never for citing other people)

An OpenAlex author ID maps to a graph author only if the names are compatible: OpenAlex sometimes
mixes up people who share a name.

Output: data/citation_links.parquet, results/phase_6_citations.md
"""
import json
import re
from collections import Counter, defaultdict

import pandas as pd
from rapidfuzz import fuzz
from unidecode import unidecode

from common import DATA, RAW, RESULTS, read_jsonl, write_text_atomic
from names import compatible, compatible_with_evidence, is_initial_only, tokens
from fulltext import load_fulltext

TITLE_MIN = 92
COMMON_SURNAME_MIN = 20


def short_id(url):
    return url.rsplit("/", 1)[-1] if url else None


def norm_title(t):
    return re.sub(r"[^a-z0-9]+", "", unidecode(t or "").lower())


def norm_doi(doi):
    return (doi or "").lower().removeprefix("https://doi.org/") or None


def surname(name):
    t = tokens(name)
    return t[-1] if t else None


class WorkIndex:
    """Every work we know the authors of: the 5000 papers plus all cited works from OpenAlex."""

    def __init__(self, papers, mentions, refs):
        self.works = {}   # work key -> {"title", "year", "authors": [(oa_id, name) | author_id]}
        self.by_doi, self.by_arxiv, self.by_title, self.title_block = {}, {}, {}, defaultdict(list)
        by_paper = defaultdict(list)
        for m in mentions.itertuples(index=False):
            by_paper[m.arxiv_id].append(m.author_id)
        for p in papers.itertuples(index=False):
            key = f"arxiv:{p.arxiv_id}"
            self.works[key] = {"title": p.title, "year": p.year, "first": p.first_author, "graph_authors": by_paper[p.arxiv_id]}
            self.by_arxiv[p.arxiv_id.lower()] = key
            self.by_doi[f"10.48550/arxiv.{p.arxiv_id.lower()}"] = key
            if isinstance(p.doi, str):
                self.by_doi[p.doi.lower()] = key
            self._index_title(p.title, key)
        for r in refs:
            if not r["found"]:
                continue
            key = r["id"]
            first = r["authors"][0]["name"] if r["authors"] else None
            self.works[key] = {"title": r["title"], "year": r["year"], "first": first, "oa_authors": r["authors"]}
            doi = norm_doi(r.get("doi"))
            if doi and doi not in self.by_doi:
                self.by_doi[doi] = key
            self._index_title(r["title"], key)

    def _index_title(self, title, key):
        t = norm_title(title)
        if len(t) >= 15:
            self.by_title.setdefault(t, key)
            self.title_block[t[:8]].append(t)

    def resolve(self, ref):
        """Return (work key, method) for a reference from the page, or (None, None)."""
        if ref["arxiv"] and ref["arxiv"].lower() in self.by_arxiv:
            return self.by_arxiv[ref["arxiv"].lower()], "arxiv_id"
        doi = norm_doi(ref["doi"])
        if doi and doi in self.by_doi:
            return self.by_doi[doi], "doi"
        t = norm_title(ref["title"])
        if len(t) < 15:
            return None, None
        key = self.by_title.get(t)
        method = "title_exact"
        if key is None:
            best, best_score = None, 0
            for other in self.title_block.get(t[:8], []):
                s = fuzz.ratio(t, other)
                if s > best_score:
                    best, best_score = other, s
            if best_score < TITLE_MIN:
                return None, None
            key, method = self.by_title[best], "title_fuzzy"
        work = self.works[key]
        first_ok = ref["authors"] and work["first"] and surname(ref["authors"][0]) == surname(work["first"])
        year_ok = ref["year"] is None or work["year"] is None or abs(ref["year"] - work["year"]) <= 2
        return (key, method) if first_ok and year_ok else (None, None)


class AuthorMap:
    """OpenAlex author ID -> graph author, checked by name."""

    def __init__(self, mentions):
        self.by_oa = defaultdict(set)
        self.names = defaultdict(set)
        for m in mentions.itertuples(index=False):
            self.names[m.author_id].add(m.name)
            if m.oa_id:
                self.by_oa[m.oa_id].add(m.author_id)

    def graph_authors(self, oa_authors):
        found = []
        for a in oa_authors:
            for author in self.by_oa.get(a.get("id"), ()):
                if any(compatible_with_evidence(a["name"], n) for n in self.names[author]):
                    found.append(author)
                    break
        return found


def self_citers(ref, citing, surname_counts):
    """Citing authors whose name fits this unresolved reference. Common surnames need a full given name."""
    hits = []
    for author_id, name in citing:
        for cited in ref["authors"]:
            if not compatible(cited, name):
                continue
            s = surname(name)
            if surname_counts[s] >= COMMON_SURNAME_MIN and (is_initial_only(cited) or is_initial_only(name)):
                continue
            hits.append(author_id)
            break
    return hits


def main():
    papers = pd.read_parquet(DATA / "papers.parquet")
    mentions = pd.read_parquet(DATA / "mentions.parquet").merge(pd.read_parquet(DATA / "author_clusters.parquet"), on="mention_id")
    mentions = mentions.astype(object).where(mentions.notna(), None)  # NaN is truthy
    first = mentions[mentions["position"] == 0].set_index("arxiv_id")["name"]
    papers = papers.assign(first_author=papers["arxiv_id"].map(first))
    refs = read_jsonl(RAW / "openalex_refs.jsonl")
    # Only the reference lists: whole OpenAlex records take several GB of memory
    works = {}
    with (RAW / "openalex_works.jsonl").open(encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            works[r["arxiv_id"]] = {"referenced_works": (r["work"] or {}).get("referenced_works")}
    index = WorkIndex(papers, mentions, refs)
    amap = AuthorMap(mentions)
    surname_counts = Counter(surname(n) for n in mentions["name"])
    citing_authors = defaultdict(list)
    for m in mentions.itertuples(index=False):
        citing_authors[m.arxiv_id].append((m.author_id, m.name))

    def authors_of(key):
        work = index.works[key]
        return work["graph_authors"] if "graph_authors" in work else amap.graph_authors(work["oa_authors"])

    rows = []
    stats = Counter()
    both_oa = both_page = both_shared = 0
    for n, p in enumerate(papers.itertuples(index=False), 1):
        aid = p.arxiv_id
        own_key = f"arxiv:{aid}"
        seen = {}
        oa_keys = set()
        for url in (works.get(aid) or {}).get("referenced_works") or []:
            key = short_id(url)
            if key in index.works:
                seen[key] = ("openalex", "openalex_id")
                oa_keys.add(key)
        references = load_fulltext(aid)["references"]
        page_keys = set()
        unresolved = []
        for ref in references:
            key, method = index.resolve(ref)
            if key and key != own_key:
                page_keys.add(key)
                seen.setdefault(key, ("html", method))
            elif not key:
                unresolved.append(ref)
        if oa_keys and references:
            both_oa += len(oa_keys)
            both_page += len(page_keys)
            both_shared += len(oa_keys & page_keys)
        stats["papers_with_oa_refs"] += bool(oa_keys)
        stats["papers_with_any_refs"] += bool(seen)
        stats["page_refs"] += len(references)
        stats["page_unresolved"] += len(unresolved)

        for key, (source, method) in seen.items():
            if key == own_key:
                continue
            rows.append({"arxiv_id": aid, "work": key, "source": source, "method": method,
                         "cited_authors": json.dumps(authors_of(key)), "self_only": False})
        for i, ref in enumerate(unresolved):
            hits = self_citers(ref, citing_authors[aid], surname_counts)
            if hits:
                rows.append({"arxiv_id": aid, "work": f"html:{aid}:{i}", "source": "html_name", "method": "name",
                             "cited_authors": json.dumps(hits), "self_only": True})
        if n % 1000 == 0:
            print(f"{n}/{len(papers)}", flush=True)

    table = pd.DataFrame(rows)
    table.to_parquet(DATA / "citation_links.parquet", index=False)
    with_graph = sum(1 for c in table["cited_authors"] if c != "[]")
    lines = [
        "# Phase 6: liên kết trích dẫn", "",
        f"- Liên kết bài → tài liệu: {len(table)}; có ít nhất một tác giả trong đồ thị: {with_graph}",
        f"- Theo nguồn: {table['source'].value_counts().to_dict()}",
        f"- Theo cách khớp: {table['method'].value_counts().to_dict()}",
        f"- Bài có references sau khi hợp nguồn: {stats['papers_with_any_refs']}/{len(papers)} "
        f"(riêng OpenAlex: {stats['papers_with_oa_refs']})",
        f"- References từ HTML: {stats['page_refs']}, không phân giải được: {stats['page_unresolved']}", "",
        "## Ước lượng độ phủ trên các bài có cả hai nguồn", "",
        f"- Tài liệu theo OpenAlex: {both_oa}; HTML phân giải được: {both_page}; trùng: {both_shared}",
        f"- HTML tìm lại được {both_shared / max(1, both_oa):.1%} tài liệu của OpenAlex",
        f"- {both_shared / max(1, both_page):.1%} tài liệu HTML phân giải được cũng có trên OpenAlex", "",
    ]
    write_text_atomic(RESULTS / "phase_6_citations.md", "\n".join(lines))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
