"""Phase 1a: crawl on-topic candidate papers from the arXiv API.

One query per submission year, paged in slices of 2000. Every page is cached under
data/raw/arxiv/, so a rerun only fetches what is missing.

Output: data/candidates.jsonl (one paper per line, deduplicated by arXiv id)
"""
import calendar
import sys
import time
import xml.etree.ElementTree as ET

import requests

from common import DATA, RAW, load_json, save_json, write_jsonl

API = "https://export.arxiv.org/api/query"
HEADERS = {"User-Agent": "author-graph-study/1.0"}
PAGE = 2000
DELAY = 5  # arXiv asks for at least 3 s between requests
YEARS = range(2015, 2027)
CACHE = RAW / "arxiv"
NS = {"a": "http://www.w3.org/2005/Atom", "arxiv": "http://arxiv.org/schemas/atom",
      "os": "http://a9.com/-/spec/opensearch/1.1/"}

TERMS = ["data mining", "knowledge discovery", "big data", "data science"]
VENUES = ["KDD", "SIGKDD", "IEEE BigData", "IEEE Big Data", "Conference on Big Data",
          "Knowledge Discovery and Data Mining"]
# Core data mining conferences, added when the keyword-only tier proved too weak (see results/phase_1.md)
DM_VENUES = ["ICDM", "International Conference on Data Mining", "SIAM International Conference on Data Mining",
             "ECML PKDD", "ECML-PKDD", "ECMLPKDD", "Principles and Practice of Knowledge Discovery", "PAKDD"]


def quoted(field, value):
    return f'{field}:"{value}"' if " " in value or "-" in value else f"{field}:{value}"


def date_scope(start, end):
    return f"(cat:cs.* OR cat:stat.ML) AND submittedDate:[{start} TO {end}]"


def build_query(start, end):
    keyword = [quoted(f, t) for t in TERMS for f in ("ti", "abs")]
    venue = [quoted(f, v) for v in VENUES for f in ("co", "jr")]
    return f"({' OR '.join(keyword + venue)}) AND {date_scope(start, end)}"


def build_dm_query(start, end):
    venue = [quoted(f, v) for v in DM_VENUES for f in ("co", "jr")]
    return f"({' OR '.join(venue)}) AND {date_scope(start, end)}"


def text_of(node):
    return " ".join(node.text.split()) if node is not None and node.text else None


def parse_entry(e):
    def text(path):
        return text_of(e.find(path, NS))

    abs_url = text("a:id")
    arxiv_id = abs_url.rsplit("/abs/", 1)[-1]
    base_id, _, version = arxiv_id.rpartition("v")
    return {
        "arxiv_id": base_id or arxiv_id,
        "version": "v" + version if base_id else None,
        "title": text("a:title"),
        "abstract": text("a:summary"),
        "published": text("a:published"),
        "updated": text("a:updated"),
        "authors": [{
            "name": text_of(a.find("a:name", NS)),
            "affiliations": [text_of(x) for x in a.findall("arxiv:affiliation", NS)],
        } for a in e.findall("a:author", NS)],
        "primary_category": e.find("arxiv:primary_category", NS).get("term"),
        "categories": [c.get("term") for c in e.findall("a:category", NS)],
        "doi": text("arxiv:doi"),
        "journal_ref": text("arxiv:journal_ref"),
        "comment": text("arxiv:comment"),
        "url": abs_url,
    }


def fetch_page(query, start):
    """Return (total, papers). Keeps retrying through 429/5xx with long cool-downs."""
    params = {"search_query": query, "start": start, "max_results": PAGE,
              "sortBy": "submittedDate", "sortOrder": "ascending"}
    for attempt in range(10):
        try:
            r = requests.get(API, params=params, headers=HEADERS, timeout=180)
            if r.status_code == 200:
                root = ET.fromstring(r.content)
                total = int(root.find("os:totalResults", NS).text)
                papers = [parse_entry(e) for e in root.findall("a:entry", NS)]
                # arXiv occasionally returns an empty page below the reported total: transient
                if papers or start >= total:
                    return total, papers
                print(f"  empty page at start={start}/{total}, retry {attempt + 1}", file=sys.stderr, flush=True)
            else:
                print(f"  status {r.status_code}, retry {attempt + 1}", file=sys.stderr, flush=True)
        except (requests.RequestException, ET.ParseError) as ex:
            print(f"  {type(ex).__name__}, retry {attempt + 1}", file=sys.stderr, flush=True)
        time.sleep(min(300, 30 * 2 ** attempt))
    raise RuntimeError(f"arXiv request failed repeatedly at start={start}")


def fetch_range(label, begin, end, query_builder=build_query):
    """Fetch all pages of one date range; returns (reported total, papers)."""
    query = query_builder(begin, end)
    papers, start, total = [], 0, None
    while total is None or start < total:
        path = CACHE / f"{label}_{start:05d}.json"
        page = load_json(path)
        if page is None:
            page_total, items = fetch_page(query, start)
            page = {"query": query, "start": start, "total": page_total, "papers": items}
            save_json(path, page)
            time.sleep(DELAY)
        total = page["total"]
        papers += page["papers"]
        print(f"{label}: {len(papers)}/{total}", flush=True)
        if not page["papers"]:
            break
        start += PAGE
    return total, papers


def main():
    seen, papers, report = set(), [], []
    for year in YEARS:
        total, got = fetch_range(str(year), f"{year}01010000", f"{year}12312359")
        if len(got) < total:
            # the API sometimes stops short on a long listing: re-query that year month by month
            print(f"{year}: only {len(got)}/{total}, refetching by month", flush=True)
            got, total = [], 0
            for month in range(1, 13):
                last = calendar.monthrange(year, month)[1]
                t, g = fetch_range(f"{year}-{month:02d}", f"{year}{month:02d}010000", f"{year}{month:02d}{last}2359")
                total += t
                got += g
        new = [p for p in got if p["arxiv_id"] not in seen]
        seen.update(p["arxiv_id"] for p in new)
        papers += new
        report.append((year, total, len(got), len(new)))
    for year in YEARS:
        total, got = fetch_range(f"dm_{year}", f"{year}01010000", f"{year}12312359", build_dm_query)
        new = [p for p in got if p["arxiv_id"] not in seen]
        seen.update(p["arxiv_id"] for p in new)
        papers += new
        report.append((f"dm_{year}", total, len(got), len(new)))
    write_jsonl(DATA / "candidates.jsonl", papers)
    print("year  reported  fetched  new")
    for row in report:
        print("%s  %8d  %7d  %3d" % row)
    print(f"total unique: {len(papers)}")


if __name__ == "__main__":
    main()
