"""Phase 2: enrich the selected papers with OpenAlex (author IDs, ORCID, ROR, references).

Stage A: find each paper by its arXiv DOI, then arXiv URL, then published DOI, then title.
         OpenAlex merges versions (arXiv, ACL, IEEE...) into one work, so a work is accepted when
         one of its locations points to the arXiv id; the weaker steps also check year and authors.
Stage B: for every referenced work, fetch only what the graph needs (authors, title, year, DOI).

Both stages append to JSONL files (one record per line), so a rerun continues where it stopped
and a checkpoint never rewrites hundreds of MB.

Input:  data/selected_5000.csv, data/pool.jsonl
Output: data/raw/openalex_works.jsonl, data/raw/openalex_refs.jsonl, results/phase_2.md
"""
import csv
import json
import os
import re
import sys
import time
from collections import Counter

import requests
from unidecode import unidecode

from common import DATA, RAW, RESULTS, load_env, read_jsonl, write_text_atomic

API = "https://api.openalex.org/works"
WORKS = RAW / "openalex_works.jsonl"
REFS = RAW / "openalex_refs.jsonl"
SELECT = ("id,doi,title,publication_year,publication_date,ids,primary_location,locations,"
          "authorships,referenced_works")
REF_SELECT = "id,doi,title,publication_year,authorships"
BATCH = 50  # OpenAlex allows up to 100 OR-values per filter; 50 keeps URLs short
ARXIV_RE = re.compile(r"arxiv\.org/(?:abs|pdf)/([^/?#]+?)(?:v\d+)?(?:\.pdf)?$|10\.48550/arxiv\.(.+)$", re.I)

load_env()
API_KEY = os.environ.get("OPENALEX_API_KEY") or None


def get(params):
    if API_KEY:
        params = {**params, "api_key": API_KEY}
    for attempt in range(12):
        try:
            r = requests.get(API, params=params, timeout=60)
            if r.status_code == 200:
                return r.json()
            if r.status_code == 400:  # bad query (e.g. odd characters in a title): not retryable
                print(f"  400 for {params.get('filter', '')[:80]}", file=sys.stderr, flush=True)
                return {"results": []}
            print(f"  status {r.status_code}, retry {attempt + 1}", file=sys.stderr, flush=True)
        except requests.RequestException as ex:
            # type only: the exception text contains the URL, and the URL contains the API key
            print(f"  {type(ex).__name__}, retry {attempt + 1}", file=sys.stderr, flush=True)
        time.sleep(min(120, 2 * 2 ** attempt))
    raise RuntimeError("OpenAlex request failed repeatedly")


def short_id(url):
    return url.rsplit("/", 1)[-1] if url else None


def arxiv_ids_of(work):
    """All arXiv ids a work points to (its DOI + every location URL)."""
    urls = [work.get("doi") or ""]
    for loc in work.get("locations") or []:
        urls += [loc.get("landing_page_url") or "", loc.get("pdf_url") or ""]
    out = set()
    for u in urls:
        m = ARXIV_RE.search(u)
        if m:
            out.add((m.group(1) or m.group(2)).lower())
    return out


def norm_title(t):
    return re.sub(r"[^a-z0-9]+", "", unidecode(t or "").lower())


def surnames(names):
    return {unidecode(n).lower().split()[-1] for n in names if n and n.split()}


def plausible_match(paper, work):
    """Guard for the weaker lookups: year within 2 and at least one shared author surname."""
    year = work.get("publication_year")
    if year is None or abs(year - int(paper["published"][:4])) > 2:
        return False
    theirs = [(a.get("author") or {}).get("display_name") or a.get("raw_author_name")
              for a in work.get("authorships") or []]
    return bool(surnames(a["name"] for a in paper["authors"]) & surnames(theirs))


def lookup(values, key, per_request):
    """Run an OR-filter in chunks and return every work found."""
    found = []
    for i in range(0, len(values), per_request):
        chunk = values[i:i + per_request]
        found += get({"filter": f"{key}:" + "|".join(chunk), "select": SELECT, "per-page": 100})["results"]
        time.sleep(0.15)
    return found


def match_batch(batch):
    """batch: lower-cased arxiv id -> paper. Returns arxiv id -> (work, step)."""
    hit = {}

    def by_arxiv_id(results, step):
        for w in results:
            for aid in arxiv_ids_of(w) & (batch.keys() - hit.keys()):
                hit[aid] = (w, step)

    by_arxiv_id(lookup([f"10.48550/arxiv.{a}" for a in batch], "doi", BATCH), "arxiv_doi")
    miss = [a for a in batch if a not in hit]
    by_arxiv_id(lookup([f"{s}://arxiv.org/abs/{a}" for a in miss for s in ("http", "https")],
                       "locations.landing_page_url", 50), "arxiv_url")

    dois = {batch[a]["doi"].lower(): a for a in batch if a not in hit and batch[a]["doi"]}
    for w in lookup(list(dois), "doi", BATCH):
        aid = dois.get((w.get("doi") or "").lower().removeprefix("https://doi.org/"))
        if aid and aid not in hit and plausible_match(batch[aid], w):
            hit[aid] = (w, "published_doi")

    for a in [a for a in batch if a not in hit]:
        title = re.sub(r"[,|:]", " ", batch[a]["title"])[:200]
        for w in get({"filter": f"title.search:{title}", "select": SELECT, "per-page": 5})["results"]:
            same_id = a in arxiv_ids_of(w)
            same_title = norm_title(w.get("title")) == norm_title(batch[a]["title"])
            if same_id or (same_title and plausible_match(batch[a], w)):
                hit[a] = (w, "title")
                break
        time.sleep(0.15)
    return hit


def stage_works(papers):
    done = {r["arxiv_id"] for r in read_jsonl(WORKS)} if WORKS.exists() else set()
    todo = [p for p in papers if p["arxiv_id"] not in done]
    print(f"[A] {len(papers)} papers, {len(todo)} to fetch", flush=True)
    with WORKS.open("a", encoding="utf-8") as out:
        for i in range(0, len(todo), BATCH):
            batch = {p["arxiv_id"].lower(): p for p in todo[i:i + BATCH]}
            hit = match_batch(batch)
            for a, p in batch.items():
                w, how = hit.get(a, (None, None))
                out.write(json.dumps({"arxiv_id": p["arxiv_id"], "matched_by": how, "work": w},
                                     ensure_ascii=False) + "\n")
            out.flush()
            print(f"[A] {i + len(batch)}/{len(todo)}", flush=True)


def compact_authorship(a):
    author = a.get("author") or {}
    return {"id": short_id(author.get("id")), "orcid": short_id(author.get("orcid")),
            "name": author.get("display_name") or a.get("raw_author_name")}


def stage_refs(wanted):
    done = {r["id"] for r in read_jsonl(REFS)} if REFS.exists() else set()
    todo = sorted(wanted - done)
    print(f"[B] {len(wanted)} unique referenced works, {len(todo)} to fetch", flush=True)
    with REFS.open("a", encoding="utf-8") as out:
        for i in range(0, len(todo), BATCH):
            ids = todo[i:i + BATCH]
            res = get({"filter": "openalex:" + "|".join(ids), "select": REF_SELECT, "per-page": BATCH})["results"]
            got = {short_id(w["id"]): w for w in res}
            for wid in ids:
                w = got.get(wid)
                out.write(json.dumps({
                    "id": wid, "found": bool(w),
                    "doi": (w or {}).get("doi"), "title": (w or {}).get("title"),
                    "year": (w or {}).get("publication_year"),
                    "authors": [compact_authorship(a) for a in (w or {}).get("authorships") or []],
                }, ensure_ascii=False) + "\n")
            out.flush()
            if (i // BATCH) % 20 == 0:
                print(f"[B] {i + len(ids)}/{len(todo)}", flush=True)
            time.sleep(0.15)


def report(papers, records):
    n = len(papers)
    wanted_ids = {p["arxiv_id"] for p in papers}
    records = [r for r in records if r["arxiv_id"] in wanted_ids]
    found = [r for r in records if r["work"]]
    how = Counter(r["matched_by"] for r in found)
    slots = [a for r in found for a in r["work"].get("authorships") or []]
    rate = lambda f: sum(1 for a in slots if f(a)) / max(1, len(slots))
    years = {}
    for r in found:
        y = r["work"].get("publication_year")
        row = years.setdefault(y, [0, 0])
        row[0] += 1
        row[1] += not r["work"].get("referenced_works")
    lines = [
        "# Phase 2: OpenAlex", "",
        f"- Bài tìm thấy: {len(found)}/{n} ({len(found) / max(1, n):.1%}). Cổng: ≥ 90%.",
        f"- Cách khớp: {dict(how)}",
        f"- Lượt tác giả: {len(slots)}",
        f"- Có ORCID: {rate(lambda a: (a.get('author') or {}).get('orcid')):.1%}",
        f"- Có cơ quan (ROR): {rate(lambda a: a.get('institutions')):.1%}",
        f"- Có chuỗi cơ quan gốc: {rate(lambda a: a.get('raw_affiliation_strings')):.1%}",
        f"- Bài không có references: {sum(1 for r in found if not r['work'].get('referenced_works'))}", "",
        "| Năm | Số bài | Không có ref |", "|---|---|---|",
        *[f"| {y} | {a} | {b} |" for y, (a, b) in sorted(years.items(), key=lambda kv: kv[0] or 0)], "",
    ]
    write_text_atomic(RESULTS / "phase_2.md", "\n".join(lines))
    print("\n".join(lines))


def main():
    with (DATA / "selected_5000.csv").open(encoding="utf-8-sig") as f:
        ids = {row["arxiv_id"] for row in csv.DictReader(f)}
    papers = [p for p in read_jsonl(DATA / "pool.jsonl") if p["arxiv_id"] in ids]
    RAW.mkdir(parents=True, exist_ok=True)
    stage_works(papers)
    records = read_jsonl(WORKS)
    wanted = {short_id(u) for r in records if r["work"] for u in r["work"].get("referenced_works") or []}
    stage_refs(wanted)
    report(papers, records)


if __name__ == "__main__":
    main()
