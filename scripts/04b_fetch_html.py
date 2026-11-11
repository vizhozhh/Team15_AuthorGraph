"""Phase 3b: fetch the HTML of papers from ar5iv.labs.arxiv.org (arXiv Labs, built from the LaTeX source).

The only source of full text for the dataset. ar5iv's robots.txt has no crawl delay, while arxiv.org asks for
15 seconds. Four connections, and it stops when the site answers 429 or 403 repeatedly. Redirects are not
followed off ar5iv: a paper without HTML redirects to arxiv.org, which has its own rules.

Output: data/html/<id>.html.gz, data/raw/html_status.jsonl
"""
import csv
import gzip
import hashlib
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from urllib.parse import urljoin, urlparse

import pandas as pd
import requests

from common import DATA, RAW, read_jsonl

HTML_DIR = DATA / "html"
STATUS = RAW / "html_status.jsonl"
BASE = "https://ar5iv.labs.arxiv.org/html/"
HOST = urlparse(BASE).netloc
HEADERS = {"User-Agent": "author-graph-study/1.0"}
WORKERS = 4
DELAY = 0.2  # per worker, so about 3 to 4 requests per second in total
STOP_AFTER = 3
SEED = "20261031"


def html_path(arxiv_id):
    return HTML_DIR / (arxiv_id.replace("/", "_") + ".html.gz")


def fetch(arxiv_id):
    """Return (status, http code, bytes of HTML). Status: ok, no_html, blocked or error."""
    url = BASE + arxiv_id
    for _ in range(3):  # only redirects inside ar5iv are followed
        try:
            r = requests.get(url, headers=HEADERS, timeout=60, allow_redirects=False)
        except requests.RequestException as ex:
            print(f"  {arxiv_id}: {type(ex).__name__}", file=sys.stderr, flush=True)
            return "error", None, None
        if r.is_redirect:
            url = urljoin(url, r.headers.get("Location", ""))
            if urlparse(url).netloc != HOST:
                return "no_html", r.status_code, None
            continue
        if r.status_code in (429, 403):
            return "blocked", r.status_code, None
        if r.status_code != 200:
            return "no_html" if r.status_code == 404 else "error", r.status_code, None
        # A page LaTeXML could not build has no document body
        return ("ok", 200, r.content) if b"ltx_document" in r.content else ("no_html", 200, None)
    return "error", None, None


def fetch_and_save(arxiv_id):
    started = time.time()
    status, code, body = fetch(arxiv_id)
    if body:
        html_path(arxiv_id).write_bytes(gzip.compress(body))
    record = {"arxiv_id": arxiv_id, "status": status, "http": code, "bytes": len(body) if body else 0,
              "seconds": round(time.time() - started, 2)}
    time.sleep(DELAY)
    return record


def tie_break(arxiv_id):
    return hashlib.sha256(f"{SEED}:{arxiv_id}".encode()).hexdigest()



def papers_by_priority(selected):
    """Every selected paper, most useful first, so stopping early loses the least: clusters waiting for
    evidence (review, multi_orcid), then an author without ORCID or no references, then the rest, which still
    give emails and ORCIDs to check identities independently of OpenAlex."""
    of_paper = lambda mention_id: mention_id.rsplit("#", 1)[0]
    clusters = pd.read_parquet(DATA / "author_clusters.parquet")
    identity = pd.read_parquet(DATA / "author_identity.parquet")
    flagged = identity[identity["flags"].fillna("") != ""]["author_id"]
    urgent = set(clusters[clusters["author_id"].isin(flagged)]["mention_id"].map(of_paper))
    mentions = pd.read_parquet(DATA / "mentions.parquet", columns=["arxiv_id", "orcid"])
    lacking = set(mentions[mentions["orcid"].isna()]["arxiv_id"])
    works = {r["arxiv_id"]: r["work"] for r in read_jsonl(RAW / "openalex_works.jsonl")}
    lacking |= {a for a in selected if not (works.get(a) or {}).get("referenced_works")}
    return sorted(selected, key=lambda a: (a not in urgent, a not in lacking, tie_break(a)))


def main():
    with (DATA / "selected_5000.csv").open(encoding="utf-8-sig") as f:
        selected = [r["arxiv_id"] for r in csv.DictReader(f)]
    wanted = papers_by_priority(selected)

    HTML_DIR.mkdir(parents=True, exist_ok=True)
    # A blocked or failed request is not a result, so those papers are tried again on the next run
    # A page removed from the folder, because its paper left the selection, is fetched again if the paper returns
    done = {r["arxiv_id"] for r in read_jsonl(STATUS) if r["status"] == "no_html" or
            (r["status"] == "ok" and html_path(r["arxiv_id"]).exists())} if STATUS.exists() else set()
    todo = [a for a in wanted if a not in done]
    print(f"{len(wanted)} wanted, {len(todo)} to fetch", flush=True)

    blocked_in_a_row = 0
    started = time.time()
    with STATUS.open("a", encoding="utf-8") as log, ThreadPoolExecutor(WORKERS) as pool:
        futures = [pool.submit(fetch_and_save, aid) for aid in todo]
        for i, fut in enumerate(as_completed(futures), 1):
            record = fut.result()
            log.write(json.dumps(record) + "\n")
            log.flush()
            blocked_in_a_row = blocked_in_a_row + 1 if record["status"] == "blocked" else 0
            if blocked_in_a_row >= STOP_AFTER:
                pool.shutdown(wait=False, cancel_futures=True)
                print(f"STOP: {STOP_AFTER} blocked answers in a row (HTTP {record['http']}). Not retrying.", flush=True)
                sys.exit(2)
            if i % 100 == 0:
                print(f"{i}/{len(todo)} in {time.time() - started:.0f}s", flush=True)
    print(f"fetched {len(todo)} in {time.time() - started:.0f}s", flush=True)


if __name__ == "__main__":
    main()
