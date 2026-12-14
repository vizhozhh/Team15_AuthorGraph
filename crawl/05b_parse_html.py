"""Phase 3b: turn the fetched ar5iv pages into data/html_parsed/<id>.json.

Same fields as a parsed PDF: title, authors (name, emails, ORCIDs, affiliations), references split by GROBID,
plus every email of the front matter. Resumable: a page already parsed is skipped.

Output: data/html_parsed/<id>.json
"""
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

import requests

from common import DATA, RAW, read_jsonl, write_text_atomic
from html_doc import parse_citations, read_gz

HTML_DIR = DATA / "html"
OUT_DIR = DATA / "html_parsed"
WORKERS = 4


def out_path(html_file):
    return OUT_DIR / (html_file.name.removesuffix(".html.gz") + ".json")


def process(html_file):
    doc = read_gz(html_file)
    for attempt in range(6):
        try:
            doc["references"] = parse_citations(doc["references"])
            break
        except (requests.RequestException, ValueError) as ex:
            print(f"  {html_file.name}: {type(ex).__name__}", file=sys.stderr, flush=True)
            time.sleep(5 * (attempt + 1))
    else:
        # Keep the raw text rather than lose the paper; the export can still show it
        doc["references"] = [{"title": None, "authors": [], "year": None, "doi": r["doi"], "arxiv": r["arxiv"],
                              "raw": r["raw"]} for r in doc["references"]]
        doc["citations_unsplit"] = True
    write_text_atomic(out_path(html_file), json.dumps(doc, ensure_ascii=False, indent=1))
    return html_file.name


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    todo = [p for p in sorted(HTML_DIR.glob("*.html.gz")) if not out_path(p).exists()]
    print(f"{len(todo)} pages to parse", flush=True)
    started = time.time()
    with ThreadPoolExecutor(WORKERS) as pool:
        futures = [pool.submit(process, p) for p in todo]
        for i, fut in enumerate(as_completed(futures), 1):
            fut.result()
            if i % 100 == 0:
                print(f"{i}/{len(todo)} in {time.time() - started:.0f}s", flush=True)
    print(f"parsed {len(todo)} in {time.time() - started:.0f}s", flush=True)


if __name__ == "__main__":
    main()
