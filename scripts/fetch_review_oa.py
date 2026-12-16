"""Use only open locations in archived OpenAlex records, linked by the exact work ID."""

from pathlib import Path
import sys
import json, re, time
import requests

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from research_atlas.common import ROOT, read_jsonl, sha256, write_json
from fetch_review_text import CACHE, fetch


def sources(base):
    pids = {r["paper_id"] for r in read_jsonl(ROOT / "data/semantic/relations.jsonl")}
    links = {}
    for p in read_jsonl(ROOT / "data/focus3155/papers.jsonl"):
        pid = p["paperId"]
        if pid not in pids or not pid.startswith("paper:openalex:"):
            continue
        for f in p["source_files"]:
            if not f.startswith("data/raw/openalex/") or ".." in Path(f).parts:
                continue
            d = json.loads((base / f).read_text())
            o = next((a for a in d.get("results", [d]) if a["id"].split("/")[-1] == pid.split(":")[-1]), None)
            if not o:
                continue
            url = o["open_access"].get("oa_url") or ""
            if o["open_access"]["is_oa"] and url:
                links[pid] = dict(url=url, record=sha256(base / f), doi=p["doi"])
            break
    return links


def main():
    base = Path(sys.argv[1])
    links = sources(base)
    ids = []
    for pid, row in links.items():
        url = row["url"]
        if re.fullmatch(r"https://arxiv.org/pdf/\d{4}\.\d{4,5}", url):
            ids.append(url.rsplit("/", 1)[1])
        elif re.fullmatch(r"https://dl.acm.org/doi/pdf/10\.1145/\d+\.\d+", url) and url.endswith(row["doi"]):
            time.sleep(1.2)
            try:
                r = requests.get(
                    url, timeout=15, allow_redirects=False, headers={"User-Agent": "ResearchAtlasFocus3155/1.0"}
                )
                print(pid, r.status_code, len(r.content), flush=True)
                if r.status_code == 200 and r.content.startswith(b"%PDF-"):
                    file = CACHE / (pid.split(":")[-1] + ".pdf")
                    file.write_bytes(r.content)
                    row["pdf_sha256"] = sha256(file)
                else:
                    row["http_status"] = r.status_code
            except requests.RequestException as ex:
                row["error"] = type(ex).__name__
    write_json(CACHE / "oa_locations.json", links)
    fetch(ids)


if __name__ == "__main__":
    main()
