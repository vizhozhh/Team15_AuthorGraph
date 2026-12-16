"""Cache targeted arXiv full text for the 182 reviewed pairs. Never send reviews to arXiv."""

from datetime import datetime, timezone
from pathlib import Path
import argparse
import json
import re
import sys
import time

import requests
from lxml import html

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from research_atlas.common import ROOT, read_jsonl, sha256, write_json

CACHE = ROOT / "release-assets/review_cache"


def fetch(ids, folder=CACHE):
    folder.mkdir(parents=True, exist_ok=True)
    client = requests.Session()
    client.headers["User-Agent"] = "ResearchAtlasFocus3155/1.0 (academic evidence verification)"
    last = 0
    for i, aid in enumerate(ids, 1):
        if not re.fullmatch(r"[0-9]{4}\.[0-9]{4,5}", aid):
            raise ValueError(aid)
        meta = folder / (aid + ".meta.json")
        if meta.exists():
            data = json.loads(meta.read_text())
            if (
                data.get("status") == "fetched"
                and sha256(folder / (aid + "." + data["format"])) == data["sha256"]
            ):
                continue
        attempts = []
        for fmt in ("html", "pdf"):
            time.sleep(max(0, 1.1 - (time.monotonic() - last)))
            url = f"https://arxiv.org/{fmt}/{aid}"
            last = time.monotonic()
            try:
                with client.get(url, timeout=(6, 22), allow_redirects=False, stream=True) as r:
                    attempts.append([fmt, r.status_code])
                    if r.status_code in (403, 429, 503):
                        write_json(meta, dict(status="paused", attempts=attempts))
                        raise SystemExit(f"Back off {aid} {r.status_code}")
                    if r.status_code != 200:
                        continue
                    payload = bytearray()
                    for chunk in r.iter_content(65536):
                        payload.extend(chunk)
                        if len(payload) > 22000000:
                            break
                    if not 2000 < len(payload) <= 22000000:
                        continue
                    if fmt == "html" and not html.fromstring(bytes(payload)).xpath("//article//section"):
                        continue
                    if fmt == "pdf" and not payload.startswith(b"%PDF-"):
                        continue
                    dst = folder / (aid + "." + fmt)
                    dst.write_bytes(payload)
                    write_json(
                        meta,
                        dict(
                            paper_id=aid,
                            final_url=url,
                            requested_url=url,
                            format=fmt,
                            sha256=sha256(dst),
                            status="fetched",
                            retrieved_at=datetime.now(timezone.utc).isoformat(),
                            attempts=attempts,
                        ),
                    )
                    print(i, aid, fmt, len(payload), flush=True)
                    break
            except requests.RequestException as exc:
                attempts.append([fmt, type(exc).__name__])
        else:
            write_json(meta, dict(status="missing", attempts=attempts))
            print(i, aid, attempts, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    report = json.loads((ROOT / ".local_review/ai/summary.json").read_text())
    urgent = {
        x["item"]["evidence"]["paper_id"] for x in report["needs_review"] if x["item"]["task"] == "semantic"
    }
    pool = [
        x
        for x in read_jsonl(ROOT / "data/semantic/relations.jsonl")
        if x["paper_id"].startswith("paper:arxiv:")
    ]
    pool.sort(key=lambda x: (x["paper_id"] not in urgent, x["spans"][1]["kind"] != "Dataset", x["paper_id"]))
    fetch([r["paper_id"].split(":")[-1] for r in pool][: args.limit])
