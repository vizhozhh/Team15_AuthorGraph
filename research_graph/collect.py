"""Resumable arXiv text enrichment; title checks reject mismatched records."""
from __future__ import annotations

import json
import time
import xml.etree.ElementTree as ET
from difflib import SequenceMatcher

import requests

from .storage import csv_rows, normalise, paper_id


def fetch_abstracts(root, output_path, limit=None, delay=3.1, session=None):
    session = session or requests.Session()
    papers = list(csv_rows(root / "data/dataset/papers_5000.csv"))
    existing = {}
    if output_path.exists():
        for line in output_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                row = json.loads(line)
                existing[paper_id(row["arxiv_id"])] = row
    todo = [p for p in papers if paper_id(p["arxiv_id"]) not in existing]
    if limit is not None:
        todo = todo[:limit]
    rejected = []
    output_path.parent.mkdir(parents=True, exist_ok=True)
    ns = {"a": "http://www.w3.org/2005/Atom"}
    fetched = 0
    for start in range(0, len(todo), 30):
        batch = {paper_id(p["arxiv_id"]): p for p in todo[start:start + 30]}
        for attempt in range(3):
            try:
                response = session.get("https://export.arxiv.org/api/query", params={"id_list": ",".join(batch), "max_results": 30},
                                       headers={"User-Agent": "AcademicResearchGraph/1.0"}, timeout=45)
                response.raise_for_status()
                break
            except requests.RequestException as exc:
                if attempt == 2:
                    raise RuntimeError(f"arXiv batch {start // 30 + 1} thất bại; dữ liệu trước đó đã lưu, chạy lại để tiếp tục.") from exc
                time.sleep(5 * (attempt + 1))
        feed = ET.fromstring(response.content)
        accepted = []
        for entry in feed.findall("a:entry", ns):
            pid = paper_id(entry.findtext("a:id", "", ns).rsplit("/abs/", 1)[-1])
            title = " ".join(entry.findtext("a:title", "", ns).split())
            abstract = " ".join(entry.findtext("a:summary", "", ns).split())
            if pid not in batch:
                continue
            if SequenceMatcher(None, normalise(title), normalise(batch[pid]["title"])).ratio() < .92:
                rejected.append({"paper_id": pid, "reason": "title_mismatch", "api_title": title})
                continue
            if abstract:
                accepted.append({"arxiv_id": pid, "abstract": abstract, "source_url": "https://arxiv.org/abs/" + pid,
                                 "source": "arxiv_atom_api", "verified_title": title})
        with output_path.open("a", encoding="utf-8") as stream:
            for row in accepted:
                stream.write(json.dumps(row, ensure_ascii=False) + "\n")
        fetched += len(accepted)
        print(f"Text enrichment: {min(start + 30, len(todo))}/{len(todo)}, accepted {fetched}", flush=True)
        if start + 30 < len(todo):
            time.sleep(max(3.1, delay))
    return {"new_abstracts": fetched, "previous_abstracts": len(existing), "rejected": rejected,
            "scope": "arXiv API title-verified records; mismatches do not overwrite local data"}
