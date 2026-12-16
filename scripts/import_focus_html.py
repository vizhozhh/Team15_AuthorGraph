"""Import verified arXiv HTML cache. Keep body text in an ignored local directory."""

import argparse
import json
from pathlib import Path
import re
import sys

from bs4 import BeautifulSoup

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from research_atlas.common import ROOT, read_jsonl, write_json, sha256

DATA = ROOT / "data/focus3155"


def extract(folder):
    local = ROOT / "release-assets/focus_text"
    local.mkdir(parents=True, exist_ok=True)
    ids = {r["paperId"] for r in read_jsonl(DATA / "papers.jsonl")}
    entries = []
    for path in sorted(folder.glob("*.html")):
        paper = "paper:arxiv:" + path.stem
        if paper not in ids:
            continue
        meta = json.loads(path.with_suffix(".meta.json").read_text())
        url = "https://arxiv.org/html/" + path.stem
        if (
            meta["paper_id"] != path.stem
            or meta["sha256"] != sha256(path)
            or not re.fullmatch(re.escape(url) + r"(?:v\d+)?/?", meta["final_url"])
        ):
            raise ValueError(f"HTML provenance mismatch for {paper}")
        soup = BeautifulSoup(path.read_text(encoding="utf-8"), "html.parser")
        block = soup.select_one(".ltx_keywords")
        raw = " ".join(block.stripped_strings) if block else ""
        clean = re.sub(r"^\s*(?:key\s*words?|index terms)\s*[:—–-]?\s*", "", raw, flags=re.I)
        keywords = [k.strip().rstrip(".") for k in re.split("[,;•]", clean) if k.strip()]
        for element in soup.select("script, style, nav, .ltx_bibliography, .ltx_authors, .ltx_role_author"):
            element.decompose()
        body = soup.select_one("article")
        if not body or not body.select_one(".ltx_section"):
            raise ValueError(f"No article sections for {paper}")
        text = " ".join(body.stripped_strings)
        dest = local / path.with_suffix(".txt").name
        dest.write_text(text, encoding="utf-8")
        entries.append(
            dict(
                paper_id=paper,
                url=meta["final_url"],
                html_sha256=meta["sha256"],
                body_sha256=sha256(dest),
                chars=len(text),
                keyword_block=raw,
                keywords=keywords,
            )
        )
    if not entries:
        raise ValueError("No Focus HTML found")
    report = dict(
        focus_sha256=sha256(DATA / "manifest.json"),
        papers=len(entries),
        papers_with_keywords=sum(bool(e["keywords"]) for e in entries),
        keywords=sum(len(e["keywords"]) for e in entries),
        entries=entries,
    )
    write_json(ROOT / "data/social/html_index.json", report)
    print(report["papers"], report["papers_with_keywords"], report["keywords"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    extract(parser.parse_args().cache)
