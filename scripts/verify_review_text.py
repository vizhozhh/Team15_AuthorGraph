"""Local verification of review evidence against downloaded originals and parsed blocks."""

from collections import Counter
from hashlib import sha256 as digest
import json, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from research_atlas.common import ROOT, read_jsonl, sha256, write_json
from build_review_text import CACHE, OUT, parse


def check(doc, excerpt, blocks):
    (text,) = [
        text
        for anchor, section, text in blocks
        if anchor == excerpt["anchor"]
        and section == excerpt["section"]
        and digest(text.encode()).hexdigest() == excerpt["block_sha256"]
    ]
    assert 0 <= excerpt["start"] < excerpt["end"] <= len(text)
    assert text[excerpt["start"] : excerpt["end"]] == excerpt["quote"]
    assert excerpt.get("link") == doc["url"] + "#" + excerpt["anchor"]


def main():
    docs = json.loads((OUT / "contexts.json").read_text())["documents"]
    files = {sha256(p): p for p in CACHE.iterdir() if p.suffix in (".html", ".pdf")}
    blind = {
        r["evidence"]["paper_id"]: r["evidence"]["source_records"]
        for r in read_jsonl(ROOT / ".local_review/ai/round2.jsonl")
        if r["task"] == "semantic"
    }
    counts = Counter()
    for pid, doc in docs.items():
        path = files[doc["sha256"]]
        assert path.suffix == "." + doc["format"]
        body = ROOT / "release-assets/fulltext_blocks" / (path.stem + ".json")
        assert doc["blocks_sha256"] == sha256(body)
        _, blocks, _ = parse(path)
        assert json.loads(body.read_text()) == list(map(list, blocks))
        counts["fulltext_reparsed"] += 1
        if ctx := doc.get("context"):
            check(doc, ctx, blocks)
            assert ctx["method"] in ctx["quote"] and ctx["target"] in ctx["quote"]
            counts["same_sentence_verified"] += 1
        if pid in blind:
            counts["round2_semantic"] += 1
            for k in ("same_sentence", "method_only", "target_only"):
                if k in blind[pid]:
                    check(doc, blind[pid][k], blocks)
                    counts["round2_" + k] += 1
    assert len(docs) == 180 and len(blind) == 22
    write_json(
        ROOT / "reports/review_text_audit.json",
        dict(
            counts=counts,
            context_sha256=sha256(OUT / "contexts.json"),
            votes_sha256=sha256(OUT / "semantic_votes.json"),
            html_sha256=sha256(ROOT / "data/social/html_index.json"),
        ),
    )
    print(dict(counts))


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    main()
