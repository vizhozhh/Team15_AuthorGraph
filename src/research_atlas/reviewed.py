"""Join two blinded AI votes and source excerpts without touching human decisions."""

import json
from hashlib import sha256 as digest
from .common import ROOT, sha256, read_jsonl
from .aliases import variants

OUT = ROOT / "data/reviewed"
LABELS = {
    "both_support": "Hai AI cùng ủng hộ",
    "both_reject": "Hai AI cùng bác",
    "disagree": "Hai AI chưa thống nhất",
    "uncertain": "Chưa đủ dữ liệu",
}


def review_status(a, b):
    if {a, b} - {"support", "reject", "uncertain"}:
        raise ValueError("Invalid AI label")
    return "uncertain" if "uncertain" in (a, b) else "disagree" if a != b else "both_" + a


def evidence_index(rows):
    audit = json.loads((ROOT / "reports/review_text_audit.json").read_text(encoding="utf-8"))
    if (
        sha256(OUT / "contexts.json") != audit["context_sha256"]
        or sha256(OUT / "semantic_votes.json") != audit["votes_sha256"]
        or sha256(ROOT / "data/social/html_index.json") != audit["html_sha256"]
    ):
        raise ValueError("Review evidence changed since last verification")
    votes = json.loads((OUT / "semantic_votes.json").read_text(encoding="utf-8"))
    extra = json.loads((OUT / "contexts.json").read_text(encoding="utf-8"))
    key = sha256(ROOT / "data/semantic/relations.jsonl")
    if (
        votes["relations_sha256"] != key
        or extra["relations_sha256"] != key
        or extra["focus_sha256"] != sha256(ROOT / "data/focus3155/manifest.json")
        or votes["comparison_sha256"] != sha256(ROOT / "reports/ai_comparison.json")
    ):
        raise ValueError("Review snapshot mismatch")
    claims = votes["votes"]
    docs = extra["documents"]
    if set(claims) != {r["paper_id"] for r in rows} or not docs.keys() <= claims.keys():
        raise ValueError("Unexpected paper in review")
    titles = {p["paperId"]: p["title"] for p in read_jsonl(ROOT / "data/focus3155/papers.jsonl")}
    results = {}
    for row in rows:
        pid = row["paper_id"]
        vote = claims[pid]
        m, t = row["spans"]
        evidence = dict(
            paper_id=pid,
            title=titles[pid],
            quote=row["quote"],
            method=m["name"],
            target=t["name"],
            target_type=t["kind"],
        )
        rid = "semantic:" + digest(json.dumps(evidence, sort_keys=True).encode()).hexdigest()
        if vote["review_id"] != rid or vote["ai_status"] != review_status(vote["label_a"], vote["label_b"]):
            raise ValueError("Invalid AI result binding")
        props = dict(vote)
        if pid in docs:
            doc = docs[pid]
            props.update(fulltext_url=doc["url"], fulltext_sha256=doc["sha256"], fulltext_format=doc["format"])
            if ctx := doc.get("context"):
                if (
                    ctx["link"] != doc["url"] + "#" + ctx["anchor"]
                    or len(ctx["quote"]) != ctx["end"] - ctx["start"]
                ):
                    raise ValueError("Invalid context coordinates")
                for name, span in (("method", m), ("target", t)):
                    if ctx[name] not in ctx["quote"] or ctx[name].casefold() not in {
                        v.casefold() for v in variants(span["kind"], span["name"])
                    }:
                        raise ValueError("Context does not mention both terms")
                props.update({"context_" + k: v for k, v in ctx.items()})
        results[pid] = props
    return results
