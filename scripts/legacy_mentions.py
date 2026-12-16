"""Align historical entity mentions within Focus3155. A named mention alone never implies experimental use."""
from hashlib import sha256

from research_atlas.common import ROOT, read_jsonl
from research_atlas.semantic import STATUS, entity_id, validate_mention


def align(docs, focus):
    def row(pid, kind, name, start, end, i, j, origin, key):
        text = docs[pid]["abstract"]
        item = dict(
            paper_id=pid,
            kind=kind,
            name=name,
            id=entity_id(kind, name),
            field="abstract",
            quote=text[start:end],
            start=start,
            end=end,
            match_start=i,
            match_end=j,
            status=STATUS,
            origin=origin,
            evidence_id=key,
            text_sha256=sha256(text.encode()).hexdigest(),
        )
        validate_mention(item, docs)
        return item

    items = []
    for r in read_jsonl(ROOT / "data/enrichment_300/entity_candidates.jsonl"):
        item = row(
            r["paper_id"],
            r["candidate_type"],
            r["mention"],
            r["quote_start"],
            r["quote_end"],
            r["start"],
            r["end"],
            "rule_300",
            r["candidate_id"],
        )
        if item["text_sha256"] != r["text_sha256"] or item["quote"] != r["quote"]:
            raise ValueError("Rule evidence mismatch")
        if item["paper_id"] in focus:
            items.append(item)

    exported = ROOT / "data/semantic/legacy_mentions.jsonl"
    if exported.exists():
        for r in read_jsonl(exported):
            if r.get("origin") == "rule_300" or r["paper_id"] not in focus:
                continue
            items.append(
                row(
                    r["paper_id"],
                    r["kind"],
                    r["name"],
                    r["start"],
                    r["end"],
                    r["match_start"],
                    r["match_end"],
                    r["origin"],
                    r["evidence_id"],
                )
            )
    return items
