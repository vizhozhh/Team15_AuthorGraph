"""Create supplemental blind packets or process both complete returns under separate IDs."""

import argparse, json, re, sys
from pathlib import Path
from hashlib import sha256 as digest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from research_atlas.common import ROOT, read_jsonl, write_json, write_jsonl, sha256
from ai_review import compare
from expand_review import expand, export, group_cases


PRIVATE = ROOT / ".local_review/ai"


def supplement(doc, spans):
    from build_review_text import matcher, CONTACT

    raw = ROOT / "release-assets/fulltext_blocks"
    paths = {sha256(f): f for f in raw.glob("*.json")}
    blocks = json.loads(paths[doc["blocks_sha256"]].read_text())
    evidence = dict(url=doc["url"], sha256=doc["sha256"])
    if doc.get("context"):
        evidence["same_sentence"] = doc["context"]
        return evidence
    for key, span in zip(("method_only", "target_only"), spans):
        pattern = matcher(span)
        found = []
        for anchor, section, text in blocks:
            for hit in pattern.finditer(text):
                start = max(0, hit.start() - 90)
                end = min(len(text), hit.end() + 90)
                if CONTACT.search(text[start:end]):
                    continue
                words = list(re.finditer(r"\S+", text[start:end]))
                pos = next(i for i, w in enumerate(words) if w.end() + start > hit.start())
                i = max(0, min(pos - 8, len(words) - 20))
                a = start + words[i].start()
                b = start + words[min(i + 19, len(words) - 1)].end()
                if hit.end() > b:
                    continue
                found.append(
                    (
                        bool(re.search(r"\b(we|our|propose|use|evaluate)\b", text[a:b], re.I)),
                        dict(
                            anchor=anchor,
                            section=section,
                            start=a,
                            end=b,
                            quote=text[a:b],
                            link=doc["url"] + "#" + anchor,
                            block_sha256=digest(text.encode()).hexdigest(),
                        ),
                    )
                )
        if found:
            evidence[key] = max(found, key=lambda t: t[0])[1]
            break
    return evidence


def build(base):
    cases = expand(base)
    docs = json.loads((ROOT / "data/reviewed/contexts.json").read_text())["documents"]
    pairs = {r["paper_id"]: r for r in read_jsonl(ROOT / "data/semantic/relations.jsonl")}
    for r in read_jsonl(PRIVATE / "paired.jsonl"):
        item = r["item"]
        if item["task"] != "semantic" or r["ai_status"] == "both_support":
            continue
        pid = item["evidence"]["paper_id"]
        item["evidence"]["source_records"] = supplement(docs[pid], pairs[pid]["spans"])
        cases.append(item)
    write_jsonl(PRIVATE / "round2.jsonl", cases)
    export(cases)
    print(len(cases), "blind items per packet")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path)
    parser.add_argument("--compare", nargs=2, type=Path)
    args = parser.parse_args()
    if args.compare:
        material = group_cases(read_jsonl(PRIVATE / "round2.jsonl"))
        result = compare(*args.compare, material=material)
        if result["paired"] != result["total"]:
            raise ValueError("Incomplete round 2")
        write_json(PRIVATE / "round2_summary.json", result)
        print(result["groups"])
    elif args.base:
        build(args.base)
    else:
        parser.error("Supply --base or --compare")
