"""Bind both reviews to the original evidence and publish only labels and aggregate statistics."""

from collections import Counter, defaultdict
import json
from pathlib import Path
import sys
from zipfile import ZipFile

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from ai_review import DEST, batches, load_return, packet, compare
from research_atlas.common import ROOT, sha256, read_jsonl, write_json, write_jsonl

OUT = ROOT / "data/reviewed"
LOCAL = ROOT / ".local_review/ai"


def check_inputs(v, material, path):
    values = load_return(path, v, material)
    if len(values) != sum(len(r) for _, r in material):
        raise ValueError("Missing votes")
    folder = path.parent / f"review_{v}_results"
    with ZipFile(DEST / f"review_{v}.zip") as z:
        for batch, rows in packet(v, material):
            raw = [json.loads(line) for line in z.read(batch + ".jsonl").splitlines()]
            if raw != [dict(id=k, task=r["task"], evidence=r["evidence"]) for k, r in rows]:
                raise ValueError(f"Packet drift {v} {batch}")
            parts = read_jsonl(folder / (batch + ".jsonl"))
            if sorted(parts, key=lambda x: x["id"]) != sorted(
                [values[r["id"]] for _, r in rows], key=lambda x: x["id"]
            ):
                raise ValueError(f"Batch drift {v} {batch}")
    return values


def metrics(pairs):
    labels = ["support", "reject", "uncertain"]
    n = len(pairs)
    x, y = map(Counter, zip(*pairs))
    same = sum(a == b for a, b in pairs)
    chance = sum(x[t] * y[t] for t in labels)
    return dict(
        n=n,
        table={a: {b: pairs.count((a, b)) for b in labels} for a in labels},
        agreement=same / n,
        kappa=(n * same - chance) / (n * n - chance) if n * n != chance else None,
    )


def run():
    material = list(batches())
    paths = [ROOT / f"review_{v}_results_merged.jsonl" for v in "AB"]
    a, b = [check_inputs(v, material, p) for v, p in zip("AB", paths)]
    raw = compare(*paths)
    write_json(LOCAL / "summary.json", raw)
    semantic = {}
    pairs = defaultdict(list)
    reconciled = []
    focus = {r["paperId"]: r for r in read_jsonl(ROOT / "data/focus3155/papers.jsonl")}
    topics = []
    for batch, rows in material:
        for r in rows:
            key, group, e = r["id"], r["task"], r["evidence"]
            x, y = a[key]["label"], b[key]["label"]
            status = "uncertain" if "uncertain" in (x, y) else "disagree" if x != y else "both_" + x
            pairs[group].append((x, y))
            if group == "relations":
                pairs["relations/" + e["relation"]].append((x, y))
            if group == "topic" and key.removeprefix("topic:") in focus:
                pairs["topic_in_focus"].append((x, y))
                if status != "both_support":
                    paper = focus[key.removeprefix("topic:")]
                    topics.append(
                        dict(
                            paper_id=paper["paperId"],
                            title=paper["title"],
                            selection=paper["selection_reason"],
                            ai_status=status,
                            label_a=x,
                            label_b=y,
                        )
                    )
            if group == "semantic":
                pid = e["paper_id"]
                if pid in semantic or pid not in focus:
                    raise ValueError("Unmatched semantic claim")
                semantic[pid] = dict(review_id=key, label_a=x, label_b=y, ai_status=status)
            reconciled.append(dict(item=r, batch=batch, A=a[key], B=b[key], ai_status=status))
    write_json(ROOT / "reports/topic_review_queue.json", topics)
    counts = Counter(r["ai_status"] for r in reconciled)
    write_jsonl(LOCAL / "paired.jsonl", reconciled)
    write_jsonl(LOCAL / "adjudication.jsonl", [r for r in reconciled if r["ai_status"] == "disagree"])
    report = dict(
        source="AI_only",
        n=len(a),
        status_counts=counts,
        input_hashes={p.name: sha256(p) for p in [*paths, DEST / "review_A.zip", DEST / "review_B.zip"]},
        decisive=raw["groups"],
        all_labels={k: metrics(v) for k, v in pairs.items()},
    )
    write_json(ROOT / "reports/ai_comparison.json", report)
    write_json(
        OUT / "semantic_votes.json",
        dict(
            relations_sha256=sha256(ROOT / "data/semantic/relations.jsonl"),
            comparison_sha256=sha256(ROOT / "reports/ai_comparison.json"),
            votes=semantic,
        ),
    )
    print(counts, report["all_labels"]["semantic"], report["all_labels"].get("topic_in_focus"))


if __name__ == "__main__":
    run()
