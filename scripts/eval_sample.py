"""Lay mau danh gia do chinh xac.

Usage: python eval_sample.py topic_A_venue --split tune --n 50
       python eval_sample.py topic_A_venue --split test

Writes eval/samples/<layer>_<split>.csv with the evidence next to empty label columns:
label_a / label_b take 1 (correct) or 0 (wrong), filled in by two people independently.
A split never reuses items from another split of the same layer. Labels must be human: they are
what makes the accuracy number defensible.
"""
import argparse
import csv
import hashlib
from pathlib import Path

from common import DATA, EVAL, read_jsonl

SEED = 20261031
TEST_SIZE = 150  # 143/150 correct gives a Wilson 95% lower bound of 90.7%


def topic_items(tier):
    selected = {r["arxiv_id"] for r in csv.DictReader((DATA / "selected_5000.csv").open(encoding="utf-8-sig"))}
    items = []
    for p in read_jsonl(DATA / "pool.jsonl"):
        if p["tier"] == tier and p["arxiv_id"] in selected:
            items.append({
                "id": p["arxiv_id"],
                "url": f"https://arxiv.org/abs/{p['arxiv_id']}",
                "title": p["title"],
                "categories": " ".join(p["categories"]),
                "comment": p.get("comment") or "",
                "journal_ref": p.get("journal_ref") or "",
                "abstract": p["abstract"],
                "question": "Bài có nội dung chính về data mining / knowledge discovery / phân tích dữ liệu lớn "
                            "/ data science, HOẶC được chấp nhận tại KDD / IEEE BigData? (1 = đúng, 0 = sai)",
            })
    return items


def read_items(path):
    """Generic layer: a CSV or JSONL produced by a pipeline step, with an 'id' field."""
    path = Path(path)
    if path.suffix == ".jsonl":
        return read_jsonl(path)
    with path.open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


LAYERS = {
    "topic_A_venue": lambda: topic_items("A_venue"),
    "topic_A_dm_venue": lambda: topic_items("A_dm_venue"),
    "topic_A_dm_journal": lambda: topic_items("A_dm_journal"),
    "topic_B_title_other": lambda: topic_items("B_title_other"),
    "topic_A_unconfirmed": lambda: topic_items("A_unconfirmed"),
    "topic_A_workshop": lambda: topic_items("A_workshop"),
    "topic_B_title": lambda: topic_items("B_title"),
    "topic_B_abstract": lambda: topic_items("B_abstract"),
}
# Layers filled by later phases: name -> file written by that phase
FILE_LAYERS = {
    "email_alignment": DATA / "eval_items" / "email_alignment.jsonl",
    "author_merge": DATA / "eval_items" / "author_merge.jsonl",
    "edge_affiliated": DATA / "eval_items" / "edge_affiliated.jsonl",
    "edge_cites": DATA / "eval_items" / "edge_cites.jsonl",
    "edge_self_cites": DATA / "eval_items" / "edge_self_cites.jsonl",
}


def order_key(layer, item_id):
    return hashlib.sha256(f"{SEED}:{layer}:{item_id}".encode()).hexdigest()


def used_ids(layer, split):
    used = set()
    for other in (EVAL / "samples").glob(f"{layer}_*.csv"):
        if other.stem != f"{layer}_{split}":
            with other.open(encoding="utf-8-sig") as f:
                used |= {row["id"] for row in csv.DictReader(f)}
    return used


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("layer", choices=[*LAYERS, *FILE_LAYERS])
    ap.add_argument("--split", default="test", help="tune, test, test2, ... (a new split after a rule change)")
    ap.add_argument("--n", type=int, default=TEST_SIZE)
    args = ap.parse_args()

    items = LAYERS[args.layer]() if args.layer in LAYERS else read_items(FILE_LAYERS[args.layer])
    used = used_ids(args.layer, args.split)
    pool = sorted((i for i in items if str(i["id"]) not in used), key=lambda i: order_key(args.layer, i["id"]))
    sample = pool[:args.n]
    if len(sample) < args.n:
        print(f"note: only {len(sample)} items available out of {args.n} requested")

    out = EVAL / "samples" / f"{args.layer}_{args.split}.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    fields = ["id", "label_a", "label_b", "note"] + [k for k in sample[0] if k != "id"]
    with out.open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(sample)
    print(f"{len(sample)} items of {len(items)} -> {out}")


if __name__ == "__main__":
    main()
