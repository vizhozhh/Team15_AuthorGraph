"""Score graph variants against separately identified source-only model references."""

import json
import re
from collections import Counter

from .evaluation import evaluate_gold, scores
from .knowledge import load_graph
from .review import load_sample, text_hash, validate_annotation
from .storage import read_json, write_json


def write_source_review(root, output, samples):
    raw = read_json(root / "data/evaluation/source_review_labels.json", {})
    path = output / "evaluation/codex_reference.jsonl"
    rows = []
    for pid, labels in raw.items():
        sample = samples[pid]
        items = []
        for kind, relation, mention, *canonical in labels:
            for field in ("abstract", "title", "fulltext"):
                match = re.search(re.escape(mention), sample["fields"].get(field, ""), re.IGNORECASE)
                if match:
                    items.append({"type": kind, "relation": relation, "mention": match.group(),
                                  "name": canonical[0] if canonical else match.group(), "source_field": field})
                    break
            else:
                raise ValueError(f"Không tìm thấy trích đoạn nhãn nguồn trong bài {pid}")
        rows.append({**validate_annotation(sample, items), "paper_id": pid, "year": sample["year"],
                     "split": sample["split"], "text_sha256": text_hash(sample["fields"]), "status": "auto_labeled",
                     "reference_type": "source_only_codex", "model": "Codex"})
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    return path


def automatic_evaluation(graph, root, output):
    samples = {r["paper_id"]: r for r in load_sample(output)}
    comparisons = {"Codex": write_source_review(root, output, samples),
                   "OpenRouter": output / "evaluation/automatic_reference.jsonl"}
    previous = output / "before_improvements/knowledge_graph.json.gz"
    variants = {"KG hiện tại": graph}
    if previous.exists():
        variants["KG trước cải tiến"] = load_graph(previous)

    def read_rows(path):
        return [json.loads(s) for s in path.read_text(encoding="utf-8").splitlines() if s.strip()] if path.exists() else []

    result = {"graph_snapshot": graph.graph.get("snapshot_sha256"), "references": {},
              "sample_size": len(samples),
              "note": "Chỉ số đối chiếu với nhãn AI đọc văn bản gốc. Đối sánh tên chuẩn hóa chính xác ở cấp bài, có thể tính khác biệt về cách đặt tên là lỗi."}
    reference_rows = {source: read_rows(path) for source, path in comparisons.items()}
    for source, rows in reference_rows.items():
        item = {"papers": len(rows), "labels": sum(len(r["spans"]) for r in rows),
                "paper_ids": [r["paper_id"] for r in rows],
                "by_year": dict(sorted(Counter(r["year"] for r in rows).items())),
                "by_split": dict(Counter(r["split"] for r in rows)), "splits": {}}
        for split in ("test", "tune"):
            if any(r["split"] == split for r in rows):
                item["splits"][split] = {label: evaluate_gold(variant, comparisons[source], "auto_labeled", split)
                                        for label, variant in variants.items()}
        result["references"][source] = item
    result["distinct_labeled_papers"] = len({r["paper_id"] for rows in reference_rows.values() for r in rows})
    result["api_run"] = read_json(output / "evaluation/automatic_run.json", {})
    from .extraction import canonical_name

    def keys(rows, field):
        return {(r["paper_id"], e.get("relation"), e["type"], canonical_name(e["type"], e["name"]))
                for r in rows for e in r[field]}

    shared = set(result["references"]["Codex"]["paper_ids"]) & set(result["references"]["OpenRouter"]["paper_ids"])
    if shared:
        left, right = ([r for r in reference_rows[source] if r["paper_id"] in shared] for source in comparisons)
        result["overlap"] = {"papers": len(shared), **{field: scores(keys(left, field), keys(right, field))
                                                       for field in ("entities", "relations")}}
    write_json(output / "evaluation/automatic_evaluation.json", result)
    return result
