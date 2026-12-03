"""Prediction-blind paper sampling and explicit, traceable annotation workflow."""
from __future__ import annotations

import hashlib
import json
from collections import Counter, defaultdict

from .extraction import ENTITY_TYPES, RELATIONS
from .storage import read_json, write_json


def text_hash(fields):
    return hashlib.sha256(json.dumps(fields, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def prepare_review(graph, output, size=120, seed=42):
    if size < 1:
        raise ValueError("Cỡ mẫu phải dương")
    directory = output / "evaluation"
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / "paper_sample.jsonl"
    papers = [d for _, d in graph.nodes(data=True) if d["type"] == "Paper"]
    population_hash = text_hash({p["paper_id"]: text_hash(p["fields"]) for p in papers})
    previous = read_json(directory / "sampling_manifest.json")
    if path.exists():
        if not previous or (previous["population_sha256"], previous["seed"], previous["requested_size"]) != (population_hash, seed, size):
            raise ValueError("Mẫu đã đóng băng; dùng thư mục output khác nếu đổi văn bản, seed hoặc cỡ mẫu.")
        return previous
    buckets = defaultdict(list)
    for paper in papers:
        buckets[paper["year"]].append(paper)
    for year in buckets:
        buckets[year].sort(key=lambda p: hashlib.sha256(f"{seed}:{p['paper_id']}".encode()).hexdigest())
    selected = []
    while buckets and len(selected) < size:
        for year in sorted(list(buckets)):
            paper = buckets[year].pop(0)
            # Split and sampling use input identity only, never predicted entities or edges.
            split = "tune" if int(hashlib.sha256(f"split:{seed}:{paper['paper_id']}".encode()).hexdigest(), 16) % 5 == 0 else "test"
            selected.append({"paper_id": paper["paper_id"], "year": year, "split": split,
                             "fields": paper["fields"], "text_sha256": text_hash(paper["fields"]),
                             "status": "pending", "entities": None, "relations": None})
            if not buckets[year]:
                del buckets[year]
            if len(selected) >= size:
                break
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in selected), encoding="utf-8")
    manifest = {"sampling": "year-stratified uniform hash order, round robin; independent of predictions",
                "seed": seed, "requested_size": size, "sample_size": len(selected),
                "population_size": len(papers), "population_sha256": population_hash,
                "year_counts": dict(Counter(p["year"] for p in selected)),
                "split_counts": dict(Counter(p["split"] for p in selected)),
                "metrics_scope": "balanced-year evaluation sample; not an unbiased corpus-wide prevalence estimate"}
    write_json(directory / "sampling_manifest.json", manifest)
    return manifest


def load_sample(output):
    path = output / "evaluation/paper_sample.jsonl"
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def validate_annotation(sample, concepts):
    """Validate evidence/schema only; do not let the extractor decide what gold may contain."""
    if not isinstance(concepts, list):
        raise ValueError("Nhãn phải là mảng JSON; [] chỉ hợp lệ sau khi đã đọc toàn bộ văn bản.")
    entities, relations, spans = [], [], []
    for item in concepts:
        if not isinstance(item, dict):
            raise ValueError("Mỗi nhãn phải là object")
        kind, relation = item.get("type"), item.get("relation")
        name, mention, field = item.get("name"), item.get("mention"), item.get("source_field")
        if not isinstance(kind, str) or kind not in ENTITY_TYPES or not isinstance(relation, str) or relation not in RELATIONS:
            raise ValueError("Sai kiểu thực thể hoặc quan hệ")
        if RELATIONS[relation] and RELATIONS[relation] != kind:
            raise ValueError("Quan hệ không khớp kiểu thực thể")
        if not all(isinstance(v, str) and v.strip() for v in (name, mention, field)):
            raise ValueError("Cần name, mention, source_field")
        if field not in sample["fields"] or mention not in sample["fields"][field]:
            raise ValueError("Mention phải xuất hiện nguyên văn trong field nguồn")
        entities.append({"type": kind, "name": name})
        relations.append({"type": kind, "name": name, "relation": relation})
        spans.append({**item, "start": sample["fields"][field].find(mention)})
    return {"entities": entities, "relations": relations, "spans": spans}


def save_annotation(output, sample, concepts, annotator, role, reviewer_type="human"):
    if role not in {"a", "b"} or reviewer_type not in {"human", "ai_assisted"} or not annotator.strip():
        raise ValueError("Cần tên người gán nhãn, vai trò a/b và loại người đánh giá")
    record = {**validate_annotation(sample, concepts), "paper_id": sample["paper_id"],
              "text_sha256": sample["text_sha256"], "split": sample["split"],
              "annotator": annotator.strip(), "reviewer_type": reviewer_type, "role": role}
    path = output / "evaluation/annotations" / f"{sample['paper_id'].replace('/', '_')}.{role}.json"
    write_json(path, record)
    return record


def adjudicate(output, sample, concepts, adjudicator):
    records = [read_json(output / "evaluation/annotations" / f"{sample['paper_id'].replace('/', '_')}.{role}.json") for role in ("a", "b")]
    if not all(r and r["reviewer_type"] == "human" and r["text_sha256"] == sample["text_sha256"] for r in records):
        raise ValueError("Cần hai lượt gán nhãn human trên đúng phiên bản văn bản")
    if records[0]["annotator"].casefold() == records[1]["annotator"].casefold():
        raise ValueError("Hai người gán nhãn phải khác nhau")
    if not adjudicator.strip():
        raise ValueError("Cần tên người phân xử")
    record = {**sample, **validate_annotation(sample, concepts), "status": "adjudicated",
              "reference_type": "independent_human", "annotators": [r["annotator"] for r in records],
              "adjudicator": adjudicator.strip()}
    write_json(output / "evaluation/adjudicated" / f"{sample['paper_id'].replace('/', '_')}.json", record)
    return record


def export_gold(output):
    rows = [read_json(path) for path in sorted((output / "evaluation/adjudicated").glob("*.json"))]
    path = output / "evaluation/human_gold.jsonl"
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    return path
