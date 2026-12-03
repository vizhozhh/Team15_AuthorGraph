"""Structural audit and honest human-gold evaluation; no self-generated accuracy claims."""
from __future__ import annotations

import hashlib
import json
import math
from collections import Counter

from .extraction import canonical_name
from .storage import csv_rows, normalise, write_csv, write_json


def audit_graph(graph, output=None, sample_size=150):
    errors = Counter()
    papers = {d["paper_id"]: d for _, d in graph.nodes(data=True) if d["type"] == "Paper"}
    text_edges, candidates = 0, []
    for source, target, key, edge in graph.edges(keys=True, data=True):
        for pid in edge.get("paper_ids", []):
            if pid not in papers:
                errors["unknown_evidence_paper"] += 1
        if edge["relation"] != "MEMBER_OF" and not edge.get("paper_ids"):
            errors["missing_evidence"] += 1
        if edge.get("extractor") not in {"dictionary_baseline", "scientific_rules", "openrouter_slm"}:
            continue
        text_edges += 1
        paper = graph.nodes[source]
        text = paper.get("fields", {}).get(edge.get("source_field"), "")
        start, end = edge.get("start", -1), edge.get("end", -1)
        if not (0 <= start < end <= len(text)) or text[start:end] != edge.get("quote"):
            errors["ungrounded_text_edge"] += 1
        if "mention_start" in edge or "mention_end" in edge:
            mention_start, mention_end = edge.get("mention_start", -1), edge.get("mention_end", -1)
            if not (start <= mention_start < mention_end <= end) or text[mention_start:mention_end] != edge.get("mention"):
                errors["ungrounded_mention"] += 1
        if support := edge.get("corroboration"):
            field = support.get("source_field")
            a, b = support.get("start", -1), support.get("end", -1)
            c, d = support.get("mention_start", -1), support.get("mention_end", -1)
            secondary = paper.get("fields", {}).get(field, "")
            if ((field, a) == (edge.get("source_field"), start)
                    or not (0 <= a <= c < d <= b <= len(secondary))
                    or secondary[a:b] != support.get("quote") or secondary[c:d] != support.get("mention")
                    or normalise(secondary[c:d]) != normalise(edge["mention"])):
                errors["ungrounded_topic_corroboration"] += 1
        candidates.append({"id": key, "paper_id": paper["paper_id"], "year": paper["year"],
                           "title": paper["title"], "entity_type": graph.nodes[target]["type"],
                           "entity": graph.nodes[target]["name"], "relation": edge["relation"],
                           "source_field": edge["source_field"], "quote": edge["quote"],
                           "extractor": edge["extractor"], "label_a": "", "label_b": "", "adjudicated": "", "note": ""})
    # Deterministic paper-level split: annotations of one paper never leak between tune and test.
    for row in candidates:
        row["split"] = "tune" if int(hashlib.sha256(row["paper_id"].encode()).hexdigest(), 16) % 5 == 0 else "test"
    candidates.sort(key=lambda row: hashlib.sha256(row["id"].encode()).hexdigest())
    # Round robin across relation/extractor/year strata, not simply the first titles in CSV order.
    buckets = {}
    for row in candidates:
        buckets.setdefault((row["split"], row["relation"], row["extractor"], row["year"]), []).append(row)
    samples = []
    while buckets and len(samples) < sample_size:
        for key in sorted(list(buckets)):
            samples.append(buckets[key].pop())
            if not buckets[key]:
                del buckets[key]
            if len(samples) >= sample_size:
                break
    report = {"nodes": len(graph), "edges": graph.number_of_edges(), "papers": len(papers),
              "text_edges": text_edges, "errors": dict(errors), "structural_checks_passed": not errors,
              "grounding_check": "quote offsets and evidence IDs; does not measure semantic precision or recall",
              "semantic_precision": None, "entity_recall": None, "relation_f1": None,
              "evaluation_status": "pending_independent_human_gold",
              "human_protocol": "Two annotators label each edge independently; adjudicate disagreements. "
                                "For recall, annotate ALL entities and relations in held-out paper texts, including misses.",
              "annotation_sample": len(samples), "split_unit": "paper"}
    if output:
        write_json(output / "quality_report.json", report)
        # Preserve all existing manual labels. Regeneration is explicit by choosing a new output directory.
        sample_path = output / "annotation_sample.csv"
        refresh_sample = not sample_path.exists()
        if sample_path.exists():
            existing = list(csv_rows(sample_path))
            label_fields = {"id", "label_a", "label_b", "adjudicated", "note"}
            refresh_sample = bool(existing) and label_fields <= existing[0].keys() and not any(
                r.get(k, "").strip() for r in existing for k in ("label_a", "label_b", "adjudicated", "note"))
        if refresh_sample:
            write_csv(sample_path, samples)
        # Legacy edge-derived template retained for compatibility. Recall evaluation now
        # uses evaluation/paper_sample.jsonl, sampled without consulting predictions.
        from .review import prepare_review, load_sample
        prepare_review(graph, output)
        independent = load_sample(output)
        report["independent_paper_sample"] = len(independent)
        predicted_papers = {r["paper_id"] for r in candidates}
        report["independent_sample_zero_prediction_papers"] = sum(r["paper_id"] not in predicted_papers for r in independent)
        write_json(output / "quality_report.json", report)
        gold_path = output / "gold_template.jsonl"
        refresh_gold = not gold_path.exists()
        if gold_path.exists():
            previous = [json.loads(line) for line in gold_path.read_text(encoding="utf-8").splitlines() if line.strip()]
            refresh_gold = all(r.get("status") == "pending" and r.get("entities") is None and r.get("relations") is None for r in previous)
        if refresh_gold:
            chosen = sorted({r["paper_id"] for r in samples if r["split"] == "test"})
            content = [{"paper_id": pid, "status": "pending", "fields": papers[pid]["fields"],
                        "entities": None, "relations": None} for pid in chosen]
            gold_path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in content), encoding="utf-8")
    return report


def scores(predicted, expected):
    tp, fp, fn = len(predicted & expected), len(predicted - expected), len(expected - predicted)
    precision = tp / (tp + fp) if tp + fp else None
    recall = tp / (tp + fn) if tp + fn else None
    return {"tp": tp, "fp": fp, "fn": fn, "precision": precision, "recall": recall,
            "f1": 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else None}


def evaluate_gold(graph, gold_path, reference_status="adjudicated", split=None):
    records = [json.loads(line) for line in gold_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if reference_status not in {"adjudicated", "ai_reviewed", "auto_labeled"}:
        raise ValueError("Trạng thái nhãn tham chiếu chưa được hỗ trợ")
    ready = [r for r in records if r.get("status") == reference_status and (split is None or r.get("split") == split)]
    if not ready:
        raise ValueError(f"Chưa có reference với status={reference_status}; không thể báo cáo precision/recall.")
    if len({r["paper_id"] for r in ready}) != len(ready):
        raise ValueError("Gold có paper_id trùng")
    entities_gold, entities_pred, relations_gold, relations_pred = set(), set(), set(), set()
    per_paper = []
    for row in ready:
        pid = row["paper_id"]
        if "paper:" + pid not in graph:
            raise ValueError("Gold paper không thuộc corpus: " + pid)
        if not isinstance(row.get("entities"), list) or not isinstance(row.get("relations"), list):
            raise ValueError("Gold đã adjudicated phải có mảng entities và relations")
        if row.get("text_sha256"):
            from .review import text_hash
            if text_hash(graph.nodes["paper:" + pid]["fields"]) != row["text_sha256"]:
                raise ValueError("Văn bản reference đã thay đổi: " + pid)
        for e in row["entities"]:
            entities_gold.add((pid, e["type"], canonical_name(e["type"], e["name"])))
        for e in row["relations"]:
            relations_gold.add((pid, e["relation"], e["type"], canonical_name(e["type"], e["name"])))
        for _, target, edge in graph.out_edges("paper:" + pid, data=True):
            entity = graph.nodes[target]
            if entity["type"] in {"Topic", "Method", "Task", "Dataset"}:
                key = (pid, entity["type"], canonical_name(entity["type"], entity["name"]))
                entities_pred.add(key)
                relations_pred.add((pid, edge["relation"], *key[1:]))
        per_paper.append({"paper_id": pid, "entities": scores({x for x in entities_pred if x[0] == pid}, {x for x in entities_gold if x[0] == pid}),
                          "relations": scores({x for x in relations_pred if x[0] == pid}, {x for x in relations_gold if x[0] == pid})})
    by_type = {kind: scores({x for x in entities_pred if x[1] == kind}, {x for x in entities_gold if x[1] == kind})
               for kind in sorted({x[1] for x in entities_pred | entities_gold})}
    by_relation = {kind: scores({x for x in relations_pred if x[1] == kind}, {x for x in relations_gold if x[1] == kind})
                   for kind in sorted({x[1] for x in relations_pred | relations_gold})}
    return {"papers_scored": len(ready), "pending_papers": len(records) - len(ready),
            "entities_micro": scores(entities_pred, entities_gold),
            "relations_micro": scores(relations_pred, relations_gold),
            "by_entity_type": by_type, "by_relation": by_relation, "per_paper": per_paper,
            "reference_status": reference_status, "split": split, "graph_snapshot": graph.graph.get("snapshot_sha256"),
            "independent_human_papers": sum(r.get("reference_type") == "independent_human" and bool(r.get("text_sha256"))
                                           and len({str(n).strip().casefold() for n in r.get("annotators", []) if str(n).strip()}) >= 2 for r in ready),
            "independence": "AI-assisted development reference; not human gold or a held-out quality claim" if reference_status == "ai_reviewed"
                            else "source-only automatic reference; agreement with model annotations" if reference_status == "auto_labeled"
                            else "human gold; inspect annotator provenance before claiming independent evaluation",
            "definition": "exact canonical type/name and typed paper->entity relation; document-level concept sets"}


def annotation_agreement(output):
    """Set agreement before adjudication; no misleading kappa without a defined negative universe."""
    from .storage import read_json
    paired, entity_a, entity_b, relation_a, relation_b = [], set(), set(), set(), set()
    for path in sorted((output / "evaluation/annotations").glob("*.a.json")):
        a, b = read_json(path), read_json(path.with_name(path.name[:-7] + ".b.json"))
        if not b or a["text_sha256"] != b["text_sha256"] or a["annotator"].casefold() == b["annotator"].casefold():
            continue
        if a["reviewer_type"] != "human" or b["reviewer_type"] != "human":
            continue
        pid = a["paper_id"]
        paired.append(pid)
        for row, entities, relations in ((a, entity_a, relation_a), (b, entity_b, relation_b)):
            entities.update((pid, e["type"], canonical_name(e["type"], e["name"])) for e in row["entities"])
            relations.update((pid, e["relation"], e["type"], canonical_name(e["type"], e["name"])) for e in row["relations"])
    return {"paired_papers": len(paired), "entities_set_agreement": scores(entity_a, entity_b),
            "relations_set_agreement": scores(relation_a, relation_b),
            "note": "Symmetric set F1 before adjudication; no assumed true negatives. Only distinct declared human reviewers."}


def wilson(correct, total):
    if not total:
        return None
    z = 1.96
    p, denom = correct / total, 1 + z * z / total
    centre = (p + z * z / (2 * total)) / denom
    half = z * math.sqrt(p * (1 - p) / total + z * z / (4 * total * total)) / denom
    return [centre - half, centre + half]
