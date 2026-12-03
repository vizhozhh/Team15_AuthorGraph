"""Offline scoring for the typed SciER tasks and the frozen Asia reference."""

from __future__ import annotations

import hashlib
import json
import re
import unicodedata
from collections.abc import Mapping
from pathlib import Path


SCIER_LABELS = ("Evaluated-With", "Used-For")
SCIER_ENDPOINTS = {
    "Evaluated-With": ("Method", "Dataset"),
    "Used-For": ("Method", "Task"),
}

# Dataset subset of research_graph.extraction.LEXICON. SciER does not use it.
DATASET_ALIASES = {
    "ImageNet": r"ImageNet",
    "MNIST": r"MNIST",
    "Cora": r"Cora",
    "MovieLens": r"MovieLens",
    "CIFAR-10": r"CIFAR[ -]?10",
    "CIFAR-100": r"CIFAR[ -]?100",
    "D4RL": r"D4RL",
    "GISAID": r"GISAID",
    "BigDataBench": r"BigDataBench",
    "OGBN-Arxiv": r"ogbn[ -]arxiv",
    "MS-COCO": r"MS[ -]?COCO",
    "Flickr30K": r"Flickr30K",
    "Visual Genome": r"Visual Genome",
    "Dreaddit": r"Dreaddit",
    "WordNet": r"WordNet",
    "DBLP": r"DBLP",
    "Wikipedia": r"Wikipedia",
    "Twitter": r"Twitter",
    "Reddit": r"Reddit",
    "CiteSeer": r"CiteSeer",
    "PubMed": r"PubMed",
    "SQuAD": r"SQuAD",
}


def _read_jsonl(path):
    with Path(path).open(encoding="utf-8-sig") as stream:
        for line_number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            row = json.loads(line)
            if not isinstance(row, dict):
                raise ValueError(f"{path}:{line_number} must contain a JSON object")
            yield row


def _scier_span(text):
    # SciER/LLM annotations contain surface strings rather than mention offsets.
    return " ".join(text.lower().split())


def load_scier(path, split):
    """Load SciER/LLM JSONL. Only id and text should be sent to an extractor."""
    path = Path(path)
    if path.is_dir():
        path = path / f"{split}.jsonl"
    rows = []
    for index, source in enumerate(_read_jsonl(path), 1):
        text = source["sentence"]
        digest = hashlib.sha256(text.encode()).hexdigest()[:16]
        entities = {
            (kind, _scier_span(span))
            for span, kind in source["ner"]
            if kind in {"Method", "Task", "Dataset"}
        }
        relations = set()
        for head, label, tail in source["rel_plus"]:
            if label not in SCIER_ENDPOINTS:
                continue
            h_span, h_type = head.rsplit(":", 1)
            t_span, t_type = tail.rsplit(":", 1)
            if (h_type, t_type) == SCIER_ENDPOINTS[label]:
                relations.add((label, h_type, _scier_span(h_span), t_type, _scier_span(t_span)))
        rows.append({
            "id": f"{split}:{source['doc_id']}:{index:05d}:{digest}",
            "text": text,
            "gold_entities": entities,
            "gold_relations": relations,
        })
    if not rows:
        raise ValueError(f"SciER split is empty: {path}")
    return rows


def _metrics(predicted, gold):
    tp = len(predicted & gold)
    fp = len(predicted - gold)
    fn = len(gold - predicted)
    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision": tp / (tp + fp) if tp + fp else None,
        "recall": tp / (tp + fn) if tp + fn else None,
        "f1": 2 * tp / (2 * tp + fp + fn) if tp + fp + fn else None,
    }


def _prediction_coverage(rows, predictions):
    ids = {row["id"] for row in rows}
    if len(ids) != len(rows):
        raise ValueError("Duplicate evaluation IDs")
    completed = {key for key in ids if predictions.get(key) is not None}
    missing = sorted(ids - completed)
    unexpected = sorted(predictions.keys() - ids)
    return completed, {
        "expected": len(ids),
        "completed": len(completed),
        "missing": len(missing),
        "fraction": len(completed) / len(ids) if ids else None,
        "complete": bool(ids) and not (missing or unexpected),
        "missing_ids": missing,
        "unexpected_ids": unexpected,
    }


def score_scier(rows, predictions, labels=SCIER_LABELS):
    """Score sentence-level typed span and relation sets with exact surface matching."""
    labels = tuple(dict.fromkeys(labels))
    invalid_labels = set(labels) - SCIER_ENDPOINTS.keys()
    if invalid_labels:
        raise ValueError(f"Unsupported SciER score labels: {sorted(invalid_labels)}")
    completed, coverage = _prediction_coverage(rows, predictions)
    gold_entities, pred_entities = set(), set()
    gold_relations, pred_relations = set(), set()
    for row in rows:
        row_id = row["id"]
        gold_entities.update((row_id, *entity) for entity in row["gold_entities"])
        gold_relations.update((row_id, *relation) for relation in row["gold_relations"] if relation[0] in labels)
        if row_id not in completed:
            continue
        result = predictions[row_id]
        entities = {
            entity["id"]: (entity["type"], _scier_span(entity["text"]))
            for entity in result["entities"]
        }
        pred_entities.update((row_id, *entity) for entity in entities.values())
        pred_relations.update(
            (row_id, relation["label"], *entities[relation["head"]], *entities[relation["tail"]])
            for relation in result["relations"] if relation["label"] in labels
        )

    def summarize(entities, relations):
        covered = {
            rel for rel in relations
            if (rel[0], rel[2], rel[3]) in pred_entities and (rel[0], rel[4], rel[5]) in pred_entities
        }
        return {
            "entities_micro": _metrics(pred_entities, entities),
            "entities_by_type": {
                kind: _metrics({x for x in pred_entities if x[1] == kind}, {x for x in entities if x[1] == kind})
                for kind in ("Method", "Task", "Dataset")
            },
            "relations_micro": _metrics(pred_relations, relations),
            "pair_coverage": {
                label: {
                    "covered": sum(rel[1] == label for rel in covered),
                    "reference": sum(rel[1] == label for rel in relations),
                }
                for label in labels
            },
            "by_label": {
                label: _metrics({x for x in pred_relations if x[1] == label}, {x for x in relations if x[1] == label})
                for label in labels
            },
        }

    return {
        "coverage": coverage,
        "full_split_score_ready": coverage["complete"],
        "definition": "Sentence-level exact typed surface sets; lowercase and collapse whitespace. Missing rows count as empty predictions in strict diagnostics.",
        "typed_relations": {label: list(SCIER_ENDPOINTS[label]) for label in labels},
        "strict": summarize(gold_entities, gold_relations),
        "completed_only": summarize(
            {x for x in gold_entities if x[0] in completed},
            {x for x in gold_relations if x[0] in completed},
        ),
        "error_examples": {
            status: [
                {"id": row_id, "label": label, "head_type": ht, "head": head, "tail_type": tt, "tail": tail}
                for row_id, label, ht, head, tt, tail in sorted(examples)[:20]
            ]
            for status, examples in {
                "fp": pred_relations - gold_relations,
                "fn_on_completed": {rel for rel in gold_relations - pred_relations if rel[0] in completed},
            }.items()
        },
    }


def _dataset_normalized(name):
    text = unicodedata.normalize("NFKD", name).casefold().replace("đ", "d")
    text = "".join(char for char in text if not unicodedata.combining(char))
    return " ".join(re.findall(r"[a-z0-9]+", text))


def _canonical_dataset(name):
    norm = _dataset_normalized(name)
    for canonical, alias in DATASET_ALIASES.items():
        if norm == _dataset_normalized(canonical) or re.fullmatch(alias, name, re.I):
            return canonical
    return norm


def load_asia(input_root):
    """Load source fields and matching AI reference for the frozen Asia test split."""
    directory = Path(input_root)
    if (directory / "asia").is_dir():
        directory = directory / "asia"
    papers = {}
    for row in _read_jsonl(directory / "papers.jsonl"):
        paper_id = row["paper_id"]
        if paper_id in papers:
            raise ValueError(f"Duplicate Asia source paper ID: {paper_id}")
        papers[paper_id] = row

    rows = []
    seen = set()
    for reference in _read_jsonl(directory / "reference.jsonl"):
        if reference["split"] != "test" or reference["status"] != "auto_labeled":
            continue
        paper_id = reference["paper_id"]
        if paper_id in seen:
            raise ValueError(f"Duplicate Asia reference paper ID: {paper_id}")
        seen.add(paper_id)
        if paper_id not in papers:
            raise ValueError(f"Asia reference has no source paper: {paper_id}")
        source = papers[paper_id]
        fields = source["fields"]
        text_hash = hashlib.sha256(json.dumps(fields, sort_keys=True, ensure_ascii=False).encode()).hexdigest()
        if any(row.get("text_sha256") not in (None, text_hash) for row in (source, reference)):
            raise ValueError(f"Asia source fields do not match reference text SHA-256: {paper_id}")
        gold_datasets = {
            _canonical_dataset(relation["name"])
            for relation in reference["relations"]
            if relation["relation"] == "EVALUATED_ON" and relation["type"] == "Dataset"
        }
        rows.append({
            "id": paper_id,
            "paper_id": paper_id,
            "year": source["year"],
            "url": source["url"],
            "fields": fields,
            "text_sha256": text_hash,
            "gold_datasets": gold_datasets,
        })
    if not rows:
        raise ValueError("Asia reference contains no auto_labeled test rows")
    return rows


def score_asia(rows, predictions):
    """Score canonical Paper→EVALUATED_ON→Dataset sets against source-only AI rows."""
    completed, coverage = _prediction_coverage(rows, predictions)
    gold = {(row["id"], name) for row in rows for name in row["gold_datasets"]}
    predicted = set()
    for paper_id in completed:
        records = predictions[paper_id]
        if isinstance(records, Mapping):
            records = records["datasets"]
        for record in records:
            name = record.get("dataset") or record["name"]
            predicted.add((paper_id, _canonical_dataset(name)))

    def details(pairs):
        return [{"paper_id": paper_id, "dataset": dataset} for paper_id, dataset in sorted(pairs)]

    return {
        "coverage": coverage,
        "full_split_score_ready": coverage["complete"],
        "reference_status": "auto_labeled",
        "reference_type": "source_only_antigravity",
        "positive_reference_papers": len({paper_id for paper_id, _ in gold}),
        "gold_relations": len(gold),
        "strict": _metrics(predicted, gold),
        "completed_only": _metrics(predicted, {pair for pair in gold if pair[0] in completed}),
        "true_positives": details(gold & predicted),
        "false_positives": details(predicted - gold),
        "false_negatives": details(gold - predicted),
    }
