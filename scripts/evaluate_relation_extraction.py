"""Tune relation rules or compare two published extraction snapshots."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from functools import partial
from hashlib import sha256
from pathlib import Path

import networkx as nx

from research_graph.evaluation import evaluate_gold
from research_graph.extraction import ENTITY_TYPES, canonical_name
from research_graph.knowledge import add_relation, load_graph
from research_graph.relation_rules import VERSION, refine_relations
from research_graph.storage import normalise, read_json, write_csv, write_json
from research_graph.topic_support import PROFILES, VERSION as TOPIC_VERSION, support_topics


def predicted(graph, pid):
    for _, target, data in graph.out_edges("paper:" + pid, data=True):
        node = graph.nodes[target]
        if node["type"] in ENTITY_TYPES and data.get("source_field"):
            yield {**data, "type": node["type"], "name": node["name"], "entity_id": target}


def relation_key(record):
    kind = record["type"]
    return kind, canonical_name(kind, record["name"]), record["relation"]


def diagnostics(graph, reference):
    rows = []
    for paper in reference:
        pid = paper["paper_id"]
        actual = {relation_key(r): r for r in predicted(graph, pid)}
        expected = {relation_key(r): r for r in paper["spans"]}
        for side, missed, other in (("FN", expected, actual), ("FP", actual, expected)):
            for kind, name, relation in sorted(missed.keys() - other.keys()):
                row = missed[kind, name, relation]
                same_entity = sorted(p for t, n, p in other if (t, n) == (kind, name))
                name_other_type = sorted(t for t, n, _ in other if t != kind and normalise(n) == normalise(name))
                overlapping = sorted({n for t, n, _ in other if t == kind and n != name
                                      and (f" {normalise(n)} " in f" {normalise(name)} "
                                           or f" {normalise(name)} " in f" {normalise(n)} ")})
                reason = ("predicate" if same_entity else "type" if name_other_type
                          else "overlap_or_boundary" if overlapping else "candidate_or_name")
                rows.append({"paper_id": pid, "side": side, "type": kind, "name": name, "relation": relation,
                             "diagnostic_hint": reason, "other_relations": " | ".join(same_entity),
                             "other_types": " | ".join(set(name_other_type)), "overlapping_names": " | ".join(overlapping),
                             "source_field": row.get("source_field", ""), "mention": row.get("mention", ""),
                             "evidence": row.get("evidence", row.get("quote", ""))})
    return rows


def tune_variant(base, reference, transform):
    graph = nx.MultiDiGraph()
    for paper in reference:
        pid = paper["paper_id"]
        node = "paper:" + pid
        attrs = base.nodes[node]
        graph.add_node(node, **attrs)
        for record in transform(attrs["fields"], list(predicted(base, pid))):
            target = record["entity_id"]
            graph.add_node(target, type=record["type"], name=record["name"])
            add_relation(graph, node, target, record["relation"], [pid], **{k: v for k, v in record.items()
                         if k not in {"entity_id", "type", "name", "relation", "paper_ids"}})
    return graph


def reviewed_topics(base, candidate, reference, path, split):
    review = read_json(path)
    signature = review["signature"]
    if signature["snapshot"] != candidate.graph["snapshot_sha256"] or signature["split"] != split:
        raise ValueError("Cache xác minh cần khớp snapshot ứng viên và split")
    accepted = review["decisions"]
    expected, reviewed = set(), base.copy()
    reviewed.graph.pop("snapshot_sha256", None)
    for paper in reference:
        source = "paper:" + paper["paper_id"]
        for _, target, edge_id, edge in candidate.out_edges(source, keys=True, data=True):
            if edge["relation"] != "ABOUT" or not edge.get("corroboration"):
                continue
            expected.add(edge_id)
            if not accepted.get(edge_id):
                continue
            if target not in reviewed:
                reviewed.add_node(target, **candidate.nodes[target])
            for old_target in edge.get("supersedes_topic_ids", []):
                for key, old in list(reviewed.get_edge_data(source, old_target, default={}).items()):
                    if old["relation"] == "ABOUT":
                        reviewed.remove_edge(source, old_target, key)
            for key, old in list(reviewed.get_edge_data(source, target, default={}).items()):
                if old["relation"] == "MENTIONS":
                    reviewed.remove_edge(source, target, key)
            reviewed.add_edge(source, target, key=edge_id, **edge)
    if expected != set(review["expected_ids"]) or not set(accepted) <= expected or not all(type(v) is bool for v in accepted.values()):
        raise ValueError("Danh sách ứng viên đã xác minh không khớp tập chấm")
    return reviewed, {"coverage": len(accepted), "total": len(expected), "accepted": sum(accepted.values()),
                      "unverified_policy": "keep baseline", "model": signature["model"]}


def main(args):
    base = load_graph(args.baseline)
    reference_bytes = args.reference.read_bytes()
    reference = [r for line in reference_bytes.splitlines() if line.strip() and (r := json.loads(line))["split"] == args.split]
    graphs = {args.baseline_name: base}
    verification = None
    if args.candidate:
        if args.candidate_name == args.baseline_name:
            raise ValueError("Tên baseline và ứng viên cần khác nhau")
        graphs[args.candidate_name] = load_graph(args.candidate)
        if args.topic_review:
            graphs["api_verified"], verification = reviewed_topics(base, graphs[args.candidate_name], reference,
                                                                 args.topic_review, args.split)
    elif args.split == "tune":
        if args.topic_support:
            for profile in PROFILES:
                graphs[profile] = tune_variant(base, reference, partial(support_topics, profile=profile))
        else:
            for name, kinds in {"about_only": ("Topic",), "about_and_method": ("Topic", "Method"),
                                "evidence_v1": ("Topic", "Method", "Task")}.items():
                graphs[name] = tune_variant(base, reference, partial(refine_relations, kinds=kinds))
    else:
        raise ValueError("Cần snapshot ứng viên đã khóa khi chấm test")
    metrics = {}
    for name, graph in graphs.items():
        score = evaluate_gold(graph, args.reference, "auto_labeled", args.split)
        errors = diagnostics(graph, reference)
        scores_by_hint = Counter((r["side"], r["diagnostic_hint"]) for r in errors)
        score["diagnostic_hints"] = {f"{side}:{key}": n for (side, key), n in sorted(scores_by_hint.items())}
        write_csv(args.output / f"errors_{args.split}_{name}.csv", errors)
        metrics[name] = score
        print(name, score["papers_scored"], round(score["relations_micro"]["f1"] or 0, 4),
              {rel: tuple(round(stats[k] or 0, 3) for k in ("precision", "recall", "f1"))
               for rel, stats in score["by_relation"].items() if rel in {"ABOUT", "USES_METHOD", "ADDRESSES"}})
    write_json(args.output / f"evaluation_{args.split}.json", {"policy": TOPIC_VERSION if args.topic_support else VERSION, "split": args.split,
               "reference_sha256": sha256(reference_bytes).hexdigest(), "variants": metrics, **({"verification": verification} if verification else {})})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ("baseline", "reference", "output"):
        parser.add_argument(f"--{option}", type=Path, required=True)
    parser.add_argument("--candidate", type=Path)
    parser.add_argument("--topic-review", type=Path, help="Compare verified topic edges alongside a candidate snapshot")
    parser.add_argument("--baseline-name", default="v2")
    parser.add_argument("--candidate-name", default="v3")
    parser.add_argument("--topic-support", action="store_true", help="Compare corroborated topic profiles on the tune set")
    parser.add_argument("--split", choices=["tune", "test"], default="tune")
    main(parser.parse_args())
