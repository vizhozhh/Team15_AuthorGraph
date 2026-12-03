"""Compare rules and cached API extraction on identical completed tune papers."""

import argparse
import json
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory

import networkx as nx

from research_graph.evaluation import evaluate_gold
from research_graph.extraction import cached_extraction
from research_graph.knowledge import add_relation
from research_graph.scientific_rules import rule_extract
from research_graph.slm import DEFAULT_MODEL
from research_graph.storage import write_json
from research_graph.task_rules import enrich_tasks


def compare(sample, reference, cache, model, output):
    sample_content = sample.read_bytes()
    tune = [row for line in sample_content.splitlines() if line.strip()
            and (row := json.loads(line))["split"] == "tune"]
    graphs = {name: nx.MultiDiGraph() for name in ("rules_with_task_context", "api_only", "hybrid_with_task_context")}
    completed = []
    for row in tune:
        pid, fields = row["paper_id"], row["fields"]
        result = cached_extraction(pid, fields, model, cache)
        if result is None:
            continue
        completed.append(pid)
        records = result["records"]
        model_ids = {record["entity_id"] for record in records}
        rules = rule_extract(fields)["records"]
        comparison = {
            "rules_with_task_context": enrich_tasks(fields, rules),
            "api_only": records,
            "hybrid_with_task_context": enrich_tasks(fields, records + [r for r in rules if r["entity_id"] not in model_ids]),
        }
        for name, graph in graphs.items():
            paper = "paper:" + pid
            graph.add_node(paper, fields=fields, type="Paper")
            for record in comparison[name]:
                node = record["entity_id"]
                graph.add_node(node, name=record["name"], type=record["type"])
                add_relation(graph, paper, node, record["relation"], [pid])

    if not completed:
        raise ValueError("Không có bài tune đã trích xuất thành công qua API")
    reference_content = reference.read_bytes()
    pool = set(completed)
    lines = [line for line in reference_content.splitlines() if line.strip() and (row := json.loads(line))["split"] == "tune"
             and row["paper_id"] in pool]
    if len(lines) != len(completed):
        raise ValueError("Thiếu nhãn tune cho các bài API đã hoàn thành")
    with TemporaryDirectory() as temp:
        subset = Path(temp) / "reference.jsonl"
        subset.write_bytes(b"\n".join(lines) + b"\n")
        variants = {name: evaluate_gold(graph, subset, "auto_labeled", "tune") for name, graph in graphs.items()}
    report = {"model": model, "split": "tune", "coverage": f"{len(completed)}/{len(tune)}",
              "sample_sha256": sha256(sample_content).hexdigest(), "reference_sha256": sha256(reference_content).hexdigest(),
              "matched_paper_ids": completed, "variants": variants}
    write_json(output, report)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for value in ("sample", "reference", "cache", "output"):
        parser.add_argument(f"--{value}", required=True, type=Path)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    args = parser.parse_args()
    result = compare(args.sample, args.reference, args.cache, args.model, args.output)
    print("Bài tune có kết quả API:", result["coverage"])
    for variant, metrics in result["variants"].items():
        print(variant, metrics["entities_micro"]["f1"], metrics["relations_micro"]["f1"])
