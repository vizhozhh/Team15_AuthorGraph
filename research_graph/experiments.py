"""Comparable development measurements and provenance diagnostics from actual artifacts."""
from collections import Counter, defaultdict

import networkx as nx

from .evaluation import evaluate_gold, annotation_agreement
from .extraction import baseline_extract
from .knowledge import add_relation, load_graph, graph_fingerprint
from .scientific_rules import rule_extract
from .storage import read_json, write_json


def development_experiments(graph, root, output):
    reference = root / "data/evaluation/ai_development.jsonl"
    candidates = {"current_hybrid": graph}
    before = output / "before_improvements/knowledge_graph.json.gz"
    if before.exists():
        candidates["before_pipeline"] = load_graph(before)
    for name, extractor in (("dictionary_current", baseline_extract), ("scientific_rules", rule_extract)):
        candidate = nx.MultiDiGraph()
        for node, attrs in graph.nodes(data=True):
            if attrs["type"] != "Paper":
                continue
            candidate.add_node(node, **attrs)
            for item in extractor(attrs["fields"])["records"]:
                candidate.add_node(item["entity_id"], type=item["type"], name=item["name"])
                add_relation(candidate, node, item["entity_id"], item["relation"], [attrs["paper_id"]])
        candidates[name] = candidate
    measurements = {name: evaluate_gold(candidate, reference, "ai_reviewed", "tune") for name, candidate in candidates.items()}
    import json
    reference_ids = {"paper:" + json.loads(line)["paper_id"] for line in reference.read_text(encoding="utf-8").splitlines() if line.strip()}
    for name, candidate in candidates.items():
        measurements[name]["papers_with_slm_edges"] = sum(any(e.get("extractor") == "openrouter_slm" for _, _, e in candidate.out_edges(p, data=True)) for p in reference_ids)
    result = {"graph_snapshot": graph_fingerprint(graph), "reference": str(reference.relative_to(root)), "scope": "11 AI-assisted tune papers, used during development; not held-out human accuracy",
              "comparison": "All variants scored by the same current canonicalizer on identical frozen text/reference sets",
              "variants": measurements}
    write_json(output / "development_comparison.json", result)
    write_json(output / "annotation_agreement.json", annotation_agreement(output))
    counts = defaultdict(Counter)
    concepts = defaultdict(set)
    for _, b, attrs in graph.edges(data=True):
        if attrs.get("extractor") in {"dictionary_baseline", "scientific_rules", "openrouter_slm"}:
            counts[attrs["extractor"]][attrs["relation"]] += 1
            concepts[attrs["extractor"]].add(b)
    write_json(output / "extraction_diagnostics.json", {"relations_by_extractor": {k: dict(v) for k, v in counts.items()},
               "distinct_concepts_by_extractor": {k: len(v) for k, v in concepts.items()},
               "note": "Counts and structural grounding are not semantic precision. Rule-based and model-based evidence kept distinct."})
    return result
