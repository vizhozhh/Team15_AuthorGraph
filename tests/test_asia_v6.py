"""Tests for post-v5 Part A (GraphRAG/Neo4j), Part B (SciER/negative fixtures), and Part C (OpenAlex)."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from research_graph.knowledge import load_graph
from research_graph.neo4j_sync import LABELS, RELATIONS, _validate_graph
from research_graph.rag import GraphRAG
from scripts.eval_scier_v6 import classify_pair_rules, open_candidates


def test_part_b_negative_fixtures():
    sent1 = "Our ModelX is trained on WikiText-103 and evaluated on GLUE."
    cands1 = open_candidates(sent1, {"Method": {"modelx"}, "Task": set(), "Dataset": {"wikitext-103", "glue"}})
    by_name = {c["norm"]: c for c in cands1}
    assert classify_pair_rules(sent1, by_name["modelx"], by_name["wikitext-103"]) is None
    assert classify_pair_rules(sent1, by_name["modelx"], by_name["glue"]) == "Evaluated-With"

    sent2 = "MethodA does not evaluate on ImageNet in this work."
    h = {"span": "MethodA", "norm": "methoda", "type": "Method", "start": 0, "end": 7}
    t = {"span": "ImageNet", "norm": "imagenet", "type": "Dataset", "start": 28, "end": 36}
    assert classify_pair_rules(sent2, h, t) is None

    sent3 = "We plan to evaluate MethodA on ImageNet as future work."
    h3 = {"span": "MethodA", "norm": "methoda", "type": "Method", "start": 20, "end": 27}
    t3 = {"span": "ImageNet", "norm": "imagenet", "type": "Dataset", "start": 31, "end": 39}
    assert classify_pair_rules(sent3, h3, t3) is None


def test_part_a_v5_graph_and_neo4j_schema():
    kg_path = Path("results/research_asia/v5/collab/knowledge_graph.json.gz")
    if not kg_path.exists():
        pytest.skip("v5 KG not present")
    g = load_graph(kg_path)
    assert "ArxivCategory" in LABELS
    assert {"PRIMARY_ARXIV_CATEGORY", "CROSSLIST_ARXIV_CATEGORY"} <= RELATIONS
    _validate_graph(g, 1000)

    rag = GraphRAG(g)
    r2023 = rag.answer("Xu hướng cs.IR năm 2023?")
    assert r2023["mode"] == "retrieval_only"
    assert r2023["unique_papers"] == 31
    assert r2023["category_trends"]["recent_denominator"] == 228

    r2027 = rag.answer("Xu hướng cs.IR?", start_year=2027, end_year=2027)
    assert r2027["mode"] == "insufficient_evidence"
    assert r2027["unique_papers"] == 0

    r_inter = rag.answer("Xu hướng cs.IR năm 2023?", start_year=2025, end_year=2025)
    assert r_inter["mode"] == "insufficient_evidence"

    r_bt = rag.answer("cs.IR tầng B_title năm 2024-2025?")
    assert r_bt["category_trends"]["recent_papers"] == 4
    assert r_bt["category_trends"]["recent_denominator"] == 67


def test_part_c_openalex_158_and_experimental_kg():
    res_path = Path("results/research_asia/v6/openalex/pilot_results.json")
    kg_oa = Path("results/research_asia/v6/openalex/knowledge_graph_openalex.json.gz")
    if not res_path.exists() or not kg_oa.exists():
        pytest.skip("Part C OpenAlex artifacts not present")
    res = json.loads(res_path.read_text(encoding="utf-8"))
    assert res["window_gates_passed"] is True
    assert res["ambiguous_count"] == 0
    assert res["by_window"]["2022-2023"]["matched"] == 56
    assert res["by_window"]["2024-2025"]["matched"] == 96
    g = load_graph(kg_oa)
    assert g.graph["node_counts"]["OpenAlexTopic"] == 16
    assert g.graph["relation_counts"]["HAS_OPENALEX_TOPIC"] == 152
