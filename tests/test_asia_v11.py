"""Regression and acceptance tests for GraphRAG v11 (M1, M2, M3)."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from research_graph.knowledge import load_graph
from research_graph.rag import GraphRAG
from scripts.run_v11_benchmark import run_v11_mutations


@pytest.fixture(scope="module")
def g_v5():
    return load_graph("results/research_asia/v5/collab/knowledge_graph.json.gz")


@pytest.fixture(scope="module")
def g_v7():
    return load_graph("results/research_asia/v7/openalex/cs_ir/knowledge_graph.json.gz")


def test_m1_g14_edge_contract_and_paper_cli_year_filter(g_v5, g_v7):
    r7 = GraphRAG(g_v7)
    g14_h3 = r7.answer("Xu hướng T10203 năm 2024 với đường nối 3 bước?", start_year=2024, end_year=2024, max_hops=3)
    assert g14_h3["openalex_trends"]["recent_papers"] == 44
    assert g14_h3["openalex_trends"]["recent_matched"] == 55
    assert len(g14_h3["paths"]) > 0
    for path in g14_h3["paths"]:
        assert path["hops"] == 3
        for edge in path["edges"]:
            assert "edge_id" in edge and edge["edge_id"] is not None
            assert edge.get("direction") in {"out", "in"}

    g14_h2 = r7.answer("Xu hướng T10203 năm 2024?", start_year=2024, end_year=2024, max_hops=2)
    assert len(g14_h2["paths"]) == 0
    assert all(s["year"] == 2024 and s.get("work_id") for s in g14_h2["sources"])

    r5 = GraphRAG(g_v5)
    p2025 = r5.answer("Bài 2403.12660 nói gì?", start_year=2025, end_year=2025)
    assert p2025["mode"] == "insufficient_evidence"
    assert p2025["query_plan"]["intent"] == "paper_year_conflict"
    assert p2025["sources"] == []

    p2024 = r5.answer("Bài 2403.12660 nói gì?", start_year=2024, end_year=2024)
    assert p2024["sources"][0]["paper_id"] == "2403.12660"


def test_m2_all_7_scorer_mutations_caught(g_v5):
    r5 = GraphRAG(g_v5)
    mut = run_v11_mutations(g_v5, r5)
    assert mut["total_mutations"] == 7
    assert mut["all_caught"] is True


def test_m3_configurable_ledger_and_emerg_qa_route(g_v5, tmp_path):
    # 1. Absent by default (no CWD auto-discovery)
    r_plain = GraphRAG(g_v5)
    assert r_plain.experiment_layer_status == "absent"
    assert r_plain.all_verified_exp_events == []

    # 2. Hash mismatch refuses stale ledger
    bad_manifest = tmp_path / "bad_manifest.json"
    bad_manifest.write_text(json.dumps({
        "schema_version": "exp-manifest-v1",
        "kg_sha256": "0000deadbeef",
        "ledger_path": "missing.jsonl",
        "ledger_sha256": "0000",
        "blocks_path": "missing_blocks.jsonl",
        "blocks_sha256": "0000",
    }), encoding="utf-8")
    r_bad = GraphRAG(g_v5, experiment_manifest=bad_manifest)
    assert r_bad.experiment_layer_status == "hash_mismatch"

    # 3. Loaded ledger handles positive & negative experiment QA routes (using validated v12 manifest)
    r_exp = GraphRAG(
        g_v5,
        experiment_ledger="results/research_asia/v12/graphrag/experiment_evidence/experiment_events.jsonl",
        experiment_manifest="results/research_asia/v12/graphrag/experiment_evidence/experiment_manifest.json",
    )
    assert r_exp.experiment_layer_status == "loaded"

    pos_tb = r_exp.answer("EmerG trên Taobao")
    assert pos_tb["query_plan"]["intent"] == "experiment_evidence_qa"
    assert pos_tb["sources"][0]["paper_id"] == "2407.10112"

    neg_img = r_exp.answer("Bài 2407.10112 có đánh giá EmerG trên ImageNet không?")
    assert neg_img["mode"] == "insufficient_evidence"
    assert neg_img["sources"] == []

    neg_yr = r_exp.answer("EmerG trên Taobao năm 2019")
    assert neg_yr["mode"] == "insufficient_evidence"
    assert neg_yr["sources"] == []

    neg_role = r_exp.answer("Bài 2207.09051 đánh giá Amazon-CD5 trên Amazon")
    assert neg_role["mode"] == "insufficient_evidence"
    assert neg_role["sources"] == []
