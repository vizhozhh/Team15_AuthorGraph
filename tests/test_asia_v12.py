"""Regression and acceptance tests for GraphRAG v12 (P0, P1, P2)."""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

from research_graph.knowledge import load_graph
from research_graph.rag import GraphRAG
from scripts.run_v12_benchmark import run_v12_mutations


@pytest.fixture(scope="module")
def g_v5():
    return load_graph("results/research_asia/v5/collab/knowledge_graph.json.gz")


@pytest.fixture(scope="module")
def g_v7():
    return load_graph("results/research_asia/v7/openalex/cs_ir/knowledge_graph.json.gz")


@pytest.fixture(scope="module")
def rag_v5_exp(g_v5):
    return GraphRAG(
        g_v5,
        experiment_ledger="results/research_asia/v12/graphrag/experiment_evidence/experiment_events.jsonl",
        experiment_manifest="results/research_asia/v12/graphrag/experiment_evidence/experiment_manifest.json",
    )


def test_p0_all_seven_red_cases(g_v5, rag_v5_exp, tmp_path):
    # 1. Dual-ID compare with CLI 2025 -> paper_year_conflict, 0 sources
    cmp_25 = rag_v5_exp.answer("So sánh 2403.12660 và 2407.10112", start_year=2025, end_year=2025)
    assert cmp_25["mode"] == "insufficient_evidence"
    assert cmp_25["query_plan"]["intent"] == "paper_year_conflict"
    assert cmp_25["sources"] == []

    # 2. Closed range 2023-2025 includes 2024; discrete 2023 & 2025 excludes 2024
    r_rng = rag_v5_exp.answer("EmerG trên Taobao giai đoạn 2023–2025")
    assert r_rng["mode"] == "retrieval_only"
    assert r_rng["experiment_events"][0]["event_id"] == "fabf5fcfd5efd987"
    r_disc = rag_v5_exp.answer("EmerG trên Taobao năm 2023 và 2025")
    assert r_disc["mode"] == "insufficient_evidence" and r_disc["sources"] == []

    # 3. Reversed direction & trained_on assertion
    assert rag_v5_exp.answer("Taobao được đánh giá trên EmerG phải không?")["mode"] == "insufficient_evidence"
    assert rag_v5_exp.answer("EmerG được huấn luyện trên Taobao không?")["mode"] == "insufficient_evidence"

    # 4. Unknown entity (case-insensitive) -> 0 sources
    assert rag_v5_exp.answer("EmerG đánh giá trên zebralithquasar")["mode"] == "insufficient_evidence"
    assert rag_v5_exp.answer("Bài 2407.10112 đánh giá ZebralithQuasar trên Taobao không?")["mode"] == "insufficient_evidence"

    # 5. AND vs OR Taobao + ImageNet
    r_and = rag_v5_exp.answer("EmerG được đánh giá trên Taobao và ImageNet không?")
    assert r_and["and_satisfied"] is False
    assert [s["paper_id"] for s in r_and["sources"]] == ["2407.10112"]
    r_or = rag_v5_exp.answer("EmerG được đánh giá trên Taobao hoặc ImageNet không?")
    assert r_or["and_satisfied"] is True

    # 6. Role / tier / version checks
    assert rag_v5_exp.answer("EmerG trên Taobao", role="crosslist_only")["mode"] == "insufficient_evidence"
    assert rag_v5_exp.answer("EmerG trên Taobao", tier="A_dm_journal")["mode"] == "insufficient_evidence"
    assert rag_v5_exp.answer("Bài 2407.10112v999 đánh giá EmerG trên Taobao không?")["mode"] == "insufficient_evidence"
    assert rag_v5_exp.answer("EmerG trên Taobao", tier="A_venue")["mode"] == "retrieval_only"

    # 7. Tampered ledger rejected with hash_mismatch while KG continues working
    bad_ledger = tmp_path / "tampered.jsonl"
    bad_ledger.write_text(
        Path("results/research_asia/v12/graphrag/experiment_evidence/experiment_events.jsonl").read_text().replace("EmerG", "Fake"),
        encoding="utf-8",
    )
    rag_bad = GraphRAG(
        g_v5,
        experiment_ledger=bad_ledger,
        experiment_manifest="results/research_asia/v12/graphrag/experiment_evidence/experiment_manifest.json",
    )
    assert rag_bad.experiment_layer_status == "hash_mismatch"
    assert rag_bad.all_verified_exp_events == []
    assert rag_bad.answer("Xu hướng cs.IR năm 2024?")["category_trends"]["recent_papers"] == 55


def test_p1_all_13_mutations_caught(g_v5, g_v7):
    mut = run_v12_mutations(g_v5, g_v7)
    assert mut["total_mutations"] == 13
    assert mut["all_caught"] is True
    assert mut["g14_original_valid"] is True


def test_p2_cli_and_streamlit_apptest(tmp_path):
    # CLI demo check with v5 & v7 snapshots
    out_v5 = tmp_path / "v5"
    out_v5.mkdir()
    (out_v5 / "knowledge_graph.json.gz").symlink_to(Path("results/research_asia/v5/collab/knowledge_graph.json.gz").resolve())
    proc = subprocess.run(
        [sys.executable, "-m", "research_graph", "--output", str(out_v5), "ask", "EmerG đánh giá trên Taobao như thế nào?"],
        capture_output=True, text=True,
    )
    assert proc.returncode == 0
    last_ans = json.loads((out_v5 / "last_answer.json").read_text(encoding="utf-8"))
    assert last_ans["experiment_layer_status"] == "loaded"
    assert last_ans["sources"][0]["paper_id"] == "2407.10112"

    # Streamlit AppTest smoke
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_file(str(Path("app.py").resolve()), default_timeout=20)
    at.run()
    assert not at.exception
