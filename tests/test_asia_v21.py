"""Tests for GraphRAG v21 HTML table expansion, scoped analytics, and comparisons (AI components frozen)."""
from __future__ import annotations

import os
from pathlib import Path

import pytest

from research_graph.experiment_evidence import _discover_paper_datasets
from research_graph.knowledge import load_graph
from research_graph.rag import GraphRAG, resolve_default_experiment_manifest

KG_V5 = Path("results/research_asia/v5/collab/knowledge_graph.json.gz")
KG_V7 = Path("results/research_asia/v7/openalex/cs_ir/knowledge_graph.json.gz")
V21_MANIFEST = Path("results/research_asia/v21/graphrag/experiment_evidence_v21/experiment_manifest.json")


@pytest.fixture(scope="module")
def g_v5():
    return load_graph(KG_V5)


@pytest.fixture(scope="module")
def g_v7():
    return load_graph(KG_V7)


@pytest.fixture(scope="module")
def rag_v5(g_v5):
    return GraphRAG(g_v5, experiment_manifest=resolve_default_experiment_manifest(g_v5, KG_V5))


@pytest.fixture(scope="module")
def rag_v7(g_v7):
    return GraphRAG(g_v7, experiment_manifest=resolve_default_experiment_manifest(g_v7, KG_V7))


def test_v21_manifest_cleanliness_and_unlocked_table_papers(g_v5, g_v7, rag_v5, rag_v7):
    m5 = resolve_default_experiment_manifest(g_v5, KG_V5)
    m7 = resolve_default_experiment_manifest(g_v7, KG_V7)
    assert m5 == V21_MANIFEST and m7 == V21_MANIFEST
    assert rag_v5.experiment_layer_status == "loaded"
    assert rag_v7.experiment_layer_status == "loaded"
    assert len(rag_v5.all_verified_exp_events) == 2647
    assert len(rag_v7.all_verified_exp_events) == 2647

    tbl_pids = {e["paper_id"] for e in rag_v5.all_verified_exp_events if (e.get("evidence") or [{}])[0].get("dom_id")}
    assert len(tbl_pids) >= 21
    assert {"2308.06480", "2501.11034", "2503.22182"} <= tbl_pids

    bad = [
        e for e in rag_v5.all_verified_exp_events
        if str(e.get("method_id") or "").startswith("#")
        or len(str(e.get("method_id") or "").strip()) < 2
        or str(e.get("method_id") or "").strip().lower() in {"for", "with", "from"}
        or (str(e.get("method_id") or "").strip().lower() in {"in", "on", "at"} and not str(e.get("method_id") or "").strip().isupper())
    ]
    assert bad == []
    assert any(e.get("method_id") == "AT" for e in rag_v5.all_verified_exp_events)

    r1 = rag_v5.answer("Bài 2308.06480 đánh giá SeCoGD trên IR như thế nào?")
    assert any(ev["method_id"] == "SeCoGD" and ev["dataset_id"] == "IR" and ev["evidence"][0]["dom_id"] == "S4.T3" for ev in r1["experiment_events"])

    r2 = rag_v7.answer("Bài 2501.11034 đánh giá RepBERT trên WhatsThatBook như thế nào?")
    assert any(ev["method_id"] == "RepBERT" and ev["dataset_id"] == "WhatsThatBook" and ev["evidence"][0]["dom_id"] == "S4.T2" for ev in r2["experiment_events"])

    r3 = rag_v5.answer("Bài 2503.22182 đánh giá CLIP-H trên PickaPic như thế nào?")
    assert any(ev["method_id"] == "CLIP-H" and ev["dataset_id"] == "PickaPic" and ev["evidence"][0]["dom_id"] == "S5.T2" for ev in r3["experiment_events"])

    # Short uppercase "IS" dataset must not hijack English copula "is"
    r_en = rag_v5.answer("Which datasets is AutoField+ evaluated on?")
    assert r_en["mode"] == "retrieval_only"
    assert r_en["query_plan"]["intent"] == "experiment_evidence_qa"


def test_discover_paper_datasets_ignores_diagonal_eval_tables():
    fake_eval = {
        "block_type": "table",
        "ambiguous": False,
        "caption": "Table 2. Performance comparison on Criteo datasets.",
        "header_paths": ["Dataset / Metrics", "CRITEO / QINI", "CRITEO / AUUC"],
        "data_rows": [{"cells": ["S-Learner", "0.0902", "0.0354"]}],
    }
    real_stats = {
        "block_type": "table",
        "ambiguous": False,
        "caption": "Table 1. Dataset Statistics.",
        "header_paths": ["Datasets", "#Users", "#Items"],
        "data_rows": [{"cells": ["WhatsThatBook", "1000", "2000"]}],
    }
    discovered = _discover_paper_datasets([fake_eval, real_stats])
    assert "WhatsThatBook" in discovered
    assert "S-Learner" not in discovered


def test_v21_scoped_author_and_community_ranking_on_v5(rag_v5):
    r_kg = rag_v5.answer("Tác giả nào nổi bật nhất về knowledge graphs?")
    assert r_kg["mode"] == "retrieval_only"
    assert r_kg["query_plan"]["intent"] == "scoped_author_ranking"
    assert r_kg["analytics_rows"][0]["scoped_papers"] >= 2
    assert "knowledge graph" in r_kg["answer"].lower()

    r_llm = rag_v5.answer("Top tác giả nghiên cứu large language models?")
    assert r_llm["mode"] == "retrieval_only"
    assert r_llm["query_plan"]["intent"] == "scoped_author_ranking"
    assert r_llm["analytics_rows"][0]["name"] != "Philip S. Yu"
    assert "large language model" in r_llm["answer"].lower()

    r_bad_yr = rag_v5.answer("Tác giả nào nổi bật nhất về knowledge graphs năm 2030?")
    assert r_bad_yr["mode"] == "insufficient_evidence"
    assert r_bad_yr["sources"] == []

    r_comm = rag_v5.answer("Cộng đồng nào nghiên cứu knowledge graphs nhiều nhất năm 2024?")
    assert r_comm["mode"] == "retrieval_only"
    assert r_comm["query_plan"]["intent"] == "entity_intersection"
    assert len(r_comm.get("analytics_rows") or []) >= 2
    assert r_comm["analytics_rows"][0]["community_id"] is not None
    assert "Xếp hạng cộng đồng" in r_comm["answer"]


def test_v21_community_and_entity_comparisons(rag_v5):
    rc = rag_v5.answer("So sánh Cộng đồng 0 và Cộng đồng 1")
    assert rc["mode"] == "retrieval_only"
    assert rc["query_plan"]["intent"] == "community_compare"
    assert {r["community_id"] for r in rc["analytics_rows"]} == {0, 1}
    assert "311" in rc["answer"] and "297" in rc["answer"]

    ra = rag_v5.answer("So sánh Philip S. Yu và Jie Tang")
    assert ra["mode"] == "retrieval_only"
    assert ra["query_plan"]["intent"] == "entity_compare"
    assert [r["name"] for r in ra["analytics_rows"]] == ["Philip S. Yu", "Jie Tang"]
    assert "Philip S. Yu" in ra["answer"] and "Jie Tang" in ra["answer"]

    ro = rag_v5.answer("So sánh Tsinghua University và Peking University")
    assert ro["mode"] == "retrieval_only"
    assert ro["query_plan"]["intent"] == "entity_compare"
    assert {r["name"] for r in ro["analytics_rows"]} == {"Tsinghua University", "Peking University"}

    # Explicit connection query must stay on shortest_evidence_path route
    rp = rag_v5.answer("Tìm đường kết nối đồng tác giả giữa Philip S. Yu và Xiangnan He")
    assert rp["query_plan"]["intent"] == "entity_connection"


def test_v21_v7_openalex_and_category_scoped_author_qa(rag_v7):
    r_oa = rag_v7.answer("Tác giả nổi bật nhất trong chủ đề OpenAlex T10203 năm 2024?")
    assert r_oa["mode"] == "retrieval_only"
    assert r_oa["query_plan"]["intent"] == "openalex_author_ranking"
    assert len(r_oa["analytics_rows"]) >= 5
    assert all(bool(s.get("work_id")) for s in r_oa["sources"])

    r_cat = rag_v7.answer("Top tác giả trong cs.IR năm 2024?")
    assert r_cat["mode"] == "retrieval_only"
    assert r_cat["query_plan"]["intent"] == "category_author_ranking"
    assert len(r_cat["analytics_rows"]) >= 5
    assert all(s["year"] == 2024 for s in r_cat["sources"])

    r_cmp = rag_v7.answer("So sánh OpenAlex T10203 và T10286 năm 2024")
    assert r_cmp["query_plan"]["intent"] == "openalex_topic_compare"
    assert len(r_cmp["comparisons"]) == 2


def test_v21_streamlit_comparison_and_scoped_ui():
    from streamlit.testing.v1 import AppTest

    old_out = os.environ.get("RESEARCH_OUTPUT")
    old_man = os.environ.get("RESEARCH_EXPERIMENT_MANIFEST")
    os.environ["RESEARCH_OUTPUT"] = str(Path("results/research_asia/v5/collab").resolve())
    os.environ.pop("RESEARCH_EXPERIMENT_MANIFEST", None)
    try:
        at = AppTest.from_file(str(Path("app.py").resolve()), default_timeout=25)
        at.run()
        assert not at.exception
        q_box = next(ti for ti in at.text_input if "Câu hỏi" in ti.label)
        submit_btn = next(b for b in at.button if "Phân tích" in b.label)
        q_box.set_value("So sánh Philip S. Yu và Jie Tang").run()
        submit_btn.click().run()
        assert not at.exception
        assert at.session_state["rag_answer"]["query_plan"]["intent"] == "entity_compare"
    finally:
        if old_out is None:
            os.environ.pop("RESEARCH_OUTPUT", None)
        else:
            os.environ["RESEARCH_OUTPUT"] = old_out
        if old_man is not None:
            os.environ["RESEARCH_EXPERIMENT_MANIFEST"] = old_man
