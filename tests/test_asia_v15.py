"""Regression and verification tests for GraphRAG v15."""
from __future__ import annotations

import hashlib
import json
import tempfile
from pathlib import Path

import pytest

from research_graph.experiment_evidence import extract_experiment_events, parse_html_experiment_blocks
from research_graph.knowledge import load_graph
from research_graph.rag import GraphRAG


KG_V5 = Path("results/research_asia/v5/collab/knowledge_graph.json.gz")
V12_MANIFEST = Path("results/research_asia/v12/graphrag/experiment_evidence/experiment_manifest.json")
V15_MANIFEST = Path("results/research_asia/v15/graphrag/experiment_evidence_v15/experiment_manifest.json")
V15_SUMMARY_ABC = Path("results/research_asia/v15/graphrag/benchmark/summary_ABC.json")


@pytest.fixture(scope="module")
def rag_v12():
    return GraphRAG(load_graph(KG_V5), experiment_manifest=V12_MANIFEST)


@pytest.fixture(scope="module")
def rag_v15():
    return GraphRAG(load_graph(KG_V5), experiment_manifest=V15_MANIFEST)


def test_p1_cell_scoped_dataset_rejects_forged_taobao_to_movielens():
    g_v5 = load_graph(KG_V5)
    ev_dir = V12_MANIFEST.parent
    with tempfile.TemporaryDirectory() as td:
        evs = [json.loads(l) for l in (ev_dir / "experiment_events.jsonl").read_text().splitlines() if l.strip()]
        for e in evs:
            if e["paper_id"] == "2407.10112" and e.get("method_id") == "EmerG" and e.get("dataset_id") == "Taobao":
                e["dataset_id"] = "MovieLens"
        t_led = Path(td) / "experiment_events.jsonl"
        t_led.write_text("\n".join(json.dumps(x) for x in evs) + "\n")
        t_blk = Path(td) / "blocks.jsonl"
        t_blk.write_bytes((ev_dir / "blocks.jsonl").read_bytes())
        man = json.loads(V12_MANIFEST.read_text())
        man["ledger_sha256"] = hashlib.sha256(t_led.read_bytes()).hexdigest()
        t_man = Path(td) / "experiment_manifest.json"
        t_man.write_text(json.dumps(man))
        rag = GraphRAG(g_v5, experiment_manifest=t_man)
        ml_cell_ids = [
            e.get("evidence", [{}])[0].get("cell_id")
            for e in rag.verified_exp_events.get("2407.10112", [])
            if e.get("dataset_id") == "MovieLens" and e.get("method_id") == "EmerG"
        ]
        assert "r41:c1" not in ml_cell_ids


def test_p2_metric_filter_blocks_auc_for_f1_in_v12_and_returns_f1_in_v15(rag_v12, rag_v15):
    q = "Trong 2407.10112, EmerG trên Taobao đạt F1 bao nhiêu?"
    r12 = rag_v12.answer(q)
    assert r12["mode"] == "insufficient_evidence"
    assert r12["query_plan"]["intent"] == "metric_not_found_in_evidence"
    assert r12["sources"] == []

    r15 = rag_v15.answer(q)
    assert r15["mode"] == "retrieval_only"
    evs = r15.get("experiment_events") or []
    assert any(e.get("metric") == "F1" and "13.99" in (e.get("evidence") or [{}])[0].get("cell_value", "") for e in evs)


def test_p3_multi_pair_no_cross_product(rag_v12):
    r = rag_v12.answer("EmerG trên Taobao và DeepFM trên MovieLens đạt kết quả gì?")
    pairs = {(e.get("method_id"), e.get("dataset_id")) for e in (r.get("experiment_events") or [])}
    assert ("DeepFM", "Taobao") not in pairs
    assert ("EmerG", "MovieLens") not in pairs
    assert ("EmerG", "Taobao") in pairs


def test_p4_prepositional_positive_and_direction_negative(rag_v12):
    pos = rag_v12.answer("Trên Taobao, EmerG được đánh giá thế nào?")
    assert pos["mode"] == "retrieval_only"
    assert pos["query_plan"]["intent"] == "experiment_evidence_qa"
    assert len(pos["sources"]) >= 1

    neg = rag_v12.answer("Taobao được đánh giá trên EmerG thế nào?")
    assert neg["mode"] == "insufficient_evidence"
    assert neg["query_plan"]["intent"] == "experiment_direction_mismatch"
    assert neg["sources"] == []


def test_v15_bundle_covers_multilevel_and_method_in_columns(rag_v15):
    assert rag_v15.experiment_layer_status == "loaded"
    # 2407.10112: EmerG Taobao AUC & F1
    emerg_tb = [
        e for e in rag_v15.verified_exp_events.get("2407.10112", [])
        if e.get("method_id") == "EmerG" and e.get("dataset_id") == "Taobao"
    ]
    metrics = {e.get("metric") for e in emerg_tb}
    assert {"AUC", "F1"}.issubset(metrics)
    # 2406.08827: XSimGCL (method_col=1)
    xsim = [e for e in rag_v15.verified_exp_events.get("2406.08827", []) if e.get("method_id") == "XSimGCL"]
    assert any(e.get("dataset_id") == "Yelp" for e in xsim)
    # 2311.10501: Method-in-columns
    assert len(rag_v15.verified_exp_events.get("2311.10501", [])) > 0


def test_v15_html_eval_artifacts_and_mutations():
    assert V15_SUMMARY_ABC.exists()
    data = json.loads(V15_SUMMARY_ABC.read_text(encoding="utf-8"))
    assert data["mutations_all_caught"] is True
    assert data["C_v15_v15"]["exact_cell_hit_at_3"] > 0.5
    assert data["C_v15_v15"]["figure_hit_at_3"] > data["B_v15_v12"]["figure_hit_at_3"]
