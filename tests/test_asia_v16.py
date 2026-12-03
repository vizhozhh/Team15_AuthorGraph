"""Regression and verification tests for GraphRAG & Kaggle v16."""
from __future__ import annotations

import json
import tempfile
from pathlib import Path

import pytest

from kaggle_qwen35.repair_grounding import ground_asia_dataset_two_step, ground_scier_pair_two_step
from research_graph.knowledge import load_graph
from research_graph.rag import GraphRAG
from scripts.run_v16_html_eval import score_raw_file

KG_V5 = Path("results/research_asia/v5/collab/knowledge_graph.json.gz")
V16_MANIFEST = Path("results/research_asia/v16/graphrag/experiment_evidence_v16/experiment_manifest.json")
V16_SUMMARY = Path("results/research_asia/v16/graphrag/benchmark/summary_v16.json")
V16_CASES = Path("results/research_asia/v16/graphrag/benchmark/v16_oracle_cases.jsonl")
V16_RAW_C = Path("results/research_asia/v16/graphrag/benchmark/raw_C_v16_v16.jsonl")


@pytest.fixture(scope="module")
def rag_v16():
    return GraphRAG(load_graph(KG_V5), experiment_manifest=V16_MANIFEST)


def test_v16_config_rows_excluded_and_negative_probes(rag_v16):
    bad = [
        e for e in rag_v16.all_verified_exp_events
        if any(tok in (e.get("method_id") or "").lower() for tok in ("batch size", "adam", "density"))
    ]
    assert bad == []
    res = rag_v16.answer("batch size trên Taobao đạt bao nhiêu?")
    assert res["mode"] == "insufficient_evidence"
    assert res["sources"] == []


def test_v16_f1_phases_and_unverified_phase_rejection(rag_v16):
    r_cold = rag_v16.answer("Trong 2407.10112v1, EmerG trên Taobao đạt F1 cold-start bao nhiêu?")
    assert r_cold["mode"] == "retrieval_only"
    assert any(
        e.get("metric") == "F1" and e.get("phase") == "Cold-Start"
        and e["evidence"][0].get("cell_dom_id") == "S5.T1.2.42.3"
        and "13.99(0.05)" in e["evidence"][0].get("cell_value", "")
        for e in (r_cold.get("experiment_events") or [])
    )

    r_wuc = rag_v16.answer("Trong 2407.10112v1, EmerG trên Taobao đạt F1 Warm-Up C bao nhiêu?")
    assert r_wuc["mode"] == "retrieval_only"
    assert any(
        e.get("metric") == "F1" and e.get("phase") == "Warm-Up C"
        and e["evidence"][0].get("cell_dom_id") == "S5.T1.2.42.9"
        and "15.21(0.02)" in e["evidence"][0].get("cell_value", "")
        for e in (r_wuc.get("experiment_events") or [])
    )

    r_bad_ph = rag_v16.answer("Trong 2407.10112v1, EmerG trên Taobao đạt F1 Warm-Up D bao nhiêu?")
    assert r_bad_ph["mode"] == "insufficient_evidence"
    assert r_bad_ph["sources"] == []


def test_v16_typed_vocab_scientific_and_topic_parity(rag_v16):
    r_sci = rag_v16.answer("SASRec trên Scientific đạt kết quả gì?")
    assert r_sci["mode"] == "retrieval_only"
    assert "2311.10501" in [s["paper_id"] for s in r_sci["sources"]]

    r_topic = rag_v16.answer("Scientific collaboration network trends 2020-2024")
    assert r_topic["query_plan"]["intent"] != "experiment_evidence_qa"


def test_v16_hash_locked_scorer_catches_tampered_and_duplicate_raw():
    cases = [json.loads(l) for l in V16_CASES.read_text(encoding="utf-8").splitlines() if l.strip()]
    raw_lines = [l for l in V16_RAW_C.read_text(encoding="utf-8").splitlines() if l.strip()]
    with tempfile.TemporaryDirectory() as td:
        dup_path = Path(td) / "dup.jsonl"
        dup_path.write_text("\n".join([raw_lines[0], raw_lines[0]]) + "\n", encoding="utf-8")
        with pytest.raises(ValueError, match="Duplicate"):
            score_raw_file(cases, dup_path)

        bad_hash_row = json.loads(raw_lines[0])
        bad_hash_row["case_hash"] = "deadbeef"
        bad_path = Path(td) / "bad_hash.jsonl"
        bad_path.write_text("\n".join([json.dumps(bad_hash_row), *raw_lines[1:]]) + "\n", encoding="utf-8")
        with pytest.raises(ValueError, match="case_hash mismatch"):
            score_raw_file(cases, bad_path)


def test_v16_summary_mutations_and_kaggle_cpu_fixtures():
    summary = json.loads(V16_SUMMARY.read_text(encoding="utf-8"))
    assert summary["mutations_all_caught"] is True
    assert summary["C_v16_v16"]["exact_cell_hit_at_3"] > summary["B_v16_v12"]["exact_cell_hit_at_3"]

    cpu_audit = json.loads(Path("results/research_asia/v16/kaggle/cpu_fixture_audit.json").read_text(encoding="utf-8"))
    assert cpu_audit["all_passed"] is True
    assert ground_asia_dataset_two_step("We evaluate on real world datasets.", "real world datasets")["status"] == "candidate_generic"
    assert ground_scier_pair_two_step(
        "We evaluate EmerG on Taobao.",
        {"e1": {"text": "EmerG", "type": "Method", "span": [12, 17]}, "e2": {"text": "Taobao", "type": "Dataset", "span": [21, 27]}},
        "e1", "e2", "Evaluated-With", {"r1"}, "r1",
    )["status"] == "valid"
