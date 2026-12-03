"""Regression and verification tests for GraphRAG & Kaggle v17."""
from __future__ import annotations

import hashlib
import json
import tempfile
from pathlib import Path

import pytest

from kaggle_qwen35.repair_grounding import ground_asia_dataset_two_step, ground_scier_pair_two_step
from research_graph.knowledge import load_graph
from research_graph.rag import GraphRAG
from scripts.run_v17_html_eval import score_raw_file

KG_V5 = Path("results/research_asia/v5/collab/knowledge_graph.json.gz")
V12_MANIFEST = Path("results/research_asia/v12/graphrag/experiment_evidence/experiment_manifest.json")
V17_MANIFEST = Path("results/research_asia/v17/graphrag/experiment_evidence_v17/experiment_manifest.json")
V17_SUMMARY = Path("results/research_asia/v17/graphrag/benchmark/summary_v17.json")
V17_CASES = Path("results/research_asia/v17/graphrag/benchmark/v17_oracle_cases.jsonl")
V17_RAW = Path("results/research_asia/v17/graphrag/benchmark/raw_v17_v17.jsonl")


@pytest.fixture(scope="module")
def rag_v17():
    return GraphRAG(load_graph(KG_V5), experiment_manifest=V17_MANIFEST)


def test_v17_metric_recovery_and_tarnet_qini(rag_v17):
    # 2207.05584/S4.T2 td metric header recovery (HR@5 = 0.198)
    r_bert = rag_v17.answer("Trong 2207.05584, BERT4Rec trên Taobao đạt HR@5 bao nhiêu?")
    assert r_bert["mode"] == "retrieval_only"
    assert any(e.get("metric") == "HR@5" and e["evidence"][0].get("cell_value") == "0.198" for e in (r_bert.get("experiment_events") or []))

    # 2311.10501/S4.T4 method-in-columns H@10
    r_zes = rag_v17.answer("Trong 2311.10501, ZESRec trên Scientific đạt H@10 bao nhiêu?")
    assert r_zes["mode"] == "retrieval_only"
    evs_zes = r_zes.get("experiment_events") or []
    assert len(evs_zes) >= 1 and all(e.get("metric") == "H@10" and e.get("dataset_id") == "Scientific" for e in evs_zes)

    # 2511.18997/S5.T2 QINI on TARNet (no ID)
    r_qini = rag_v17.answer("QINI trên TARNet")
    assert r_qini["mode"] == "retrieval_only"
    assert any(
        e.get("paper_id") == "2511.18997" and e.get("dataset_id") == "LAZADA"
        and e.get("metric") == "QINI" and e["evidence"][0].get("cell_dom_id") == "S5.T2.2.1.6.2"
        and e["evidence"][0].get("cell_value") == "0.0214"
        for e in (r_qini.get("experiment_events") or [])
    )


def test_v17_loader_rejects_tampered_metric_phase_and_cell_dom():
    g_v5 = load_graph(KG_V5)
    ev_dir = V17_MANIFEST.parent
    with tempfile.TemporaryDirectory() as td:
        evs = [json.loads(l) for l in (ev_dir / "experiment_events.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
        for e in evs:
            if e["paper_id"] == "2407.10112" and e.get("method_id") == "EmerG" and e.get("dataset_id") == "Taobao" and e.get("metric") == "F1" and e.get("phase") == "Cold-Start":
                e["phase"] = "Warm-Up C"
                e["evidence"][0]["cell_dom_id"] = "S5.T1.2.42.9"
        t_led = Path(td) / "experiment_events.jsonl"
        t_led.write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in evs) + "\n", encoding="utf-8")
        t_blk = Path(td) / "blocks.jsonl"
        t_blk.write_bytes((ev_dir / "blocks.jsonl").read_bytes())
        man = json.loads(V17_MANIFEST.read_text(encoding="utf-8"))
        man["ledger_sha256"] = hashlib.sha256(t_led.read_bytes()).hexdigest()
        t_man = Path(td) / "experiment_manifest.json"
        t_man.write_text(json.dumps(man), encoding="utf-8")
        rag = GraphRAG(g_v5, experiment_manifest=t_man)
        cold_cell_still_there = [
            e for e in rag.verified_exp_events.get("2407.10112", [])
            if e.get("method_id") == "EmerG" and e.get("dataset_id") == "Taobao" and e.get("metric") == "F1" and e["evidence"][0].get("cell_value", "").startswith("13.99")
        ]
        assert cold_cell_still_there == []


def test_v17_nonexistent_metric_and_config_row_on_v12(rag_v17):
    r_bad_m = rag_v17.answer("EmerG trên Taobao đạt Recall@999 bao nhiêu?")
    assert r_bad_m["mode"] == "insufficient_evidence"
    assert r_bad_m["query_plan"]["intent"] == "metric_not_found_in_evidence"
    assert r_bad_m["sources"] == []

    rag_v12 = GraphRAG(load_graph(KG_V5), experiment_manifest=V12_MANIFEST)
    bad_v12 = [e for e in rag_v12.all_verified_exp_events if any(t in (e.get("method_id") or "").lower() for t in ("batch size", "number of heads"))]
    assert bad_v12 == []


def test_v17_strict_eval_checks_response_question_and_k3():
    cases = [json.loads(l) for l in V17_CASES.read_text(encoding="utf-8").splitlines() if l.strip()]
    raw_lines = [l for l in V17_RAW.read_text(encoding="utf-8").splitlines() if l.strip()]
    with tempfile.TemporaryDirectory() as td:
        bad_q = json.loads(raw_lines[0])
        bad_q["response"]["question"] = "Different question"
        p = Path(td) / "bad_q.jsonl"
        p.write_text("\n".join([json.dumps(bad_q), *raw_lines[1:]]) + "\n", encoding="utf-8")
        with pytest.raises(ValueError, match="question"):
            score_raw_file(cases, p, k=3)

    summary = json.loads(V17_SUMMARY.read_text(encoding="utf-8"))
    assert summary["v17_engine_v17_at3"]["exact_cell_hit_at_3"] > summary["v17_engine_v16_at3"]["exact_cell_hit_at_3"]
    assert summary["intersection_by_response_question"]["v17_engine_v17_bundle"]["exact_cell_hit_at_3"] > summary["intersection_by_response_question"]["v17_engine_v16_bundle"]["exact_cell_hit_at_3"]


def test_v17_kaggle_closed_loop_and_negation_future_guards():
    audit = json.loads(Path("results/research_asia/v17/kaggle/closed_loop_cpu_audit.json").read_text(encoding="utf-8"))
    assert audit["rejected_count"] == 371
    assert audit["unknown_error_count"] == 0
    assert audit["all_cpu_fixtures_passed"] is True
    assert audit["closed_loop_sim"]["original_valid_count"] == 1147
    assert audit["closed_loop_sim"]["original_1147_digest_preserved"] is True

    assert ground_asia_dataset_two_step("We did not evaluate on Taobao.", "Taobao")["status"] == "invalid"
    assert ground_asia_dataset_two_step("We will evaluate on Taobao.", "Taobao")["status"] == "invalid"
    assert ground_scier_pair_two_step("We evaluate EmerG on Taobao.", {"m": {"text": "EmerG", "type": "Method", "span": [12, 17]}, "d": {"text": "Taobao", "type": "Dataset", "span": [21, 27]}}, "m", "d", "Evaluated-With", {"r1"}, "r1")["status"] == "valid"
