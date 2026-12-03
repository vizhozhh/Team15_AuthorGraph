"""Regression and verification tests for GraphRAG & Kaggle v18."""
from __future__ import annotations

import hashlib
import json
import tempfile
from pathlib import Path

import pytest

from research_graph.knowledge import load_graph
from research_graph.rag import GraphRAG

KG_V5 = Path("results/research_asia/v5/collab/knowledge_graph.json.gz")
V18_MANIFEST = Path("results/research_asia/v18/graphrag/experiment_evidence_v18/experiment_manifest.json")
V18_SUMMARY = Path("results/research_asia/v18/graphrag/benchmark/summary_v18.json")
V18_KAGGLE_AUDIT = Path("results/research_asia/v18/kaggle/e2e_cpu_audit.json")


@pytest.fixture(scope="module")
def rag_v18():
    return GraphRAG(load_graph(KG_V5), experiment_manifest=V18_MANIFEST)


def test_v18_cutoff_unknown_ds_longest_match_and_stage_d(rag_v18):
    # Recall@999 & nDCG@999 on XSimGCL-Yelp must return 0 sources
    for q in ("XSimGCL trên Yelp đạt Recall@999 bao nhiêu?", "XSimGCL trên Yelp đạt nDCG@999 bao nhiêu?"):
        r = rag_v18.answer(q)
        assert r["mode"] == "insufficient_evidence"
        assert r["query_plan"]["intent"] == "metric_not_found_in_evidence"
        assert r["sources"] == []

    # qqqbench & Scientific-things must return 0 sources
    for q in ("Trong 2407.10112, EmerG trên qqqbench đạt kết quả gì?", "Trong 2311.10501, ZESRec trên Scientific-things đạt kết quả gì?"):
        r = rag_v18.answer(q)
        assert r["mode"] == "insufficient_evidence"
        assert r["sources"] == []

    # Warm-Up C vs warm-up stage D
    r_wuc = rag_v18.answer("Trong 2407.10112v1, EmerG trên Taobao đạt F1 Warm-Up C bao nhiêu?")
    assert r_wuc["mode"] == "retrieval_only"
    r_stage_d = rag_v18.answer("Trong 2407.10112v1, EmerG trên Taobao đạt F1 warm-up stage D bao nhiêu?")
    assert r_stage_d["mode"] == "insufficient_evidence" and r_stage_d["sources"] == []

    # Longest-match FLASH-Large vs FLASH
    r_fl = rag_v18.answer("Trong 2512.12740, FLASH-Large trên KuaiRand đạt kết quả gì?")
    assert r_fl["mode"] == "retrieval_only"
    evs_fl = r_fl.get("experiment_events") or []
    assert evs_fl and all(e.get("method_id") == "FLASH-Large" for e in evs_fl)


def test_v18_loader_method_col_bounds_and_assertion_trained_on():
    g_v5 = load_graph(KG_V5)
    ev_dir = V18_MANIFEST.parent
    with tempfile.TemporaryDirectory() as td:
        evs = [json.loads(l) for l in (ev_dir / "experiment_events.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
        evs[0]["method_col"] = "invalid"
        for e in evs:
            if e["paper_id"] == "2407.10112" and e.get("method_id") == "EmerG" and e.get("dataset_id") == "Taobao":
                e["assertion"] = "trained_on"
        t_led = Path(td) / "experiment_events.jsonl"
        t_led.write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in evs) + "\n", encoding="utf-8")
        t_blk = Path(td) / "blocks.jsonl"
        t_blk.write_bytes((ev_dir / "blocks.jsonl").read_bytes())
        man = json.loads(V18_MANIFEST.read_text(encoding="utf-8"))
        man["ledger_sha256"] = hashlib.sha256(t_led.read_bytes()).hexdigest()
        t_man = Path(td) / "experiment_manifest.json"
        t_man.write_text(json.dumps(man), encoding="utf-8")
        rag = GraphRAG(g_v5, experiment_manifest=t_man)
        assert rag.experiment_layer_status == "loaded"
        assert rag.answer("Trong 2407.10112, EmerG đánh giá trên Taobao thế nào?")["sources"] == []


def test_v18_kaggle_e2e_cpu_and_summary():
    k_audit = json.loads(V18_KAGGLE_AUDIT.read_text(encoding="utf-8"))
    assert k_audit["notebook_ast_ok"] is True
    assert k_audit["repair_job_counts"] == {"test": 276, "test_ood": 75, "asia84": 20}
    assert k_audit["duplicate_and_unknown_manifest_rejected"] is True
    assert k_audit["grounding_fixtures_ok"] is True
    assert k_audit["importer_e2e_ok"] is True
    assert k_audit["original_valid_count"] == 1147
    assert k_audit["original_1147_digest_preserved"] is True

    summary = json.loads(V18_SUMMARY.read_text(encoding="utf-8"))
    assert summary["v18_engine_v18_bundle_at3"]["exact_cell_hit_at_3"] >= 0.74
    assert summary["miss_causes_v18_at3"].get("rejected_by_loader", 0) == 0
