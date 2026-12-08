"""Regression and verification tests for Research Atlas v19 (GraphRAG + Kaggle)."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from kaggle_qwen35.btl_runner import InvalidOutput, _validate_asia, _validate_scier
from research_graph.knowledge import load_graph
from research_graph.rag import GraphRAG

KG_V5 = Path("results/research_asia/v5/collab/knowledge_graph.json.gz")
V19_MANIFEST = Path("results/research_asia/v19/graphrag/experiment_evidence_v19/experiment_manifest.json")
V19_SUMMARY = Path("results/research_asia/v19/graphrag/benchmark/summary_v19.json")
V19_KAGGLE_AUDIT = Path("results/research_asia/v19/kaggle/v19_kaggle_audit.json")


@pytest.fixture(scope="module")
def rag_v19():
    return GraphRAG(load_graph(KG_V5), experiment_manifest=V19_MANIFEST)


def test_v19_holdout_and_method_recovery_probes(rag_v19):
    # P1: Holdout 2507.03895 AutoField+ on Avazu
    r1 = rag_v19.answer("Bài 2507.03895 đánh giá AutoField+ trên Avazu như thế nào?")
    evs1 = r1.get("experiment_events") or []
    assert any(e.get("method_id") == "AutoField+" and e.get("dataset_id") == "Avazu" for e in evs1)

    # P2: Holdout 2308.07048 UIPC-MF-L1L^{1} on ML-1M
    r2 = rag_v19.answer("Bài 2308.07048 đánh giá UIPC-MF-L1L^{1} trên ML-1M như thế nào?")
    evs2 = r2.get("experiment_events") or []
    assert any(e.get("method_id") == "UIPC-MF-L1L^{1}" and e.get("dataset_id") == "ML-1M" for e in evs2)

    # P3: Holdout 2509.20904 +KNN-10 on Amazon
    r3 = rag_v19.answer("Bài 2509.20904 đánh giá +KNN-10 trên Amazon như thế nào?")
    evs3 = r3.get("experiment_events") or []
    assert any(e.get("method_id") == "+KNN-10" and e.get("dataset_id") == "Amazon" for e in evs3)

    # P4: Method-in-columns 2207.09051/S4.T2 CML on Amazon-Book
    r4 = rag_v19.answer("Bài 2207.09051 đánh giá CML trên Amazon-Book như thế nào?")
    evs4 = r4.get("experiment_events") or []
    assert any(e.get("method_id") == "CML" and e.get("dataset_id") == "Amazon-Book" and e["evidence"][0].get("dom_id") == "S4.T2" for e in evs4)

    # P5: Multi-word dataset Online Retail in 2311.10501
    r5 = rag_v19.answer("Bài 2311.10501 đánh giá CoWPiRec trên Online Retail như thế nào?")
    evs5 = r5.get("experiment_events") or []
    assert any(e.get("method_id") == "CoWPiRec" and e.get("dataset_id") == "Online Retail" for e in evs5)

    # P6: Mamba4Rec (MM) exact token match (does not fall back to Mamba4Rec)
    r6 = rag_v19.answer("Bài 2507.04651 đánh giá Mamba4Rec (MM) trên MovieLens như thế nào?")
    evs6 = r6.get("experiment_events") or []
    assert evs6 and all(e.get("method_id") == "Mamba4Rec (MM)" for e in evs6)

    # P7: 2411.10676 BPRMF surfaces S5.T7 in top 3
    r7 = rag_v19.answer("Bài 2411.10676 đánh giá BPRMF trên CiteULike như thế nào?")
    evs7 = r7.get("experiment_events") or []
    assert any(e["evidence"][0].get("dom_id") == "S5.T7" for e in evs7[:3])


def test_v19_cli_answer_includes_cell_dom_id_and_metric_phase(rag_v19):
    res = rag_v19.answer("Trong 2407.10112v1, EmerG trên Taobao đạt F1 Warm-Up C bao nhiêu?")
    ans = res["answer"]
    assert "S5.T1#S5.T1.2.42.9" in ans
    assert "[F1 | Warm-Up C]" in ans


def test_v19_benchmark_and_negative_gates():
    summary = json.loads(V19_SUMMARY.read_text(encoding="utf-8"))
    v18_b = summary["unchanged_v18_oracle_407"]["v18_engine_v18_bundle_at3"]
    v19_o = summary["unchanged_v18_oracle_407"]["v19_engine_v19_bundle_at3"]
    assert v19_o["exact_cell_count"] > v18_b["exact_cell_count"]
    assert v19_o["by_split"]["holdout"]["exact_cell_hit"] > v18_b["by_split"]["holdout"]["exact_cell_hit"]
    assert all(p["ok"] for p in summary["negative_probes"])
    assert all(p["ok"] for p in summary["v19_red_probes_after"])

    c19 = summary["cleaned_v19_oracle"]["v19_engine_v19_bundle_at3"]
    assert c19["exact_cell_hit_at_3"] == 1.0


def test_v19_kaggle_generic_phrase_and_merge_audit():
    with pytest.raises(InvalidOutput, match="cụm mô tả chung"):
        _validate_asia(
            {"datasets": [{"dataset": "real world datasets", "field": "abstract", "quote": "We evaluate on real world datasets."}]},
            {"fields": {"abstract": "We evaluate on real world datasets."}},
        )
    with pytest.raises(InvalidOutput, match="phủ định"):
        _validate_scier(
            {
                "entities": [{"id": "m", "type": "Method", "text": "EmerG"}, {"id": "d", "type": "Dataset", "text": "Taobao"}],
                "relations": [{"head": "m", "tail": "d", "label": "Evaluated-With", "quote": "We did not evaluate EmerG on Taobao."}],
            },
            {"text": "We did not evaluate EmerG on Taobao."},
        )

    audit = json.loads(V19_KAGGLE_AUDIT.read_text(encoding="utf-8"))
    assert audit["notebook_has_generic_filter"] is True
    assert audit["fp_audit"]["tp_falsely_blocked_by_generic_filter"] == 0
    assert audit["fp_audit"]["generic_phrase_fps_count"] >= 20
    assert audit["merge_cli_audit"]["original_digest_preserved"] is True
