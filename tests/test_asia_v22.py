"""Tests for Nhánh B1 / GraphRAG v22: full fact_bank coverage, DOM claim validation, SLM safety supplementation, and UI."""
from __future__ import annotations

import os
from pathlib import Path

import pytest

from research_graph.knowledge import load_graph
from research_graph.rag import GraphRAG, resolve_default_experiment_manifest, validate_claims
from research_graph.slm import SLMError
from scripts.audit_slm_v22 import OracleSelectorSLM, PaperBiasedWeakSLM

KG_V5 = Path("results/research_asia/v5/collab/knowledge_graph.json.gz")
KG_V7 = Path("results/research_asia/v7/openalex/cs_ir/knowledge_graph.json.gz")


@pytest.fixture(scope="module")
def rag_v5():
    g5 = load_graph(KG_V5)
    return GraphRAG(g5, experiment_manifest=resolve_default_experiment_manifest(g5, KG_V5))


@pytest.fixture(scope="module")
def rag_v7():
    g7 = load_graph(KG_V7)
    return GraphRAG(g7, experiment_manifest=resolve_default_experiment_manifest(g7, KG_V7))


def test_v22_validate_claims_allows_html_dom_ids_and_blocks_citation_spoofs():
    ctx = {
        "sources": [{"id": "S1", "paper_id": "2407.10112"}],
        "paths": [{"id": "P1", "paper_ids": ["2407.10112"]}],
    }
    valid_dom = "Sự kiện thực nghiệm fabf5fcfd5efd987 (2407.10112v1, S5.T1#S5.T1.2.42.9) (F1 | Warm-Up C): EmerG evaluated_on Taobao — 15.21(0.02)."
    spoof_s1 = "Xem thêm từ S1 trong bài."
    spoof_bracket = "Kết quả [S1] giả mạo."
    spoof_url = "Chi tiết tại https://example.com"
    spoof_html = "Nhấn <b>đây</b>."

    accepted = validate_claims({
        "claims": [
            {"text": valid_dom, "source_ids": ["S1"]},
            {"text": spoof_s1, "source_ids": ["S1"]},
            {"text": spoof_bracket, "source_ids": ["S1"]},
            {"text": spoof_url, "source_ids": ["S1"]},
            {"text": spoof_html, "source_ids": ["S1"]},
        ]
    }, ctx)
    assert len(accepted) == 1
    assert accepted[0]["text"] == valid_dom


def test_v22_fact_bank_covers_analytics_profiles_compare_and_experiments(rag_v5, rag_v7):
    queries_and_kinds = [
        (rag_v5, "Trong bài 2407.10112v1, EmerG đạt F1 bao nhiêu trên Taobao ở Warm-Up C?", {"experiment_comparison", "experiment_event"}),
        (rag_v5, "EmerG được đánh giá trên những dataset nào?", {"experiment_summary", "experiment_event"}),
        (rag_v5, "So sánh LightGCN và NGCF trên Amazon-Book trong bài 2207.09051", {"experiment_comparison", "experiment_event"}),
        (rag_v5, "Mạng đồng tác giả có bao nhiêu tác giả, bao nhiêu cạnh và bao nhiêu cộng đồng?", {"network_stats"}),
        (rag_v5, "Cộng đồng 0 gồm những tác giả lõi nào?", {"community_profile"}),
        (rag_v5, "Tác giả nào nổi bật nhất về knowledge graphs?", {"analytics"}),
        (rag_v5, "Jie Tang nghiên cứu những chủ đề nào?", {"entity_profile", "group"}),
        (rag_v5, "So sánh Cộng đồng 0 và Cộng đồng 1", {"analytics"}),
        (rag_v5, "So sánh Philip S. Yu và Jie Tang", {"analytics"}),
        (rag_v7, "Tác giả nổi bật nhất trong chủ đề OpenAlex T10203 năm 2024?", {"analytics", "trend"}),
        (rag_v7, "So sánh OpenAlex T10203 và T10286 năm 2024", {"comparison", "trend"}),
    ]
    for eng, q, expected_kinds in queries_and_kinds:
        ctx = eng.retrieve(q)
        facts = eng.fact_bank(ctx)
        kinds = {f["kind"] for f in facts}
        assert expected_kinds <= kinds, f"Missing kinds on {q!r}: expected {expected_kinds}, got {kinds}"


def test_v22_slm_oracle_and_weak_supplementation_end_to_end(rag_v5, rag_v7):
    cases = [
        (rag_v5, "Trong bài 2407.10112v1, EmerG đạt F1 bao nhiêu trên Taobao ở Warm-Up C?", lambda r: "S5.T1#S5.T1.2.42.9" in r["answer"] and "Warm-Up C" in r["answer"]),
        (rag_v5, "Bài 2308.06480 đánh giá SeCoGD trên IR như thế nào?", lambda r: "SeCoGD" in r["answer"] and "S4.T3" in r["answer"]),
        (rag_v5, "Tác giả nào nổi bật nhất về knowledge graphs?", lambda r: "knowledge graph" in r["answer"].lower() and "Xếp hạng tác giả" in r["answer"]),
        (rag_v5, "Cộng đồng 0 gồm những tác giả lõi nào?", lambda r: "311" in r["answer"] and "Yao Hu" in r["answer"]),
        (rag_v5, "So sánh Cộng đồng 0 và Cộng đồng 1", lambda r: "311" in r["answer"] and "297" in r["answer"]),
        (rag_v5, "So sánh Philip S. Yu và Jie Tang", lambda r: "Philip S. Yu" in r["answer"] and "Jie Tang" in r["answer"]),
        (rag_v5, "Mạng đồng tác giả có bao nhiêu tác giả, bao nhiêu cạnh và bao nhiêu cộng đồng?", lambda r: "9.018" in r["answer"] and "35.745" in r["answer"]),
        (rag_v7, "Tác giả nổi bật nhất trong chủ đề OpenAlex T10203 năm 2024?", lambda r: "T10203" in r["answer"] and "Xếp hạng tác giả" in r["answer"]),
        (rag_v7, "Top tác giả trong cs.IR năm 2024?", lambda r: "cs.IR" in r["answer"] and "Xếp hạng tác giả" in r["answer"]),
    ]
    for eng, q, pred in cases:
        s_ora = OracleSelectorSLM()
        res_ora = eng.answer(q, s_ora)
        assert res_ora["mode"] == "openrouter_slm"
        assert pred(res_ora)

        s_weak = PaperBiasedWeakSLM()
        res_weak = eng.answer(q, s_weak)
        assert res_weak["mode"] == "openrouter_slm"
        assert res_weak["supplemented_fact_ids"], f"Expected safety supplementation for {q!r}"
        assert pred(res_weak), f"Weak selector lost answer payload on {q!r}: {res_weak['answer']}"


def test_v22_slm_guards_zero_call_partial_and_bracketed_titles(rag_v5):
    # Negative / unresolved queries must never spend SLM calls
    for neg_q in (
        "FakeModel đánh giá trên Taobao như thế nào?",
        "batch size trên Taobao là bao nhiêu?",
        "Xu hướng lượng tử hóa năm 2028 là gì?",
    ):
        s_neg = OracleSelectorSLM()
        rn = rag_v5.answer(neg_q, s_neg)
        assert rn["mode"] == "insufficient_evidence"
        assert rn["sources"] == []
        assert s_neg.calls == 0

    # SLM raising error safely falls back to deterministic retrieval_only
    class BrokenSLM(OracleSelectorSLM):
        def complete_json(self, *args, **kwargs):
            raise SLMError("429 simulated")

    rb = rag_v5.answer("Tác giả nào nổi bật nhất về knowledge graphs?", BrokenSLM())
    assert rb["mode"] == "retrieval_only"
    assert "429 simulated" in rb["api_error"]
    assert "Xếp hạng tác giả" in rb["answer"]

    # Partial AND query preserves incomplete-AND caveat even under SLM
    rp = rag_v5.answer("Trong 2407.10112v1, EmerG có đánh giá trên Taobao và ImageNet không?", OracleSelectorSLM())
    assert rp["mode"] == "openrouter_slm"
    assert rp["and_satisfied"] is False
    assert "Điều kiện AND chưa được chứng minh đầy đủ" in rp["answer"]

    # Bracketed paper title [Technical Report] must be sanitized cleanly for validate_claims
    ctx_br = rag_v5.retrieve("2605.26474")
    facts_br = rag_v5.fact_bank(ctx_br)
    assert any("Technical Report" in f["text"] for f in facts_br)
    assert validate_claims({"claims": [{"text": f["text"], "source_ids": f["source_ids"], "path_ids": f["path_ids"]} for f in facts_br]}, ctx_br)


def test_v22_streamlit_slm_mode_renders_claims_and_tables(monkeypatch):
    import research_graph.slm as slm_mod
    from streamlit.testing.v1 import AppTest

    class MockUISLM:
        def __init__(self, *args, **kwargs):
            self.api_key = "test-key"

        @property
        def configured(self):
            return True

        def metadata(self):
            return {"provider": "OpenRouter", "model": "liquid/lfm-3-1.7b:free", "free_only": True}

        def complete_json(self, system, payload, max_tokens=1800, schema=None):
            facts = payload.get("facts") or []
            preferred = [f["id"] for f in facts if f.get("kind") != "paper"][:4] or [f["id"] for f in facts[:2]]
            return {"fact_ids": preferred}, {"usage": {"cost": 0}}

    monkeypatch.setattr(slm_mod, "OpenRouterSLM", MockUISLM)
    old_out = os.environ.get("RESEARCH_OUTPUT")
    old_man = os.environ.get("RESEARCH_EXPERIMENT_MANIFEST")
    os.environ["RESEARCH_OUTPUT"] = str(Path("results/research_asia/v5/collab").resolve())
    os.environ.pop("RESEARCH_EXPERIMENT_MANIFEST", None)
    try:
        at = AppTest.from_file(str(Path("app.py").resolve()), default_timeout=25)
        at.run()
        assert not at.exception
        key_box = next(ti for ti in at.text_input if "API key" in ti.label)
        key_box.set_value("sk-or-test-key").run()
        chk = next(cb for cb in at.checkbox if "API" in cb.label)
        q_box = next(ti for ti in at.text_input if "Câu hỏi" in ti.label)
        submit_btn = next(b for b in at.button if "Phân tích" in b.label)
        chk.set_value(True)
        q_box.set_value("Tác giả nào nổi bật nhất về knowledge graphs?")
        submit_btn.click().run()
        assert not at.exception
        ans = at.session_state["rag_answer"]
        assert ans["question"] == "Tác giả nào nổi bật nhất về knowledge graphs?"
        assert ans["mode"] == "openrouter_slm"
        assert ans["generation"] == "extractive_graph_facts"
        assert "Xếp hạng tác giả" in ans["answer"]
    finally:
        if old_out is None:
            os.environ.pop("RESEARCH_OUTPUT", None)
        else:
            os.environ["RESEARCH_OUTPUT"] = old_out
        if old_man is not None:
            os.environ["RESEARCH_EXPERIMENT_MANIFEST"] = old_man
