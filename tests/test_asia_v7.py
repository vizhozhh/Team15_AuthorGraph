"""Tests for post-v6 Part A (year-set filters, stub SLM), Part B (clause rules, 429 checkpoint), and Part C (OpenAlex 158)."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from research_graph.knowledge import load_graph
from research_graph.rag import GraphRAG
from research_graph.slm import SLMRateLimitError
from scripts.eval_scier_v7 import classify_clause_conservative, run_verifier_with_checkpoint


class _StubSLMSinglePaper:
    def metadata(self):
        return {"model": "stub-slm", "provider": "stub"}

    def complete_json(self, system, compact, max_tokens=1200, schema=None):
        paper_fact = next((f["id"] for f in compact["facts"] if f["kind"] == "paper"), compact["facts"][0]["id"])
        return {"fact_ids": [paper_fact]}, {"usage": {"cost": 0.0}}


class _StubSLMError:
    def metadata(self):
        return {"model": "stub-err", "provider": "stub"}

    def complete_json(self, system, compact, max_tokens=1200, schema=None):
        raise SLMRateLimitError("HTTP 429")


class _Fake429Verifier:
    model = "fake-429:free"

    def __init__(self):
        self.calls = 0

    def complete_json(self, system, payload, max_tokens=1500, schema=None):
        self.calls += 1
        raise SLMRateLimitError("HTTP 429")


def test_part_a_matrix_and_stub_slm():
    kg_path = Path("results/research_asia/v5/collab/knowledge_graph.json.gz")
    if not kg_path.exists():
        pytest.skip("v5 KG not present")
    rag = GraphRAG(load_graph(kg_path))

    assert rag.answer("Cho các bài cs.IR ở năm 2023 và 2025?")["category_trends"]["recent_papers"] == 78
    assert rag.answer("Cho các bài cs.IR từ 2023 đến 2025?")["category_trends"]["recent_papers"] == 133
    c_cmp = rag.answer("So sánh cs.IR năm 2023 với 2025?")["category_trends"]
    assert (c_cmp["baseline_papers"], c_cmp["recent_papers"]) == (31, 47)
    assert rag.answer("Xu hướng cs.AR trong năm 2025?")["category_trends"]["recent_papers"] == 0
    assert rag.answer("Hỏi arxiv.org và cs.IR năm 2025?")["category_trends"]["recent_papers"] == 47

    for k in (1, 8):
        ans = rag.answer(
            "Tỷ trọng truy hồi thông tin thay đổi thế nào và cộng đồng nào có nhiều bài trong 2024–2025?",
            slm=_StubSLMSinglePaper(), max_hops=3, top_k=k, end_year=2025,
        )
        assert ans["mode"] == "openrouter_slm"
        assert "56/411" in ans["answer"] and "102/647" in ans["answer"]
        assert "PageRank đồng tác giả" in ans["answer"]
        assert len(ans["groups"][0]["paper_ids"]) == 28

    ans_h2 = rag.answer(
        "Tỷ trọng truy hồi thông tin thay đổi thế nào và cộng đồng nào có nhiều bài trong 2024–2025?",
        slm=_StubSLMSinglePaper(), max_hops=2, top_k=8, end_year=2025,
    )
    assert ans_h2["paths"] == [] and ans_h2["groups"][0]["relevant_papers"] == 28

    ans_err = rag.answer(
        "Tỷ trọng truy hồi thông tin thay đổi thế nào và cộng đồng nào có nhiều bài trong 2024–2025?",
        slm=_StubSLMError(), max_hops=3, top_k=8, end_year=2025,
    )
    assert ans_err["mode"] == "retrieval_only" and "56/411" in ans_err["answer"]


def test_part_b_two_experiments_and_429_single_call(tmp_path):
    sent = "MethodA was evaluated on DatasetX, while MethodB was evaluated on DatasetY."
    h_a = {"span": "MethodA", "norm": "methoda", "type": "Method", "start": 0, "end": 7}
    h_b = {"span": "MethodB", "norm": "methodb", "type": "Method", "start": 43, "end": 50}
    d_x = {"span": "DatasetX", "norm": "datasetx", "type": "Dataset", "start": 25, "end": 33}
    d_y = {"span": "DatasetY", "norm": "datasety", "type": "Dataset", "start": 68, "end": 76}
    assert classify_clause_conservative(sent, h_a, d_x) == "Evaluated-With"
    assert classify_clause_conservative(sent, h_b, d_y) == "Evaluated-With"
    assert classify_clause_conservative(sent, h_a, d_y) is None
    assert classify_clause_conservative(sent, h_b, d_x) is None

    fake = _Fake429Verifier()
    rows = [
        {"doc_id": "d1", "sentence": "MethodA was evaluated on DatasetX."},
        {"doc_id": "d2", "sentence": "MethodB was evaluated on DatasetY."},
    ]
    lex = {"Method": {"methoda", "methodb"}, "Task": set(), "Dataset": {"datasetx", "datasety"}}
    res = run_verifier_with_checkpoint(rows, "dev", lex, fake, tmp_path / "ckpt.json", max_api_requests=5)
    assert fake.calls == 1
    assert res["blocked_rate_limit"] == 1 and res["pending"] == 2


def test_part_c_openalex_v7_cases():
    kg_path = Path("results/research_asia/v7/openalex/cs_ir/knowledge_graph.json.gz")
    if not kg_path.exists():
        pytest.skip("v7 OpenAlex KG not present")
    g_oa = load_graph(kg_path)
    rag = GraphRAG(g_oa)
    ans = rag.answer("Xu hướng chủ đề T10203 và cộng đồng 2024–2025?", max_hops=3)
    assert ans["unique_papers"] == 74
    assert ans["total_groups"] == 29
    assert ans["total_group_paper_pairs"] == 96
    assert "2403.12660" in ans["groups"][0]["paper_ids"]
    assert g_oa.has_edge("paper:2403.12660", "openalex-topic:T10203")
    assert len(ans["paths"]) == 3 and all(p["hops"] == 3 for p in ans["paths"])
    assert rag.answer("Xu hướng chủ đề T99999?")["mode"] == "insufficient_evidence"
