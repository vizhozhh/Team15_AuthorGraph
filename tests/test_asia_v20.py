"""Regression and verification tests for GraphRAG v20 core improvements (AI components frozen)."""
from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

from research_graph.knowledge import load_graph
from research_graph.rag import GraphRAG, resolve_default_experiment_manifest

KG_V5 = Path("results/research_asia/v5/collab/knowledge_graph.json.gz")
KG_V7 = Path("results/research_asia/v7/openalex/cs_ir/knowledge_graph.json.gz")
V20_MANIFEST = Path("results/research_asia/v20/graphrag/experiment_evidence_v20/experiment_manifest.json")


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


def test_v20_dual_kg_default_manifest_and_tamper_guard(g_v5, g_v7, tmp_path):
    # Frozen v20 manifest keeps exact dual-KG compatibility and 2283 events
    for g in (g_v5, g_v7):
        r_v20 = GraphRAG(g, experiment_manifest=V20_MANIFEST)
        assert r_v20.experiment_layer_status == "loaded"
        assert len(r_v20.all_verified_exp_events) == 2248  # 2283 minus 35 '#...' stat noise rows filtered by v21 CONFIG_ROW_RE

    # Default resolver picks the newest compatible bundle (v21 or newer) identically across v5 & v7
    m5 = resolve_default_experiment_manifest(g_v5, KG_V5)
    m7 = resolve_default_experiment_manifest(g_v7, KG_V7)
    assert m5 is not None and m5 == m7 and m5.exists()

    r5 = GraphRAG(g_v5, experiment_manifest=m5)
    r7 = GraphRAG(g_v7, experiment_manifest=m7)
    assert r5.experiment_layer_status == "loaded"
    assert r7.experiment_layer_status == "loaded"
    assert len(r5.all_verified_exp_events) >= 2283
    assert len(r7.all_verified_exp_events) >= 2283

    base_meta = json.loads(V20_MANIFEST.read_text(encoding="utf-8"))
    bad_hash_man = tmp_path / "bad_kg.json"
    bad_hash_man.write_text(json.dumps({**base_meta, "kg_sha256": "deadbeef", "compatible_kg_sha256": ["deadbeef"]}))
    assert GraphRAG(g_v5, experiment_manifest=bad_hash_man).experiment_layer_status == "hash_mismatch"

    bad_type_man = tmp_path / "bad_compat.json"
    bad_type_man.write_text(json.dumps({**base_meta, "compatible_kg_sha256": "not-a-list"}))
    assert GraphRAG(g_v5, experiment_manifest=bad_type_man).experiment_layer_status == "invalid"


def test_v20_entity_noise_trend_hijack_and_year_ranges(rag_v5):
    # Jie Tang must resolve as Author profile, not hijacked by "tăng" -> topic_trend
    r_jt = rag_v5.answer("Jie Tang nghiên cứu những chủ đề nào?")
    assert r_jt["mode"] == "retrieval_only"
    assert r_jt["query_plan"]["intent"] == "entity_intersection"
    assert r_jt["matching_papers"] >= 15
    assert r_jt.get("entity_profile", {}).get("top_topics")

    # Authentic trend questions remain unaffected
    r_tr_ok = rag_v5.answer("Top chủ đề có xu hướng tăng trưởng mạnh nhất")
    assert r_tr_ok["query_plan"]["intent"] == "topic_trend"

    # Generic "dataset" word must not bind bogus Method node
    r_em = rag_v5.answer("EmerG được đánh giá trên những dataset nào?")
    assert r_em["query_plan"]["intent"] == "experiment_evidence_qa"
    assert not any(e.get("name") == "dataset" for e in (r_em.get("entities") or []))

    # Closed range vs discrete years
    r_rng = rag_v5.answer("Xu hướng chủ đề nổi bật giai đoạn 2022-2025 là gì?")
    assert r_rng["filters"]["allowed_years"] == [2022, 2023, 2024, 2025]
    r_disc = rag_v5.answer("Xu hướng chủ đề năm 2023 và 2025 là gì?")
    assert r_disc["filters"]["allowed_years"] == [2023, 2025]


def test_v20_open_ended_and_comparison_experiment_qa(rag_v5, rag_v7):
    # Works on both v5 and v7 default manifests
    for eng in (rag_v5, rag_v7):
        res = eng.answer("Trong bài 2407.10112v1, EmerG đạt F1 bao nhiêu trên Taobao ở Warm-Up C?")
        assert "S5.T1#S5.T1.2.42.9" in res["answer"]
        assert "[F1 | Warm-Up C]" in res["answer"]

    # Method-only open dataset QA
    r_ds1 = rag_v5.answer("EmerG được đánh giá trên những dataset nào?")
    assert r_ds1["mode"] == "retrieval_only"
    assert any(ev.get("dataset_id") == "Taobao" for ev in r_ds1["experiment_events"])
    assert r_ds1.get("experiment_summary")

    r_ds2 = rag_v5.answer("Which datasets is AutoField+ evaluated on?")
    assert r_ds2["mode"] == "retrieval_only"
    assert len({ev.get("dataset_id") for ev in r_ds2["experiment_events"]}) >= 2

    # Dataset-only open method QA
    r_m1 = rag_v5.answer("Những phương pháp nào được đánh giá trên Taobao?")
    assert r_m1["mode"] == "retrieval_only"
    assert len({ev.get("method_id") for ev in r_m1["experiment_events"]}) >= 3
    assert r_m1.get("experiment_summary")

    r_m2 = rag_v5.answer("Which methods are evaluated on Avazu?")
    assert r_m2["mode"] == "retrieval_only"
    assert len({ev.get("method_id") for ev in r_m2["experiment_events"]}) >= 3

    r_m3 = rag_v5.answer("Các mô hình nào được đánh giá trên Taobao và kết quả AUC?")
    assert r_m3["mode"] == "retrieval_only"
    assert any(ev.get("metric") == "AUC" for ev in r_m3["experiment_events"])

    # Side-by-side comparison QA
    r_cmp1 = rag_v5.answer("So sánh LightGCN và NGCF trên Amazon-Book trong bài 2207.09051")
    assert r_cmp1["mode"] == "retrieval_only"
    assert any("LightGCN" in row.get("values", {}) and "NGCF" in row.get("values", {}) for row in r_cmp1.get("experiment_comparison", []))

    r_cmp2 = rag_v5.answer("Compare CML and LightGCN on Amazon-Book in 2207.09051")
    assert any("CML" in row.get("values", {}) and "LightGCN" in row.get("values", {}) for row in r_cmp2.get("experiment_comparison", []))

    # Negative guards must still refuse unverified claims
    for neg_q in (
        "FakeModel đánh giá trên Taobao như thế nào?",
        "FakeModel hay phương pháp nào đánh giá trên Taobao?",
        "batch size trên Taobao là bao nhiêu?",
        "Kết quả của GPT-5 trên ImageNet trong bài 2407.10112 là gì?",
    ):
        rn = rag_v5.answer(neg_q)
        assert rn["mode"] == "insufficient_evidence"
        assert rn["sources"] == []


def test_v20_social_analytics_intents_path_chains_and_streamlit_dual_kg():
    from streamlit.testing.v1 import AppTest

    g5 = load_graph(KG_V5)
    rag5 = GraphRAG(g5, experiment_manifest=resolve_default_experiment_manifest(g5, KG_V5))

    r_pr = rag5.answer("Tác giả nào có ảnh hưởng nhất trong mạng đồng tác giả?")
    assert r_pr["query_plan"]["intent"] == "author_ranking"
    assert r_pr["analytics_rows"][0]["name"] == "Philip S. Yu"

    r_cit = rag5.answer("Top tác giả có PageRank trích dẫn cao nhất?")
    assert r_cit["query_plan"]["intent"] == "author_ranking"
    assert r_cit["query_plan"]["metric"] == "citation_pagerank"
    assert r_cit["analytics_rows"][0]["name"] == "Jie Tang"

    r_cr = rag5.answer("Cộng đồng nghiên cứu lớn nhất gồm những tác giả nào?")
    assert r_cr["query_plan"]["intent"] == "community_ranking"
    assert r_cr["analytics_rows"][0]["size"] == 311
    assert "Yao Hu" in r_cr["answer"]

    r_c0 = rag5.answer("Cộng đồng 0 gồm những tác giả lõi nào?")
    assert r_c0["query_plan"]["intent"] == "community_profile"
    assert r_c0["community_profile"]["community_id"] == 0
    assert "Yao Hu" in r_c0["answer"]

    r_c10 = rag5.answer("Cộng đồng 10 có bao nhiêu tác giả và nghiên cứu chủ đề gì?")
    assert r_c10["query_plan"]["intent"] == "community_profile"
    assert r_c10["community_profile"]["top_topics"]

    r_org = rag5.answer("Tổ chức nào có nhiều bài báo nhất trong bộ dữ liệu?")
    assert r_org["query_plan"]["intent"] == "organization_ranking"
    assert len(r_org["analytics_rows"]) >= 5

    r_co = rag5.answer("Ai là đồng tác giả nhiều nhất với Philip S. Yu?")
    assert r_co["query_plan"]["intent"] == "author_coauthors"
    assert len(r_co["analytics_rows"]) >= 3

    r_net = rag5.answer("Mạng đồng tác giả có bao nhiêu tác giả, bao nhiêu cạnh và bao nhiêu cộng đồng?")
    assert r_net["query_plan"]["intent"] == "network_overview"
    assert r_net["network_stats"]["authors"] == 9018
    assert r_net["network_stats"]["coauthor_edges"] == 35745

    r_path = rag5.answer("Tìm đường kết nối đồng tác giả giữa Philip S. Yu và Xiangnan He")
    assert r_path["query_plan"]["intent"] == "entity_connection"
    assert "COAUTHOR_WITH" in r_path["answer"] and "→" in r_path["answer"]

    # Preserves existing LLM community query routing
    r_llm = rag5.answer("Nhóm nào đang nghiên cứu large language models?")
    assert r_llm["query_plan"]["intent"] == "entity_intersection"
    assert r_llm["groups"]

    # Streamlit AppTest default bundle works seamlessly on v7 OpenAlex KG too
    old_out = os.environ.get("RESEARCH_OUTPUT")
    old_man = os.environ.get("RESEARCH_EXPERIMENT_MANIFEST")
    os.environ["RESEARCH_OUTPUT"] = str(Path("results/research_asia/v7/openalex/cs_ir").resolve())
    os.environ.pop("RESEARCH_EXPERIMENT_MANIFEST", None)
    try:
        at = AppTest.from_file(str(Path("app.py").resolve()), default_timeout=25)
        at.run()
        assert not at.exception
        q_box = next(ti for ti in at.text_input if "Câu hỏi" in ti.label)
        submit_btn = next(b for b in at.button if "Phân tích" in b.label)
        q_box.set_value("Trong bài 2407.10112v1, EmerG đạt F1 bao nhiêu trên Taobao ở Warm-Up C?").run()
        submit_btn.click().run()
        assert not at.exception
        assert at.session_state["rag_answer"]["experiment_layer_status"] == "loaded"
        assert len(at.session_state["rag_answer"]["experiment_events"]) >= 1

        q_box = next(ti for ti in at.text_input if "Câu hỏi" in ti.label)
        submit_btn = next(b for b in at.button if "Phân tích" in b.label)
        q_box.set_value("Tác giả nào có ảnh hưởng nhất trong mạng đồng tác giả?").run()
        submit_btn.click().run()
        assert not at.exception
        assert at.session_state["rag_answer"]["query_plan"]["intent"] == "author_ranking"
    finally:
        if old_out is None:
            os.environ.pop("RESEARCH_OUTPUT", None)
        else:
            os.environ["RESEARCH_OUTPUT"] = old_out
        if old_man is not None:
            os.environ["RESEARCH_EXPERIMENT_MANIFEST"] = old_man
