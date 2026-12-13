"""T2, T5 & T6 GraphRAG Multi-hop, SNA overview, BM25 fallback, refusal and Streamlit AppTest suite."""
from __future__ import annotations

from pathlib import Path
import sys

from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src")]

from research_atlas.chat import FocusChat
from research_atlas.search_data import FocusCorpus


def test_graphrag_multihop_pair_network_and_refusal_offline():
    corpus = FocusCorpus()
    chat = FocusChat(corpus=corpus, dense_search=False)

    # 2-hop coauthor connection
    res_2hop = chat.answer("Mối liên hệ giữa Jian-Yun Nie và Chenyang Wang?")
    assert res_2hop["path"], "Expected verified 2-hop coauthor path"
    assert len(res_2hop["path"]) == 2
    reply_text = res_2hop.get("answer_summary") or res_2hop.get("answer") or ""
    assert "Weizhi Ma" in reply_text
    assert len(res_2hop["sources"]) >= 2

    # Pair paper count
    res_pair = chat.answer("Wei Jin và Jiliang Tang viết chung bao nhiêu bài?")
    assert res_pair["intent"] == "pair_papers"
    assert len(res_pair["paper_sets"][0]["paper_ids"]) == 5

    # Small-world & PageRank SNA intents
    res_sw = chat.answer("Mạng đồng tác giả có tính thế giới nhỏ không?")
    assert res_sw["intent"] == "network_stats" and res_sw["status"] == "answered"
    assert "81,6" in res_sw["answer"] and "6,51" in res_sw["answer"]

    res_pr = chat.answer("Tác giả nào có PageRank cao nhất?")
    assert res_pr["intent"] == "pagerank" and "Philip S. Yu" in res_pr["answer"]
    res_pr_cit = chat.answer("PageRank trích dẫn")
    assert res_pr_cit["intent"] == "pagerank" and "Carlos Guestrin" in res_pr_cit["answer"]

    # Vietnamese BM25 query without syllable leakage & natural non-robotic intro
    res_fraud = chat.answer("Bài nào nói về phát hiện gian lận bằng đồ thị?")
    assert res_fraud["status"] == "answered"
    assert "Fraud" in res_fraud["sources"][0]["title"]
    assert not res_fraud["answer"].startswith("Bài khớp nhất với mô tả là")

    # Natural collaboration, org ranking, topic trend & off-domain refusal routing
    res_coop = chat.answer("Ai hợp tác nhiều nhất với Philip S. Yu?")
    assert res_coop["intent"] == "coauthors" and res_coop["status"] == "answered" and res_coop["rows"]
    res_org = chat.answer("Cơ quan nào công bố nhiều bài về LLM nhất?")
    assert res_org["intent"] == "organization_ranking" and res_org["status"] == "answered" and res_org["rows"]
    res_trend = chat.answer("Xu hướng Large Language Models ở KDD thay đổi thế nào?")
    assert res_trend["intent"] == "trend" and res_trend["status"] == "answered" and res_trend.get("table")
    assert "59/263" in res_trend["answer"]
    res_ambig = chat.answer("Ai hợp tác với Wei Wang?")
    assert res_ambig["status"] == "clarify" and res_ambig["choices"][0]["coauthors"] > 0
    res_off = chat.answer("Ai vô địch World Cup 2026?")
    assert res_off["status"] == "insufficient_evidence" and "ngoài phạm vi" in res_off["answer"]

    # Insufficient evidence / negative refusal cases
    res_missing_id = chat.answer("Bài arXiv 9999.99999 nói về điều gì?")
    assert not res_missing_id["sources"]
    res_no_joint = chat.answer("Jian-Yun Nie và Chenyang Wang viết chung bao nhiêu bài?")
    assert res_no_joint["intent"] == "pair_papers"
    assert len(res_no_joint["paper_sets"][0]["paper_ids"]) == 0


def test_streamlit_app_all_five_pages_and_state_persistence():
    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=45)
    at.run()
    assert not at.exception
    assert at.radio(key="v2_page").options == [
        "Xu hướng", "Mạng xã hội", "Nhóm nghiên cứu", "Dự báo", "Hỏi đáp GraphRAG"
    ]

    # Tab 2: Mạng xã hội (small world, PageRank, Louvain & k-core)
    at.radio(key="v2_page").set_value("Mạng xã hội").run()
    assert not at.exception
    metric_values = {m.label: m.value for m in at.metric}
    assert metric_values["Hệ số thế giới nhỏ σ"] == "81,6"
    assert metric_values["Khoảng cách TB (L · LCC)"] == "6,51"
    assert metric_values["Hệ số phân cụm (C · LCC)"] == "0,874"
    assert metric_values["Cộng đồng Louvain"] == "1.220"
    at.button_group(key="ra_pr_kind").set_value("Trích dẫn (có hướng)").run()
    assert not at.exception
    assert "Carlos Guestrin" in at.dataframe[1].value["Tác giả"].tolist()

    # Tab 3: Nhóm nghiên cứu (set IEEE BigData + 2024, Altair map, no stale selectbox)
    at.radio(key="v2_page").set_value("Nhóm nghiên cứu").run()
    at.selectbox(key="v2_venue").select("IEEE BigData").run()
    at.selectbox(key="v2_period").select(2024).run()
    assert not at.exception and len(at.get("vega_lite_chart")) == 1
    at.selectbox(key="v2_group_topic").select("Graph Neural Networks").run()
    assert not at.exception
    chosen_group = next(w for w in at.selectbox if w.key and w.key.startswith("v2_chosen_group_"))
    assert 0 <= chosen_group.value < len(chosen_group.options)

    # Tab 4: Dự báo (persists IEEE BigData, both forecast modes)
    at.radio(key="v2_page").set_value("Dự báo").run()
    assert not at.exception and at.selectbox(key="v2_venue").value == "IEEE BigData"
    at.radio(key="v2_forecast_method").set_value("Theo tỷ trọng").run()
    assert not at.exception

    # Tab 5: Hỏi đáp GraphRAG (quick chip, evidence mode, preserves IEEE BigData across pass-through)
    at.radio(key="v2_page").set_value("Hỏi đáp GraphRAG").run()
    assert not at.exception
    at.radio(key="v2_answer_mode").set_value("Chỉ dùng bằng chứng").run()
    at.button(key="v2_chip_0").click().run()
    assert not at.exception
    rendered_html = " ".join(h.value for h in at.html)
    assert "Weizhi Ma" in rendered_html

    # Returning to Nhóm nghiên cứu keeps IEEE BigData & 2024
    at.radio(key="v2_page").set_value("Nhóm nghiên cứu").run()
    assert at.selectbox(key="v2_venue").value == "IEEE BigData"
    assert at.selectbox(key="v2_period").value == 2024
