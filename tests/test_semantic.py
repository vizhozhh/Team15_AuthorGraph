from copy import deepcopy
import json
from pathlib import Path
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/"src"),str(ROOT/"scripts")]
from research_atlas.chat import FocusChat
from research_atlas.common import read_jsonl, sha256
from research_atlas.evidence_graph import evidence_graphs,graph_html
from research_atlas.neo4j_graph import semantic_edges
from research_atlas.review import connect, submit, votes, summary, tasks
from research_atlas.semantic import STORE, load_mentions, validate


@pytest.fixture(scope="module")
def chat():
    return FocusChat(dense_search=False)


def test_candidate_coverage_and_grounding(chat):
    info = json.loads((STORE/"manifest.json").read_text())
    for filename,digest in info["files"].items():
        assert sha256(STORE/filename)==digest
    ids = set(chat.data.papers)
    enrichment = {p["paperId"] for p in read_jsonl(ROOT/"data/enrichment_300/papers.jsonl")}
    qwen = read_jsonl(STORE/"decisions.jsonl")
    assert len(qwen)==len(ids|enrichment)==3262
    assert {r["paper_id"] for r in qwen} == ids|enrichment
    assert info["overlap"]==len(ids&enrichment)==193
    assert info["focus"]["processed"]==3155
    assert info["enrichment"]["processed"]==300
    assert not ids.intersection(r["paper_id"] for r in read_jsonl(STORE/"outside_focus.jsonl"))
    assert all(r["status"]=="machine_candidate" for r in chat.semantic_rows)
    legacy = load_mentions(chat.data.papers)
    entities, edges = semantic_edges(chat.semantic_rows,legacy)
    assert {e["kind"] for e in entities}=={"Method","Dataset","Task"}
    assert len(edges)==info["focus_candidate_edges"]==3*len(chat.semantic_rows)+len(legacy)
    for edge in edges:
        assert edge["props"]["paper_id"] in ids and edge["props"]["status"]=="machine_candidate"
    for field in ("offset","identity","paper","text","type"):
        bad = deepcopy(chat.semantic_rows[0])
        if field=="offset":
            bad["spans"][0]["start"] += 1
        elif field=="identity":
            bad["spans"][1]["id"] = "wrong"
        elif field=="paper":
            bad["paper_id"]="missing"
        elif field=="text":
            bad["quote"]+=" changed"
        else:
            bad["spans"].reverse()
        with pytest.raises(ValueError):
            validate(bad,chat.data.papers)


def test_semantic_question_evidence(chat):
    descriptive = chat.answer("Có bài nào giải bài toán hồi quy khi ma trận dữ liệu không thể nạp toàn bộ vào bộ nhớ?")
    assert descriptive["intent"]=="text" and descriptive["sources"]
    for question,pid in (
        ("Bài nào dùng MobileNet-v2 trên bộ dữ liệu ImageNet?", "paper:openalex:W4206174631"),
        ("Bài nào dùng UltraSTF trên LargeST?", "paper:openalex:W7134185813"),
        ("Phương pháp nào cho bài toán phát hiện cộng đồng?", "paper:openalex:W3081199232"),
    ):
        result = chat.answer(question)
        assert result["intent"]=="semantic_pair" and result["status"]=="answered"
        assert "chưa được" in result["answer"] and "[S1]" in result["answer"]
        assert pid in {s["paper_id"] for s in result["sources"]}
        graphs = evidence_graphs(result,chat.data)
        assert len(graphs)==len(result["sources"])
        for g,s in zip(graphs,result["sources"],strict=True):
            assert len(g.nodes)==3 and [e["step"] for e in g.edges]==[1,2]
            assert g.edges[0]["to"]==g.edges[1]["from"]
            assert "CANDIDATE_" in graph_html(g,result["sources"])
            for edge in g.edges:
                proof, = edge["proofs"]
                assert proof["paper_id"]==edge["paper_id"]==s["paper_id"]
                text = chat.data.papers[s["paper_id"]][proof["field"]]
                assert text[proof["start"]:proof["end"]]==proof["text"]==s["excerpt"]
                assert text[proof["match_start"]:proof["match_end"]]==proof["match"]
    for q in ("Bài nào dùng UltraSTF trên bộ dữ liệu ImageNet?",
              "Bài nào dùng MobileNet-v2 trên bộ dữ liệu ImageNet năm 2015?",
              "Bài nào đánh giá MobileNet-v2 trên bộ dữ liệu ImageNet?",
              "Bài nào dùng QQQ999 trên bộ dữ liệu ImageNet?"):
        res = chat.answer(q)
        assert res["status"]=="insufficient_evidence" and not res["sources"],q


def test_human_review_blind_and_conflicts(tmp_path):
    items = tasks()
    assert sum(i["task"]!="semantic" for i in items)==1100
    assert len({i["id"] for i in items})==len(items)
    db = connect(tmp_path/"test.sqlite")
    item = items[0]["id"]
    assert not summary(items,votes(db))["human_annotations_completed"]
    submit(db,item,"reader-a",1,"test only")
    with pytest.raises(ValueError):
        submit(db,item,"READER-A",0,"second vote")
    submit(db,item,"reader-b",0,"test only")
    assert summary(items[:1],votes(db))["finalized"]==0
    submit(db,item,"reader-c",0,"synthetic tie break")
    assert summary(items[:1],votes(db))["human_annotations_completed"]
    assert not summary(items,votes(db))["human_annotations_completed"]
    with pytest.raises(ValueError):
        submit(db,item,"reader-d",1,"already closed")
    db.close()


def test_semantic_ui_and_review_form(tmp_path,monkeypatch):
    from streamlit.testing.v1 import AppTest
    monkeypatch.setenv("RA_CHAT_SESSIONS",str(tmp_path/"ui.json"))
    app = AppTest.from_file(str(ROOT/"app.py"),default_timeout=45).run()
    app.radio(key="v2_page").set_value("Hỏi đáp GraphRAG").run()
    app.session_state["v2_answer_mode"] = "Local"       # deterministic router path; the agent needs a live model
    app.chat_input[0].set_value("Bài nào dùng MobileNet-v2 trên bộ dữ liệu ImageNet?").run()
    assert not app.exception
    rendered = " ".join(h.value for h in app.html)
    assert "MobileNet-v2" in rendered and "tiền huấn luyện" in rendered and "ImageNet" in rendered
    assert "Bước 2" in " ".join(m.value for m in app.markdown)
    monkeypatch.setenv("RA_REVIEW_DB",str(tmp_path/"review.sqlite"))
    review = AppTest.from_file(str(ROOT/"review_app.py"),default_timeout=20).run()
    review.text_input[0].set_value("test-reader").run()
    assert not review.exception and review.radio[0].value is None
