import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from research_atlas.chat_sessions import MAX_SESSIONS, MAX_TURNS, TITLE_LENGTH, ChatSessionStore, make_title


def turn(q="Câu hỏi?", **extra):
    return {"question": q, "result": {"answer": "ok", "sources": []}, "slm_selected": False, **extra}


def test_create_append_title_and_reload(tmp_path):
    path = tmp_path / "s" / "sessions.json"
    store = ChatSessionStore(path)
    sid = store.create()["id"]
    store.append_turn(sid, turn("Tác giả nào có PageRank cao nhất trong KDD?"))
    reopened = ChatSessionStore(path)
    session = reopened.get(sid)
    assert session["title"].startswith("Tác giả nào")
    assert session["turns"][0]["result"]["answer"] == "ok"
    assert [s["id"] for s in reopened.list()] == [sid]


def test_long_title_is_truncated():
    assert len(make_title("a " * 200)) <= TITLE_LENGTH


def test_rename_validates_and_persists(tmp_path):
    store = ChatSessionStore(tmp_path / "s.json")
    sid = store.create()["id"]
    with pytest.raises(ValueError):
        store.rename(sid, "   ")
    store.rename(sid, "  Phiên   PageRank ")
    assert ChatSessionStore(tmp_path / "s.json").get(sid)["title"] == "Phiên PageRank"


def test_custom_title_survives_first_turn(tmp_path):
    store = ChatSessionStore(tmp_path / "s.json")
    sid = store.create()["id"]
    store.rename(sid, "Tên của tôi")
    store.append_turn(sid, turn("câu đầu"))
    assert store.get(sid)["title"] == "Tên của tôi"


def test_delete_and_clear(tmp_path):
    store = ChatSessionStore(tmp_path / "s.json")
    a, b = store.create()["id"], store.create()["id"]
    store.append_turn(a, turn())
    store.clear_turns(a)
    assert store.get(a)["turns"] == []
    store.delete(b)
    store.delete("missing")  # no error
    assert ChatSessionStore(tmp_path / "s.json").get(b) is None


def test_most_recent_first(tmp_path):
    store = ChatSessionStore(tmp_path / "s.json")
    a, b = store.create()["id"], store.create()["id"]
    store.append_turn(a, turn())
    assert store.list()[0]["id"] == a


def test_caps(tmp_path):
    store = ChatSessionStore(tmp_path / "s.json")
    first = store.create()["id"]
    for _ in range(MAX_SESSIONS + 3):
        newest = store.create()["id"]
    assert len(store.list()) == MAX_SESSIONS
    assert store.get(newest) is not None
    sid = store.list()[0]["id"]
    for i in range(MAX_TURNS + 5):
        store.append_turn(sid, turn(f"q{i}"))
    assert len(store.get(sid)["turns"]) == MAX_TURNS
    assert store.get(sid)["turns"][-1]["question"] == f"q{MAX_TURNS + 4}"


def test_corrupt_file_is_moved_aside(tmp_path):
    path = tmp_path / "s.json"
    path.write_text("{not json", encoding="utf-8")
    store = ChatSessionStore(path)
    assert store.list() == []
    assert list(tmp_path.glob("s.corrupt-*.json"))
    store.create()  # still usable


def test_unserialisable_turn_stays_in_memory_only(tmp_path):
    path = tmp_path / "s.json"
    store = ChatSessionStore(path)
    sid = store.create()["id"]
    store.append_turn(sid, turn("ok"))
    store.append_turn(sid, {"question": "bad", "result": {"x": {1, 2}}, "slm_selected": False})
    assert len(store.get(sid)["turns"]) == 2
    saved = json.loads(path.read_text(encoding="utf-8"))["sessions"][sid]["turns"]
    assert [t["question"] for t in saved] == ["ok"]


def test_malformed_turns_are_dropped_on_load(tmp_path):
    path = tmp_path / "s.json"
    path.write_text(json.dumps({"sessions": {"a": {"title": "t", "turns": [turn(), {"question": "no result"}, 5]}}}),
                    encoding="utf-8")
    assert len(ChatSessionStore(path).get("a")["turns"]) == 1


def test_streamlit_sessions_flow(tmp_path, monkeypatch):
    from streamlit.testing.v1 import AppTest

    root = Path(__file__).resolve().parents[1]
    monkeypatch.setenv("RA_CHAT_SESSIONS", str(tmp_path / "sessions.json"))
    at = AppTest.from_file(str(root / "app.py"), default_timeout=60)
    at.run()
    at.radio(key="v2_page").set_value("Hỏi đáp GraphRAG").run()
    assert not at.exception

    at.chat_input[0].set_value("Wei Jin và Jiliang Tang viết chung bao nhiêu bài?").run()
    assert not at.exception
    saved = json.loads((tmp_path / "sessions.json").read_text(encoding="utf-8"))["sessions"]
    assert len(saved) == 1
    first_id = next(iter(saved))
    assert at.session_state["v2_active_session"] == first_id

    at.button(key="v2_new_session").click().run()
    assert at.session_state["v2_active_session"] is None
    at.chat_input[0].set_value("PageRank là gì?").run()
    assert not at.exception
    saved = json.loads((tmp_path / "sessions.json").read_text(encoding="utf-8"))["sessions"]
    assert len(saved) == 2
    second_id = at.session_state["v2_active_session"]
    assert second_id != first_id

    at.button(key=f"v2_open_{first_id}").click().run()
    assert not at.exception
    assert at.session_state["v2_active_session"] == first_id


def test_every_sourced_answer_gets_an_evidence_graph():
    from research_atlas.chat import FocusChat
    from research_atlas.evidence_graph import evidence_graphs, overview_graph
    from research_atlas.search_data import FocusCorpus

    corpus = FocusCorpus()
    chat = FocusChat(corpus=corpus, dense_search=False)
    result = chat.answer("Các bài về federated learning gần đây")
    graph = overview_graph(result, corpus) if result["sources"] else None
    if result["sources"] and not evidence_graphs(result, corpus):
        assert graph is not None
        kinds = {n["kind"] for n in graph.nodes.values()}
        assert "paper" in kinds and "author" in kinds
        assert all(e["proofs"] for e in graph.edges)  # every edge carries verifiable proof
        assert {e["source_ref"] for e in graph.edges} <= {s["source_ref"] for s in result["sources"]}


def test_neo4j_subgraph_matches_corpus_when_database_is_up():
    from research_atlas.chat import FocusChat
    from research_atlas.neo4j_graph import connect, reasoning_subgraph
    from research_atlas.search_data import FocusCorpus

    try:
        driver, database = connect(timeout=1.0)
        driver.verify_connectivity()
    except Exception:
        pytest.skip("Neo4j chưa chạy hoặc chưa nạp focus3155")
    corpus = FocusCorpus()
    result = FocusChat(corpus=corpus, dense_search=False).answer("Các bài về federated learning gần đây")
    graph = reasoning_subgraph(driver, database, result, corpus)
    assert graph is not None
    papers = {n for n, v in graph.nodes.items() if v["kind"] == "paper"}
    assert papers <= {s["paper_id"] for s in result["sources"]}
    assert all(e["proofs"] for e in graph.edges if e["relation"] in ("AUTHORED", "HAS_TOPIC"))
    driver.close()


@pytest.mark.parametrize("question", [
    "Tác giả Philip S. Yu thường làm việc với tác giả nào khác",
    "Philip S. Yu làm việc cùng những ai",
    "Đồng nghiệp của Philip S. Yu là ai",
])
def test_collaboration_questions_route_to_coauthors(question):
    from research_atlas.chat import FocusChat
    from research_atlas.search_data import FocusCorpus

    result = FocusChat(corpus=FocusCorpus(), dense_search=False).answer(question)
    assert result["intent"] == "coauthors", question
    assert "bài" in result["answer"] and "Wensheng Gan" in result["answer"]


def test_workplace_question_is_still_an_affiliation_question():
    from research_atlas.chat import FocusChat
    from research_atlas.search_data import FocusCorpus

    result = FocusChat(corpus=FocusCorpus(), dense_search=False).answer("Philip S. Yu làm việc ở cơ quan nào")
    assert result["intent"] == "author_affiliation"


@pytest.fixture(scope="module")
def probe_chat():
    from research_atlas.chat import FocusChat
    from research_atlas.search_data import FocusCorpus

    return FocusChat(corpus=FocusCorpus(), dense_search=False)


@pytest.mark.parametrize("question,intent,needle", [
    ("Với ai Hui Xiong thường xuyên công bố bài báo", "coauthors", "Hao Liu"),
    ("Who does Hui Xiong collaborate with most?", "coauthors", "Hao Liu"),
    ("Hui Xiong co tac gia voi ai", "coauthors", "Hao Liu"),
    ("Hui Xiong làm việc ở đâu", "author_affiliation", "Hong Kong"),
    ("Nhóm nghiên cứu nào mạnh nhất về graph neural network", "group_ranking", "Graph Neural Networks"),
    ("Chủ đề nào đang tăng nhanh nhất ở IEEE BigData", "trend", "tăng"),
    ("Có bao nhiêu bài trong cơ sở dữ liệu", "corpus_count", "3.155"),
    ("Có bao nhiêu bài về federated learning", "keyword_count", "federated learning"),
    ("Bài nào trích dẫn nhiều nhất trong tập", "most_cited", "XGBoost"),
])
def test_probe_questions_are_on_topic(probe_chat, question, intent, needle):
    result = probe_chat.answer(question)
    assert result["intent"] == intent, (question, result["intent"])
    assert needle in result["answer"], (question, result["answer"][:200])


def test_keyword_count_is_exact(probe_chat):
    result = probe_chat.answer("Có bao nhiêu bài về federated learning")
    ids = {p for p, row in probe_chat.data.papers.items()
           if "federated learning" in f'{row["title"]} {row.get("abstract") or ""}'.casefold()}
    assert f"Có {len(ids)} bài" in result["answer"]


@pytest.mark.parametrize("a,b", [("Jian-Yun Nie", "Chenyang Wang"), ("Jie Wu", "Fei Qing Wu"),
                                 ("Alex D. Leow", "Harry Shomer"), ("Jie Wu", "Xiaozhong Liu")])
@pytest.mark.parametrize("template", ["Mối liên hệ giữa {a} và {b}?", "{a} kết nối với {b} qua những ai?"])
def test_multihop_path_length_matches_graph_distance(probe_chat, a, b, template):
    import networkx as nx

    ids = {}
    for author, name in probe_chat.data.names.items():
        ids.setdefault(name, author)
    expected = nx.shortest_path_length(nx.Graph(probe_chat.data.graph), ids[a], ids[b])
    result = probe_chat.answer(template.format(a=a, b=b))
    assert result["intent"] == "path"
    assert len(result["path"]) == expected
