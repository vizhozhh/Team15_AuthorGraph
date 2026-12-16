import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from research_atlas.chat import FocusChat
from research_atlas.evidence_graph import evidence_graphs, graph_html


@pytest.fixture(scope="module")
def chat():
    return FocusChat()


def test_pair_question_follows_several_relation_types(chat):
    result = chat.answer("Mối liên hệ giữa Jiliang Tang và Christos Faloutsos?")
    assert result["intent"] == "path" and len(result["path"]) == 2
    kinds = {route["kind"] for route in result["routes"]}
    assert {"org", "topic"} <= kinds and kinds <= {"org", "org_pair", "topic", "cites", "cocited"}
    # every hop of every route names the paper that proves it
    assert all(hop["paper_id"] in chat.data.papers for route in result["routes"] for hop in route["hops"])
    assert "Cùng viết về" in result["answer_summary"]


def test_routes_become_a_source_linked_graph(chat):
    result = chat.answer("Mối liên hệ giữa Jian-Yun Nie và Chenyang Wang?")
    graphs = evidence_graphs(result, chat.data)
    routes = graphs[-1]
    assert routes.label.startswith("Các đường nối khác") and routes.sources
    assert all(edge["source_ref"].startswith("R") and edge["proofs"] is not None for edge in routes.edges)
    assert {"org", "paper", "topic"} & {n["kind"] for n in routes.nodes.values()}
    assert '"width": 1100' in graph_html(routes, result["sources"], basis=[])


def test_fixed_hop_question_stays_co_author_only(chat):
    result = chat.answer("Mối liên hệ giữa Jiliang Tang và Christos Faloutsos đúng 2 hop?")
    assert not result.get("routes")


def test_authors_with_no_coauthor_path_are_still_related_through_other_routes(chat):
    from research_atlas.multihop import author_routes
    a, b = (next(i for i, n in chat.data.names.items() if n == name) for name in ("Weizhi Ma", "Philip S. Yu"))
    routes = author_routes(chat, a, b, set(chat.data.papers))
    assert routes and all(route["chain"][0]["id"] == a and route["chain"][-1]["id"] == b for route in routes)


@pytest.mark.parametrize("question, intent, needle", [
    ("Các tác giả đồng tác giả với Weizhi Ma thuộc cơ quan nào?", "coauthor_organizations", "Tsinghua University"),
    ("Tsinghua University hợp tác với những cơ quan nào?", "organization_partners", "Alibaba"),
    ("Những tác giả viết về Anomaly Detection thuộc cơ quan nào?", "topic_author_organizations", "Carnegie Mellon University"),
    ("Bài nào trích dẫn bài Towards Representation Alignment and Uniformity in Collaborative Filtering "
     "và những bài đó thuộc chủ đề gì?", "citers", "Recommender Systems (11 bài)"),
])
def test_chains_cross_relation_types(chat, question, intent, needle):
    result = chat.answer(question)
    assert result["intent"] == intent and result["status"] == "answered"
    assert needle in (result.get("answer_summary") or result["answer"])
