import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from research_atlas.chat import FocusChat
from research_atlas.slm import SLMError

QUESTION = "Mối liên hệ giữa Jian-Yun Nie và Chenyang Wang?"


class FakeModel:
    def __init__(self, rewrite):
        self.rewrite = rewrite
        self.calls = 0

    def complete_json(self, system, payload, max_tokens=1800, schema=None):
        self.calls += 1
        if self.rewrite is None:
            raise SLMError("unavailable")
        return {"vietnamese": self.rewrite(payload["verified_answer"])}, {"model": "fake"}


@pytest.fixture(scope="module")
def chat():
    return FocusChat(use_agent=False)


def test_model_writes_the_reply_from_verified_facts(chat):
    model = FakeModel(lambda locked: f"Theo đồ thị: {locked}")
    result = chat.answer(QUESTION, slm=model)
    assert model.calls >= 1 and result["mode"] == "local_qwen"
    assert result["answer_summary"].startswith("Theo đồ thị:")
    assert "Weizhi Ma" in result["answer_summary"] and result["answer_locked"] in result["answer_summary"]


@pytest.mark.parametrize("rewrite", [
    lambda locked: locked + " Có 99 bài.",                    # invented number
    lambda locked: locked.replace("[S1]", "").replace("[S2]", ""),  # dropped every citation
    lambda locked: locked + " Theo Albert Einstein điều này đúng.",  # invented name
    lambda locked: locked + " Xem https://example.com",        # link
    None,                                                      # model unavailable
])
def test_drifting_or_failing_model_keeps_locked_answer(chat, rewrite):
    locked = chat.answer(QUESTION)
    result = chat.answer(QUESTION, slm=FakeModel(rewrite))
    assert result["mode"] == "fallback"
    assert result["answer_summary"] == locked["answer_summary"]


def test_no_model_stays_deterministic(chat):
    assert chat.answer(QUESTION)["mode"] == "deterministic"


def test_corpus_size_question_is_not_a_dataset_search(chat):
    result = chat.answer("Bao nhiêu bài trong tập dữ liệu?")
    assert result["intent"] == "corpus_count" and "3.155" in result["answer"]


def test_invented_reference_is_dropped_not_trusted(chat):
    result = chat.answer("Top 3 tác giả có nhiều bài nhất về Graph Neural Networks?",
                         slm=FakeModel(lambda locked: locked + " [Gốc]"))
    assert result["mode"] == "local_qwen" and "[Gốc]" not in result["answer_summary"]


def test_cluster_ranking_graph_is_one_circle_per_community_with_its_authors(chat):
    from research_atlas.evidence_graph import ranking_graph, graph_html
    result = chat.answer("Top 3 nhóm tác giả nổi bật về Graph Neural Networks?")
    assert result["intent"] == "group_ranking"
    graph = ranking_graph(result["rank_comparison"], chat.data)
    clusters = {n["id"] for n in graph.nodes.values() if n["kind"] == "cluster"}
    members = [n for n in graph.nodes.values() if n["kind"] == "author"]
    assert len(clusters) == 3 and 9 <= len(members) <= 18
    # the circle IS the cluster node: authors point at it and sit on a ring inside, no separate icon node above them
    assert all(n["cluster"] in clusters and n["ring"]["count"] >= 3 for n in members)
    assert [n["ring"]["index"] for n in members if n["cluster"] == sorted(clusters)[0]] == list(range(
        len([n for n in members if n["cluster"] == sorted(clusters)[0]])))
    assert all(link["from"] in graph.nodes and link["to"] in graph.nodes and link["weight"] >= 1 for link in graph.links)
    assert graph.links and '"links"' in graph_html(graph, [], basis=[])


def test_math_symbols_are_not_mistaken_for_markup(chat):
    ok = chat.answer("Mạng đồng tác giả có tính thế giới nhỏ không?", slm=FakeModel(lambda locked: locked))
    assert ok["mode"] == "local_qwen" and "> 1" in ok["answer_summary"]
    bad = chat.answer("Mạng đồng tác giả có tính thế giới nhỏ không?", slm=FakeModel(lambda locked: locked + " <b>đậm</b>"))
    assert bad["mode"] == "fallback"



def test_capitalised_names_ignore_lowercase_letters_that_look_like_capitals():
    from research_atlas.answering import capitalised_names
    assert capitalised_names("Theo đồ thị, Philip S. Yu và Hui Xiong viết Large Language Models.") == [
        "Philip S. Yu", "Hui Xiong", "Large Language Models"]
    assert capitalised_names("Theo đồ thị này") == []


def test_comparing_affiliations_does_not_require_a_joint_paper(chat):
    none = chat.answer("Philip S. Yu và Hui Xiong có cùng cơ quan không?")
    assert none["status"] == "answered" and "không có cơ quan chung" in none["answer"]
    some = chat.answer("Jiliang Tang và Christos Faloutsos có cùng cơ quan không?")
    assert some["status"] == "answered" and "Amazon" in some["answer"] and some["sources"]


def test_vietnamese_wording_is_not_mistaken_for_an_invented_name():
    from research_atlas.answering import capitalised_names
    assert capitalised_names("Đại học Khoa học Hồng Kông và Trung Quốc hợp tác.") == []
    found = capitalised_names("Theo Albert Einstein điều này đúng.")          # "Theo" starts the sentence; grounding drops it
    assert len(found) == 1 and found[0].endswith("Albert Einstein")
