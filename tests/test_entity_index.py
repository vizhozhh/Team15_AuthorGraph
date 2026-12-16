import os
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from research_atlas.chat import FocusChat
from research_atlas.embedder import DenseUnavailable, available_embedders
from research_atlas.entity_index import EntityIndex, build_entity_index
from test_embedder import WordEmbedder


class PreciseWords(WordEmbedder):
    """Same bag-of-words idea with enough buckets that unrelated words do not collide."""
    name, index_file, dimensions = "fake-words-2048", "index_fake2048.npz", 2048


@pytest.fixture(scope="module")
def chat():
    return FocusChat(dense_search=False)


@pytest.fixture(scope="module")
def offline(chat, tmp_path_factory):
    path = tmp_path_factory.mktemp("entities") / "entities_fake.npz"
    embedder = PreciseWords()
    report = build_entity_index(chat, embedder, path=path, batch_size=512)
    assert not report["cached"] and report["rows"] > 14000
    assert build_entity_index(chat, embedder, path=path)["cached"]
    return EntityIndex(chat, embedder, path=path)


def kinds(candidates, kind):
    return [c for c in candidates if c["kind"] == kind]


def test_exact_names_are_found_with_their_wording(offline):
    found = offline.candidates("Philip Yu có bao nhiêu bài?")
    assert found[0]["label"] == "Philip S. Yu" and found[0]["how"] == "exact" and found[0]["span"] == "Philip Yu"
    assert found[0]["papers"] > 30


def test_homonyms_are_all_returned_so_the_agent_can_ask_which(offline):
    wangs = [c for c in offline.candidates("Wei Wang làm việc ở đâu?") if c["label"] == "Wei Wang"]
    assert len(wangs) >= 3 and len({c["id"] for c in wangs}) == len(wangs)


def test_words_already_explained_by_a_name_do_not_spawn_fuzzy_matches(offline):
    found = offline.candidates("Suhang Wang và Jiliang Tang có bài chung không?")
    assert {c["label"] for c in kinds(found, "author")} == {"Suhang Wang", "Jiliang Tang"}
    assert not kinds(found, "org")                      # "Jiliang" is part of a person's name, not China Jiliang University


def test_topic_and_organization_by_their_vietnamese_names(offline):
    found = offline.candidates("Những bài về hệ thống gợi ý của Đại học Thanh Hoa")
    assert any(c["label"] == "Tsinghua University" and c["span"] == "Đại học Thanh Hoa" for c in kinds(found, "org"))
    assert any(c["label"] == "Recommender Systems" for c in kinds(found, "topic"))


def test_a_question_without_names_yields_no_candidates(offline):
    assert offline.candidates("Có bao nhiêu bài trong tập dữ liệu?") == []


def test_missing_index_is_reported(chat, tmp_path):
    with pytest.raises(DenseUnavailable):
        EntityIndex(chat, PreciseWords(), path=tmp_path / "nope.npz")


needs_api = pytest.mark.skipif(not (os.environ.get("OPENAI_API_KEY") or "").strip() and
                               not any(e.name.startswith("text-embedding") and getattr(e, "api_key", None)
                                       for e in available_embedders()), reason="no embedding API key configured")


@needs_api
def test_live_vector_linking_finds_typos_and_foreign_spellings(chat):
    try:
        live = EntityIndex(chat)
    except DenseUnavailable:
        pytest.skip("entity index for the configured embedding model has not been built")
    assert any(c["label"] == "Philip S. Yu" for c in live.candidates("Fillip S. Yu viết về chủ đề gì?"))
    stanford = kinds(live.candidates("Cơ quan ở Stanford viết về gì?"), "org")
    assert stanford and stanford[0]["label"] == "Stanford University"


@pytest.mark.parametrize("typo,right", [("philip s yul công bố bài nào", "Philip S. Yu"), ("fillip s yu viết bài nào", "Philip S. Yu"),
                                        ("Hui Xiogn có bao nhiêu bài", "Hui Xiong")])
def test_a_misspelt_author_is_linked_to_the_closest_name(offline, typo, right):
    assert [c["label"] for c in kinds(offline.candidates(typo), "author")] == [right]
