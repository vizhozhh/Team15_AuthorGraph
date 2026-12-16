import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from research_atlas.chat import FocusChat
from research_atlas.chunk_index import MAX_CHARS, ChunkIndex, build_chunk_index, chunk_text
from research_atlas.embedder import DenseUnavailable
from test_embedder import WordEmbedder


class PreciseWords(WordEmbedder):
    name, index_file, dimensions = "fake-words-2048", "index_fake2048.npz", 2048


@pytest.fixture(scope="module")
def chat():
    return FocusChat(dense_search=False)


def test_every_abstract_is_covered_by_overlapping_bounded_chunks(chat):
    overlaps = []
    for paper in chat.data.papers.values():
        text = paper.get("abstract") or ""
        chunks = chunk_text(text)
        assert chunks[0][0] <= len(text) - len(text.lstrip()) and chunks[-1][1] >= len(text.rstrip())
        assert all(end - start <= MAX_CHARS for start, end in chunks)
        for (a0, a1), (b0, b1) in zip(chunks, chunks[1:]):
            assert b0 < a1 < b1 and b0 > a0                 # moves forward and repeats the tail of the previous chunk
            overlaps.append((a1 - b0) / (a1 - a0))
    assert overlaps and all(.08 <= o <= .22 for o in overlaps)


def test_chunks_follow_sentences_and_short_texts_stay_whole():
    text = "First sentence is here. " * 5 + "Second part follows now. " * 40
    chunks = chunk_text(text.strip())
    assert len(chunks) >= 2 and all(text[s:e].strip() for s, e in chunks)
    assert chunk_text("A short abstract. It has two sentences.") == [(0, len("A short abstract. It has two sentences."))]
    assert chunk_text("") == []


@pytest.fixture(scope="module")
def index(chat, tmp_path_factory):
    path, embedder = tmp_path_factory.mktemp("chunks") / "chunks_fake.npz", PreciseWords()
    seen = []
    report = build_chunk_index(embedder, path=path, batch_size=256, progress=lambda d, n: seen.append(d))
    assert not report["cached"] and report["chunks"] > 7000 and report["paper_count"] == 3155
    assert build_chunk_index(embedder, path=path)["cached"]
    return ChunkIndex(chat.data.papers, path=path, embedder=embedder)


def test_passages_keep_their_text_and_offsets(chat, index):
    hits = index.search("graph neural networks anomaly detection", k=5)
    assert len(hits) == 5 and hits[0]["score"] >= hits[-1]["score"]
    for hit in hits:
        abstract = chat.data.papers[hit["paper_id"]]["abstract"]
        assert abstract[hit["start"]:hit["end"]] == hit["text"]


def test_paper_ranking_uses_the_best_passage_and_filters(chat, index):
    eligible = {p for p, r in chat.data.papers.items() if r.get("venue") == "KDD"}
    ranked = index.rank("anomaly detection in graphs", eligible, limit=10)
    assert len(ranked) == len(set(ranked)) == 10 and set(ranked) <= eligible
    best = index.passage_for("anomaly detection in graphs", ranked[0])
    assert best["score"] == max(index.search("anomaly detection in graphs", {ranked[0]}, k=5), key=lambda h: h["score"])["score"]


def test_other_models_index_is_refused(chat, index, tmp_path):
    class Other(PreciseWords):
        name = "other"
    with pytest.raises(DenseUnavailable):
        ChunkIndex(chat.data.papers, path=index_path(index), embedder=Other())


def index_path(index):
    from research_atlas.chunk_index import chunk_path
    return chunk_path.__globals__["INDEX_DIR"] / "nonexistent.npz"


def test_free_text_answers_from_stored_passages_without_embedding_again(chat, index):
    engine = FocusChat(chat.data, dense_search=False)
    engine.chunks = index
    result = engine.answer("Tìm bài báo về graph neural networks anomaly detection")
    assert result["retrieval"] == "hybrid" and result["status"] == "answered"
    for source in result["sources"]:
        span = source["excerpt_span"]
        assert chat.data.papers[source["paper_id"]]["abstract"][span["start"]:span["end"]] == source["excerpt"]
    assert index.calls["passages"] == 0 and index.calls["query"] >= 1 and engine.vector_calls() == index.calls["query"]
