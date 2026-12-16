import re
import sys
import zlib
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from research_atlas import dense
from research_atlas.chat import FocusChat
from research_atlas.embedder import (DenseUnavailable, Embedder, OpenAIEmbedder, available_embedders,
                                     configured_embedder)


class WordEmbedder(Embedder):
    """Deterministic bag-of-hashed-words vectors: related texts share words, so ranking is meaningful."""
    name, index_file, dimensions = "fake-words", "index_fake.npz", 64

    def digest(self):
        return "fake"

    def embed_documents(self, texts, *, timeout=0):
        out = np.zeros((len(texts), self.dimensions), dtype=np.float32)
        for row, text in enumerate(texts):
            for word in re.findall(r"[a-z]{3,}", text.casefold()):
                out[row, zlib.crc32(word.encode()) % self.dimensions] += 1
        out[out.sum(axis=1) == 0, 0] = 1
        return out / np.linalg.norm(out, axis=1)[:, None]


class FakeSession:
    def __init__(self, statuses):
        self.statuses, self.calls = list(statuses), []

    def post(self, url, json, headers, timeout, allow_redirects):
        self.calls.append((url, json, headers))
        status = self.statuses.pop(0)

        class Response:
            status_code = status

            def json(_):
                rows = [{"index": i, "embedding": [float(i + 1), 1.0, 0.5]} for i in reversed(range(len(json["input"])))]
                return {"data": rows}
        return Response()


def test_openai_backend_batches_orders_and_normalises():
    session = FakeSession([200, 200])
    embedder = OpenAIEmbedder("text-embedding-3-small", "sk-test", dimensions=3, session=session)
    vectors = embedder.embed_documents([f"doc {i}" for i in range(70)])
    assert vectors.shape == (70, 3) and np.allclose(np.linalg.norm(vectors, axis=1), 1)
    assert len(session.calls) == 2 and len(session.calls[0][1]["input"]) == 64      # batches of 64
    assert vectors[0][0] < vectors[1][0] < vectors[2][0]                              # restored to input order
    assert session.calls[0][2]["Authorization"] == "Bearer sk-test" and session.calls[0][1]["dimensions"] == 3


def test_openai_backend_retries_rate_limits_and_reports_bad_keys(monkeypatch):
    monkeypatch.setattr("research_atlas.embedder.time.sleep", lambda _: None)
    ok = OpenAIEmbedder("m", "k", dimensions=3, session=FakeSession([429, 200]))
    assert ok.embed_documents(["a"]).shape == (1, 3)
    with pytest.raises(DenseUnavailable, match="401"):
        OpenAIEmbedder("m", "k", dimensions=3, session=FakeSession([401])).embed_documents(["a"])
    with pytest.raises(DenseUnavailable, match="OPENAI_API_KEY"):
        OpenAIEmbedder("m", None, dimensions=3, session=FakeSession([])).embed_documents(["a"])


def test_keys_only_go_to_allowed_https_hosts():
    for url in ("http://api.openai.com/v1", "https://evil.example/v1"):
        with pytest.raises(DenseUnavailable):
            OpenAIEmbedder("m", "k", base_url=url)
    assert OpenAIEmbedder("m", "k", base_url="https://openrouter.ai/api/v1").index_file.startswith("index_openrouter.ai-m-")


def test_provider_is_read_from_env_and_never_silently_replaced(monkeypatch):
    monkeypatch.setenv("EMBEDDING_PROVIDER", "openai")
    monkeypatch.setenv("EMBEDDING_MODEL", "text-embedding-3-large")
    monkeypatch.setenv("OPENAI_API_KEY", "")
    only = available_embedders()
    assert len(only) == 1 and only[0].name == "text-embedding-3-large" and only[0].dimensions == 3072
    with pytest.raises(DenseUnavailable, match="OPENAI_API_KEY"):
        only[0].digest()                                      # missing key is reported, not hidden
    monkeypatch.setenv("EMBEDDING_PROVIDER", "nonsense")
    with pytest.raises(DenseUnavailable):
        configured_embedder("nonsense")


def test_auto_prefers_the_api_when_a_key_exists(monkeypatch):
    monkeypatch.setenv("EMBEDDING_PROVIDER", "auto")
    monkeypatch.setenv("OPENAI_API_KEY", "sk-x")
    assert available_embedders()[0].name == "text-embedding-3-small"


@pytest.fixture(scope="module")
def corpus_chat():
    return FocusChat(dense_search=False)


def test_index_builds_resumes_and_is_used_for_ranking(tmp_path, corpus_chat):
    path, embedder = tmp_path / "index_fake.npz", WordEmbedder()
    seen = []
    report = dense.build_index(embedder, path=path, batch_size=64, progress=lambda done, total: seen.append(done))
    assert not report["cached"] and seen[-1] == 3155
    assert dense.build_index(embedder, path=path)["cached"]                          # second run reuses it
    index = dense.DenseIndex(corpus_chat.data.papers, path=path, embedder=embedder)
    top = index.rank("graph neural networks anomaly detection", set(index.ids), limit=5)
    assert len(top) == 5 and index.calls["query"] == 1
    assert "anomaly" in corpus_chat.data.papers[top[0]]["title"].casefold() + (corpus_chat.data.papers[top[0]]["abstract"] or "").casefold()
    index.rank("graph neural networks anomaly detection", set(index.ids))
    assert index.calls["query"] == 1                                                  # query vector cached


def test_index_from_another_model_is_refused(tmp_path, corpus_chat):
    path = tmp_path / "index_fake.npz"
    dense.build_index(WordEmbedder(), path=path, batch_size=64)

    class Other(WordEmbedder):
        name = "another-model"
    with pytest.raises(DenseUnavailable):
        dense.DenseIndex(corpus_chat.data.papers, path=path, embedder=Other())


def test_free_text_fuses_bm25_with_the_vector_store(tmp_path, corpus_chat):
    question = "Tìm bài báo về graph neural networks anomaly detection"
    path, embedder = tmp_path / "index_fake.npz", WordEmbedder()
    dense.build_index(embedder, path=path, batch_size=64)
    chat = FocusChat(corpus_chat.data, dense_search=False)
    chat.dense = dense.DenseIndex(chat.data.papers, path=path, embedder=embedder)
    result = chat.answer(question)
    assert result["retrieval"] == "hybrid" and result["status"] == "answered" and result["sources"]
    assert chat.dense.calls["query"] >= 1 and "retrieval_notice" not in result
    assert any("BM25" in line and "vector" in line for line in result["trace"])


def test_missing_vector_store_is_stated_not_hidden(corpus_chat):
    result = FocusChat(corpus_chat.data, dense_search=False).answer("Tìm bài báo về graph neural networks anomaly detection")
    assert result["retrieval"] == "bm25_only" and result["status"] == "answered"
    assert "chỉ dựa trên BM25" in result["answer"] and "chỉ dựa trên BM25" in result["answer_summary"]
