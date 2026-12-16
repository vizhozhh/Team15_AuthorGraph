"""Build every vector index with the embedding model set in .env (EMBEDDING_PROVIDER / EMBEDDING_MODEL).

    python scripts/build_dense_index.py

Indexes written to data/focus3155_embeddings/:
  chunks_*   overlapping passages of each paper (the store the chatbot retrieves from), with their text
  index_*    one vector per paper
  entities_* names of authors, organizations and topics (entity linking)
"""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from research_atlas.chunk_index import ChunkIndex, build_chunk_index  # noqa: E402
from research_atlas.dense import DenseIndex, build_index  # noqa: E402
from research_atlas.embedder import available_embedders  # noqa: E402
from research_atlas.entity_index import EntityIndex, build_entity_index  # noqa: E402
from research_atlas.search_data import FocusCorpus  # noqa: E402
from research_atlas.chat import FocusChat  # noqa: E402


def ticker(label):
    started = time.time()
    return lambda done, total: print(f"  {label} {done}/{total} ({time.time() - started:.0f}s)", flush=True) \
        if done % 1600 == 0 or done == total else None


def main():
    embedder = available_embedders()[0]
    print(f"Embedding model: {embedder.name} ({embedder.dimensions} chiều)", flush=True)
    chat = FocusChat(FocusCorpus(), dense_search=False)
    for label, build in (("đoạn văn", lambda: build_chunk_index(embedder, progress=ticker("đoạn văn"))),
                         ("bài báo", lambda: build_index(embedder, progress=ticker("bài báo"))),
                         ("thực thể", lambda: build_entity_index(chat, embedder, progress=ticker("thực thể")))):
        report = build()
        print(f"{label}: {'đã có sẵn' if report['cached'] else 'đã dựng'}", flush=True)
    papers = chat.data.papers
    chunks, entities = ChunkIndex(papers, embedder=embedder), EntityIndex(chat, embedder)
    hits = chunks.search("graph neural network anomaly detection", k=2)
    print("Thử truy xuất đoạn:", [(h["paper_id"], round(h["score"], 3)) for h in hits])
    print("Thử liên kết:", [c["label"] for c in entities.candidates("Philip Yu viết về Anomaly Detection")][:3])
    assert DenseIndex(papers, embedder=embedder)


if __name__ == "__main__":
    main()
