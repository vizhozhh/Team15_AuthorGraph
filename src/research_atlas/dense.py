"""Vector index over the immutable 3,155-paper application view, built with a local embedding model."""
from collections import defaultdict
from contextlib import contextmanager
import json
import os
from zipfile import BadZipFile

import numpy as np

from .common import ROOT, read_jsonl, sha256
from .corpus import VIEW, load_artifacts
from .embedder import INSTRUCTION, QWEN_DIMENSIONS, DenseUnavailable, available_embedders, normalized

INDEX_DIR = ROOT / "data/focus3155_embeddings"
INDEX = INDEX_DIR / "index.npz"  # the index made with the Ollama backend; other backends use their own file
PROTOCOL = {   # the Ollama/Qwen protocol; protocol_for() derives it for any other backend
    "document": "title + full abstract, capped at 2200 characters for indexing",
    "query_instruction": INSTRUCTION,
    "dimensions": QWEN_DIMENSIONS,
    "rank_fusion": {"constant": 60, "max_each": 32, "lexical": .30, "dense": .70},
}


def protocol_for(embedder):
    return {**PROTOCOL, "query_instruction": embedder.instruction, "dimensions": embedder.dimensions}


__all__ = ["DenseIndex", "DenseUnavailable", "build_index", "fuse", "INDEX", "INDEX_DIR", "PROTOCOL", "protocol_for"]


def _read_index(path):
    try:
        with np.load(path, allow_pickle=False) as data:
            return json.loads(str(data["metadata"].item())), data["ids"].tolist(), data["vectors"]
    except (OSError, KeyError, ValueError, BadZipFile) as exc:
        raise DenseUnavailable("Chỉ mục ngữ nghĩa còn thiếu hoặc không đọc được.") from exc


def _save_index(path, metadata, ids, vectors):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".tmp")
    # float16 + compression halves the file; cosine ranking is unaffected at this precision. Readers convert back to float32.
    with temp.open("wb") as stream:
        np.savez_compressed(stream, metadata=json.dumps(metadata, sort_keys=True), ids=np.asarray(ids),
                            vectors=np.asarray(vectors, dtype=np.float16))
    temp.replace(path)


@contextmanager
def _exclusive(lock_path):
    """Cross-platform, non-blocking file lock (fcntl on POSIX, msvcrt on Windows)."""
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    handle = lock_path.open("a+")
    try:
        try:
            if os.name == "nt":
                import msvcrt
                handle.seek(0)
                msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            raise DenseUnavailable("Một tiến trình khác đang dựng chỉ mục embedding.") from exc
        yield
    finally:
        try:
            if os.name == "nt":
                import msvcrt
                handle.seek(0)
                msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
        except OSError:
            pass
        handle.close()
        try:
            lock_path.unlink()
        except OSError:
            pass


def index_path(embedder, directory=INDEX_DIR):
    return directory / embedder.index_file


def _documents():
    load_artifacts()
    records = sorted(read_jsonl(VIEW / "papers.jsonl"), key=lambda p: p["paperId"])
    ids = [p["paperId"] for p in records]
    return ids, [f"{p['title']}\n{p['abstract'] or ''}"[:2200] for p in records]


def _metadata(embedder, ids):
    return {"view_sha256": sha256(VIEW / "manifest.json"), "model": embedder.name, "model_digest": embedder.digest(),
            "protocol": protocol_for(embedder), "paper_count": len(ids)}


def build_index(embedder=None, path=None, batch_size=16, progress=None):
    """Build (or resume) the paper index for one backend. An interrupted build resumes from the last batch.

    progress(done, total) is called after each batch so a UI can show it.
    """
    if not 1 <= batch_size <= 64:
        raise ValueError("batch_size phải nằm trong 1..64")
    embedder = embedder or available_embedders()[0]
    path = path or index_path(embedder)
    with _exclusive(path.with_suffix(".lock")):
        return _build_locked(embedder, path, batch_size, progress)


def _build_locked(embedder, path, batch_size, progress):
    ids, documents = _documents()
    metadata = _metadata(embedder, ids)
    checkpoint = path.with_name(path.stem + ".partial.npz")
    if path.exists():
        try:
            old, found_ids, matrix = _read_index(path)
            if old == metadata and found_ids == ids and matrix.shape == (len(ids), embedder.dimensions):
                return {**metadata, "cached": True, "index_sha256": sha256(path)}
        except DenseUnavailable:
            pass
    done = 0
    vectors = np.empty((len(ids), embedder.dimensions), dtype=np.float32)
    if checkpoint.exists():
        try:
            old, partial_ids, partial = _read_index(checkpoint)
            n = len(partial_ids)
            if old == metadata and partial_ids == ids[:n] and partial.shape == (n, embedder.dimensions):
                vectors[:n] = partial
                done = n
        except DenseUnavailable:
            pass
    for start in range(done, len(ids), batch_size):
        end = min(start + batch_size, len(ids))
        vectors[start:end] = embedder.embed_documents(documents[start:end], timeout=180)
        _save_index(checkpoint, metadata, ids[:end], vectors[:end])
        if progress:
            progress(end, len(ids))
    _save_index(path, metadata, ids, vectors)
    checkpoint.unlink(missing_ok=True)
    return {**metadata, "cached": False, "index_sha256": sha256(path)}


class DenseIndex:
    """Brute-force cosine search; 3,155 x 1024 floats is small enough that no ANN library is needed."""

    def __init__(self, paper_ids, path=None, embedder=None):
        problems = []
        for candidate in ([embedder] if embedder else available_embedders()):
            location = path or index_path(candidate)
            try:
                self._open(candidate, location, paper_ids)
                return
            except DenseUnavailable as exc:
                problems.append(f"{candidate.name}: {exc}")
        raise DenseUnavailable("Chưa có chỉ mục embedding dùng được. " + " | ".join(problems))

    def _open(self, embedder, path, paper_ids):
        metadata, ids, matrix = _read_index(path)
        if (metadata.get("view_sha256") != sha256(VIEW / "manifest.json")
                or metadata.get("model") != embedder.name or metadata.get("protocol") != protocol_for(embedder)
                or metadata.get("paper_count") != len(paper_ids) or ids != sorted(paper_ids)):
            raise DenseUnavailable("Chỉ mục embedding không khớp snapshot hoặc cấu hình hiện tại.")
        if metadata.get("model_digest") != embedder.digest():
            raise DenseUnavailable("Model hiện tại khác bản đã sinh chỉ mục.")
        self.embedder, self.metadata, self.ids = embedder, metadata, ids
        self.matrix = normalized(matrix, len(ids), embedder.dimensions)
        self.matrix.flags.writeable = False
        self._queries, self._passages = {}, {}
        self.calls = {"query": 0, "passages": 0}   # how often the vector store was really used

    @property
    def model(self):
        return self.embedder.name

    def _query_vector(self, question):
        if question not in self._queries:
            self.calls["query"] += 1
            self._queries[question] = self.embedder.embed_queries([question], timeout=30)[0]
        return self._queries[question]

    def rank(self, question, eligible, limit=32):
        scores = self.matrix @ self._query_vector(question)
        # Stable ID order breaks ties reproducibly. Filter before selecting neighbors.
        return [self.ids[i] for i in np.argsort(-scores, kind="stable") if self.ids[i] in eligible][:limit]

    def score_passages(self, question, passages):
        key = (question, tuple(passages))
        if key not in self._passages:
            self.calls["passages"] += 1
            vectors = self.embedder.embed_documents(list(passages), timeout=60)
            self._passages[key] = tuple(float(s) for s in vectors @ self._query_vector(question))
        return self._passages[key]


def fuse(lexical, dense, limit=8):
    """Weighted RRF, no dependence on the numeric scale of either ranker."""
    cfg = PROTOCOL["rank_fusion"]
    scores = defaultdict(float)
    for ranking, weight in ((lexical, cfg["lexical"]), (dense, cfg["dense"])):
        for i, identity in enumerate(ranking[:cfg["max_each"]], 1):
            scores[identity] += weight / (cfg["constant"] + i)
    return sorted(scores, key=lambda p: (-scores[p], p))[:limit]
