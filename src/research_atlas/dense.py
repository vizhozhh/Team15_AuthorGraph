"""Local multilingual search over the immutable 3,155-paper application view."""
from collections import defaultdict
from functools import lru_cache
import json
from zipfile import BadZipFile

import numpy as np
import requests

from .common import ROOT, read_jsonl, sha256
from .corpus import VIEW, load_artifacts

MODEL = "qwen3-embedding:0.6b"
OLLAMA = "http://127.0.0.1:11434"
INDEX = ROOT / "data/focus3155_embeddings/index.npz"
DIMENSIONS = 1024
INSTRUCTION = "Given a research question in Vietnamese or English, retrieve scientific papers that address its specific topic, method or contribution."
PROTOCOL = {
    "document": "title + full abstract, capped at 2200 characters for indexing",
    "query_instruction": INSTRUCTION,
    "dimensions": DIMENSIONS,
    "rank_fusion": {"constant": 60, "max_each": 32, "lexical": .30, "dense": .70},
}


class DenseUnavailable(RuntimeError):
    """The optional local ranker cannot return compatible vectors."""


def installed_digest():
    try:
        response = requests.get(OLLAMA + "/api/tags", timeout=2, allow_redirects=False)
        response.raise_for_status()
        for row in response.json()["models"]:
            if row.get("name") == MODEL and isinstance(row.get("digest"), str):
                return row["digest"]
    except (requests.RequestException, ValueError, KeyError, TypeError) as exc:
        raise DenseUnavailable("Không đọc được danh sách model Ollama cục bộ.") from exc
    raise DenseUnavailable(f"Ollama chưa có {MODEL}.")


def normalized_vectors(values, expected):
    try:
        matrix = np.asarray(values, dtype=np.float32)
    except (TypeError, ValueError) as exc:
        raise DenseUnavailable("Embedding không phải ma trận số.") from exc
    if matrix.shape != (expected, DIMENSIONS) or not np.isfinite(matrix).all():
        raise DenseUnavailable("Embedding sai kích thước hoặc chứa giá trị không hợp lệ.")
    norm = np.linalg.norm(matrix, axis=1)
    if not np.all(np.isfinite(norm) & (norm > 0)):
        raise DenseUnavailable("Embedding có véc-tơ rỗng hoặc chuẩn không hữu hạn.")
    return matrix / norm[:, None]


def embed(input_texts, *, timeout):
    try:
        response = requests.post(
            OLLAMA + "/api/embed",
            json={"model": MODEL, "input": input_texts, "truncate": False, "options": {"num_ctx": 2048}},
            timeout=timeout,
            allow_redirects=False,
        )
        response.raise_for_status()
        payload = response.json()
        if payload["model"] != MODEL:
            raise DenseUnavailable("Ollama trả embedding từ model khác.")
        return normalized_vectors(payload["embeddings"], len(input_texts))
    except (requests.RequestException, ValueError, KeyError, TypeError) as exc:
        raise DenseUnavailable("Ollama không trả được embedding hợp lệ.") from exc


def _read_index(path):
    try:
        with np.load(path, allow_pickle=False) as data:
            return json.loads(str(data["metadata"].item())), data["ids"].tolist(), data["vectors"]
    except (OSError, KeyError, ValueError, BadZipFile) as exc:
        raise DenseUnavailable("Chỉ mục ngữ nghĩa còn thiếu hoặc không đọc được.") from exc


def _save_index(path, metadata, ids, vectors):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".tmp")
    with temp.open("wb") as stream:
        np.savez(stream, metadata=json.dumps(metadata, sort_keys=True), ids=np.asarray(ids), vectors=vectors)
    temp.replace(path)


def build_index(path=INDEX, batch_size=24):
    """An interrupted build resumes from the last atomic batch."""
    import fcntl

    if not 1 <= batch_size <= 64:
        raise ValueError("batch_size phải nằm trong 1..64")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.with_suffix(".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return _build_locked(path, batch_size)


def _build_locked(path, batch_size):
    load_artifacts()
    records = sorted(read_jsonl(VIEW / "papers.jsonl"), key=lambda p: p["paperId"])
    ids = [p["paperId"] for p in records]
    documents = [f"{p['title']}\n{p['abstract'] or ''}"[:2200] for p in records]
    metadata = {"view_sha256": sha256(VIEW / "manifest.json"), "model": MODEL,
                "model_digest": installed_digest(), "protocol": PROTOCOL, "paper_count": len(ids)}
    checkpoint = path.with_name("partial.npz")
    if path.exists():
        old, found_ids, matrix = _read_index(path)
        if old == metadata and found_ids == ids and matrix.shape == (len(ids), DIMENSIONS):
            return {**metadata, "cached": True, "index_sha256": sha256(path)}
    done = 0
    vectors = np.empty((len(ids), DIMENSIONS), dtype=np.float32)
    if checkpoint.exists():
        old, partial_ids, partial_vectors = _read_index(checkpoint)
        n = len(partial_ids)
        if old == metadata and partial_ids == ids[:n] and partial_vectors.shape == (n, DIMENSIONS):
            vectors[:n] = partial_vectors
            done = n
    for start in range(done, len(ids), batch_size):
        end = min(start + batch_size, len(ids))
        vectors[start:end] = embed(documents[start:end], timeout=180)
        if installed_digest() != metadata["model_digest"]:
            raise DenseUnavailable("Tag model thay đổi giữa hai lô.")
        _save_index(checkpoint, metadata, ids[:end], vectors[:end])
        print(f"Embedding {end}/{len(ids)}", flush=True)
    _save_index(path, metadata, ids, vectors)
    checkpoint.unlink(missing_ok=True)
    return {**metadata, "cached": False, "index_sha256": sha256(path)}


class DenseIndex:
    def __init__(self, paper_ids, path=INDEX):
        self.metadata, self.ids, matrix = _read_index(path)
        if (self.metadata.get("view_sha256") != sha256(VIEW / "manifest.json")
                or self.metadata.get("model") != MODEL or self.metadata.get("protocol") != PROTOCOL
                or self.metadata.get("paper_count") != len(paper_ids) or self.ids != sorted(paper_ids)):
            raise DenseUnavailable("Chỉ mục embedding không khớp snapshot hoặc cấu hình hiện tại.")
        self.matrix = normalized_vectors(matrix, len(self.ids))
        self.matrix.flags.writeable = False

    @lru_cache(maxsize=128)
    def _query_vector(self, question, digest):
        query = f"Instruct: {INSTRUCTION}\nQuery: {question}"
        return embed([query], timeout=8)[0]

    def rank(self, question, eligible, limit=32):
        digest = installed_digest()
        if digest != self.metadata["model_digest"]:
            raise DenseUnavailable("Model hiện tại khác bản đã sinh chỉ mục.")
        vector = self._query_vector(question, digest)
        scores = self.matrix @ vector
        # Stable ID order breaks ties reproducibly. Filter before selecting neighbors.
        return [self.ids[i] for i in np.argsort(-scores, kind="stable") if self.ids[i] in eligible][:limit]

    @lru_cache(maxsize=64)
    def _passage_scores(self, question, passages, digest):
        vectors = embed(list(passages), timeout=12)
        return tuple(float(s) for s in vectors @ self._query_vector(question, digest))

    def score_passages(self, question, passages):
        digest = installed_digest()
        if digest != self.metadata["model_digest"]:
            raise DenseUnavailable("Model hiện tại khác bản đã sinh chỉ mục.")
        return self._passage_scores(question, tuple(passages), digest)


def fuse(lexical, dense, limit=8):
    """Weighted RRF, no dependence on the numeric scale of either ranker."""
    cfg = PROTOCOL["rank_fusion"]
    scores = defaultdict(float)
    for ranking, weight in ((lexical, cfg["lexical"]), (dense, cfg["dense"])):
        for i, identity in enumerate(ranking[:cfg["max_each"]], 1):
            scores[identity] += weight / (cfg["constant"] + i)
    return sorted(scores, key=lambda p: (-scores[p], p))[:limit]
