"""Embedding backends for the vector store, chosen by `.env`.

    EMBEDDING_PROVIDER   openai | ollama | hf | auto        (default auto)
    EMBEDDING_MODEL      e.g. text-embedding-3-small         (default depends on the provider)
    EMBEDDING_API_KEY    key for openai-style APIs; OPENAI_API_KEY is also read
    EMBEDDING_BASE_URL   https://api.openai.com/v1 (default) or https://openrouter.ai/api/v1
    EMBEDDING_DIMENSIONS optional, shortens text-embedding-3-* vectors

`auto` picks the API when a key is configured, else Ollama when it already has the model, else the in-process
sentence-transformers model. An explicit provider is never silently replaced by another: each model has its own
index file, and a missing key or model is reported instead.
"""
from __future__ import annotations

import os
import re
import time
from urllib.parse import urlparse

import numpy as np
import requests

from .common import load_env

OLLAMA = "http://127.0.0.1:11434"
OLLAMA_MODEL = "qwen3-embedding:0.6b"
HF_MODEL = "Qwen/Qwen3-Embedding-0.6B"
OPENAI_MODEL = "text-embedding-3-small"
OPENAI_URL = "https://api.openai.com/v1"
API_HOSTS = {"api.openai.com", "openrouter.ai"}    # endpoints that may receive text; keys never go elsewhere
QWEN_DIMENSIONS = 1024
INSTRUCTION = ("Given a research question in Vietnamese or English, retrieve scientific papers "
               "that address its specific topic, method or contribution.")


class DenseUnavailable(RuntimeError):
    """No embedding backend can return compatible vectors."""


def normalized(values, expected=None, dimensions=None):
    try:
        matrix = np.asarray(values, dtype=np.float32)
    except (TypeError, ValueError) as exc:
        raise DenseUnavailable("Embedding không phải ma trận số.") from exc
    if matrix.ndim != 2 or (dimensions and matrix.shape[1] != dimensions) or (expected is not None and len(matrix) != expected):
        raise DenseUnavailable("Embedding sai kích thước.")
    if not np.isfinite(matrix).all():
        raise DenseUnavailable("Embedding chứa giá trị không hợp lệ.")
    norm = np.linalg.norm(matrix, axis=1)
    if not np.all(norm > 0):
        raise DenseUnavailable("Embedding có véc-tơ rỗng.")
    return matrix / norm[:, None]


class Embedder:
    name = ""            # model id stored in the index so a different model never reads a foreign index
    index_file = ""
    dimensions = 0
    instruction = None   # prefix style for queries, None when the model takes the raw question

    def digest(self) -> str:
        raise NotImplementedError

    def embed_documents(self, texts, *, timeout=180) -> np.ndarray:
        raise NotImplementedError

    def embed_queries(self, questions, *, timeout=30) -> np.ndarray:
        if self.instruction:
            questions = [f"Instruct: {self.instruction}\nQuery: {q}" for q in questions]
        return self.embed_documents(list(questions), timeout=timeout)


class OllamaEmbedder(Embedder):
    index_file = "index.npz"
    dimensions = QWEN_DIMENSIONS
    instruction = INSTRUCTION

    def __init__(self, model=OLLAMA_MODEL):
        self.name = model

    def digest(self) -> str:
        try:
            response = requests.get(OLLAMA + "/api/tags", timeout=2, allow_redirects=False)
            response.raise_for_status()
            for row in response.json()["models"]:
                if row.get("name") == self.name and isinstance(row.get("digest"), str):
                    return row["digest"]
        except (requests.RequestException, ValueError, KeyError, TypeError) as exc:
            raise DenseUnavailable("Không đọc được danh sách model Ollama cục bộ.") from exc
        raise DenseUnavailable(f"Ollama chưa có {self.name}. Chạy: ollama pull {self.name}")

    def embed_documents(self, texts, *, timeout=180):
        try:
            response = requests.post(OLLAMA + "/api/embed", allow_redirects=False, timeout=timeout,
                                     json={"model": self.name, "input": list(texts), "truncate": False,
                                           "options": {"num_ctx": 2048}})
            response.raise_for_status()
            payload = response.json()
            if payload["model"] != self.name:
                raise DenseUnavailable("Ollama trả embedding từ model khác.")
            return normalized(payload["embeddings"], len(texts), self.dimensions)
        except (requests.RequestException, ValueError, KeyError, TypeError) as exc:
            raise DenseUnavailable("Ollama không trả được embedding hợp lệ.") from exc


class SentenceTransformerEmbedder(Embedder):
    """Qwen3-Embedding-0.6B loaded in this process (CPU or GPU), no external service."""
    index_file = "index_hf.npz"
    dimensions = QWEN_DIMENSIONS
    instruction = INSTRUCTION
    _models = {}

    def __init__(self, model=HF_MODEL):
        self.name = model

    def _load(self):
        if self.name not in self._models:
            try:
                from sentence_transformers import SentenceTransformer
                import torch
                device = "cuda" if torch.cuda.is_available() else "cpu"
                model = SentenceTransformer(self.name, device=device)
                model.max_seq_length = 640
                self._models[self.name] = model
            except Exception as exc:  # missing package, offline first run, out of memory
                raise DenseUnavailable(f"Không nạp được model embedding {self.name}: {exc}") from exc
        return self._models[self.name]

    def digest(self) -> str:
        return f"hf:{self.name}:{self.dimensions}"

    def embed_documents(self, texts, *, timeout=180):
        model = self._load()
        try:
            return normalized(model.encode(list(texts), batch_size=16, normalize_embeddings=True,
                                           show_progress_bar=False, convert_to_numpy=True), len(texts), self.dimensions)
        except DenseUnavailable:
            raise
        except Exception as exc:
            raise DenseUnavailable(f"Model embedding lỗi: {exc}") from exc


class OpenAIEmbedder(Embedder):
    """OpenAI-compatible /embeddings endpoint (OpenAI itself, or OpenRouter)."""
    BATCH = 64

    def __init__(self, model=OPENAI_MODEL, api_key=None, base_url=OPENAI_URL, dimensions=None, session=None):
        parsed = urlparse(base_url)
        if parsed.scheme != "https" or parsed.hostname not in API_HOSTS:
            raise DenseUnavailable(f"EMBEDDING_BASE_URL phải là https và thuộc {sorted(API_HOSTS)}.")
        self.name, self.base_url, self.api_key = model, base_url.rstrip("/"), api_key
        self.requested_dimensions = dimensions
        self.dimensions = dimensions or (1536 if "3-small" in model else 3072 if "3-large" in model else 1536)
        self.session = session or requests.Session()
        slug = re.sub(r"[^A-Za-z0-9._-]+", "-", f"{parsed.hostname}-{model}-{self.dimensions}")
        self.index_file = f"index_{slug}.npz"

    def digest(self) -> str:
        if not self.api_key:
            raise DenseUnavailable("Thiếu EMBEDDING_API_KEY hoặc OPENAI_API_KEY trong .env.")
        return f"api:{self.base_url}:{self.name}:{self.dimensions}"

    def embed_documents(self, texts, *, timeout=180):
        self.digest()
        texts = [t if t.strip() else " " for t in texts]
        vectors = []
        for start in range(0, len(texts), self.BATCH):
            vectors.extend(self._post(texts[start:start + self.BATCH], timeout))
        return normalized(vectors, len(texts), self.dimensions)

    def _post(self, batch, timeout):
        body = {"model": self.name, "input": batch, "encoding_format": "float"}
        if self.requested_dimensions:
            body["dimensions"] = self.requested_dimensions
        for attempt in range(4):
            try:
                response = self.session.post(f"{self.base_url}/embeddings", json=body, timeout=timeout,
                                             headers={"Authorization": f"Bearer {self.api_key}"}, allow_redirects=False)
            except requests.RequestException as exc:
                raise DenseUnavailable("Không gọi được API embedding.") from exc
            if response.status_code == 429 and attempt < 3:
                time.sleep(2 ** attempt)
                continue
            if response.status_code == 401:
                raise DenseUnavailable("API embedding từ chối khóa (401). Kiểm tra OPENAI_API_KEY trong .env.")
            if response.status_code != 200:
                raise DenseUnavailable(f"API embedding trả HTTP {response.status_code}.")
            try:
                rows = sorted(response.json()["data"], key=lambda row: row["index"])
                return [row["embedding"] for row in rows]
            except (ValueError, KeyError, TypeError) as exc:
                raise DenseUnavailable("API embedding trả dữ liệu không hợp lệ.") from exc
        raise DenseUnavailable("API embedding bị giới hạn tốc độ (429).")


def configured_embedder(provider):
    """The backend `provider` names, read from .env. Raises DenseUnavailable when it is not configured."""
    load_env()
    model = os.environ.get("EMBEDDING_MODEL") or None
    if provider == "openai":
        key = os.environ.get("EMBEDDING_API_KEY") or os.environ.get("OPENAI_API_KEY")
        dims = os.environ.get("EMBEDDING_DIMENSIONS")
        return OpenAIEmbedder(model or OPENAI_MODEL, key or None, os.environ.get("EMBEDDING_BASE_URL") or OPENAI_URL,
                              int(dims) if dims and dims.isdigit() else None)
    if provider == "ollama":
        return OllamaEmbedder(model or OLLAMA_MODEL)
    if provider in {"hf", "st", "sentence-transformers"}:
        return SentenceTransformerEmbedder(model or HF_MODEL)
    raise DenseUnavailable(f"EMBEDDING_PROVIDER không hợp lệ: {provider}")


def available_embedders():
    """Backends to try, best first. An explicit EMBEDDING_PROVIDER yields exactly that backend."""
    load_env()
    provider = (os.environ.get("EMBEDDING_PROVIDER") or "auto").lower()
    if provider != "auto":
        return [configured_embedder(provider)]
    chain = []
    if os.environ.get("EMBEDDING_API_KEY") or os.environ.get("OPENAI_API_KEY"):
        chain.append(configured_embedder("openai"))
    ollama = OllamaEmbedder()
    try:
        ollama.digest()
        chain.append(ollama)
    except DenseUnavailable:
        pass
    chain.append(SentenceTransformerEmbedder())
    return chain
