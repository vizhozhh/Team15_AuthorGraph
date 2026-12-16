"""Chunk-level vector store: every paper's text is cut into overlapping passages, embedded once, stored with its text.

Indexing (once):   title + abstract -> sentence-aware chunks (300-1000 characters, 15% overlap)
                   -> embedding model -> vectors saved together with the chunk text and its character offsets.
Answering (query): embed the question with the same model -> cosine search over all chunks -> best passages
                   (and, grouped by paper, a paper ranking) -> the passages go to the language model as context.
"""
from __future__ import annotations

import json
import re
from collections import defaultdict

import numpy as np

from .answering import SENTENCE_BREAK
from .common import ROOT, read_jsonl, sha256
from .corpus import VIEW, load_artifacts
from .dense import INDEX_DIR, _exclusive, _read_index, _save_index, protocol_for
from .embedder import DenseUnavailable, available_embedders, normalized

MIN_CHARS, TARGET_CHARS, MAX_CHARS = 300, 700, 1000
OVERLAP, OVERLAP_MIN, OVERLAP_MAX = .15, .10, .20
CHUNKING = {"unit": "sentences of the abstract", "min": MIN_CHARS, "target": TARGET_CHARS, "max": MAX_CHARS,
            "overlap": OVERLAP, "embedded_text": "title + chunk"}


def sentence_spans(text):
    """(start, end) of each sentence, offsets into `text`."""
    bounds = [0, *(m.end() for m in SENTENCE_BREAK.finditer(text)), len(text)]
    spans = []
    for left, right in zip(bounds, bounds[1:]):
        piece = text[left:right]
        start, end = left + len(piece) - len(piece.lstrip()), left + len(piece.rstrip())
        if start < end:
            spans.append((start, end))
    return spans


def _split_long(start, end, text):
    """A sentence longer than MAX_CHARS is cut at word boundaries, with the same overlap."""
    pieces, cursor = [], start
    while end - cursor > MAX_CHARS:
        cut = text.rfind(" ", cursor + TARGET_CHARS // 2, cursor + TARGET_CHARS + 1)
        cut = cut if cut > cursor else cursor + TARGET_CHARS
        pieces.append((cursor, cut))
        back = text.rfind(" ", cut - int(OVERLAP * TARGET_CHARS) - 20, cut - int(OVERLAP * TARGET_CHARS) + 1)
        cursor = back + 1 if back > cursor else cut
    pieces.append((cursor, end))
    return pieces


def chunk_text(text):
    """Chunks as (start, end) offsets: end at a sentence boundary (<= ~700 characters), and the next chunk starts
    about 15% before that end (10-20%), at the start of a sentence when one falls in that window."""
    sentences = []
    for start, end in sentence_spans(text):
        sentences.extend(_split_long(start, end, text) if end - start > MAX_CHARS else [(start, end)])
    if not sentences:
        return []
    text_end = sentences[-1][1]
    ends = [e for _, e in sentences]
    chunks, start, previous_end = [], sentences[0][0], -1
    while True:
        fitting = [e for e in ends if e > previous_end and e > start and e - start <= TARGET_CHARS]
        end = max(fitting) if fitting else min(e for e in ends if e > max(previous_end, start))
        if end - start > MAX_CHARS:             # a long sentence after the overlap: move the start forward, never exceed MAX
            start = text.find(" ", end - MAX_CHARS) + 1
        if 0 < text_end - end < MIN_CHARS and text_end - start <= MAX_CHARS:
            end = text_end                      # a short remainder is merged instead of becoming a stub
        chunks.append((start, end))
        if end >= text_end:
            break
        length = end - start
        window = [s for s, _ in sentences if end - OVERLAP_MAX * length <= s <= end - OVERLAP_MIN * length and s > start]
        if window:
            nxt = min(window, key=lambda s: abs(s - (end - OVERLAP * length)))
        else:
            guess = int(end - OVERLAP * length)
            cut = text.rfind(" ", start + 1, guess + 1)
            nxt = cut + 1 if cut > start else guess
        previous_end, start = end, (nxt if nxt > start else end)
    return chunks


def paper_chunks(title, abstract):
    abstract = abstract or ""
    if not abstract.strip():
        return [(0, 0, "")]
    return [(s, e, abstract[s:e]) for s, e in chunk_text(abstract)]


def protocol(embedder):
    return {**protocol_for(embedder), "chunking": CHUNKING, "scope": "chunks"}


def chunk_path(embedder):
    return INDEX_DIR / f"chunks_{embedder.index_file}"


def _records():
    load_artifacts()
    return sorted(read_jsonl(VIEW / "papers.jsonl"), key=lambda p: p["paperId"])


def build_chunk_index(embedder=None, path=None, batch_size=64, progress=None):
    embedder = embedder or available_embedders()[0]
    path = path or chunk_path(embedder)
    rows = []                                   # (paper id, n, start, end, text, embedded text)
    for paper in _records():
        for n, (start, end, text) in enumerate(paper_chunks(paper["title"], paper["abstract"])):
            rows.append((paper["paperId"], n, start, end, text, f"{paper['title']}\n{text}"))
    metadata = {"view_sha256": sha256(VIEW / "manifest.json"), "model": embedder.name, "model_digest": embedder.digest(),
                "protocol": protocol(embedder), "paper_count": len({r[0] for r in rows}), "chunks": len(rows)}
    with _exclusive(path.with_suffix(".lock")):
        if path.exists():
            try:
                old, _keys, matrix = _read_index(path)
                if old == metadata and matrix.shape == (len(rows), embedder.dimensions):
                    return {**metadata, "cached": True}
            except DenseUnavailable:
                pass
        vectors = np.empty((len(rows), embedder.dimensions), dtype=np.float32)
        for start in range(0, len(rows), batch_size):
            end = min(start + batch_size, len(rows))
            vectors[start:end] = embedder.embed_documents([r[5] for r in rows[start:end]], timeout=120)
            if progress:
                progress(end, len(rows))
        keys = [json.dumps(list(r[:5]), ensure_ascii=False) for r in rows]
        _save_index(path, metadata, keys, vectors)
    return {**metadata, "cached": False}


class ChunkIndex:
    """Brute-force cosine search over ~7,000 chunks; each hit carries its text and offsets in the abstract."""

    def __init__(self, paper_ids, path=None, embedder=None):
        problems = []
        for candidate in ([embedder] if embedder else available_embedders()):
            try:
                self._open(candidate, path or chunk_path(candidate), paper_ids)
                return
            except DenseUnavailable as exc:
                problems.append(f"{candidate.name}: {exc}")
        raise DenseUnavailable("Chưa có chỉ mục đoạn văn. " + " | ".join(problems))

    def _open(self, embedder, path, paper_ids):
        metadata, keys, matrix = _read_index(path)
        if (metadata.get("view_sha256") != sha256(VIEW / "manifest.json") or metadata.get("model") != embedder.name
                or metadata.get("protocol") != protocol(embedder) or metadata.get("paper_count") != len(paper_ids)):
            raise DenseUnavailable("Chỉ mục đoạn văn không khớp snapshot hoặc cấu hình hiện tại.")
        if metadata.get("model_digest") != embedder.digest():
            raise DenseUnavailable("Model hiện tại khác bản đã sinh chỉ mục.")
        self.embedder, self.metadata = embedder, metadata
        self.chunks = [json.loads(k) for k in keys]          # [paper id, n, start, end, text]
        if {c[0] for c in self.chunks} != set(paper_ids):
            raise DenseUnavailable("Chỉ mục đoạn văn thiếu hoặc thừa bài.")
        self.matrix = normalized(matrix, len(self.chunks), embedder.dimensions)
        self.matrix.flags.writeable = False
        self.paper_of = np.array([c[0] for c in self.chunks])
        self._queries, self._scores = {}, {}
        self.calls = {"query": 0, "passages": 0}

    @property
    def model(self):
        return self.embedder.name

    def _query_vector(self, question):
        if question not in self._queries:
            self.calls["query"] += 1
            self._queries[question] = self.embedder.embed_queries([question], timeout=30)[0]
        return self._queries[question]

    def _chunk_scores(self, question):
        if question not in self._scores:
            self._scores[question] = self.matrix @ self._query_vector(question)
        return self._scores[question]

    def search(self, question, eligible=None, k=8):
        """The k best passages: [{paper_id, n, start, end, text, score}]."""
        scores = self._chunk_scores(question)
        order = np.argsort(-scores, kind="stable")
        hits = []
        for i in order:
            paper = self.chunks[i][0]
            if eligible is None or paper in eligible:
                p, n, start, end, text = self.chunks[i]
                hits.append({"paper_id": p, "n": n, "start": start, "end": end, "text": text, "score": float(scores[i])})
                if len(hits) == k:
                    break
        return hits

    def rank(self, question, eligible, limit=32):
        """Papers ordered by their best passage, so a paper wins because one passage answers the question."""
        scores = self._chunk_scores(question)
        best = {}
        for i in np.argsort(-scores, kind="stable"):
            paper = self.chunks[i][0]
            if paper in eligible and paper not in best:
                best[paper] = i
                if len(best) == limit:
                    break
        self.best_chunk = {p: {"paper_id": p, "n": self.chunks[i][1], "start": self.chunks[i][2], "end": self.chunks[i][3],
                               "text": self.chunks[i][4], "score": float(scores[i])} for p, i in best.items()}
        return list(best)

    def passage_for(self, question, paper_id):
        """The paper's own best passage for this question (works for any paper, e.g. one only BM25 found)."""
        if not hasattr(self, "_by_paper"):
            self._by_paper = defaultdict(list)
            for i, chunk in enumerate(self.chunks):
                self._by_paper[chunk[0]].append(i)
        scores = self._chunk_scores(question)
        i = max(self._by_paper[paper_id], key=lambda k: (scores[k], -k))
        _, n, start, end, text = self.chunks[i]
        return {"paper_id": paper_id, "n": n, "start": start, "end": end, "text": text, "score": float(scores[i])}

    def score_passages(self, question, passages):
        self.calls["passages"] += 1
        vectors = self.embedder.embed_documents(list(passages), timeout=60)
        return tuple(float(s) for s in vectors @ self._query_vector(question))
