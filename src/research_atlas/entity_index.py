"""Entity linking with the vector store: map phrases in a question to author / organization / topic nodes.

An exact alias match is always kept. On top of it, every 1-4 word window of the question is embedded and compared
with the names of all entities, which finds spelling variants, transliterations and other-language mentions
("Đại học Thanh Hoa" -> Tsinghua University, "phát hiện gian lận" -> Fraud Detection). Person names are noisy in
embedding space, so an author is only accepted from the vector side when the spelling is also close.
"""
from __future__ import annotations

from collections import defaultdict
from difflib import SequenceMatcher
import json
import re
from functools import cached_property

import numpy as np

from .aliases import ORG_ALIASES
from .common import normalise, sha256
from .corpus import VIEW
from .dense import INDEX_DIR, _exclusive, _read_index, _save_index
from .embedder import DenseUnavailable, available_embedders, normalized

KINDS = ("author", "org", "topic", "method", "task", "dataset")
WINDOW = 4                       # longest phrase (in words) tried as a mention
MIN_SCORE = {"author": .60, "org": .62, "topic": .50, "method": .55, "task": .55, "dataset": .55}   # cosine floors per kind (authors also need MIN_SPELLING)
NEAREST_NEXT = .85               # a second misspelt name in the same question must be this close
NEAREST = .80                    # closest-name search: a multi-word window this similar to a name may be a misspelling of it
MIN_SPELLING = .78               # an author also needs this much spelling similarity
PER_KIND = 5


def _rows(chat):
    """(kind, id, text) for every name an entity answers to."""
    d = chat.data
    rows = []
    for author, name in d.names.items():
        for text in dict.fromkeys([name, *d.author_aliases.get(author, [])]):
            rows.append(("author", author, text))
    for org, name in d.organizations.items():
        for text in dict.fromkeys([name, *ORG_ALIASES.get(org, ())]):
            rows.append(("org", org, text))
    for topic in sorted({t for ts in d.paper_topics.values() for t in ts}):
        rows.append(("topic", topic, topic))
    from .aliases import canonical_id, canonical_name
    seen = set()          # method / task / dataset candidates extracted from the abstracts, by canonical id
    for row in chat.semantic_rows:
        for span in row["spans"]:
            identity = canonical_id(span)
            if identity not in seen:
                seen.add(identity)
                rows.append((span["kind"].lower(), identity, canonical_name(span["kind"], span["name"])))
    return rows


def index_path(embedder):
    return INDEX_DIR / f"entities_{embedder.index_file}"


def _metadata(chat, embedder, rows):
    return {"view_sha256": sha256(VIEW / "manifest.json"), "model": embedder.name, "model_digest": embedder.digest(),
            "rows": len(rows), "dimensions": embedder.dimensions, "kinds": list(KINDS)}


def build_entity_index(chat, embedder=None, path=None, batch_size=64, progress=None):
    embedder = embedder or available_embedders()[0]
    path = path or index_path(embedder)
    rows = _rows(chat)
    metadata = _metadata(chat, embedder, rows)
    with _exclusive(path.with_suffix(".lock")):
        if path.exists():
            try:
                old, ids, matrix = _read_index(path)
                if old == metadata and len(ids) == len(rows) and matrix.shape == (len(rows), embedder.dimensions):
                    return {**metadata, "cached": True}
            except DenseUnavailable:
                pass
        vectors = np.empty((len(rows), embedder.dimensions), dtype=np.float32)
        for start in range(0, len(rows), batch_size):
            end = min(start + batch_size, len(rows))
            vectors[start:end] = embedder.embed_documents([text for _, _, text in rows[start:end]], timeout=120)
            if progress:
                progress(end, len(rows))
        keys = [json.dumps([kind, identity, text], ensure_ascii=False) for kind, identity, text in rows]
        _save_index(path, metadata, keys, vectors)
    return {**metadata, "cached": False}


class EntityIndex:
    def __init__(self, chat, embedder=None, path=None):
        problems = []
        for candidate in ([embedder] if embedder else available_embedders()):
            try:
                self._open(chat, candidate, path or index_path(candidate))
                return
            except DenseUnavailable as exc:
                problems.append(f"{candidate.name}: {exc}")
        raise DenseUnavailable("Chưa có chỉ mục thực thể. " + " | ".join(problems))

    def _open(self, chat, embedder, path):
        metadata, keys, matrix = _read_index(path)
        if (metadata.get("view_sha256") != sha256(VIEW / "manifest.json") or metadata.get("model") != embedder.name
                or metadata.get("model_digest") != embedder.digest()):
            raise DenseUnavailable("Chỉ mục thực thể không khớp snapshot hoặc model hiện tại.")
        self.chat, self.embedder, self.metadata = chat, embedder, metadata
        self.rows = [tuple(json.loads(k)) for k in keys]
        self.matrix = normalized(matrix, len(self.rows), embedder.dimensions)
        self.by_kind = {kind: np.array([i for i, r in enumerate(self.rows) if r[0] == kind]) for kind in KINDS}
        self.calls = 0

    # ---- mention windows ---------------------------------------------------------------------------------------
    @staticmethod
    def windows(question):
        words = [w for w in re.split(r"\s+", question.strip()) if w]
        words = [w.strip("?!,.;:()[]\"'«»“”") for w in words]
        words = [w for w in words if w]
        spans = []
        for size in range(1, WINDOW + 1):
            for start in range(len(words) - size + 1):
                spans.append(" ".join(words[start:start + size]))
        return list(dict.fromkeys(spans))

    @cached_property
    def _author_names(self):
        return [(identity, normalise(name)) for identity, name in self.chat.data.names.items() if len(name.split()) >= 2 and len(name) >= 7]

    def _label(self, kind, identity):
        d = self.chat.data
        if kind in ("method", "task", "dataset"):
            return self.chat.graph_tools.graph.label(identity)
        return d.names.get(identity) if kind == "author" else d.organizations.get(identity) if kind == "org" else identity

    def _surface(self, kind, identity, folded_question):
        """The wording in the question that matched this entity: the longest of its names found in the text."""
        if not hasattr(self, "_names"):
            self._names = defaultdict(list)
            for row_kind, row_id, row_text in self.rows:
                self._names[row_kind, row_id].append(row_text)
        found = [t for t in self._names.get((kind, identity), []) if f" {normalise(t)} " in f" {folded_question} "]
        return max(found, key=len) if found else self._label(kind, identity)

    def _papers(self, kind, identity):
        c = self.chat
        if kind in ("method", "task", "dataset"):
            return len(c.graph_tools.graph.adjacency.get(identity, ()))
        return len(c.author_papers[identity]) if kind == "author" else len(c.org_papers[identity]) if kind == "org" else \
            sum(identity in t for t in c.data.paper_topics.values())

    def candidates(self, question, *, per_kind=PER_KIND):
        """Entities the question may mention, best first within each kind."""
        found = {}      # (kind, id) -> candidate

        def keep(kind, identity, span, score, how):
            key = (kind, identity)
            if key not in found or score > found[key]["score"]:
                found[key] = {"kind": kind, "id": identity, "label": self._label(kind, identity), "span": span,
                              "score": round(float(score), 3), "how": how, "papers": self._papers(kind, identity)}

        text = normalise(question)
        chat = self.chat
        for group in chat.authors.matches(text, original=question):
            for identity in group:
                keep("author", identity, self._surface("author", identity, text), 1.0, "exact")
        for group in chat.organizations.matches(text, original=question):
            for identity in group:
                keep("org", identity, self._surface("org", identity, text), 1.0, "exact")
        topic = chat._topic(text)
        if topic:
            keep("topic", topic, topic, 1.0, "exact")

        exact_words = {w for c in found.values() if c["how"] == "exact" for w in normalise(c["span"]).split()}
        near = []                                           # (ratio, identity, span): the closest names to a misspelt window
        for span in self.windows(question):
            folded = normalise(span)
            if 2 <= len(folded.split()) <= 4 and len(folded) >= 6 and span.isascii() and not exact_words & set(folded.split()):   # Vietnamese words are never names
                matcher = SequenceMatcher(None, "", folded)
                for identity, name in self._author_names:
                    if abs(len(name) - len(folded)) <= 4:
                        matcher.set_seq1(name)
                        if matcher.real_quick_ratio() >= NEAREST and matcher.quick_ratio() >= NEAREST and matcher.ratio() >= NEAREST:
                            near.append((matcher.ratio(), identity, span))
        near.sort(key=lambda r: -r[0])
        used, claimed = set(), {}
        for ratio, identity, span in near:                  # the strongest window claims its words; overlapping windows are noise
            words = set(normalise(span).split())
            if span in claimed:
                if ratio >= claimed[span] - .03:            # a near-tie stays a candidate (the user can be asked)
                    keep("author", identity, span, ratio, "spelling")
                continue
            if words & used or ((claimed or exact_words) and ratio < NEAREST_NEXT):      # the first window may be a loose match; later ones must be close
                continue
            claimed[span] = ratio
            used |= words
            keep("author", identity, span, ratio, "spelling")
        explained = {w for c in found.values() if c["how"] in ("exact", "spelling") for w in normalise(c["span"]).split()}
        spans = [sp for sp in self.windows(question) if not explained & set(normalise(sp).split())]
        if spans:
            self.calls += 1
            vectors = self.embedder.embed_documents(spans, timeout=30)     # a window is a plain name, no instruction
            for kind in KINDS:
                positions = self.by_kind[kind]
                scores = vectors @ self.matrix[positions].T
                for s, span in enumerate(spans):
                    row = scores[s]
                    for j in np.argsort(-row)[:3]:
                        score = float(row[j])
                        if score < MIN_SCORE[kind]:
                            break
                        _, identity, text_row = self.rows[positions[j]]
                        if len(normalise(text_row)) <= 3 and normalise(span) != normalise(text_row):
                            continue                                    # an acronym such as "OT" is only matched by itself, never by a similar-looking word
                        if kind == "author" and SequenceMatcher(None, normalise(span), normalise(text_row)).ratio() < MIN_SPELLING:
                            continue
                        keep(kind, identity, span, score, "vector")
        ranked = defaultdict(list)
        for candidate in found.values():
            ranked[candidate["kind"]].append(candidate)
        out = []
        for kind in KINDS:
            rows = sorted(ranked[kind], key=lambda c: (c["how"] != "exact", -c["score"], -c["papers"], c["label"] or ""))
            out.extend(rows[:per_kind])
        return out
