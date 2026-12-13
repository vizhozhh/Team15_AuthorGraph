"""Lexical tokenizer and BM25 ranker for Vietnamese/English scientific queries."""
from __future__ import annotations

from collections import Counter, defaultdict
import math

from .common import normalise

STOP = set(
    "the a an of and to for in on with from using via is are do does what which who how about "
    "paper research study method data model co nhung nao ve cua va la trong cho voi cac nghien "
    "cuu bai bao dang duoc quan tam nhom noi tieng xu huong".split()
)

VI_ALIASES = {
    "mo hinh ngon ngu lon": "large language models",
    "do thi tri thuc": "knowledge graphs",
    "mang no ron do thi": "graph neural networks",
    "hoc lien ket": "federated learning",
    "he goi y": "recommender systems",
    "phat hien bat thuong": "anomaly detection",
    "chuoi thoi gian": "time series",
    "hoc tang cuong": "reinforcement learning",
    "khai pha du lieu": "data mining",
    "du lieu lon": "big data",
}


def tokens(text: str) -> list[str]:
    return [word for word in normalise(text).split() if len(word) > 1 and word not in STOP]


class BM25:
    def __init__(self, documents: dict[str, str]):
        self.documents = documents
        self.index: dict[str, dict[str, int]] = defaultdict(dict)
        self.lengths: dict[str, int] = {}
        for identity, text in documents.items():
            counts = Counter(tokens(text))
            self.lengths[identity] = sum(counts.values())
            for token, count in counts.items():
                self.index[token][identity] = count
        self.average = sum(self.lengths.values()) / max(1, len(documents)) or 1

    def search(self, question: str) -> dict[str, float]:
        scores: dict[str, float] = defaultdict(float)
        total = len(self.documents)
        for token in set(tokens(question)):
            postings = self.index.get(token, {})
            idf = math.log(1 + (total - len(postings) + 0.5) / (len(postings) + 0.5))
            for identity, frequency in postings.items():
                denom = frequency + 1.5 * (1 - 0.75 + 0.75 * self.lengths[identity] / self.average)
                scores[identity] += idf * frequency * 2.5 / denom
        return dict(scores)
