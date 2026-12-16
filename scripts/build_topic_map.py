"""Fixed-seed FastRP on the undirected Focus graph and UMAP only for display."""

from collections import defaultdict
from pathlib import Path
import sys

import numpy as np
from scipy.sparse import coo_matrix, diags
from umap import UMAP

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from research_atlas.common import ROOT, read_jsonl, write_json, sha256

DATA = ROOT / "data/focus3155"
SEED = 3155
DIM = 512


def unit(x):
    return x / np.maximum(1e-12, np.linalg.norm(x, axis=1, keepdims=True))


def build():
    index = {}
    left, right = [], []

    def link(a, b):
        left.append(index.setdefault(a, len(index)))
        right.append(index.setdefault(b, len(index)))

    support = defaultdict(set)
    for row in read_jsonl(DATA / "paper_topics.jsonl"):
        support[row["name"]].add(row["paper_id"])
        link(row["name"], row["paper_id"])
    for row in read_jsonl(DATA / "authorships.jsonl"):
        link(row["paper_id"], row["author_id"])
    for row in read_jsonl(DATA / "citation_events.jsonl"):
        link(row["citing_paper"], row["cited_paper"])
    n = len(index)
    adj = coo_matrix((np.ones(len(left), dtype=np.float32), (left, right)), shape=(n, n)).tocsr()
    adj = adj.maximum(adj.T)
    degree = np.array(adj.sum(axis=1)).flatten()
    walk = diags(1 / degree) @ adj
    # Very sparse random projection with unit expected column variance before scaling.
    rng = np.random.default_rng(SEED)
    s = np.sqrt(n)
    projection = rng.random((n, DIM), dtype=np.float32)
    x = np.where(projection < 0.5 / s, -1, np.where(projection < 1 / s, 1, 0)).astype(np.float32) * np.float32(
        np.sqrt(s / DIM)
    )
    x *= np.power(degree, -0.5)[:, None]
    names = sorted(support)
    ids = [index[t] for t in names]
    embedding = np.zeros((len(ids), DIM))
    for weight in (1.0, 1.0, 0.5):
        x = walk @ x
        embedding += weight * unit(x[ids])
    vector = unit(embedding)
    similarity = vector @ vector.T
    xy = UMAP(
        n_neighbors=5, metric="cosine", min_dist=0.35, n_components=2, n_jobs=1, random_state=SEED
    ).fit_transform(vector)
    if not np.isfinite(xy).all():
        raise ValueError("Non-finite projection")
    points = {}
    for i, t in enumerate(names):
        neighbors = sorted((j for j in range(len(names)) if j != i), key=lambda j: -similarity[i, j])
        points[t] = dict(
            x=float(xy[i, 0]),
            y=float(xy[i, 1]),
            count=len(support[t]),
            neighbors=[
                dict(
                    name=names[j],
                    cosine=round(float(similarity[i, j]), 6),
                    shared=len(support[t] & support[names[j]]),
                )
                for j in neighbors
            ],
        )
    info = dict(
        seed=SEED,
        dimensions=DIM,
        nodes=n,
        edges=adj.nnz // 2,
        focus_sha256=sha256(DATA / "manifest.json"),
        topics=points,
    )
    write_json(ROOT / "data/social/topic_map.json", info)
    print(n, adj.nnz // 2, len(points))


if __name__ == "__main__":
    build()
