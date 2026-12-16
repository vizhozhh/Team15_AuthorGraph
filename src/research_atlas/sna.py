"""Social-network metrics per author, computed once and stored as node properties (Neo4j) and as a JSON artifact.

Graph: the simple undirected co-authorship projection (COAUTHOR_WITH, weight = shared papers) of the focus3155 view.
  pagerank     weighted PageRank, alpha 0.85
  betweenness  approximate (k sampled sources, fixed seed): "bridge" authors between groups
  community_id Louvain community (weighted, seed 42), numbered 1.. from the largest community
  k_core       core number (k-core decomposition)
"""
from __future__ import annotations

import json

import networkx as nx

from .common import ROOT, sha256
from .corpus import VIEW

OUT = ROOT / "data/focus3155_sna/author_metrics.json"
SAMPLE = 400          # betweenness sources; exact betweenness on 10.8k nodes is minutes of pure Python
SEED = 42


def compute(corpus):
    graph = corpus.graph
    pagerank = nx.pagerank(graph, alpha=.85, weight="weight")
    betweenness = nx.betweenness_centrality(graph, k=min(SAMPLE, len(graph)), seed=SEED, normalized=True)
    core = nx.core_number(graph)
    parts = sorted(nx.community.louvain_communities(graph, weight="weight", seed=SEED), key=lambda c: (-len(c), min(c)))
    community = {author: i for i, part in enumerate(parts, 1) for author in part}
    sizes = {i: len(part) for i, part in enumerate(parts, 1)}
    modularity = nx.community.modularity(graph, parts, weight="weight")
    metrics = {a: {"pagerank": pagerank[a], "betweenness": betweenness[a], "community_id": community[a],
                   "k_core": core[a], "community_size": sizes[community[a]]} for a in graph}
    return {"graph": {"nodes": graph.number_of_nodes(), "edges": graph.number_of_edges(), "communities": len(parts),
                      "modularity": modularity, "max_core": max(core.values()), "betweenness_sample": SAMPLE, "seed": SEED},
            "view_sha256": sha256(VIEW / "manifest.json"), "authors": metrics}


def load(corpus, path=OUT, *, rebuild=False):
    """The stored metrics when they match this graph, otherwise computed (and saved) now."""
    if path.exists() and not rebuild:
        data = json.loads(path.read_text(encoding="utf-8"))
        if (data["view_sha256"] == sha256(VIEW / "manifest.json") and data["graph"]["nodes"] == corpus.graph.number_of_nodes()
                and data["graph"]["edges"] == corpus.graph.number_of_edges()):
            return data
    data = compute(corpus)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, sort_keys=True) + "\n", encoding="utf-8", newline="\n")
    return data
