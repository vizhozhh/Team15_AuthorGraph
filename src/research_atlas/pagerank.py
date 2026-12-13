"""PageRank analysis (Coauthor & Citation projections) on the 3,155-paper focus graph."""
from __future__ import annotations

from collections import Counter, defaultdict
import networkx as nx

from .search_data import FocusCorpus

DEFAULT_ALPHA = 0.85
DEFAULT_TOL = 1e-10


def build_citation_author_graph(corpus: FocusCorpus) -> nx.DiGraph:
    """Build directed author-to-author citation graph (citing -> cited, excluding self-citations)."""
    weights: Counter[tuple[str, str]] = Counter()
    for (citing_pid, cited_pid) in corpus.citation_events:
        citing_authors = corpus.byline.get(citing_pid, set())
        cited_authors = corpus.byline.get(cited_pid, set())
        for src in citing_authors:
            for dst in cited_authors:
                if src != dst:
                    weights[(src, dst)] += 1
    graph = nx.DiGraph()
    for (src, dst), w in weights.items():
        graph.add_edge(src, dst, weight=int(w))
    return graph


def compute_focus_pagerank(
    corpus: FocusCorpus,
    *,
    alpha: float = DEFAULT_ALPHA,
    tol: float = DEFAULT_TOL,
    top_k: int = 20,
) -> dict:
    """Compute weighted Coauthor PageRank and directed Citation PageRank on focus3155."""
    coauthor_g = corpus.graph
    coauthor_pr = nx.pagerank(coauthor_g, alpha=alpha, weight="weight", tol=tol, max_iter=500)

    citation_g = build_citation_author_graph(corpus)
    citation_pr = (
        nx.pagerank(citation_g, alpha=alpha, weight="weight", tol=tol, max_iter=500)
        if citation_g.number_of_nodes() > 0
        else {}
    )

    author_papers: dict[str, set[str]] = defaultdict(set)
    for pid, authors in corpus.byline.items():
        for aid in authors:
            author_papers[aid].add(pid)

    all_authors = sorted(set(coauthor_g.nodes()) | set(citation_g.nodes()))
    rows = []
    for aid in all_authors:
        rows.append({
            "author_id": aid,
            "name": corpus.names.get(aid, aid),
            "papers_in_focus3155": len(author_papers.get(aid, set())),
            "coauthor_degree": int(coauthor_g.degree(aid)) if aid in coauthor_g else 0,
            "coauthor_weighted_degree": int(coauthor_g.degree(aid, weight="weight")) if aid in coauthor_g else 0,
            "coauthor_pagerank": round(float(coauthor_pr.get(aid, 0.0)), 8),
            "citation_in_degree": int(citation_g.in_degree(aid)) if aid in citation_g else 0,
            "citation_in_weight": int(citation_g.in_degree(aid, weight="weight")) if aid in citation_g else 0,
            "citation_pagerank": round(float(citation_pr.get(aid, 0.0)), 8),
        })

    top_coauthor = sorted(
        rows,
        key=lambda r: (-r["coauthor_pagerank"], -r["coauthor_degree"], r["author_id"]),
    )[:top_k]
    top_citation = sorted(
        rows,
        key=lambda r: (-r["citation_pagerank"], -r["citation_in_weight"], r["author_id"]),
    )[:top_k]

    return {
        "scope": "focus3155",
        "alpha": alpha,
        "tol": tol,
        "coauthor_graph": {
            "nodes": coauthor_g.number_of_nodes(),
            "edges": coauthor_g.number_of_edges(),
            "pagerank_sum": round(sum(coauthor_pr.values()), 10),
        },
        "citation_author_graph": {
            "nodes": citation_g.number_of_nodes(),
            "edges": citation_g.number_of_edges(),
            "internal_paper_citations": len(corpus.citation_events),
            "pagerank_sum": round(sum(citation_pr.values()), 10),
        },
        "top_coauthor_pagerank": top_coauthor,
        "top_citation_pagerank": top_citation,
        "all_rows": rows,
    }
