"""T2 & T3 Data Integrity, Small-World structure and PageRank tests on focus3155."""
from __future__ import annotations

from pathlib import Path
import sys

import networkx as nx

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src")]

from research_atlas.corpus import load_artifacts
from research_atlas.pagerank import compute_focus_pagerank
from research_atlas.search_data import FocusCorpus


def test_focus3155_manifest_and_counts():
    manifest = load_artifacts()
    assert manifest["paper_count"] == 3155
    assert manifest["authors_with_edges"] == 10866
    assert manifest["coauthor_edges"] == 41630
    assert manifest["resolved_internal_paper_citations"] == 2106
    assert manifest["lcc_nodes"] == 4233
    assert manifest["lcc_edges"] == 20419

    corpus = FocusCorpus()
    assert len(corpus.papers) == 3155
    assert corpus.graph.number_of_nodes() == 10866
    assert corpus.graph.number_of_edges() == 41630
    assert len(corpus.citation_events) == 2106
    largest = max(nx.connected_components(corpus.graph), key=len)
    assert len(largest) == 4233
    assert corpus.graph.subgraph(largest).number_of_edges() == 20419


def test_focus3155_pagerank_coauthor_and_citation():
    corpus = FocusCorpus()
    result = compute_focus_pagerank(corpus, top_k=10)

    assert result["coauthor_graph"]["nodes"] == 10866
    assert result["coauthor_graph"]["edges"] == 41630
    assert abs(result["coauthor_graph"]["pagerank_sum"] - 1.0) < 1e-6

    assert result["citation_author_graph"]["internal_paper_citations"] == 2106
    assert abs(result["citation_author_graph"]["pagerank_sum"] - 1.0) < 1e-6

    top_co_names = [row["name"] for row in result["top_coauthor_pagerank"][:5]]
    assert top_co_names[0] == "Philip S. Yu"
    assert "Hui Xiong" in top_co_names

    top_cit_names = [row["name"] for row in result["top_citation_pagerank"][:5]]
    assert "Tianqi Chen" in top_cit_names[:2]
    assert "Carlos Guestrin" in top_cit_names[:2]
    assert "Jure Leskovec" in top_cit_names
