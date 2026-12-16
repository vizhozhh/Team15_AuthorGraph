import sys
from pathlib import Path

import networkx as nx

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from research_atlas.community_map import NODE_LIMITS, representative_map


def _graph():
    graph = nx.Graph()
    # A chain of real collaborations, plus a 6-author one-paper clique that is not connected to it.
    for a, b in [("lead", "a"), ("a", "b"), ("b", "c"), ("c", "d"), ("d", "e"), ("a", "c")]:
        graph.add_edge(a, b, papers=frozenset({f"{a}{b}", f"{a}{b}2"}), weight=2)
    clique = [f"x{i}" for i in range(6)]
    for i, a in enumerate(clique):
        for b in clique[i + 1:]:
            graph.add_edge(a, b, papers=frozenset({"big"}), weight=1)
    return graph


def test_map_draws_one_connected_group_and_reports_the_detached_core():
    graph = _graph()
    for limit in NODE_LIMITS:
        diagram = representative_map(graph, limit)
        assert nx.is_connected(graph.subgraph(diagram.authors))
        assert not any(a.startswith("x") for a in diagram.authors)
        assert diagram.components == 2 and diagram.detached == (5, 6, 1)
        assert any(diagram.cores[a] == diagram.max_core for a in diagram.authors)
