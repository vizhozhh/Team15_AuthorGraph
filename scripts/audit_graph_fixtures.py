"""Read locked GraphRAG fixtures and rebuild the test projection from the byline ledger."""
from collections import defaultdict
from itertools import combinations
from pathlib import Path
import sys

import networkx as nx

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src")]

from research_atlas.corpus import VIEW
from research_atlas.common import read_jsonl

CONTENT = ROOT / "evaluation/focus3155_vietnamese_content.json"
GRAPH_CASES = ROOT / "evaluation/focus3155_new_graph_questions.json"


def raw_ledger():
    """Replay the citation table and byline table, separate from the serving dictionaries."""
    byline = defaultdict(list)
    for row in read_jsonl(VIEW / "authorships.jsonl"):
        byline[row["paper_id"]].append(row["author_id"])
    events = {}
    for row in read_jsonl(VIEW / "citation_events.jsonl"):
        assert row["target_resolved"] and row["proofs"]
        pair = (row["citing_paper"], row["cited_paper"])
        assert pair not in events
        events[pair] = row
    return byline, events


def independent_projection(index, byline):
    graph = nx.Graph()
    qualified = set(index.data.graph)
    for names in byline.values():
        if 2 <= len(names) <= 50:
            graph.add_edges_from(combinations(sorted(set(names) & qualified), 2))
    assert {frozenset(e) for e in graph.edges()} == {frozenset(e) for e in index.data.graph.edges()}
    return graph
