"""Unit and acceptance tests for Asia Research Graph v5 arXiv category integration."""
from __future__ import annotations

import json
from pathlib import Path

import networkx as nx
import pytest

from research_graph.arxiv_categories import (
    CROSSLIST_REL,
    PRIMARY_REL,
    audit_arxiv_categories,
    category_community_view,
    compute_category_trends,
    enrich_graph_with_categories,
    resolve_category_query,
)
from research_graph.knowledge import add_relation
from research_graph.rag import GraphRAG
from research_graph.visual import topic_map_dot


def _mini_graph():
    g = nx.MultiDiGraph(geographic_scope={"name": "Asia", "complete_through_year": 2025})
    g.add_node("paper:2401.00001", type="Paper", paper_id="2401.00001", name="IR Paper", title="IR Paper", year=2024, url="https://arxiv.org/abs/2401.00001", fields={"title": "IR Paper", "abstract": ""})
    g.add_node("paper:2201.00001", type="Paper", paper_id="2201.00001", name="Old AI Paper", title="Old AI Paper", year=2022, url="https://arxiv.org/abs/2201.00001", fields={"title": "Old AI Paper", "abstract": ""})
    g.add_node("author:a1", type="Author", name="Author One", coauthor_pagerank=0.5)
    g.add_node("author:a2", type="Author", name="Author Two", coauthor_pagerank=0.4)
    g.add_node("community:1", type="Community", name="Community 1", community_id=1)
    add_relation(g, "author:a1", "paper:2401.00001", "AUTHORED", paper_ids=["2401.00001"])
    add_relation(g, "author:a2", "paper:2401.00001", "AUTHORED", paper_ids=["2401.00001"])
    add_relation(g, "author:a1", "community:1", "MEMBER_OF", paper_ids=[], method="louvain")
    add_relation(g, "author:a2", "community:1", "MEMBER_OF", paper_ids=[], method="louvain")
    add_relation(g, "author:a1", "paper:2201.00001", "AUTHORED", paper_ids=["2201.00001"])

    meta = {
        "csv_sha256": "deadbeef",
        "papers": {
            "2401.00001": {"paper_id": "2401.00001", "title": "IR Paper", "year": 2024, "primary_category": "cs.IR", "categories": ["cs.IR", "cs.AI"], "tier": "A_venue"},
            "2201.00001": {"paper_id": "2201.00001", "title": "Old AI Paper", "year": 2022, "primary_category": "cs.AI", "categories": ["cs.AI"], "tier": "B_venue"},
        },
    }
    taxonomy = {
        "source_url": "https://arxiv.org/category_taxonomy",
        "retrieved_at": "2026-12-01T00:00:00+00:00",
        "html_sha256": "cafebabe",
        "categories": {"cs.IR": "Information Retrieval", "cs.AI": "Artificial Intelligence"},
    }
    return enrich_graph_with_categories(g, meta, taxonomy), meta


def test_enrichment_audit_and_multi_author_dedup():
    g, meta = _mini_graph()
    audit = audit_arxiv_categories(g, meta)
    assert audit["passed"] is True
    assert audit["primary_edges"] == 2
    assert audit["crosslist_edges"] == 1

    view = category_community_view(g, "cs.IR", 2024, 2025, role="primary")
    assert view["unique_papers"] == 1
    assert view["groups"][0]["relevant_papers"] == 1
    assert view["groups"][0]["paper_ids"] == ["2401.00001"]
    dot = topic_map_dot(g, view)
    assert "Danh mục arXiv" in dot
    assert "chính" in dot


def test_category_trends_roles_and_rag():
    g, _ = _mini_graph()
    trends_p = compute_category_trends(g, role="primary")
    ir_p = next(r for r in trends_p["categories"] if r["category_code"] == "cs.IR")
    assert (ir_p["baseline_papers"], ir_p["recent_papers"]) == (0, 1)
    assert ir_p["status"] == "emerging"

    trends_any = compute_category_trends(g, role="any_role")
    ai_any = next(r for r in trends_any["categories"] if r["category_code"] == "cs.AI")
    assert (ai_any["baseline_papers"], ai_any["recent_papers"]) == (1, 1)

    assert resolve_category_query(g, "Xu hướng truy hồi thông tin?")["category_code"] == "cs.IR"
    assert resolve_category_query(g, "Xu hướng cs.zz?")["missing_code"] == "cs.zz"

    engine = GraphRAG(g)
    missing = engine.answer("Xu hướng cs.zz năm 2024–2025?", max_hops=3)
    assert missing["mode"] == "insufficient_evidence"
    ans_h2 = engine.answer("Tỷ trọng truy hồi thông tin 2024–2025?", max_hops=2)
    assert ans_h2["paths"] == []


def test_p0_acceptance_artifact_if_present():
    acc = Path("results/research_asia/v5/collab/acceptance_p0.json")
    if not acc.exists():
        pytest.skip("v5 P0 acceptance artifact not built in this environment")
    data = json.loads(acc.read_text(encoding="utf-8"))
    assert data["all_passed"] is True
    assert len(data["checks"]) == 8
