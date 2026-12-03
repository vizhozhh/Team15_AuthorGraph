"""Regression and acceptance tests for GraphRAG v9 (P0, P1, P3)."""
from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from pathlib import Path

import pytest

from research_graph.experiment_evidence import extract_experiment_events, parse_html_experiment_blocks
from research_graph.knowledge import load_graph
from research_graph.rag import GraphRAG, edge_path


@pytest.fixture(scope="module")
def rag_v5():
    g = load_graph("results/research_asia/v5/collab/knowledge_graph.json.gz")
    return GraphRAG(g)


@pytest.fixture(scope="module")
def rag_v7():
    g = load_graph("results/research_asia/v7/openalex/cs_ir/knowledge_graph.json.gz")
    return GraphRAG(g)


def test_p0_openalex_tier_and_role_filtering(rag_v7):
    a_tier = rag_v7.answer("Xu hướng T10203 năm 2024?", start_year=2024, end_year=2024, tier="A_venue")
    assert a_tier["openalex_trends"]["recent_papers"] == 38
    assert a_tier["openalex_trends"]["recent_matched"] == 45

    a_cross = rag_v7.answer("Xu hướng T10203 năm 2024?", start_year=2024, end_year=2024, role="crosslist_only")
    assert a_cross["mode"] == "insufficient_evidence"
    assert a_cross["matching_papers"] == 0

    a_cli_lock = rag_v7.answer("Xu hướng T10203 năm 2024?", start_year=2025, end_year=2025, allow_partial_2026=True)
    assert a_cli_lock["mode"] == "insufficient_evidence"
    assert a_cli_lock["matching_papers"] == 0


def test_p0_compare_queries(rag_v5, rag_v7):
    arx_cmp = rag_v5.answer("So sánh arXiv cs.IR và cs.CL trong 2025?")
    by_code = {r["category_code"]: (r["recent_papers"], r["recent_denominator"]) for r in arx_cmp["comparisons"]}
    assert by_code["cs.IR"] == (47, 293)
    assert by_code["cs.CL"] == (38, 293)

    oa_cmp = rag_v7.answer("So sánh OpenAlex T10203 và T10286 năm 2024?")
    by_tid = {r["topic_id"]: (r["recent_papers"], r["recent_matched"]) for r in oa_cmp["comparisons"]}
    assert by_tid["T10203"] == (44, 55)
    assert by_tid["T10286"] == (5, 55)


def test_p0_discrete_years_boolean_and_paper_lookup(rag_v5):
    gnn = rag_v5.answer("Có bao nhiêu bài về GNN năm 2023 và 2025?")
    assert gnn["matching_papers"] == 69
    assert {s["year"] for s in gnn["sources"]} <= {2023, 2025}

    both = rag_v5.answer("Tìm các bài về GNN và LLM năm 2025?")
    either = rag_v5.answer("Các bài về GNN hoặc LLM năm 2025?")
    not_gnn = rag_v5.answer("Các bài về LLM nhưng không dùng GNN năm 2025?")
    assert both["matching_papers"] == 2
    assert either["matching_papers"] == 126
    assert not_gnn["matching_papers"] == 88

    p = rag_v5.answer("Bài 2403.12660 nói gì?")
    assert p["sources"][0]["paper_id"] == "2403.12660"
    assert p["query_plan"]["intent"] == "paper_lookup"


def test_p0_disambiguation_and_unresolved_entity(rag_v5):
    unpinned = rag_v5.answer("Các bài của Xiangyu Zhao năm 2024?")
    assert len(unpinned["disambiguation_candidates"]) == 2

    pinned = rag_v5.answer("Các bài cs.IR của Xiangyu Zhao author:e12c2722ad95a241 năm 2024?")
    assert pinned["matching_papers"] == 4
    assert {s["paper_id"] for s in pinned["sources"]} == {"2403.12660", "2405.16789", "2406.06043", "2407.00082"}

    unk = rag_v5.answer("Có bài nào dùng ZebralithQuasar trên FakeBench không?")
    assert unk["mode"] == "insufficient_evidence"
    assert unk["matching_papers"] == 0


def test_p1_parallel_edge_filter_and_witness_budget(rag_v5):
    res = rag_v5.answer("Tìm đường kết nối đồng tác giả giữa Dagui Chen và Yuanzhuo Lu", top_k=1, max_hops=4)
    assert res["paths"][0]["hops"] == 4
    assert len(res["sources"]) >= 4

    ep = edge_path(rag_v5.graph, [res["paths"][0]["nodes"][0], res["paths"][0]["nodes"][1]], allowed_relations={"COAUTHOR_WITH"})
    assert ep is not None
    assert ep["edges"][0]["relation"] == "COAUTHOR_WITH"
    assert "edge_id" in ep["edges"][0] and "direction" in ep["edges"][0]


def test_p1_openalex_builder_rejects_tampered_pilot_results(tmp_path):
    pilot = json.loads(Path("results/research_asia/v6/openalex/pilot_results.json").read_text(encoding="utf-8"))
    for rec in pilot["records"]:
        if rec.get("paper_id") == "2403.12660":
            rec["primary_topic"]["id"] = "https://openalex.org/T10764"
            break
    tampered_path = tmp_path / "tampered_pilot.json"
    tampered_path.write_text(json.dumps(pilot), encoding="utf-8")
    proc = subprocess.run(
        [sys.executable, "-m", "scripts.build_openalex_v7", "--pilot-results", str(tampered_path), "--output", str(tmp_path / "out")],
        capture_output=True, text=True,
    )
    assert proc.returncode != 0
    assert "Provenance" in proc.stderr or "Provenance" in proc.stdout


def test_p3_html_figcaption_and_metric_token_rejection():
    html = """
    <html><body>
      <h2>4 Experiments</h2>
      <p>We evaluate our model MyRecNet on MovieLens-1M and Amazon.</p>
      <figure class="ltx_table">
        <figcaption class="ltx_caption">Table 17: Results on MovieLens</figcaption>
        <table>
          <thead><tr><th>Metric</th><th>MovieLens</th></tr></thead>
          <tbody>
            <tr><td>Recall@10</td><td>0.412</td></tr>
            <tr><td>NDCG@20</td><td>0.315</td></tr>
            <tr><td>MyRecNet</td><td>0.518</td></tr>
          </tbody>
        </table>
      </figure>
    </body></html>
    """
    blocks = parse_html_experiment_blocks(html, "2207.09051", "https://arxiv.org/html/2207.09051v2", "abc123", "v2")
    tbl = next(b for b in blocks if b["block_type"] == "table")
    assert "Table 17" in tbl["caption"]
    events, reviews = extract_experiment_events(blocks, "2207.09051", "v2", proposed_method="MyRecNet")
    methods = {e["method_id"] for e in events}
    assert "Recall@10" not in methods and "NDCG@20" not in methods
    assert "MyRecNet" in methods
    assert any(r.get("rejection_reason") == "metric_or_numeric_token_not_method" for r in reviews)
