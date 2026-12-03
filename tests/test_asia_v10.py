"""Regression and acceptance tests for GraphRAG v10 (M1, M2, M3)."""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

from research_graph.experiment_evidence import extract_experiment_events, parse_html_experiment_blocks
from research_graph.knowledge import load_graph
from research_graph.rag import GraphRAG, edge_path
from scripts.run_v10_benchmark import run_scorer_mutations


@pytest.fixture(scope="module")
def rag_v5():
    return GraphRAG(load_graph("results/research_asia/v5/collab/knowledge_graph.json.gz"))


@pytest.fixture(scope="module")
def rag_v7():
    return GraphRAG(load_graph("results/research_asia/v7/openalex/cs_ir/knowledge_graph.json.gz"))


def test_m1_coauthor_paths_window_and_filler_filtering(rag_v5):
    # "the nao voi" and "bo du lieu" must not create spurious Method:the or Author:Bo Du
    r_p2 = rag_v5.answer("Dagui Chen có liên hệ đồng tác giả thế nào với Yuanzhuo Lu?", max_hops=4)
    assert r_p2["paths"] and r_p2["paths"][0]["hops"] == 4
    assert all(e["type"] == "Author" for e in r_p2["entities"])

    # SeongKu Kang <-> Sangam Lee: full snapshot has 2-hop 2026 witness; <=2025 has 0
    r_full = rag_v5.answer("Tìm đường kết nối đồng tác giả giữa SeongKu Kang và Sangam Lee")
    assert r_full["paths"] and set(r_full["paths"][0]["paper_ids"]) <= {"2601.02708", "2602.12187"}
    r_2025 = rag_v5.answer("Tìm đường kết nối đồng tác giả giữa SeongKu Kang và Sangam Lee", end_year=2025, max_hops=2)
    assert len(r_2025["paths"]) == 0

    # Fengran Mo <-> Weizhi Ma in 2023 & 2025 with max_hops=1 -> 0 valid paths (2406.13996 is 2024)
    r_fm = rag_v5.answer("Tìm đường kết nối đồng tác giả giữa Fengran Mo và Weizhi Ma năm 2023 và 2025", max_hops=1)
    assert len(r_fm["paths"]) == 0


def test_m1_paper_conflicts_and_openalex_multi_year_and_b_title(rag_v5, rag_v7):
    assert rag_v5.answer("Bài 2403.12660 năm 2025 nói gì?")["query_plan"]["intent"] == "paper_year_conflict"
    assert rag_v5.answer("Bài 2403.12660 có dùng FakeBench không?")["query_plan"]["intent"] == "paper_relation_unverified"

    cmp_oa = rag_v7.answer("So T10203 2024 với T10286 2025")
    by_tid = {c["topic_id"]: (c["recent_years"], c["recent_papers"], c["recent_matched"], c["recent_cohort_total"]) for c in cmp_oa["comparisons"]}
    assert by_tid["T10203"] == ([2024], 44, 55, 55)
    assert by_tid["T10286"] == ([2025], 4, 41, 47)

    inter = rag_v7.answer("Các bài T10203 năm 2024 của author:e12c2722ad95a241")
    assert inter["matching_papers"] == 4

    b_title = rag_v7.answer("Xu hướng T10203 năm 2024?", start_year=2024, end_year=2024, tier="B_title")
    assert b_title["mode"] == "retrieval_only"
    assert b_title["openalex_trends"]["recent_papers"] == 0
    assert b_title["openalex_trends"]["recent_matched"] == 3


def test_m1_openalex_builder_rejects_same_topic_work_swap(tmp_path):
    pilot = json.loads(Path("results/research_asia/v6/openalex/pilot_results.json").read_text(encoding="utf-8"))
    rec_a = next(r for r in pilot["records"] if r.get("paper_id") == "2202.06701")
    rec_b = next(r for r in pilot["records"] if r.get("paper_id") == "2206.12401")
    # Swap work_id between two papers sharing the same topic
    rec_a["work_id"], rec_b["work_id"] = rec_b["work_id"], rec_a["work_id"]
    swapped = tmp_path / "swapped_pilot.json"
    swapped.write_text(json.dumps(pilot), encoding="utf-8")
    proc = subprocess.run(
        [sys.executable, "-m", "scripts.build_openalex_v7", "--pilot-results", str(swapped), "--output", str(tmp_path / "out")],
        capture_output=True, text=True,
    )
    assert proc.returncode != 0
    assert "Provenance" in proc.stderr or "Provenance" in proc.stdout


def test_m2_scorer_mutations_all_caught(rag_v5):
    res = run_scorer_mutations(rag_v5.graph)
    assert res["all_caught"] is True
    assert res["total_mutations"] == 4


def test_m3_2407_10112_s5_t1_and_verified_demo_slice(rag_v5):
    html_s5 = """
    <html><body>
      <h2>5 Experiments</h2>
      <figure id="S5.T1" class="ltx_table">
        <figcaption class="ltx_caption">Table 1. Test performance obtained on MovieLens and Taobao.</figcaption>
        <table id="S5.T1.2">
          <tbody>
            <tr><th rowspan="2">MovieLens</th><td colspan="2">Cold-Start Phase</td></tr>
            <tr><td>AUC(%)</td><td>F1(%)</td></tr>
            <tr><td>EmerG</td><td>75.1</td><td>68.2</td></tr>
            <tr><th rowspan="2">Taobao</th><td colspan="2">Cold-Start Phase</td></tr>
            <tr><td>AUC(%)</td><td>F1(%)</td></tr>
            <tr><td>EmerG</td><td>71.4</td><td>64.0</td></tr>
          </tbody>
        </table>
      </figure>
    </body></html>
    """
    blocks = parse_html_experiment_blocks(html_s5, "2407.10112", "https://arxiv.org/html/2407.10112v1", "sha_demo", "v1")
    events, reviews = extract_experiment_events(blocks, "2407.10112", "v1", proposed_method="EmerG")
    assert not any(e["method_id"] == "MovieLens" for e in events)
    assert {(e["method_id"], e["dataset_id"], e["ledger_status"]) for e in events} == {
        ("EmerG", "MovieLens", "verified"),
        ("EmerG", "Taobao", "verified"),
    }
    assert all(e["evidence"][0]["dom_id"] == "S5.T1" for e in events)
    assert any(r["rejection_reason"] == "dataset_section_header_not_method" for r in reviews)

    # Verified HTML slice is attached to GraphRAG paper lookup when validated bundle is configured
    rag_with_exp = GraphRAG(rag_v5.graph, experiment_manifest="results/research_asia/v12/graphrag/experiment_evidence/experiment_manifest.json")
    p_res = rag_with_exp.answer("Bài 2407.10112 nói gì?")
    assert p_res["sources"][0]["paper_id"] == "2407.10112"
    assert len(p_res["sources"][0].get("verified_experiment_events", [])) >= 1
