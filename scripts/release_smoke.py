"""Independent release smoke check for arXiv (v5) and OpenAlex (v7) demo flows."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from research_graph.knowledge import load_graph
from research_graph.rag import GraphRAG
from research_graph.storage import write_json


def _case(cid: str, question: str, expected, actual, ok: bool, kg_sha: str) -> dict:
    return {
        "case_id": cid,
        "question": question,
        "expected": expected,
        "actual": actual,
        "status": "Đạt" if ok else "Chưa đạt",
        "kg_sha256": kg_sha,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arxiv-output", type=Path, default=Path("results/research_asia/v5/collab"))
    parser.add_argument("--openalex-output", type=Path, default=Path("results/research_asia/v7/openalex/cs_ir"))
    parser.add_argument("--output", type=Path, default=Path("results/research_asia/v8/demo_qa"))
    args = parser.parse_args()

    args.output.mkdir(parents=True, exist_ok=True)
    g_arx = load_graph(args.arxiv_output / "knowledge_graph.json.gz")
    g_oa = load_graph(args.openalex_output / "knowledge_graph.json.gz")
    sha_arx = g_arx.graph.get("snapshot_sha256", "")
    sha_oa = g_oa.graph.get("snapshot_sha256", "")
    rag_arx = GraphRAG(g_arx)
    rag_oa = GraphRAG(g_oa)

    cases = []

    # 1. T10203 2024, top_k=1 & 8, max_hops=2 -> 44/55, community 1 = 15, 0 paths, all sources 2024 with Work ID
    a1_k1 = rag_oa.answer("Xu hướng T10203 năm 2024?", start_year=2024, end_year=2024, top_k=1, max_hops=2)
    a1_k8 = rag_oa.answer("Xu hướng T10203 năm 2024?", start_year=2024, end_year=2024, top_k=8, max_hops=2)
    g1_1 = next((g for g in a1_k1["groups"] if str(g["community_id"]) == "1"), {})
    c1_ok = (
        a1_k1["openalex_trends"]["recent_papers"] == 44
        and a1_k1["openalex_trends"]["recent_matched"] == 55
        and g1_1.get("relevant_papers") == 15
        and len(a1_k1["paths"]) == 0
        and len(a1_k8["paths"]) == 0
        and len(a1_k8["sources"]) == 8
        and all(s["year"] == 2024 and bool(s.get("work_id")) for s in a1_k8["sources"])
    )
    cases.append(_case(
        "C1_T10203_2024_h2",
        "Xu hướng T10203 năm 2024? (max_hops=2, top_k=1/8)",
        {"papers": "44/55", "community_1": 15, "paths": 0, "sources_2024_with_work_id": True},
        {
            "papers": f"{a1_k8['openalex_trends']['recent_papers']}/{a1_k8['openalex_trends']['recent_matched']}",
            "community_1": g1_1.get("relevant_papers"),
            "paths": len(a1_k8["paths"]),
            "sources_2024_with_work_id": all(s["year"] == 2024 and bool(s.get("work_id")) for s in a1_k8["sources"]),
        },
        c1_ok,
        sha_oa,
    ))
    write_json(args.output / "case_t10203_2024_h2.json", a1_k8)

    # 2. T10203 2024, max_hops=3 -> valid 3-hop paths + 2403.12660 Work W4401863288 in community 1
    a2 = rag_oa.answer("Xu hướng T10203 năm 2024?", start_year=2024, end_year=2024, top_k=8, max_hops=3)
    edge_2403 = next(iter(g_oa.get_edge_data("paper:2403.12660", "openalex-topic:T10203", default={}).values()), {})
    c2_ok = (
        len(a2["paths"]) > 0
        and all(p["hops"] == 3 and g_oa.nodes[p["nodes"][1]]["year"] == 2024 for p in a2["paths"])
        and "W4401863288" in str(edge_2403.get("work_id", ""))
        and "2403.12660" in next((g["paper_ids"] for g in a2["groups"] if str(g["community_id"]) == "1"), [])
    )
    cases.append(_case(
        "C2_T10203_2024_h3",
        "Xu hướng T10203 năm 2024? (max_hops=3)",
        {"valid_3hop": True, "work_2403_12660": "W4401863288"},
        {"paths": len(a2["paths"]), "work_2403_12660": edge_2403.get("work_id")},
        c2_ok,
        sha_oa,
    ))
    write_json(args.output / "case_t10203_2024_h3.json", a2)

    # 3. T10203 year 2027 -> insufficient_evidence, 0 papers, 0 sources
    a3 = rag_oa.answer("Xu hướng T10203 năm 2027?", start_year=2027, end_year=2027)
    c3_ok = a3["mode"] == "insufficient_evidence" and a3["matching_papers"] == 0 and len(a3["sources"]) == 0
    cases.append(_case("C3_T10203_2027", "Xu hướng T10203 năm 2027?", {"mode": "insufficient_evidence", "papers": 0}, {"mode": a3["mode"], "papers": a3["matching_papers"]}, c3_ok, sha_oa))

    # 4. arXiv cs.IR 2026 + --end-year 2025 -> empty intersection
    a4 = rag_arx.answer("Xu hướng cs.IR năm 2026?", end_year=2025)
    c4_ok = a4["mode"] == "insufficient_evidence" and a4["matching_papers"] == 0 and len(a4["sources"]) == 0
    cases.append(_case("C4_csIR_2026_end2025", "Xu hướng cs.IR năm 2026? (--end-year 2025)", {"mode": "insufficient_evidence"}, {"mode": a4["mode"], "papers": a4["matching_papers"]}, c4_ok, sha_arx))

    # 5. arXiv cs.IR 2023 and 2025 -> 78/521, all sources 2023 or 2025
    a5 = rag_arx.answer("Cho các bài cs.IR ở năm 2023 và 2025?")
    c5_ok = (
        a5["category_trends"]["recent_papers"] == 78
        and a5["category_trends"]["recent_denominator"] == 521
        and all(s["year"] in (2023, 2025) for s in a5["sources"])
    )
    cases.append(_case("C5_csIR_2023_2025", "Cho các bài cs.IR ở năm 2023 và 2025?", {"ratio": "78/521"}, {"ratio": f"{a5['category_trends']['recent_papers']}/{a5['category_trends']['recent_denominator']}"}, c5_ok, sha_arx))

    all_ok = all(c["status"] == "Đạt" for c in cases)
    write_json(args.output / "release_smoke.json", {"all_passed": all_ok, "cases": cases})
    for c in cases:
        print(f"{c['case_id']}: {c['status']} | {c['actual']}")
    if not all_ok:
        sys.exit(1)


if __name__ == "__main__":
    main()
