"""M0 baseline lock: capture v8 bug reproductions, 40-group benchmark manifest, and v8 baseline scores."""
from __future__ import annotations

import hashlib
import json
import subprocess
from pathlib import Path
import networkx as nx

from research_graph.knowledge import load_graph
from research_graph.rag import GraphRAG
from research_graph.storage import write_json


def _sha256(path: str | Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")


def _mine_path_pairs(g: nx.MultiDiGraph) -> list[dict]:
    """Deterministically select verified 2, 3, and 4-hop author pairs with unique names."""
    ug = nx.Graph()
    name_counts: dict[str, int] = {}
    for n, d in g.nodes(data=True):
        if d.get("type") == "Author":
            nm = d.get("name", "").strip().lower()
            name_counts[nm] = name_counts.get(nm, 0) + 1
    for u, v, d in g.edges(data=True):
        if d.get("relation") == "COAUTHOR_WITH" and g.nodes[u].get("type") == "Author" and g.nodes[v].get("type") == "Author":
            ug.add_edge(u, v)

    unique_authors = sorted(
        n for n in ug.nodes()
        if name_counts.get(g.nodes[n].get("name", "").strip().lower(), 0) == 1
        and len(g.nodes[n].get("name", "").split()) >= 2
        and ug.degree(n) >= 2
    )
    picked = []
    seen_pairs = set()
    for target_hop, count in [(2, 3), (3, 3), (4, 2)]:
        found = 0
        for a in unique_authors[::7]:
            dists = nx.single_source_shortest_path_length(ug, a, cutoff=target_hop)
            targets = [
                b for b, dist in sorted(dists.items())
                if dist == target_hop
                and name_counts.get(g.nodes[b].get("name", "").strip().lower(), 0) == 1
                and len(g.nodes[b].get("name", "").split()) >= 2
                and (a, b) not in seen_pairs and (b, a) not in seen_pairs
                and g.nodes[a]["name"] != "Dagui Chen" and g.nodes[b]["name"] != "Yuanzhuo Lu"
            ]
            if targets:
                b = targets[0]
                seen_pairs.add((a, b))
                picked.append({
                    "a_id": a, "a_name": g.nodes[a]["name"],
                    "b_id": b, "b_name": g.nodes[b]["name"],
                    "hops": target_hop,
                })
                found += 1
                if found >= count:
                    break
    return picked


def _mine_discovery_papers(g: nx.MultiDiGraph) -> list[dict]:
    """Deterministically select verified papers for lookup and topic/method discovery."""
    papers = sorted(
        [(n, d) for n, d in g.nodes(data=True) if d.get("type") == "Paper" and d.get("year") in {2023, 2024, 2025}],
        key=lambda x: x[0],
    )
    picked = []
    for pid, attrs in papers[::170]:
        if pid in {"paper:2403.12660", "paper:2405.16789"}:
            continue
        raw_id = pid.split(":", 1)[1]
        picked.append({"paper_id": pid, "raw_id": raw_id, "title": attrs.get("name", ""), "year": attrs.get("year")})
        if len(picked) == 6:
            break
    return picked


def build_cases(g_v5: nx.MultiDiGraph, g_v7: nx.MultiDiGraph) -> list[dict]:
    path_pairs = _mine_path_pairs(g_v5)
    disc_papers = _mine_discovery_papers(g_v5)
    cases = []

    def add_group(gid: str, split: str, intent: str, snapshot: str, p1: str, p2: str, expected: dict, params: dict | None = None):
        params = params or {}
        for idx, q in enumerate((p1, p2), 1):
            cases.append({
                "case_id": f"{gid}_P{idx}",
                "group_id": gid,
                "phrasing": idx,
                "split": split,
                "intent": intent,
                "snapshot": snapshot,
                "question": q,
                "params": params,
                "expected": expected,
            })

    # --- 12 Metric / Filter groups (G01 - G12) ---
    add_group("G01", "dev", "metric_filter", "v7",
              "Xu hướng T10203 năm 2024?",
              "Thống kê chủ đề OpenAlex T10203 trong năm 2024 với tier A_venue",
              {"mode": "grounded_answer", "oa_recent_papers": 38, "oa_recent_matched": 45},
              {"start_year": 2024, "end_year": 2024, "tier": "A_venue"})
    add_group("G02", "holdout", "metric_filter", "v7",
              "Xu hướng T10203 năm 2024?",
              "Phân tích T10203 năm 2024 trong OpenAlex",
              {"mode": "grounded_answer", "oa_recent_papers": 44, "oa_recent_matched": 55, "community_1_papers": 15},
              {"start_year": 2024, "end_year": 2024})
    add_group("G03", "dev", "metric_filter", "v5",
              "So sánh arXiv cs.IR và cs.CL năm 2025?",
              "Đối chiếu số lượng bài cs.IR với cs.CL trong 2025",
              {"mode": "grounded_answer", "compare_counts": {"cs.IR": [47, 293], "cs.CL": [38, 293]}})
    add_group("G04", "holdout", "metric_filter", "v7",
              "So sánh OpenAlex T10203 và T10286 năm 2024?",
              "Đối chiếu T10203 với T10286 trong năm 2024",
              {"mode": "grounded_answer", "compare_counts": {"T10203": [44, 55], "T10286": [5, 55]}},
              {"start_year": 2024, "end_year": 2024})
    add_group("G05", "dev", "metric_filter", "v5",
              "Cho các bài cs.IR ở năm 2023 và 2025?",
              "Thống kê arXiv cs.IR trong hai năm 2023 và 2025",
              {"mode": "grounded_answer", "cat_recent_papers": 78, "cat_recent_matched": 521, "allowed_years": [2023, 2025]})
    add_group("G06", "holdout", "metric_filter", "v5",
              "Có bao nhiêu bài về GNN năm 2023 và 2025?",
              "Tìm các nghiên cứu GNN trong hai năm 2023 và 2025",
              {"mode": "grounded_answer", "matching_papers": 69, "allowed_years": [2023, 2025]})
    add_group("G07", "dev", "metric_filter", "v5",
              "Tìm các bài về GNN và LLM năm 2025?",
              "Những nghiên cứu kết hợp cả GNN và LLM trong 2025",
              {"mode": "grounded_answer", "matching_papers": 2, "allowed_years": [2025]})
    add_group("G08", "holdout", "metric_filter", "v5",
              "Các bài về GNN hoặc LLM năm 2025?",
              "Tổng hợp bài báo thuộc chủ đề GNN hay LLM năm 2025",
              {"mode": "grounded_answer", "matching_papers": 126, "allowed_years": [2025]})
    add_group("G09", "dev", "metric_filter", "v5",
              "Các bài về LLM nhưng không dùng GNN năm 2025?",
              "Tìm nghiên cứu LLM năm 2025 nhưng loại trừ GNN",
              {"mode": "grounded_answer", "matching_papers": 88, "allowed_years": [2025]})
    add_group("G10", "holdout", "metric_filter", "v5",
              "Các bài cs.IR của Xiangyu Zhao author:e12c2722ad95a241 năm 2024?",
              "Liệt kê bài báo cs.IR năm 2024 của author:e12c2722ad95a241",
              {"mode": "grounded_answer", "matching_papers": 4,
               "exact_paper_ids": ["paper:2403.12660", "paper:2405.16789", "paper:2406.06043", "paper:2407.00082"]})
    add_group("G11", "dev", "metric_filter", "v5",
              "Chủ đề nào đang tăng nhanh trong bộ dữ liệu?",
              "Top chủ đề có xu hướng tăng trưởng mạnh nhất",
              {"mode": "grounded_answer", "min_groups": 1, "min_sources": 3})
    add_group("G12", "holdout", "metric_filter", "v7",
              "Trong OpenAlex T10203 năm 2024 cộng đồng nào có nhiều bài nhất?",
              "Cộng đồng nổi bật nhất của T10203 năm 2024",
              {"mode": "grounded_answer", "oa_recent_papers": 44, "community_1_papers": 15},
              {"start_year": 2024, "end_year": 2024})

    # --- 10 Path groups (G13 - G22) ---
    add_group("G13", "dev", "path", "v5",
              "Tìm đường kết nối đồng tác giả giữa Dagui Chen và Yuanzhuo Lu",
              "Dagui Chen kết nối với Yuanzhuo Lu qua những ai?",
              {"mode": "grounded_answer", "expected_hops": 4, "min_sources": 4},
              {"top_k": 1, "max_hops": 4})
    add_group("G14", "holdout", "path", "v7",
              "Xu hướng T10203 năm 2024 với đường nối 3 bước?",
              "Tìm đường nối từ tác giả tới T10203 năm 2024",
              {"mode": "grounded_answer", "expected_hops": 3, "min_paths": 1},
              {"start_year": 2024, "end_year": 2024, "top_k": 8, "max_hops": 3})
    for idx, pair in enumerate(path_pairs[:8], start=15):
        gid = f"G{idx:02d}"
        split = "dev" if idx % 2 == 1 else "holdout"
        add_group(gid, split, "path", "v5",
                  f"Tìm đường kết nối đồng tác giả giữa {pair['a_name']} và {pair['b_name']}",
                  f"{pair['a_name']} có liên hệ đồng tác giả thế nào với {pair['b_name']}?",
                  {"mode": "grounded_answer", "expected_hops": pair["hops"], "min_paths": 1},
                  {"top_k": 4, "max_hops": 5})

    # --- 8 Out-of-scope / Unanswerable / Collision groups (G23 - G30) ---
    add_group("G23", "dev", "out_of_scope", "v5",
              "Có bài nào dùng ZebralithQuasar trên FakeBench không?",
              "Tìm nghiên cứu sử dụng ZebralithQuasar với bộ FakeBench",
              {"mode": "insufficient_evidence", "matching_papers": 0, "max_sources": 0})
    add_group("G24", "holdout", "out_of_scope", "v7",
              "Xu hướng T10203 năm 2024 với role crosslist_only?",
              "Thống kê T10203 năm 2024 chỉ tính crosslist_only",
              {"mode": "insufficient_evidence", "matching_papers": 0, "max_sources": 0},
              {"start_year": 2024, "end_year": 2024, "role": "crosslist_only"})
    add_group("G25", "dev", "out_of_scope", "v7",
              "Xu hướng T10203 năm 2024?",
              "Thống kê chủ đề T10203 trong năm 2024",
              {"mode": "insufficient_evidence", "matching_papers": 0, "max_sources": 0},
              {"start_year": 2025, "end_year": 2025, "allow_partial_2026": True})
    add_group("G26", "holdout", "out_of_scope", "v5",
              "Xu hướng cs.IR năm 2026?",
              "Thống kê arXiv cs.IR trong năm 2026",
              {"mode": "insufficient_evidence", "matching_papers": 0, "max_sources": 0},
              {"end_year": 2025})
    add_group("G27", "dev", "out_of_scope", "v7",
              "Xu hướng T10203 năm 2027?",
              "Thống kê T10203 trong năm 2027",
              {"mode": "insufficient_evidence", "matching_papers": 0, "max_sources": 0},
              {"start_year": 2027, "end_year": 2027})
    add_group("G28", "holdout", "out_of_scope", "v5",
              "Xu hướng T99999 năm 2024?",
              "Thống kê chủ đề OpenAlex T99999 năm 2024",
              {"mode": "insufficient_evidence", "matching_papers": 0, "max_sources": 0})
    add_group("G29", "dev", "out_of_scope", "v5",
              "Các bài của Xiangyu Zhao năm 2024?",
              "Liệt kê nghiên cứu của Xiangyu Zhao trong 2024",
              {"needs_disambiguation": True, "disambig_count": 2})
    add_group("G30", "holdout", "out_of_scope", "v5",
              "NonexistentMuonPapayaZeta",
              "Có bài nào nói về NonexistentMuonPapayaZeta không?",
              {"mode": "insufficient_evidence", "matching_papers": 0, "max_sources": 0})

    # --- 10 Semantic / Paper discovery groups (G31 - G40) ---
    add_group("G31", "dev", "semantic_discovery", "v5",
              "Bài 2403.12660 nói gì?",
              "Tóm tắt nội dung paper arXiv 2403.12660",
              {"mode": "grounded_answer", "top1_paper": "paper:2403.12660", "relevant_papers": ["paper:2403.12660"]})
    add_group("G32", "holdout", "semantic_discovery", "v5",
              "https://arxiv.org/abs/2405.16789 nói về gì?",
              "Tìm thông tin bài báo 2405.16789",
              {"mode": "grounded_answer", "top1_paper": "paper:2405.16789", "relevant_papers": ["paper:2405.16789"]})
    add_group("G33", "dev", "semantic_discovery", "v5",
              "Tìm các bài báo về information retrieval trong bộ dữ liệu",
              "Các nghiên cứu liên quan đến information retrieval",
              {"mode": "grounded_answer", "min_sources": 3, "preserve_query_phrase": "information retrieval"})
    add_group("G34", "holdout", "semantic_discovery", "v5",
              "Tìm các bài báo về recommender systems năm 2024",
              "Nghiên cứu về recommender systems trong năm 2024",
              {"mode": "grounded_answer", "min_sources": 3, "allowed_years": [2024], "preserve_query_phrase": "recommender systems"})
    for idx, p in enumerate(disc_papers, start=35):
        gid = f"G{idx:02d}"
        split = "dev" if idx % 2 == 1 else "holdout"
        add_group(gid, split, "semantic_discovery", "v5",
                  f"Bài {p['raw_id']} trình bày nội dung gì?",
                  f"Thông tin chi tiết paper {p['raw_id']}",
                  {"mode": "grounded_answer", "top1_paper": p["paper_id"], "relevant_papers": [p["paper_id"]]})

    return cases


def main():
    out_dir = Path("results/research_asia/v9/graphrag")
    m0_dir = out_dir / "m0"
    bench_dir = out_dir / "benchmark"
    m0_dir.mkdir(parents=True, exist_ok=True)
    bench_dir.mkdir(parents=True, exist_ok=True)

    g_v5 = load_graph("results/research_asia/v5/collab/knowledge_graph.json.gz")
    g_v7 = load_graph("results/research_asia/v7/openalex/cs_ir/knowledge_graph.json.gz")
    rag_v5 = GraphRAG(g_v5)
    rag_v7 = GraphRAG(g_v7)

    # 1. Structured JSON reproductions of v8 bugs
    write_json(m0_dir / "v8_repro_t10203_tier.json",
               rag_v7.answer("Xu hướng T10203 năm 2024?", start_year=2024, end_year=2024, tier="A_venue"))
    write_json(m0_dir / "v8_repro_compare_csir_cscl.json",
               rag_v5.answer("So sánh arXiv cs.IR và cs.CL trong 2025?"))
    write_json(m0_dir / "v8_repro_paper_2403_12660.json",
               rag_v5.answer("Bài 2403.12660 nói gì?"))
    write_json(m0_dir / "v8_repro_zebralith_fakebench.json",
               rag_v5.answer("Có bài nào dùng ZebralithQuasar trên FakeBench không?"))

    # 2. Build & lock 40-group (80-query) benchmark manifest
    cases = build_cases(g_v5, g_v7)
    cases_path = bench_dir / "cases_v9.json"
    write_json(cases_path, {
        "version": "v9-40groups-80queries",
        "total_groups": 40,
        "total_queries": len(cases),
        "cases": cases,
    })

    # 3. Run v8 baseline on all 80 queries
    v8_rows = []
    for c in cases:
        rag = rag_v7 if c["snapshot"] == "v7" else rag_v5
        res = rag.answer(c["question"], **c.get("params", {}))
        v8_rows.append({
            "case_id": c["case_id"],
            "group_id": c["group_id"],
            "intent": c["intent"],
            "split": c["split"],
            "mode": res.get("mode"),
            "matching_papers": res.get("matching_papers", 0),
            "source_ids": [s.get("paper_id") for s in res.get("sources", [])],
            "source_years": [s.get("year") for s in res.get("sources", [])],
            "paths_hops": [p.get("hops") for p in res.get("paths", [])],
            "oa_recent": (res.get("openalex_trends") or {}).get("recent_papers"),
            "oa_matched": (res.get("openalex_trends") or {}).get("recent_matched"),
            "cat_recent": (res.get("category_trends") or {}).get("recent_papers"),
            "cat_matched": (res.get("category_trends") or {}).get("recent_matched"),
        })
    _write_jsonl(m0_dir / "v8_benchmark_per_case.jsonl", v8_rows)

    git_head = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    manifest = {
        "git_head": git_head,
        "v5_kg_sha256": _sha256("results/research_asia/v5/collab/knowledge_graph.json.gz"),
        "v7_kg_sha256": _sha256("results/research_asia/v7/openalex/cs_ir/knowledge_graph.json.gz"),
        "cases_v9_sha256": _sha256(cases_path),
        "total_groups": 40,
        "total_queries": len(cases),
    }
    write_json(m0_dir / "baseline_manifest.json", manifest)
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
