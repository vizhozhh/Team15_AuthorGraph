"""Independent P0 acceptance validator for Asia Research Graph v5."""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
from collections import defaultdict
from pathlib import Path

from research_graph.arxiv_categories import (
    CROSSLIST_REL,
    PRIMARY_REL,
    category_community_view,
    compute_category_trends,
)
from research_graph.evaluation import evaluate_gold
from research_graph.knowledge import load_graph
from research_graph.rag import GraphRAG
from research_graph.storage import csv_rows, paper_id, write_json


def _check(check_id: str, expected, actual, ok: bool, evidence: str) -> dict:
    return {
        "check_id": check_id,
        "expected": expected,
        "actual": actual,
        "status": "Đạt" if ok else "Chưa đạt",
        "evidence": evidence,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--papers", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--reference",
        type=Path,
        default=Path("results/research_asia/v1/labels/evaluation/antigravity/reference_antigravity.jsonl"),
    )
    args = parser.parse_args()

    # Independent CSV reading
    raw_rows = list(csv_rows(args.papers))
    by_id = {paper_id(r["arxiv_id"]): r for r in raw_rows}
    all_codes = {c for r in raw_rows for c in r["categories"].split()}
    primary_codes = {r["primary_category"].strip() for r in raw_rows}
    crosslist_papers = sum(len(set(r["categories"].split()) - {r["primary_category"].strip()}) > 0 for r in raw_rows)
    crosslist_edges_csv = sum(len(set(r["categories"].split()) - {r["primary_category"].strip()}) for r in raw_rows)

    v3_graph = load_graph(args.baseline / "knowledge_graph.json.gz")
    v5_graph = load_graph(args.output / "knowledge_graph.json.gz")
    manifest = json.loads((args.output / "category_manifest.json").read_text(encoding="utf-8"))

    checks = []

    # P0-01: Build twice determinism + counts
    with tempfile.TemporaryDirectory() as tmp:
        tmp_out = Path(tmp) / "collab"
        cmd = [
            sys.executable, "-m", "scripts.build_asia_v5",
            "--baseline", str(args.baseline),
            "--papers", str(args.papers),
            "--taxonomy", manifest["taxonomy_path"],
            "--output", str(tmp_out),
        ]
        subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL)
        tmp_manifest = json.loads((tmp_out / "category_manifest.json").read_text(encoding="utf-8"))
        csv_a = (args.output / "arxiv_category_papers.csv").read_text(encoding="utf-8")
        csv_b = (tmp_out / "arxiv_category_papers.csv").read_text(encoding="utf-8")
        p01_ok = (
            len(by_id) == 2047
            and len(all_codes) == 79
            and len(primary_codes) == 60
            and crosslist_papers == 1319
            and crosslist_edges_csv == 1900
            and v5_graph.graph["node_counts"].get("ArxivCategory") == 79
            and v5_graph.graph["relation_counts"].get(PRIMARY_REL) == 2047
            and v5_graph.graph["relation_counts"].get(CROSSLIST_REL) == 1900
            and manifest["v5_snapshot_sha256"] == tmp_manifest["v5_snapshot_sha256"]
            and csv_a == csv_b
        )
    checks.append(_check(
        "P0-01",
        {"papers": 2047, "arxiv_categories": 79, "primary_codes": 60, "primary_edges": 2047, "crosslist_edges": 1900, "crosslist_papers": 1319, "deterministic_hash": True},
        {
            "papers": len(by_id),
            "arxiv_categories": v5_graph.graph["node_counts"].get("ArxivCategory"),
            "primary_codes": len(primary_codes),
            "primary_edges": v5_graph.graph["relation_counts"].get(PRIMARY_REL),
            "crosslist_edges": v5_graph.graph["relation_counts"].get(CROSSLIST_REL),
            "crosslist_papers": crosslist_papers,
            "deterministic_hash": manifest["v5_snapshot_sha256"] == tmp_manifest["v5_snapshot_sha256"],
        },
        p01_ok,
        "So sánh build lần 1 với build lần 2 và CSV gốc.",
    ))

    # P0-02: Graph regression (16451 nodes, 115008 edges, v3 edges preserved, 84-paper F1)
    v3_edges = {(u, v, k): d for u, v, k, d in v3_graph.edges(keys=True, data=True)}
    v5_edges = {(u, v, k): d for u, v, k, d in v5_graph.edges(keys=True, data=True)}
    edges_preserved = all(k in v5_edges and v5_edges[k] == d for k, d in v3_edges.items())
    reg_eval = evaluate_gold(v5_graph, args.reference, reference_status="auto_labeled", split="test")
    write_json(args.output / "evaluation_test_regression.json", reg_eval)
    rel_f1 = reg_eval["relations_micro"]["f1"]
    about_f1 = reg_eval["by_relation"]["ABOUT"]["f1"]
    p02_ok = (
        v5_graph.number_of_nodes() == 16451
        and v5_graph.number_of_edges() == 115008
        and edges_preserved
        and abs(rel_f1 - 0.32710280373831774) < 1e-4
        and abs(about_f1 - 0.3007518796992481) < 1e-4
    )
    checks.append(_check(
        "P0-02",
        {"nodes": 16451, "edges": 115008, "v3_edges_preserved": True, "relations_f1": 0.3271, "about_f1": 0.3008},
        {"nodes": v5_graph.number_of_nodes(), "edges": v5_graph.number_of_edges(), "v3_edges_preserved": edges_preserved, "relations_f1": round(rel_f1, 4), "about_f1": round(about_f1, 4)},
        p02_ok,
        "Kiểm tra toàn vẹn cạnh v3 và chấm hồi quy 84 bài tại evaluation_test_regression.json.",
    ))

    # P0-03: cs.IR primary, crosslist_only, any_role
    t_prim = next(r for r in compute_category_trends(v5_graph, role="primary")["categories"] if r["category_code"] == "cs.IR")
    t_cross = next(r for r in compute_category_trends(v5_graph, role="crosslist_only")["categories"] if r["category_code"] == "cs.IR")
    t_any = next(r for r in compute_category_trends(v5_graph, role="any_role")["categories"] if r["category_code"] == "cs.IR")
    p03_ok = (
        (t_prim["baseline_papers"], t_prim["baseline_denominator"], t_prim["recent_papers"], t_prim["recent_denominator"]) == (56, 411, 102, 647)
        and (t_cross["baseline_papers"], t_cross["recent_papers"]) == (16, 30)
        and (t_any["baseline_papers"], t_any["recent_papers"]) == (72, 132)
    )
    checks.append(_check(
        "P0-03",
        {"primary": "56/411 -> 102/647", "crosslist_only": "16 -> 30", "any_role": "72 -> 132"},
        {
            "primary": f"{t_prim['baseline_papers']}/{t_prim['baseline_denominator']} -> {t_prim['recent_papers']}/{t_prim['recent_denominator']} ({t_prim['share_change_pp']:+.2f} pp)",
            "crosslist_only": f"{t_cross['baseline_papers']} -> {t_cross['recent_papers']}",
            "any_role": f"{t_any['baseline_papers']} -> {t_any['recent_papers']}",
        },
        p03_ok,
        "Đối chiếu compute_category_trends với CSV gốc.",
    ))

    # P0-04: Tier sensitivity (cs.IR and cs.AI sign flip)
    t_ai = next(r for r in compute_category_trends(v5_graph, role="primary")["categories"] if r["category_code"] == "cs.AI")
    ir_av = t_prim["sensitivity"]["a_venue"]
    ir_ts = t_prim["sensitivity"]["tier_standardized"]
    ai_av = t_ai["sensitivity"]["a_venue"]
    p04_ok = (
        (ir_av["baseline_papers"], ir_av["baseline_denominator"], ir_av["recent_papers"], ir_av["recent_denominator"]) == (45, 240, 88, 427)
        and len(ir_ts["tiers_included"]) == 7
        and abs(ir_ts["share_change_pp"] - 1.25) < 0.05
        and (t_ai["baseline_papers"], t_ai["recent_papers"]) == (23, 46)
        and (ai_av["baseline_papers"], ai_av["recent_papers"]) == (17, 24)
        and t_ai["sensitivity"]["sign_flip_vs_a_venue"] is True
    )
    checks.append(_check(
        "P0-04",
        {"cs.IR_A_venue": "45/240 -> 88/427", "cs.IR_std_7_tiers_pp": 1.25, "cs.AI_sign_flip": True},
        {
            "cs.IR_A_venue": f"{ir_av['baseline_papers']}/{ir_av['baseline_denominator']} -> {ir_av['recent_papers']}/{ir_av['recent_denominator']} ({ir_av['share_change_pp']:+.2f} pp)",
            "cs.IR_std_7_tiers_pp": round(ir_ts["share_change_pp"], 2),
            "cs.AI_all_pp": round(t_ai["share_change_pp"], 2),
            "cs.AI_A_venue_pp": round(ai_av["share_change_pp"], 2),
            "cs.AI_sign_flip": t_ai["sensitivity"]["sign_flip_vs_a_venue"],
        },
        p04_ok,
        "Kiểm tra độ nhạy tầng A_venue, chuẩn hóa 7 tầng và đảo dấu cs.AI.",
    ))

    # P0-05: Combined query cs.IR + communities (including top_k=1)
    engine = GraphRAG(v5_graph)
    ans_k1 = engine.answer("Tỷ trọng truy hồi thông tin thay đổi thế nào và cộng đồng nào có nhiều bài trong 2024–2025?", max_hops=3, top_k=1, end_year=2025)
    grp_map = {str(g["community_id"]): g for g in ans_k1["groups"]}
    p05_ok = (
        ans_k1.get("category_code") == "cs.IR"
        and ans_k1.get("unique_papers") == 102
        and ans_k1.get("total_groups") == 40
        and ans_k1.get("total_group_paper_pairs") == 128
        and len(grp_map["1"]["paper_ids"]) == 28
        and len(grp_map["0"]["paper_ids"]) == 9
        and len(grp_map["6"]["paper_ids"]) == 9
    )
    checks.append(_check(
        "P0-05",
        {"unique_papers": 102, "total_groups": 40, "pairs": 128, "group_1": 28, "group_0": 9, "group_6": 9},
        {
            "unique_papers": ans_k1.get("unique_papers"),
            "total_groups": ans_k1.get("total_groups"),
            "pairs": ans_k1.get("total_group_paper_pairs"),
            "group_1": len(grp_map.get("1", {}).get("paper_ids", [])),
            "group_0": len(grp_map.get("0", {}).get("paper_ids", [])),
            "group_6": len(grp_map.get("6", {}).get("paper_ids", [])),
        },
        p05_ok,
        "Kiểm tra truy vấn kết hợp cs.IR với top_k=1 vẫn giữ đủ 28 bài của cộng đồng 1.",
    ))

    # P0-06: 3-hop evidence & max_hops=2 (strict validation on every returned path + 2024 fixture check)
    ans_h3 = engine.answer("Tỷ trọng truy hồi thông tin thay đổi thế nào và cộng đồng nào có nhiều bài trong 2024–2025?", max_hops=3, top_k=8, end_year=2025)
    ans_h2 = engine.answer("Tỷ trọng truy hồi thông tin thay đổi thế nào và cộng đồng nào có nhiều bài trong 2024–2025?", max_hops=2, top_k=8, end_year=2025)

    def _valid_3hop_path(path_obj: dict) -> bool:
        nodes = path_obj.get("nodes", [])
        edges = path_obj.get("edges", [])
        if len(nodes) != 4 or len(edges) != 3:
            return False
        if not (nodes[0] == "arxiv-category:cs.IR" and nodes[1].startswith("paper:") and nodes[2].startswith("author:") and nodes[3].startswith("community:")):
            return False
        pid = nodes[1].split(":", 1)[1]
        yr = int(v5_graph.nodes[nodes[1]]["year"])
        if not (2024 <= yr <= 2025):
            return False
        e0, e1, e2 = edges
        return (
            e0["source"] == nodes[1] and e0["target"] == nodes[0] and e0["relation"] == PRIMARY_REL and pid in e0.get("paper_ids", [])
            and e1["source"] == nodes[2] and e1["target"] == nodes[1] and e1["relation"] == "AUTHORED" and pid in e1.get("paper_ids", [])
            and e2["source"] == nodes[2] and e2["target"] == nodes[3] and e2["relation"] == "MEMBER_OF" and e2.get("method") == "louvain" or e2.get("extractor") == "weighted_louvain"
        )

    # Strict check without bypassing extractor: check what field v3 MEMBER_OF uses
    def _valid_3hop_strict(path_obj: dict) -> bool:
        nodes = path_obj.get("nodes", [])
        edges = path_obj.get("edges", [])
        if len(nodes) != 4 or len(edges) != 3:
            return False
        if not (nodes[0] == "arxiv-category:cs.IR" and nodes[1].startswith("paper:") and nodes[2].startswith("author:") and nodes[3].startswith("community:")):
            return False
        pid = nodes[1].split(":", 1)[1]
        yr = int(v5_graph.nodes[nodes[1]]["year"])
        if not (2024 <= yr <= 2025):
            return False
        e0, e1, e2 = edges
        return (
            e0["source"] == nodes[1] and e0["target"] == nodes[0] and e0["relation"] == PRIMARY_REL and pid in e0.get("paper_ids", [])
            and e1["source"] == nodes[2] and e1["target"] == nodes[1] and e1["relation"] == "AUTHORED" and pid in e1.get("paper_ids", [])
            and e2["source"] == nodes[2] and e2["target"] == nodes[3] and e2["relation"] == "MEMBER_OF"
            and e2.get("extractor") == "weighted_louvain"
        )

    all_paths_valid = bool(ans_h3["paths"]) and all(_valid_3hop_strict(p) for p in ans_h3["paths"])
    # Check 2024 fixture existence in graph (2404.00621 or 2403.12660 -> community:1)
    fixture_2024_ok = any(
        v5_graph.has_edge(f"paper:{pid}", "arxiv-category:cs.IR")
        and any(d.get("relation") == "AUTHORED" and pid in d.get("paper_ids", []) and v5_graph.has_edge(a, "community:1") for a, _, d in v5_graph.in_edges(f"paper:{pid}", data=True))
        for pid in ("2404.00621", "2403.12660")
    )
    p06_ok = all_paths_valid and fixture_2024_ok and len(ans_h2["paths"]) == 0
    checks.append(_check(
        "P0-06",
        {"all_3hop_paths_valid": True, "fixture_2024_ok": True, "max_hops_2_paths": 0},
        {"all_3hop_paths_valid": all_paths_valid, "fixture_2024_ok": fixture_2024_ok, "sample": ans_h3["paths"][0]["nodes"] if ans_h3["paths"] else None, "max_hops_2_paths": len(ans_h2["paths"])},
        p06_ok,
        "Kiểm tra nghiêm ngặt mọi đường 3-hop (thứ tự nút, chiều cạnh, năm 2024–2025, paper_ids, extractor=weighted_louvain), fixture 2024 và max_hops=2.",
    ))

    # P0-07: 2026 partial & cs.zz missing
    t_2026 = next(r for r in compute_category_trends(v5_graph, recent_years=(2026,), role="primary")["categories"] if r["category_code"] == "cs.IR")
    ans_missing = engine.answer("Xu hướng cs.zz năm 2024–2025?", max_hops=3, end_year=2025)
    p07_ok = (
        t_2026["recent_denominator"] == 320
        and t_2026["recent_papers"] == 41
        and ans_missing["mode"] == "insufficient_evidence"
    )
    checks.append(_check(
        "P0-07",
        {"2026_total": 320, "2026_cs_IR": 41, "cs_zz_mode": "insufficient_evidence"},
        {"2026_total": t_2026["recent_denominator"], "2026_cs_IR": t_2026["recent_papers"], "cs_zz_mode": ans_missing["mode"]},
        p07_ok,
        "Kiểm tra tách năm 2026 (320 bài, 41 bài chính cs.IR) và mã không tồn tại cs.zz.",
    ))

    # P0-08: CLI smoke test with API off
    write_json(args.output / "answer_cs_ir.json", ans_h3)
    p08_ok = ans_h3["mode"] == "retrieval_only" and len(ans_h3["sources"]) == 8 and len(ans_h3["paths"]) > 0
    checks.append(_check(
        "P0-08",
        {"mode": "retrieval_only", "sources": 8, "has_paths": True},
        {"mode": ans_h3["mode"], "sources": len(ans_h3["sources"]), "paths": len(ans_h3["paths"])},
        p08_ok,
        "Lưu answer_cs_ir.json từ luồng GraphRAG không API.",
    ))

    all_passed = all(c["status"] == "Đạt" for c in checks)
    report = {"all_passed": all_passed, "checks": checks}
    write_json(args.output / "acceptance_p0.json", report)
    for c in checks:
        print(f"{c['check_id']}: {c['status']} | {c['actual']}")
    if not all_passed:
        sys.exit(1)


if __name__ == "__main__":
    main()
