"""Build Asia Research Graph v5 with arXiv category metadata, trends, and audits."""
from __future__ import annotations

import argparse
import csv
import shutil
from pathlib import Path

from research_graph.arxiv_categories import (
    CROSSLIST_REL,
    PRIMARY_REL,
    audit_arxiv_categories,
    compute_category_trends,
    enrich_graph_with_categories,
    load_taxonomy,
    read_papers_metadata,
)
from research_graph.evaluation import audit_graph
from research_graph.knowledge import load_graph, save_graph
from research_graph.storage import write_json


def _write_category_papers_csv(graph, out_path: Path):
    rows = []
    for u, v, d in graph.edges(data=True):
        if d.get("relation") not in (PRIMARY_REL, CROSSLIST_REL):
            continue
        pattrs = graph.nodes[u]
        cattrs = graph.nodes[v]
        rows.append({
            "paper_id": pattrs["paper_id"],
            "year": int(pattrs["year"]),
            "tier": pattrs.get("tier", ""),
            "category_code": cattrs["code"],
            "role": d["role"],
            "paper_url": d.get("paper_url", pattrs.get("url", "")),
        })
    rows.sort(key=lambda r: (r["paper_id"], 0 if r["role"] == "primary" else 1, r["category_code"]))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["paper_id", "year", "tier", "category_code", "role", "paper_url"])
        writer.writeheader()
        writer.writerows(rows)
    return len(rows)


def _write_category_trends_csv(trends_by_role: dict, out_path: Path):
    fieldnames = [
        "role", "tier", "category_code", "category_name",
        "baseline_papers", "baseline_denominator", "baseline_share",
        "recent_papers", "recent_denominator", "recent_share",
        "share_change_pp", "status",
        "a_venue_baseline_papers", "a_venue_baseline_denominator", "a_venue_recent_papers", "a_venue_recent_denominator",
        "a_venue_share_change_pp", "tier_standardized_share_change_pp", "sign_flip_vs_a_venue",
    ]
    with out_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for role, report in trends_by_role.items():
            for row in report["categories"]:
                sens = row.get("sensitivity", {})
                av = sens.get("a_venue", {})
                ts = sens.get("tier_standardized", {})
                writer.writerow({
                    "role": role,
                    "tier": row["tier"],
                    "category_code": row["category_code"],
                    "category_name": row["category_name"],
                    "baseline_papers": row["baseline_papers"],
                    "baseline_denominator": row["baseline_denominator"],
                    "baseline_share": row["baseline_share"],
                    "recent_papers": row["recent_papers"],
                    "recent_denominator": row["recent_denominator"],
                    "recent_share": row["recent_share"],
                    "share_change_pp": row["share_change_pp"],
                    "status": row["status"],
                    "a_venue_baseline_papers": av.get("baseline_papers"),
                    "a_venue_baseline_denominator": av.get("baseline_denominator"),
                    "a_venue_recent_papers": av.get("recent_papers"),
                    "a_venue_recent_denominator": av.get("recent_denominator"),
                    "a_venue_share_change_pp": av.get("share_change_pp"),
                    "tier_standardized_share_change_pp": ts.get("share_change_pp"),
                    "sign_flip_vs_a_venue": sens.get("sign_flip_vs_a_venue"),
                })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--papers", type=Path, required=True)
    parser.add_argument("--taxonomy", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    args.output.mkdir(parents=True, exist_ok=True)
    graph = load_graph(args.baseline / "knowledge_graph.json.gz")
    baseline_sha = graph.graph.get("snapshot_sha256")
    meta = read_papers_metadata(args.papers)
    taxonomy = load_taxonomy(args.taxonomy)

    enrich_graph_with_categories(graph, meta, taxonomy, source_label=str(args.papers))

    general_audit = audit_graph(graph)
    cat_audit = audit_arxiv_categories(graph, meta)
    write_json(args.output / "category_audit.json", {"general_audit": general_audit, "arxiv_category_audit": cat_audit})
    if not cat_audit["passed"]:
        raise RuntimeError(f"Kiểm tra danh mục arXiv thất bại: {cat_audit}")

    save_graph(graph, args.output / "knowledge_graph.json.gz")
    csv_count = _write_category_papers_csv(graph, args.output / "arxiv_category_papers.csv")

    trends_by_role = {
        role: compute_category_trends(graph, baseline_years=(2022, 2023), recent_years=(2024, 2025), role=role)
        for role in ("primary", "crosslist_only", "any_role")
    }
    write_json(args.output / "category_trends.json", {"windows": {"baseline": [2022, 2023], "recent": [2024, 2025]}, "roles": trends_by_role})
    _write_category_trends_csv(trends_by_role, args.output / "category_trends.csv")

    for fname in ("author_metrics.csv", "communities.json", "community_core_members.csv", "network_analysis.json"):
        src = args.baseline / fname
        if src.exists():
            shutil.copy2(src, args.output / fname)

    manifest = {
        "baseline_dir": str(args.baseline),
        "baseline_snapshot_sha256": baseline_sha,
        "papers_csv": str(args.papers),
        "papers_csv_sha256": meta["csv_sha256"],
        "taxonomy_path": str(args.taxonomy),
        "taxonomy_source_url": taxonomy.get("source_url"),
        "taxonomy_retrieved_at": taxonomy.get("retrieved_at"),
        "taxonomy_html_sha256": taxonomy.get("html_sha256"),
        "taxonomy_missing_names": taxonomy.get("missing_names", []),
        "v5_snapshot_sha256": graph.graph["snapshot_sha256"],
        "total_nodes": graph.number_of_nodes(),
        "total_edges": graph.number_of_edges(),
        "node_counts": graph.graph["node_counts"],
        "relation_counts": graph.graph["relation_counts"],
        "arxiv_category_papers_rows": csv_count,
    }
    write_json(args.output / "category_manifest.json", manifest)
    print(f"Built v5 KG: {manifest['total_nodes']} nodes, {manifest['total_edges']} edges, sha256={manifest['v5_snapshot_sha256']}")


if __name__ == "__main__":
    main()
