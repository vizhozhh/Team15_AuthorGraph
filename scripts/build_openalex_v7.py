"""Cache-only reproducible builder for OpenAlex 158 cs.IR experimental KG (v7)."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import shutil
from pathlib import Path

from research_graph.knowledge import load_graph, save_graph
from research_graph.openalex_topics import (
    compute_openalex_topic_trends,
    enrich_graph_with_openalex,
)
from research_graph.storage import write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, default=Path("results/research_asia/v5/collab"))
    parser.add_argument("--manifest", type=Path, default=Path("results/research_asia/v6/openalex/pilot_manifest_158.json"))
    parser.add_argument("--pilot-results", type=Path, default=Path("results/research_asia/v6/openalex/pilot_results.json"))
    parser.add_argument("--cache", type=Path, default=Path("results/research_asia/v6/openalex/works_cache.json"))
    parser.add_argument("--output", type=Path, default=Path("results/research_asia/v7/openalex/cs_ir"))
    args = parser.parse_args()

    args.output.mkdir(parents=True, exist_ok=True)
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    pilot_results = json.loads(args.pilot_results.read_text(encoding="utf-8"))
    cache_bytes = args.cache.read_bytes()
    cache_obj = json.loads(cache_bytes.decode("utf-8"))
    if not isinstance(cache_obj, dict) or not isinstance(cache_obj.get("works"), list) or not cache_obj.get("sha256"):
        raise ValueError("Cache OpenAlex thiếu cấu trúc works/sha256 hợp lệ")
    recomputed_works_sha = hashlib.sha256(
        json.dumps(cache_obj["works"], sort_keys=True, ensure_ascii=False).encode("utf-8")
    ).hexdigest()
    if recomputed_works_sha != cache_obj["sha256"]:
        raise ValueError(f"Cache OpenAlex bị hỏng: SHA-256 không khớp ({recomputed_works_sha} != {cache_obj['sha256']})")
    cache_sha256 = hashlib.sha256(cache_bytes).hexdigest()

    # Re-verify Work ID, Paper-Work pairing (DOI/arXiv URL), and primary_topic against locked works_cache.json
    manifest_by_pid = {p["paper_id"]: p for p in manifest.get("papers", [])}
    works_by_id = {w["id"]: w for w in cache_obj["works"] if isinstance(w, dict) and w.get("id")}
    for rec in pilot_results.get("records", []):
        if rec.get("status") != "matched":
            continue
        pid = rec.get("paper_id")
        wid = rec.get("work_id")
        if not wid or wid not in works_by_id:
            raise ValueError(f"Provenance lỗi: Work ID {wid} của {pid} không có trong works_cache.json")
        w_obj = works_by_id[wid]
        w_doi = (w_obj.get("doi") or "").lower().replace("https://doi.org/", "")
        m_doi = (manifest_by_pid.get(pid, {}).get("doi") or "").lower().replace("https://doi.org/", "")
        loc_urls = " ".join(
            f"{loc.get('landing_page_url') or ''} {loc.get('pdf_url') or ''}"
            for loc in (w_obj.get("locations") or [])
            if isinstance(loc, dict)
        ).lower()
        pid_in_work = (pid.lower() in w_doi) or (pid.lower() in loc_urls)
        doi_match = bool(m_doi and w_doi and m_doi == w_doi)
        if not (pid_in_work or doi_match):
            raise ValueError(f"Provenance không khớp Paper-Work cho {pid}: {wid} thuộc DOI/URL khác ({w_doi or loc_urls[:80]})")
        cached_pt = (w_obj.get("primary_topic") or {}).get("id")
        rec_pt = (rec.get("primary_topic") or {}).get("id")
        if cached_pt != rec_pt:
            raise ValueError(
                f"Provenance không khớp cho {pid} ({wid}): "
                f"pilot_results={rec_pt} != works_cache={cached_pt}"
            )

    graph = load_graph(args.baseline / "knowledge_graph.json.gz")
    baseline_sha = graph.graph.get("snapshot_sha256")
    graph, unmatched = enrich_graph_with_openalex(graph, manifest, pilot_results, cache_sha256)

    save_graph(graph, args.output / "knowledge_graph.json.gz")
    trends = compute_openalex_topic_trends(graph)
    write_json(args.output / "openalex_trends.json", trends)

    with (args.output / "openalex_topics.csv").open("w", encoding="utf-8", newline="") as f:
        fields = [
            "topic_id", "topic_name", "baseline_papers", "baseline_matched", "baseline_cohort_total",
            "baseline_matched_share", "recent_papers", "recent_matched", "recent_cohort_total",
            "recent_matched_share", "matched_share_change_pp", "interval_low_pp", "interval_high_pp",
            "direction_undetermined", "low_support",
        ]
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in trends["topics"]:
            w.writerow({
                "topic_id": r["topic_id"],
                "topic_name": r["topic_name"],
                "baseline_papers": r["baseline_papers"],
                "baseline_matched": r["baseline_matched"],
                "baseline_cohort_total": r["baseline_cohort_total"],
                "baseline_matched_share": r["baseline_matched_share"],
                "recent_papers": r["recent_papers"],
                "recent_matched": r["recent_matched"],
                "recent_cohort_total": r["recent_cohort_total"],
                "recent_matched_share": r["recent_matched_share"],
                "matched_share_change_pp": r["matched_share_change_pp"],
                "interval_low_pp": r["uncertainty_interval_pp"][0],
                "interval_high_pp": r["uncertainty_interval_pp"][1],
                "direction_undetermined": r["direction_undetermined"],
                "low_support": r["low_support"],
            })

    for fname in ("author_metrics.csv", "communities.json", "community_core_members.csv", "network_analysis.json"):
        src = args.baseline / fname
        if src.exists():
            shutil.copy2(src, args.output / fname)

    out_manifest = {
        "mode": "cache_only",
        "http_requests": 0,
        "baseline_snapshot_sha256": baseline_sha,
        "cache_path": str(args.cache),
        "cache_sha256": cache_sha256,
        "v7_openalex_snapshot_sha256": graph.graph["snapshot_sha256"],
        "total_nodes": graph.number_of_nodes(),
        "total_edges": graph.number_of_edges(),
        "node_counts": graph.graph["node_counts"],
        "relation_counts": graph.graph["relation_counts"],
        "cohort_total": len(manifest["papers"]),
        "matched": len(manifest["papers"]) - len(unmatched),
        "unmatched": unmatched,
    }
    write_json(args.output / "openalex_manifest.json", out_manifest)
    print(f"Built OpenAlex v7 KG (0 HTTP): nodes={out_manifest['total_nodes']}, edges={out_manifest['total_edges']}, sha={out_manifest['v7_openalex_snapshot_sha256']}")


if __name__ == "__main__":
    main()
