"""Run Branch B 24-paper cs.IR HTML section/table experiment evidence pilot."""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import urllib.error
import urllib.request
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

from research_graph.experiment_evidence import extract_experiment_events, parse_html_experiment_blocks
from research_graph.knowledge import load_graph
from research_graph.storage import write_json

PILOT_24_IDS = {
    "2022-2023": [
        "2207.09051", "2302.02592", "2312.06424", "2309.11177", "2305.12837", "2310.06491",
        "2308.06480", "2311.10501", "2202.06701", "2306.01792", "2207.05584", "2308.07048",
    ],
    "2024-2025": [
        "2507.04651", "2406.08827", "2411.10676", "2509.20904", "2507.03895", "2501.11034",
        "2407.10112", "2511.12081", "2402.05740", "2503.22182", "2511.18997", "2512.12740",
    ],
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snapshot", type=Path, default=Path("results/research_asia/v7/openalex/cs_ir/knowledge_graph.json.gz"))
    parser.add_argument("--output", type=Path, default=Path("results/research_asia/v8/experiment_evidence"))
    parser.add_argument("--cache-dir", type=Path, help="Optional HTML cache directory override")
    parser.add_argument("--fetch", action="store_true", help="Fetch missing arXiv HTML into cache")
    parser.add_argument("--write-manifest", action="store_true", help="Write experiment_manifest.json alongside ledger/blocks")
    args = parser.parse_args()

    args.output.mkdir(parents=True, exist_ok=True)
    cache_dir = args.cache_dir if args.cache_dir else (args.output / "html_cache")
    cache_dir.mkdir(parents=True, exist_ok=True)

    g = load_graph(args.snapshot)
    cohort = []
    for win, pids in PILOT_24_IDS.items():
        for pid in pids:
            pattrs = g.nodes[f"paper:{pid}"]
            cohort.append({
                "paper_id": pid,
                "window": win,
                "year": int(pattrs["year"]),
                "title": pattrs["title"],
                "abstract": pattrs.get("fields", {}).get("abstract", ""),
                "sort_hash": hashlib.sha256(f"v8-experiment-pilot-v1:{pid}".encode()).hexdigest(),
            })

    write_json(args.output / "cohort_manifest.json", {
        "cohort_size": len(cohort),
        "external_fixtures": ["2205.11194v2", "2206.02631v4"],
        "papers": cohort,
    })

    status_rows = []
    all_blocks = []
    all_events = []
    all_reviews = []
    abs_only_counts = Counter()
    with_html_counts = Counter()

    for p in cohort:
        pid = p["paper_id"]
        # Variant 1: Title + Abstract baseline
        abs_text = f"{p['title']}. {p['abstract']}"
        abs_blk = {
            "paper_id": pid, "arxiv_version": "snapshot", "block_type": "paragraph",
            "block_id": f"{pid}:abs", "section_path": "Abstract",
            "text": abs_text,
            "source_uri": f"snapshot:{pid}", "source_sha256": hashlib.sha256(abs_text.encode("utf-8")).hexdigest(),
            "parser_version": "exp-evidence-v2",
        }
        ev_abs, _ = extract_experiment_events([abs_blk], pid, "snapshot")
        abs_only_counts["papers"] += 1
        if ev_abs:
            abs_only_counts["papers_with_events"] += 1
        abs_only_counts["events"] += len(ev_abs)

        # Variant 2: Cache-first HTML
        html_path = cache_dir / f"{pid}.html"
        meta_path = cache_dir / f"{pid}.meta.json"
        if not html_path.exists() and args.fetch:
            req_url = f"https://arxiv.org/html/{pid}"
            try:
                req = urllib.request.Request(req_url, headers={"User-Agent": "Team15-AuthorGraph-Research/1.0"})
                with urllib.request.urlopen(req, timeout=15) as resp:
                    raw = resp.read()
                    html_path.write_bytes(raw)
                    write_json(meta_path, {
                        "paper_id": pid, "requested_url": req_url, "final_url": resp.geturl(),
                        "sha256": hashlib.sha256(raw).hexdigest(), "retrieved_at": datetime.now(timezone.utc).isoformat(),
                        "status": "fetched",
                    })
            except Exception as exc:
                write_json(meta_path, {"paper_id": pid, "requested_url": req_url, "status": "missing_html", "error": str(exc)})

        meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {"paper_id": pid, "status": "not_fetched_offline"}
        status_rows.append(meta)

        if html_path.exists():
            html_txt = html_path.read_text(encoding="utf-8", errors="replace")
            url_ver = re.search(rf"{re.escape(pid)}(v\d+)", meta.get("final_url", ""))
            html_ver = re.search(rf"{re.escape(pid)}(v\d+)", html_txt[:15000])
            arxiv_ver = url_ver.group(1) if url_ver else (html_ver.group(1) if html_ver else "v1")
            blocks = parse_html_experiment_blocks(html_txt, pid, meta.get("final_url", ""), meta.get("sha256", ""), arxiv_ver)
            all_blocks.extend(blocks)
            ev_html, rev_html = extract_experiment_events([abs_blk, *blocks], pid, arxiv_ver)
            all_events.extend(ev_html)
            all_reviews.extend(rev_html)
            with_html_counts["papers_with_html"] += 1
            if blocks:
                with_html_counts["papers_with_blocks"] += 1
            if ev_html:
                with_html_counts["papers_with_events"] += 1
            with_html_counts["events"] += len(ev_html)
        else:
            all_events.extend(ev_abs)

    for fname, rows in [("source_status.jsonl", status_rows), ("blocks.jsonl", all_blocks),
                        ("experiment_events.jsonl", all_events), ("candidate_review.jsonl", all_reviews)]:
        with (args.output / fname).open("w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")

    paired = {
        "cohort_total": len(cohort),
        "title_abstract_baseline": dict(abs_only_counts),
        "with_html_sections_tables": dict(with_html_counts),
    }
    write_json(args.output / "paired_report.json", paired)
    if args.write_manifest:
        write_json(args.output / "experiment_manifest.json", {
            "schema_version": "exp-manifest-v1",
            "kg_sha256": g.graph.get("snapshot_sha256"),
            "ledger_path": "experiment_events.jsonl",
            "ledger_sha256": hashlib.sha256((args.output / "experiment_events.jsonl").read_bytes()).hexdigest(),
            "blocks_path": "blocks.jsonl",
            "blocks_sha256": hashlib.sha256((args.output / "blocks.jsonl").read_bytes()).hexdigest(),
        })
    print("Experiment evidence pilot:", paired)


if __name__ == "__main__":
    main()
