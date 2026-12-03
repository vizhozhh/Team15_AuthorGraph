"""Bước 0: Lock v12 baseline hashes and capture the 7 v11 reproduction cases in audit/before.jsonl."""
from __future__ import annotations

import hashlib
import json
import subprocess
import tempfile
from pathlib import Path

from research_graph.knowledge import load_graph
from research_graph.rag import GraphRAG
from research_graph.storage import write_json


def _sha256(path: str | Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    v12_dir = Path("results/research_asia/v12/graphrag")
    audit_dir = v12_dir / "audit"
    audit_dir.mkdir(parents=True, exist_ok=True)

    g_v5 = load_graph("results/research_asia/v5/collab/knowledge_graph.json.gz")
    g_v7 = load_graph("results/research_asia/v7/openalex/cs_ir/knowledge_graph.json.gz")
    ledger_v10 = Path("results/research_asia/v10/graphrag/experiment_evidence/experiment_events.jsonl")
    manifest_v11 = Path("results/research_asia/v11/graphrag/experiment_evidence/experiment_manifest.json")

    rag_v5 = GraphRAG(g_v5, experiment_ledger=ledger_v10, experiment_manifest=manifest_v11)

    repro_specs = [
        ("R1_compare_2025", "So sánh 2403.12660 và 2407.10112", {"start_year": 2025, "end_year": 2025}, "Returned 2024 papers despite 2025 filter"),
        ("R2_emerg_range_2023_2025", "EmerG trên Taobao giai đoạn 2023–2025", {}, "Range 2023-2025 excluded 2024 paper"),
        ("R3_reversed_or_trained", "Taobao được đánh giá trên EmerG phải không?", {}, "Accepted reversed dataset->method direction"),
        ("R4_unknown_zebralith", "Bài 2407.10112 đánh giá ZebralithQuasar trên Taobao không?", {}, "Returned wrong Taobao event or generic search"),
        ("R5_and_taobao_imagenet", "EmerG được đánh giá trên Taobao và ImageNet không?", {}, "Missing per-pair AND status for Taobao vs ImageNet"),
        ("R6_role_tier_version", "EmerG trên Taobao", {"role": "crosslist_only"}, "Ignored crosslist_only role filter"),
    ]

    before_rows = []
    for cid, q, params, reason in repro_specs:
        res = rag_v5.answer(q, **params)
        before_rows.append({
            "case_id": cid, "question": q, "params": params, "expected_bug": reason,
            "actual_mode": res.get("mode"), "actual_intent": (res.get("query_plan") or {}).get("intent"),
            "actual_sources": [s.get("paper_id") for s in res.get("sources", [])],
            "actual_events": len(res.get("experiment_events") or []),
            "response": res,
        })

    # R7: Tampered ledger with old manifest
    with tempfile.TemporaryDirectory() as td:
        tampered_ledger = Path(td) / "tampered.jsonl"
        tampered_ledger.write_text(ledger_v10.read_text(encoding="utf-8").replace("EmerG", "TamperedEmerG"), encoding="utf-8")
        rag_tamper = GraphRAG(g_v5, experiment_ledger=tampered_ledger, experiment_manifest=manifest_v11)
        before_rows.append({
            "case_id": "R7_tampered_ledger", "question": "EmerG trên Taobao", "params": {"experiment_ledger": "tampered"},
            "expected_bug": "Still loaded tampered ledger without checking ledger_sha256",
            "actual_layer_status": rag_tamper.experiment_layer_status,
            "actual_events_loaded": len(rag_tamper.all_verified_exp_events),
        })

    with (audit_dir / "before.jsonl").open("w", encoding="utf-8") as fh:
        for r in before_rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")

    manifest = {
        "git_head": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        "v5_kg_sha256": _sha256("results/research_asia/v5/collab/knowledge_graph.json.gz"),
        "v7_kg_sha256": _sha256("results/research_asia/v7/openalex/cs_ir/knowledge_graph.json.gz"),
        "openalex_cache_sha256": _sha256("results/research_asia/v6/openalex/works_cache.json"),
        "v10_raw_sha256": _sha256("results/research_asia/v11/graphrag/m0/baseline_v10_raw.jsonl"),
        "v11_summary_sha256": _sha256("results/research_asia/v11/graphrag/benchmark/summary_by_task.json"),
        "v10_ledger_sha256": _sha256(ledger_v10),
        "v10_blocks_sha256": _sha256("results/research_asia/v10/graphrag/experiment_evidence/blocks.jsonl"),
    }
    write_json(v12_dir / "baseline_manifest.json", manifest)
    print(json.dumps({"repro_cases": len(before_rows), "manifest": manifest}, indent=2))


if __name__ == "__main__":
    main()
