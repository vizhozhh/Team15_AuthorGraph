"""M0 baseline lock for v11: capture full v10 responses on v9 (80) and v10_new (48) before any edits."""
from __future__ import annotations

import hashlib
import json
import subprocess
from pathlib import Path

from research_graph.knowledge import load_graph
from research_graph.rag import GraphRAG
from research_graph.storage import write_json


def _sha256(path: str | Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    m0_dir = Path("results/research_asia/v11/graphrag/m0")
    m0_dir.mkdir(parents=True, exist_ok=True)

    cases_v9_path = Path("results/research_asia/v9/graphrag/benchmark/cases_v9.json")
    cases_v10_path = Path("results/research_asia/v10/graphrag/benchmark/cases_v10_new.json")
    cases_v9 = json.loads(cases_v9_path.read_text(encoding="utf-8"))["cases"]
    cases_v10 = json.loads(cases_v10_path.read_text(encoding="utf-8"))["cases"]

    g_v5 = load_graph("results/research_asia/v5/collab/knowledge_graph.json.gz")
    g_v7 = load_graph("results/research_asia/v7/openalex/cs_ir/knowledge_graph.json.gz")
    rag_v5 = GraphRAG(g_v5)
    rag_v7 = GraphRAG(g_v7)

    raw_path = m0_dir / "baseline_v10_raw.jsonl"
    with raw_path.open("w", encoding="utf-8") as fh:
        for suite, cases in (("v9_regression", cases_v9), ("v10_new", cases_v10)):
            for c in cases:
                rag = rag_v7 if c["snapshot"] == "v7" else rag_v5
                g = g_v7 if c["snapshot"] == "v7" else g_v5
                res = rag.answer(c["question"], **c.get("params", {}))
                record = {
                    "suite": suite,
                    "case_id": c["case_id"],
                    "group_id": c["group_id"],
                    "task": c.get("task") or c["intent"],
                    "split": c["split"],
                    "snapshot_sha256": g.graph.get("snapshot_sha256"),
                    "question": c["question"],
                    "params": c.get("params", {}),
                    "response": res,
                }
                fh.write(json.dumps(record, ensure_ascii=False) + "\n")

    git_head = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    tracked_files = [
        "research_graph/rag.py",
        "research_graph/arxiv_categories.py",
        "research_graph/openalex_topics.py",
        "research_graph/experiment_evidence.py",
        "scripts/run_v10_benchmark.py",
        "scripts/run_v10_experiment_retrieval_eval.py",
        "app.py",
    ]
    manifest = {
        "git_head": git_head,
        "v5_kg_sha256": _sha256("results/research_asia/v5/collab/knowledge_graph.json.gz"),
        "v7_kg_sha256": _sha256("results/research_asia/v7/openalex/cs_ir/knowledge_graph.json.gz"),
        "cases_v9_sha256": _sha256(cases_v9_path),
        "cases_v10_new_sha256": _sha256(cases_v10_path),
        "v10_ledger_sha256": _sha256("results/research_asia/v10/graphrag/experiment_evidence/experiment_events.jsonl"),
        "v10_blocks_sha256": _sha256("results/research_asia/v10/graphrag/experiment_evidence/blocks.jsonl"),
        "baseline_v10_raw_sha256": _sha256(raw_path),
        "code_sha256": {p: _sha256(p) for p in tracked_files if Path(p).exists()},
        "total_queries": len(cases_v9) + len(cases_v10),
    }
    write_json(m0_dir / "baseline_manifest.json", manifest)
    print(json.dumps({"total_queries": manifest["total_queries"], "baseline_v10_raw_sha256": manifest["baseline_v10_raw_sha256"]}, indent=2))


if __name__ == "__main__":
    main()
