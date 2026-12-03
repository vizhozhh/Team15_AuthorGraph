"""M0 baseline lock for v10: capture full v9 outputs on all 80 queries and lock hashes."""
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
    m0_dir = Path("results/research_asia/v10/graphrag/m0")
    m0_dir.mkdir(parents=True, exist_ok=True)

    cases_path = Path("results/research_asia/v9/graphrag/benchmark/cases_v9.json")
    cases = json.loads(cases_path.read_text(encoding="utf-8"))["cases"]

    g_v5 = load_graph("results/research_asia/v5/collab/knowledge_graph.json.gz")
    g_v7 = load_graph("results/research_asia/v7/openalex/cs_ir/knowledge_graph.json.gz")
    rag_v5 = GraphRAG(g_v5)
    rag_v7 = GraphRAG(g_v7)

    raw_path = m0_dir / "baseline_v9_raw.jsonl"
    with raw_path.open("w", encoding="utf-8") as fh:
        for c in cases:
            rag = rag_v7 if c["snapshot"] == "v7" else rag_v5
            res = rag.answer(c["question"], **c.get("params", {}))
            record = {
                "case_id": c["case_id"],
                "group_id": c["group_id"],
                "intent": c["intent"],
                "split": c["split"],
                "snapshot": c["snapshot"],
                "question": c["question"],
                "params": c.get("params", {}),
                "response": res,
            }
            fh.write(json.dumps(record, ensure_ascii=False) + "\n")

    git_head = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    tracked_dirty = [
        "research_graph/rag.py",
        "research_graph/arxiv_categories.py",
        "research_graph/openalex_topics.py",
        "research_graph/experiment_evidence.py",
        "scripts/build_openalex_v7.py",
        "scripts/run_experiment_evidence.py",
        "app.py",
        "tests/test_asia_v9.py",
    ]
    manifest = {
        "git_head": git_head,
        "v5_kg_sha256": _sha256("results/research_asia/v5/collab/knowledge_graph.json.gz"),
        "v7_kg_sha256": _sha256("results/research_asia/v7/openalex/cs_ir/knowledge_graph.json.gz"),
        "cases_v9_sha256": _sha256(cases_path),
        "baseline_v9_raw_sha256": _sha256(raw_path),
        "code_sha256": {p: _sha256(p) for p in tracked_dirty if Path(p).exists()},
        "total_queries": len(cases),
    }
    write_json(m0_dir / "baseline_manifest.json", manifest)
    print(json.dumps({"total_queries": len(cases), "baseline_v9_raw_sha256": manifest["baseline_v9_raw_sha256"]}, indent=2))


if __name__ == "__main__":
    main()
