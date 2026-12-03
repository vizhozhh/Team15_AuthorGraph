"""Bước 0 for v15: freeze v14 code/data hashes and capture 4 red probes in audit/before.jsonl."""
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
    v15_dir = Path("results/research_asia/v15/graphrag")
    audit_dir = v15_dir / "audit"
    audit_dir.mkdir(parents=True, exist_ok=True)

    g_v5 = load_graph("results/research_asia/v5/collab/knowledge_graph.json.gz")
    man_v12 = Path("results/research_asia/v12/graphrag/experiment_evidence/experiment_manifest.json")
    led_v12 = Path("results/research_asia/v12/graphrag/experiment_evidence/experiment_events.jsonl")
    blk_v12 = Path("results/research_asia/v12/graphrag/experiment_evidence/blocks.jsonl")

    before = []
    # P1: Change dataset_id Taobao -> MovieLens on r41:c1 and recompute ledger_sha256
    with tempfile.TemporaryDirectory() as td:
        evs = [json.loads(l) for l in led_v12.read_text().splitlines() if l.strip()]
        for e in evs:
            if e["paper_id"] == "2407.10112" and e.get("method_id") == "EmerG" and e.get("dataset_id") == "Taobao":
                e["dataset_id"] = "MovieLens"
        p1_led = Path(td) / "p1_led.jsonl"
        p1_led.write_text("\n".join(json.dumps(e, ensure_ascii=False) for e in evs) + "\n", encoding="utf-8")
        p1_man = Path(td) / "p1_man.json"
        m1 = json.loads(man_v12.read_text())
        m1["ledger_path"] = str(p1_led)
        m1["ledger_sha256"] = _sha256(p1_led)
        m1["blocks_path"] = str(blk_v12.resolve())
        p1_man.write_text(json.dumps(m1), encoding="utf-8")
        r1 = GraphRAG(g_v5, experiment_manifest=p1_man)
        ml_evs = [e for e in r1.all_verified_exp_events if e["paper_id"] == "2407.10112" and e.get("method_id") == "EmerG" and e.get("dataset_id") == "MovieLens"]
        before.append({"probe": "P1_taobao_to_movielens_r41", "layer_status": r1.experiment_layer_status, "movielens_events_on_2407": len(ml_evs), "cell_ids": [e["evidence"][0].get("cell_id") for e in ml_evs]})

    r_norm = GraphRAG(g_v5, experiment_manifest=man_v12)
    a2 = r_norm.answer("Bài 2407.10112 đánh giá EmerG trên Taobao theo F1 cold-start thế nào?")
    before.append({"probe": "P2_f1_asks_returns_auc", "mode": a2.get("mode"), "cell_values": [e["evidence"][0].get("cell_value") for e in (a2.get("experiment_events") or [])]})

    a3 = r_norm.answer("EmerG trên Taobao và DeepFM trên MovieLens")
    before.append({"probe": "P3_two_pairs_cross_product", "mode": a3.get("mode"), "pairs": [(e.get("method_id"), e.get("dataset_id")) for e in (a3.get("experiment_events") or [])]})

    a4 = r_norm.answer("Trên Taobao, EmerG được đánh giá thế nào?")
    before.append({"probe": "P4_prepositional_positive", "mode": a4.get("mode"), "intent": (a4.get("query_plan") or {}).get("intent")})

    with (audit_dir / "before.jsonl").open("w", encoding="utf-8") as fh:
        for row in before:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")

    code_files = [
        "research_graph/rag.py",
        "research_graph/experiment_evidence.py",
        "scripts/run_experiment_evidence.py",
        "scripts/run_v14_html_eval.py",
        "app.py",
    ]
    manifest = {
        "git_head": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        "python_version": subprocess.check_output([".venv/bin/python", "--version"], text=True).strip(),
        "v5_kg_sha256": _sha256("results/research_asia/v5/collab/knowledge_graph.json.gz"),
        "v7_kg_sha256": _sha256("results/research_asia/v7/openalex/cs_ir/knowledge_graph.json.gz"),
        "v12_manifest_sha256": _sha256(man_v12),
        "v12_ledger_sha256": _sha256(led_v12),
        "v12_blocks_sha256": _sha256(blk_v12),
        "v14_code_sha256": {p: _sha256(p) for p in code_files if Path(p).exists()},
    }
    write_json(v15_dir / "baseline_manifest.json", manifest)
    print(json.dumps(before, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
