"""Bước 0 for v14: capture baseline manifest and 4 red probes (audit/before.jsonl)."""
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
    v14_dir = Path("results/research_asia/v14/graphrag")
    audit_dir = v14_dir / "audit"
    audit_dir.mkdir(parents=True, exist_ok=True)

    g_v5 = load_graph("results/research_asia/v5/collab/knowledge_graph.json.gz")
    man_v12 = Path("results/research_asia/v12/graphrag/experiment_evidence/experiment_manifest.json")
    led_v12 = Path("results/research_asia/v12/graphrag/experiment_evidence/experiment_events.jsonl")
    blk_v12 = Path("results/research_asia/v12/graphrag/experiment_evidence/blocks.jsonl")

    before = []
    with tempfile.TemporaryDirectory() as td:
        # B1: Tamper dataset_id EmerG->Taobao to ImageNet while keeping S5.T1/r41:c1 and recomputing ledger_sha256
        evs = [json.loads(l) for l in led_v12.read_text().splitlines() if l.strip()]
        for e in evs:
            if e["paper_id"] == "2407.10112" and e.get("method_id") == "EmerG" and e.get("dataset_id") == "Taobao":
                e["dataset_id"] = "ImageNet"
        b1_led = Path(td) / "b1_led.jsonl"
        b1_led.write_text("\n".join(json.dumps(e, ensure_ascii=False) for e in evs) + "\n", encoding="utf-8")
        b1_man = Path(td) / "b1_man.json"
        m1 = json.loads(man_v12.read_text())
        m1["ledger_path"] = str(b1_led)
        m1["ledger_sha256"] = _sha256(b1_led)
        m1["blocks_path"] = str(blk_v12.resolve())
        b1_man.write_text(json.dumps(m1), encoding="utf-8")
        r1 = GraphRAG(g_v5, experiment_manifest=b1_man)
        a1 = r1.answer("EmerG đánh giá trên ImageNet")
        before.append({"probe": "B1_tampered_dataset_id", "mode": a1.get("mode"), "sources": [s["paper_id"] for s in a1.get("sources", [])], "layer_status": r1.experiment_layer_status})

        # B2: Empty blocks.jsonl with valid hash + non-empty ledger
        b2_blk = Path(td) / "b2_blocks.jsonl"
        b2_blk.write_text("", encoding="utf-8")
        b2_man = Path(td) / "b2_man.json"
        m2 = json.loads(man_v12.read_text())
        m2["ledger_path"] = str(led_v12.resolve())
        m2["blocks_path"] = str(b2_blk)
        m2["blocks_sha256"] = _sha256(b2_blk)
        b2_man.write_text(json.dumps(m2), encoding="utf-8")
        r2 = GraphRAG(g_v5, experiment_manifest=b2_man)
        before.append({"probe": "B2_empty_blocks_nonempty_ledger", "layer_status": r2.experiment_layer_status, "events_loaded": len(r2.all_verified_exp_events)})

    # B3 & B4 on normal v12 bundle
    r_norm = GraphRAG(g_v5, experiment_manifest=man_v12)
    a3 = r_norm.answer("Bài 2407.10112 có huấn luyện EmerG trên Taobao không?")
    a4 = r_norm.answer("Bài 2407.10112 đánh giá Taobao trên EmerG phải không?")
    a_pos = r_norm.answer("EmerG đánh giá trên Taobao như thế nào?")
    before.append({"probe": "B3_pid_trained_on", "mode": a3.get("mode"), "intent": (a3.get("query_plan") or {}).get("intent"), "sources": [s["paper_id"] for s in a3.get("sources", [])]})
    before.append({"probe": "B4_pid_reversed_role", "mode": a4.get("mode"), "intent": (a4.get("query_plan") or {}).get("intent"), "sources": [s["paper_id"] for s in a4.get("sources", [])]})
    before.append({"probe": "POS_emerg_taobao", "mode": a_pos.get("mode"), "sources": [s["paper_id"] for s in a_pos.get("sources", [])], "event_id": (a_pos.get("experiment_events") or [{}])[0].get("event_id")})

    with (audit_dir / "before.jsonl").open("w", encoding="utf-8") as fh:
        for row in before:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")

    manifest = {
        "git_head": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        "python_version": subprocess.check_output([".venv/bin/python", "--version"], text=True).strip(),
        "v5_kg_sha256": _sha256("results/research_asia/v5/collab/knowledge_graph.json.gz"),
        "v7_kg_sha256": _sha256("results/research_asia/v7/openalex/cs_ir/knowledge_graph.json.gz"),
        "v12_manifest_sha256": _sha256(man_v12),
        "v12_ledger_sha256": _sha256(led_v12),
        "v12_blocks_sha256": _sha256(blk_v12),
        "v13_lxml_summary_sha256": _sha256("results/research_asia/v13/graphrag/experiment_evidence/lxml_eval_summary.json"),
    }
    write_json(v14_dir / "baseline_manifest.json", manifest)
    print(json.dumps(before, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
