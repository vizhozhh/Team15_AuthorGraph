"""Bước 0 for v13: capture baseline manifest and 4 red probes into results/research_asia/v13/graphrag/."""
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
    v13_dir = Path("results/research_asia/v13/graphrag")
    audit_dir = v13_dir / "audit"
    audit_dir.mkdir(parents=True, exist_ok=True)

    g_v5 = load_graph("results/research_asia/v5/collab/knowledge_graph.json.gz")
    man_v12 = Path("results/research_asia/v12/graphrag/experiment_evidence/experiment_manifest.json")
    led_v12 = Path("results/research_asia/v12/graphrag/experiment_evidence/experiment_events.jsonl")
    blk_v12 = Path("results/research_asia/v12/graphrag/experiment_evidence/blocks.jsonl")

    before = []
    # Probe 1: Manifest = []
    with tempfile.TemporaryDirectory() as td:
        p_arr = Path(td) / "arr_manifest.json"
        p_arr.write_text("[]", encoding="utf-8")
        try:
            r = GraphRAG(g_v5, experiment_manifest=p_arr)
            before.append({"probe": "P1_array_manifest", "status": r.experiment_layer_status})
        except Exception as exc:
            before.append({"probe": "P1_array_manifest", "error": f"{type(exc).__name__}: {exc}"})

        # Probe 2: Fake DOM/cell S5.FAKE/r9999:c9999 with recomputed hash
        evs = [json.loads(l) for l in led_v12.read_text().splitlines() if l.strip()]
        for e in evs:
            if e["paper_id"] == "2407.10112" and e.get("method_id") == "EmerG" and e.get("dataset_id") == "Taobao":
                e["evidence"][0]["dom_id"] = "S5.FAKE"
                e["evidence"][0]["cell_id"] = "r9999:c9999"
        fake_led = Path(td) / "fake_led.jsonl"
        fake_led.write_text("\n".join(json.dumps(e, ensure_ascii=False) for e in evs) + "\n", encoding="utf-8")
        fake_man = Path(td) / "fake_man.json"
        mobj = json.loads(man_v12.read_text())
        mobj["ledger_path"] = str(fake_led)
        mobj["ledger_sha256"] = _sha256(fake_led)
        mobj["blocks_path"] = str(blk_v12.resolve())
        fake_man.write_text(json.dumps(mobj), encoding="utf-8")
        r_fake = GraphRAG(g_v5, experiment_manifest=fake_man)
        ans_fake = r_fake.answer("EmerG trên Taobao")
        before.append({"probe": "P2_fake_dom_cell", "layer_status": r_fake.experiment_layer_status, "dom_id": (ans_fake.get("experiment_events") or [{}])[0].get("evidence", [{}])[0].get("dom_id")})

        # Probe 3: Empty ledger + EmerG trên Taobao falls back to generic search or returns 0
        empty_led = Path(td) / "empty.jsonl"
        empty_led.write_text("", encoding="utf-8")
        empty_man = Path(td) / "empty_man.json"
        m2 = json.loads(man_v12.read_text())
        m2["ledger_path"] = str(empty_led)
        m2["ledger_sha256"] = _sha256(empty_led)
        m2["blocks_path"] = str(blk_v12.resolve())
        empty_man.write_text(json.dumps(m2), encoding="utf-8")
        r_emp = GraphRAG(g_v5, experiment_manifest=empty_man)
        ans_emp = r_emp.answer("EmerG trên Taobao")
        before.append({"probe": "P3_empty_ledger", "layer_status": r_emp.experiment_layer_status, "mode": ans_emp.get("mode"), "sources": len(ans_emp.get("sources", []))})

    with (audit_dir / "before.jsonl").open("w", encoding="utf-8") as fh:
        for row in before:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")

    kaggle_zips = sorted(str(p) for p in Path("kaggle_qwen35").glob("*.zip"))
    manifest = {
        "git_head": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        "python_version": subprocess.check_output([".venv/bin/python", "--version"], text=True).strip(),
        "v5_kg_sha256": _sha256("results/research_asia/v5/collab/knowledge_graph.json.gz"),
        "v7_kg_sha256": _sha256("results/research_asia/v7/openalex/cs_ir/knowledge_graph.json.gz"),
        "openalex_cache_sha256": _sha256("results/research_asia/v6/openalex/works_cache.json"),
        "v12_manifest_sha256": _sha256(man_v12),
        "v12_ledger_sha256": _sha256(led_v12),
        "v12_blocks_sha256": _sha256(blk_v12),
        "kaggle_input_zips": {p: _sha256(p) for p in kaggle_zips},
    }
    write_json(v13_dir / "baseline_manifest.json", manifest)
    print(json.dumps({"probes": before, "python": manifest["python_version"]}, indent=2))


if __name__ == "__main__":
    main()
