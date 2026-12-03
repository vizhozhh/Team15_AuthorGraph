"""Regression and acceptance tests for v13 (P0-A, P0-B, P1, P2)."""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from zipfile import ZipFile

import pytest

from kaggle_qwen35.btl_eval import load_asia, load_scier
from kaggle_qwen35.btl_runner import CHECKPOINT_SCHEMA, json_digest
from research_graph.knowledge import load_graph
from research_graph.rag import GraphRAG
from scripts.import_kaggle_qwen35 import import_kaggle_results


@pytest.fixture(scope="module")
def g_v5():
    return load_graph("results/research_asia/v5/collab/knowledge_graph.json.gz")


@pytest.fixture(scope="module")
def g_v7():
    return load_graph("results/research_asia/v7/openalex/cs_ir/knowledge_graph.json.gz")


def test_p0a_manifest_schema_cell_grounding_and_empty_ledger(g_v5, tmp_path):
    # 1. Array manifest [] -> invalid, no AttributeError
    arr_man = tmp_path / "arr.json"
    arr_man.write_text("[]", encoding="utf-8")
    r_arr = GraphRAG(g_v5, experiment_manifest=arr_man)
    assert r_arr.experiment_layer_status == "invalid"
    assert r_arr.answer("Xu hướng cs.IR năm 2024?")["category_trends"]["recent_papers"] == 55

    # 2. Missing SHA in manifest -> invalid
    man_v12 = json.loads(Path("results/research_asia/v12/graphrag/experiment_evidence/experiment_manifest.json").read_text())
    no_sha = {k: v for k, v in man_v12.items() if k != "ledger_sha256"}
    no_sha_path = tmp_path / "no_sha.json"
    no_sha_path.write_text(json.dumps(no_sha), encoding="utf-8")
    assert GraphRAG(g_v5, experiment_manifest=no_sha_path).experiment_layer_status == "invalid"

    # 3. Fake DOM/cell S5.FAKE/r9999:c9999 with recomputed SHA -> event rejected
    led_orig = Path("results/research_asia/v12/graphrag/experiment_evidence/experiment_events.jsonl")
    blk_orig = Path("results/research_asia/v12/graphrag/experiment_evidence/blocks.jsonl")
    evs = [json.loads(l) for l in led_orig.read_text().splitlines() if l.strip()]
    for e in evs:
        if e["paper_id"] == "2407.10112" and e.get("method_id") == "EmerG" and e.get("dataset_id") == "Taobao":
            e["evidence"][0]["dom_id"] = "S5.FAKE"
            e["evidence"][0]["cell_id"] = "r9999:c9999"
    fake_led = tmp_path / "fake_led.jsonl"
    fake_led.write_text("\n".join(json.dumps(e, ensure_ascii=False) for e in evs) + "\n", encoding="utf-8")
    fake_man = tmp_path / "fake_man.json"
    m_fake = dict(man_v12)
    m_fake["ledger_path"] = str(fake_led)
    m_fake["ledger_sha256"] = hashlib.sha256(fake_led.read_bytes()).hexdigest()
    m_fake["blocks_path"] = str(blk_orig.resolve())
    fake_man.write_text(json.dumps(m_fake), encoding="utf-8")
    r_fake = GraphRAG(g_v5, experiment_manifest=fake_man)
    assert not any(
        e["paper_id"] == "2407.10112" and e.get("method_id") == "EmerG" and e.get("dataset_id") == "Taobao"
        for e in r_fake.all_verified_exp_events
    )

    # 4. Empty valid ledger -> empty_valid, EmerG trên Taobao returns insufficient_evidence
    emp_led = tmp_path / "empty.jsonl"
    emp_led.write_text("", encoding="utf-8")
    emp_man = tmp_path / "emp_man.json"
    m_emp = dict(man_v12)
    m_emp["ledger_path"] = str(emp_led)
    m_emp["ledger_sha256"] = hashlib.sha256(emp_led.read_bytes()).hexdigest()
    m_emp["blocks_path"] = str(blk_orig.resolve())
    emp_man.write_text(json.dumps(m_emp), encoding="utf-8")
    r_emp = GraphRAG(g_v5, experiment_manifest=emp_man)
    assert r_emp.experiment_layer_status == "empty_valid"
    ans_emp = r_emp.answer("EmerG trên Taobao")
    assert ans_emp["mode"] == "insufficient_evidence" and ans_emp["sources"] == []
    assert r_emp.answer("Xu hướng cs.IR năm 2024?")["category_trends"]["recent_papers"] == 55


def test_p0a_streamlit_apptest_cache_invalidation_same_session(tmp_path):
    from streamlit.testing.v1 import AppTest

    bundle_dir = tmp_path / "bundle"
    bundle_dir.mkdir()
    src_dir = Path("results/research_asia/v12/graphrag/experiment_evidence")
    for fname in ("experiment_manifest.json", "experiment_events.jsonl", "blocks.jsonl"):
        shutil.copy2(src_dir / fname, bundle_dir / fname)
    man_path = bundle_dir / "experiment_manifest.json"
    led_path = bundle_dir / "experiment_events.jsonl"
    orig_led_bytes = led_path.read_bytes()

    old_out = os.environ.get("RESEARCH_OUTPUT")
    old_man = os.environ.get("RESEARCH_EXPERIMENT_MANIFEST")
    os.environ["RESEARCH_OUTPUT"] = str(Path("results/research_asia/v5/collab").resolve())
    os.environ["RESEARCH_EXPERIMENT_MANIFEST"] = str(man_path.resolve())
    try:
        at = AppTest.from_file(str(Path("app.py").resolve()), default_timeout=25)
        at.run()
        assert not at.exception
        q_box = next(ti for ti in at.text_input if "Câu hỏi" in ti.label)
        submit_btn = next(b for b in at.button if "Phân tích" in b.label)
        q_box.set_value("EmerG đánh giá trên Taobao như thế nào?").run()
        submit_btn.click().run()
        assert at.session_state["rag_answer"]["experiment_layer_status"] == "loaded"
        assert len(at.session_state["rag_answer"]["experiment_events"]) >= 1

        # Mutate ledger by appending a newline while keeping manifest unchanged
        led_path.write_bytes(orig_led_bytes + b"\n")
        at.run()
        # Re-submitting now reports hash_mismatch and 0 events
        submit_btn = next(b for b in at.button if "Phân tích" in b.label)
        submit_btn.click().run()
        assert at.session_state["rag_answer"]["experiment_layer_status"] == "hash_mismatch"
        assert len(at.session_state["rag_answer"].get("experiment_events") or []) == 0

        # Restore valid bundle
        led_path.write_bytes(orig_led_bytes)
        submit_btn = next(b for b in at.button if "Phân tích" in b.label)
        submit_btn.click().run()
        assert at.session_state["rag_answer"]["experiment_layer_status"] == "loaded"
        assert len(at.session_state["rag_answer"]["experiment_events"]) >= 1
    finally:
        if old_out is None:
            os.environ.pop("RESEARCH_OUTPUT", None)
        else:
            os.environ["RESEARCH_OUTPUT"] = old_out
        if old_man is None:
            os.environ.pop("RESEARCH_EXPERIMENT_MANIFEST", None)
        else:
            os.environ["RESEARCH_EXPERIMENT_MANIFEST"] = old_man


def test_p0b_kaggle_zip_importer_notebook_contract(tmp_path):
    in_zips = sorted(Path("kaggle_qwen35").glob("*.zip"))
    if not in_zips:
        pytest.skip("No Kaggle input ZIP found")
    in_zip = in_zips[0]

    with ZipFile(in_zip) as zf:
        in_man_sha = hashlib.sha256(zf.read("manifest.json")).hexdigest()
        ext_dir = tmp_path / "in_ext"
        zf.extractall(ext_dir)
    test_rows = load_scier(ext_dir / "scier", "test")
    asia_rows = load_asia(ext_dir)

    r_test = test_rows[0]
    r_pend = test_rows[1]
    r_asia = next(r for r in asia_rows if "ImageNet" in r["fields"].get("abstract", "") or "MovieLens" in r["fields"].get("abstract", "") or r["fields"].get("abstract", ""))
    # Build valid empty-list Asia record and a pending SciER record
    cfg = {"input_manifest_sha256": in_man_sha, "mode": "cpu_fixture"}
    sig = json_digest(cfg)
    ckpt = {
        "schema": CHECKPOINT_SCHEMA,
        "signature": sig,
        "config": cfg,
        "records": {
            f"scier/{r_test['id']}": {"status": "valid"},
            f"scier/{r_pend['id']}": {"status": "pending"},
            f"asia/{r_asia['id']}": {"status": "valid"},
        },
    }
    pred_test = "\n".join([
        json.dumps({"id": r_test["id"], "prediction": {"entities": [], "relations": []}}),
        json.dumps({"id": r_pend["id"], "prediction": {"entities": [], "relations": []}}),
    ]) + "\n"
    pred_asia = json.dumps({"id": r_asia["id"], "prediction": []}) + "\n"

    res_zip = tmp_path / "btl_qwen35_results.zip"
    files = {
        "checkpoint.json": json.dumps(ckpt).encode("utf-8"),
        "predictions_test.jsonl": pred_test.encode("utf-8"),
        "predictions_asia84.jsonl": pred_asia.encode("utf-8"),
    }
    run_man = {
        "schema": "btl-qwen35-results-v1",
        "model": {"model_id": "Qwen3.5-9B-CPU-Fixture"},
        "config": cfg,
        "checkpoint_signature": sig,
        "selected_ids": {"test": [r_test["id"], r_pend["id"]], "asia84": [r_asia["id"]]},
        "outputs": {k: hashlib.sha256(v).hexdigest() for k, v in files.items()},
    }
    with ZipFile(res_zip, "w") as zf:
        for k, v in files.items():
            zf.writestr(k, v)
        zf.writestr("run_manifest.json", json.dumps(run_man))

    out_dir = tmp_path / "imported"
    audit = import_kaggle_results(in_zip, res_zip, out_dir)
    assert set(audit["splits"]) == {"scier_test", "asia"}
    assert audit["splits"]["scier_test"]["status_counts"]["valid"] == 1
    assert audit["splits"]["scier_test"]["status_counts"]["pending"] == 1
    assert audit["splits"]["asia"]["status_counts"]["valid"] == 1
    csv_lines = (out_dir / "comparison.csv").read_text(encoding="utf-8").splitlines()
    assert len(csv_lines) >= 4


def test_p2_portable_space_path_and_five_cli_parity(tmp_path):
    space_dir = tmp_path / "demo copy with spaces"
    (space_dir / "v5").mkdir(parents=True)
    (space_dir / "v7").mkdir(parents=True)
    shutil.copy2("results/research_asia/v5/collab/knowledge_graph.json.gz", space_dir / "v5/knowledge_graph.json.gz")
    shutil.copy2("results/research_asia/v7/openalex/cs_ir/knowledge_graph.json.gz", space_dir / "v7/knowledge_graph.json.gz")
    man_abs = Path("results/research_asia/v12/graphrag/experiment_evidence/experiment_manifest.json").resolve()

    # Run from a different CWD inside path with spaces
    p1 = subprocess.run(
        [sys.executable, "-m", "research_graph", "--output", str(space_dir / "v7"), "ask", "Xu hướng T10203 năm 2024?", "--max-hops", "2"],
        cwd=str(space_dir), env={**os.environ, "PYTHONPATH": str(Path.cwd())}, capture_output=True, text=True,
    )
    assert p1.returncode == 0
    j1 = json.loads((space_dir / "v7/last_answer.json").read_text())
    assert j1["openalex_trends"]["recent_papers"] == 44 and j1["openalex_trends"]["recent_matched"] == 55 and len(j1["paths"]) == 0

    p2 = subprocess.run(
        [sys.executable, "-m", "research_graph", "--output", str(space_dir / "v5"), "ask", "EmerG đánh giá trên Taobao như thế nào?", "--experiment-manifest", str(man_abs)],
        cwd=str(space_dir), env={**os.environ, "PYTHONPATH": str(Path.cwd())}, capture_output=True, text=True,
    )
    assert p2.returncode == 0
    j2 = json.loads((space_dir / "v5/last_answer.json").read_text())
    assert j2["experiment_layer_status"] == "loaded" and j2["sources"][0]["paper_id"] == "2407.10112"
