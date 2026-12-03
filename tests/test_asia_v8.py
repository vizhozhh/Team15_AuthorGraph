"""Tests for v8 parallel tracks: Branch A (Kaggle importer ZIP fixtures), Branch B (HTML/table fixtures), Branch C (demo QA)."""
from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from pathlib import Path
from zipfile import ZipFile

import pytest

from kaggle_qwen35.btl_runner import CHECKPOINT_SCHEMA, json_digest
from research_graph.experiment_evidence import extract_experiment_events, parse_html_experiment_blocks
from scripts.import_kaggle_qwen35 import import_kaggle_results


def _make_fake_kaggle_zips(tmp_path: Path, mutate=None):
    in_zip = Path("kaggle_qwen35/btl_qwen35_inputs.zip")
    with ZipFile(in_zip) as zf:
        in_manifest_sha = hashlib.sha256(zf.read("manifest.json")).hexdigest()
        dev_rows = [json.loads(ln) for ln in zf.read("scier/dev.jsonl").decode("utf-8").splitlines()[:2]]

    # Build matching stable IDs for first 2 dev sentences
    from kaggle_qwen35.btl_eval import load_scier
    with ZipFile(in_zip) as zf:
        tmp_scier = tmp_path / "scier_extract"
        tmp_scier.mkdir()
        (tmp_scier / "dev.jsonl").write_bytes(zf.read("scier/dev.jsonl"))
        loaded_dev = load_scier(tmp_scier, "dev")[:2]

    ids = [r["id"] for r in loaded_dev]
    cfg = {"input_manifest_sha256": in_manifest_sha, "model": "Qwen/Qwen3.5-9B", "split": "dev"}
    sig = json_digest(cfg)

    pred_lines = [
        {"id": ids[0], "prediction": {"entities": [], "relations": []}},
        {"id": ids[1], "prediction": {"entities": [], "relations": []}},
    ]
    ckpt = {
        "schema": CHECKPOINT_SCHEMA,
        "signature": sig,
        "config": cfg,
        "records": {
            f"scier_dev/{ids[0]}": {"status": "valid", "text_hash": hashlib.sha256(loaded_dev[0]["text"].encode()).hexdigest(), "prediction": pred_lines[0]["prediction"]},
            f"scier_dev/{ids[1]}": {"status": "pending"},
        },
    }
    pred_bytes = ("\n".join(json.dumps(r) for r in pred_lines) + "\n").encode("utf-8")
    ckpt_bytes = json.dumps(ckpt).encode("utf-8")

    run_manifest = {
        "model": {"model_id": "Qwen/Qwen3.5-9B", "params": "9B"},
        "tasks": {"scier_dev": {"split": "dev", "selected_ids": ids, "predictions_file": "predictions_scier_dev.jsonl"}},
        "outputs": {
            "predictions_scier_dev.jsonl": hashlib.sha256(pred_bytes).hexdigest(),
            "checkpoint.json": hashlib.sha256(ckpt_bytes).hexdigest(),
        },
    }
    res_zip = tmp_path / "results.zip"
    files = {
        "run_manifest.json": json.dumps(run_manifest).encode("utf-8"),
        "checkpoint.json": ckpt_bytes,
        "predictions_scier_dev.jsonl": pred_bytes,
    }
    if mutate:
        mutate(files, loaded_dev, ids, run_manifest, ckpt)
    with ZipFile(res_zip, "w") as zf:
        for k, v in files.items():
            zf.writestr(k, v)
    return in_zip, res_zip


def test_branch_a_kaggle_importer_valid_empty_pending_and_determinism(tmp_path):
    in_zip, res_zip = _make_fake_kaggle_zips(tmp_path)
    out1 = tmp_path / "out1"
    out2 = tmp_path / "out2"
    a1 = import_kaggle_results(in_zip, res_zip, out1)
    a2 = import_kaggle_results(in_zip, res_zip, out2)
    assert a1["splits"]["scier_dev"]["status_counts"] == {"valid": 1, "pending": 1}
    assert (out1 / "evaluation_scier_recomputed.json").read_text() == (out2 / "evaluation_scier_recomputed.json").read_text()


def test_branch_a_kaggle_importer_rejects_corrupt_zips(tmp_path):
    # 1. Missing member
    def m_missing(files, *_):
        files.pop("checkpoint.json")
    in_zip, rz = _make_fake_kaggle_zips(tmp_path / "m1", m_missing) if False else (None, None)
    (tmp_path / "c1").mkdir()
    in_zip, rz = _make_fake_kaggle_zips(tmp_path / "c1", m_missing)
    with pytest.raises(ValueError, match="thiếu|Thiếu"):
        import_kaggle_results(in_zip, rz, tmp_path / "o1")

    # 2. 1-byte hash mismatch
    def m_hash(files, *_):
        files["predictions_scier_dev.jsonl"] += b" "
    (tmp_path / "c2").mkdir()
    in_zip, rz = _make_fake_kaggle_zips(tmp_path / "c2", m_hash)
    with pytest.raises(ValueError, match="SHA-256"):
        import_kaggle_results(in_zip, rz, tmp_path / "o2")

    # 3. Path traversal
    def m_trav(files, *_):
        files["../evil.txt"] = b"x"
    (tmp_path / "c3").mkdir()
    in_zip, rz = _make_fake_kaggle_zips(tmp_path / "c3", m_trav)
    with pytest.raises(ValueError, match="không an toàn"):
        import_kaggle_results(in_zip, rz, tmp_path / "o3")

    # 4. Wrong ID set with same line count
    def m_ids(files, loaded_dev, ids, run_manifest, ckpt):
        bad_lines = [{"id": ids[0], "prediction": {"entities": [], "relations": []}}, {"id": "wrong:id", "prediction": {"entities": [], "relations": []}}]
        b = ("\n".join(json.dumps(r) for r in bad_lines) + "\n").encode()
        files["predictions_scier_dev.jsonl"] = b
        run_manifest["outputs"]["predictions_scier_dev.jsonl"] = hashlib.sha256(b).hexdigest()
        files["run_manifest.json"] = json.dumps(run_manifest).encode()
    (tmp_path / "c4").mkdir()
    in_zip, rz = _make_fake_kaggle_zips(tmp_path / "c4", m_ids)
    with pytest.raises(ValueError, match="không khớp selected_ids"):
        import_kaggle_results(in_zip, rz, tmp_path / "o4")

    # 5. Bad Unicode offset -> marked invalid
    def m_unicode(files, loaded_dev, ids, run_manifest, ckpt):
        txt = loaded_dev[0]["text"]
        pred = {"entities": [{"id": "m1", "type": "Method", "text": "WRONG", "start": 0, "end": 5}], "relations": []}
        bad_lines = [{"id": ids[0], "prediction": pred}, {"id": ids[1], "prediction": {"entities": [], "relations": []}}]
        b = ("\n".join(json.dumps(r) for r in bad_lines) + "\n").encode()
        files["predictions_scier_dev.jsonl"] = b
        run_manifest["outputs"]["predictions_scier_dev.jsonl"] = hashlib.sha256(b).hexdigest()
        files["run_manifest.json"] = json.dumps(run_manifest).encode()
    (tmp_path / "c5").mkdir()
    in_zip, rz = _make_fake_kaggle_zips(tmp_path / "c5", m_unicode)
    audit = import_kaggle_results(in_zip, rz, tmp_path / "o5")
    assert audit["splits"]["scier_dev"]["status_counts"]["invalid"] == 1


def test_branch_b_unifier_survey_and_2x2_fixtures():
    unifier_html = """
    <html><body>
      <h2>3 Experiments</h2>
      <p>We evaluate UnifieR on BEIR, while BERT-base is trained on WikiText-103 and evaluated on MS-MARCO Dev.</p>
      <table>
        <caption>Table 5: UnifieR warmup results on MS-MARCO Dev</caption>
        <thead><tr><th rowspan="2">Method</th><th colspan="2">MS-MARCO Dev</th></tr><tr><th>MRR@10</th><th>R@1000</th></tr></thead>
        <tbody><tr><td>UnifieR</td><td>0.391</td><td>0.978</td></tr></tbody>
      </table>
    </body></html>"""
    blocks = parse_html_experiment_blocks(unifier_html, "2205.11194v2", "https://arxiv.org/html/2205.11194v2", "abc", "v2")
    events, reviews = extract_experiment_events(blocks, "2205.11194v2", "v2", proposed_method="UnifieR")
    accepted_pairs = {(e["method_id"], e["dataset_id"]) for e in events}
    assert ("UnifieR", "BEIR") in accepted_pairs
    assert ("UnifieR", "MS-MARCO") in accepted_pairs
    assert ("UnifieR", "WikiText-103") not in accepted_pairs
    assert any(r["rejection_reason"] == "trained_on_only" for r in reviews)

    survey_html = """
    <html><body>
      <h2>4 Literature Survey</h2>
      <table>
        <caption>Table 2: Comparison of prior work reported in existing literature</caption>
        <thead><tr><th>Method</th><th>MovieLens</th></tr></thead>
        <tbody><tr><td>LightGCN</td><td>0.089</td></tr></tbody>
      </table>
    </body></html>"""
    s_blocks = parse_html_experiment_blocks(survey_html, "2206.02631v4", "https://arxiv.org/html/2206.02631v4", "def", "v4")
    s_events, s_reviews = extract_experiment_events(s_blocks, "2206.02631v4", "v4")
    assert len(s_events) == 0
    assert any(r["rejection_reason"] == "survey_or_prior_work_table" for r in s_reviews)


def test_branch_c_corrupt_openalex_cache_rejected(tmp_path):
    bad_cache = tmp_path / "bad_cache.json"
    bad_cache.write_text(json.dumps({"sha256": "0" * 64, "works": [{"id": "W1"}]}), encoding="utf-8")
    proc = subprocess.run(
        [sys.executable, "-m", "scripts.build_openalex_v7", "--cache", str(bad_cache), "--output", str(tmp_path / "out")],
        capture_output=True, text=True,
    )
    assert proc.returncode != 0
    assert "SHA-256" in proc.stderr or "hỏng" in proc.stderr
