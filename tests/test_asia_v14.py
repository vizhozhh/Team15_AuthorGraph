"""Regression and acceptance tests for GraphRAG v14 (P0-A, P0-B, Kaggle, P2)."""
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
from scripts.run_v14_html_eval import build_strict_lxml_oracle, run_single_field_mutations


@pytest.fixture(scope="module")
def g_v5():
    return load_graph("results/research_asia/v5/collab/knowledge_graph.json.gz")


@pytest.fixture(scope="module")
def g_v7():
    return load_graph("results/research_asia/v7/openalex/cs_ir/knowledge_graph.json.gz")


def test_p0b_red_cases_dataset_tamper_empty_blocks_and_pid_predicates(g_v5, g_v7, tmp_path):
    man_v12 = Path("results/research_asia/v12/graphrag/experiment_evidence/experiment_manifest.json")
    led_v12 = Path("results/research_asia/v12/graphrag/experiment_evidence/experiment_events.jsonl")
    blk_v12 = Path("results/research_asia/v12/graphrag/experiment_evidence/blocks.jsonl")

    # B1: Tampered dataset_id (Taobao -> ImageNet on S5.T1/r41:c1) with recomputed ledger_sha256 -> rejected
    evs = [json.loads(l) for l in led_v12.read_text().splitlines() if l.strip()]
    for e in evs:
        if e["paper_id"] == "2407.10112" and e.get("method_id") == "EmerG" and e.get("dataset_id") == "Taobao":
            e["dataset_id"] = "ImageNet"
    b1_led = tmp_path / "b1_led.jsonl"
    b1_led.write_text("\n".join(json.dumps(e, ensure_ascii=False) for e in evs) + "\n", encoding="utf-8")
    b1_man = tmp_path / "b1_man.json"
    m1 = json.loads(man_v12.read_text())
    m1["ledger_path"] = str(b1_led)
    m1["ledger_sha256"] = hashlib.sha256(b1_led.read_bytes()).hexdigest()
    m1["blocks_path"] = str(blk_v12.resolve())
    b1_man.write_text(json.dumps(m1), encoding="utf-8")
    r1 = GraphRAG(g_v5, experiment_manifest=b1_man)
    assert r1.answer("EmerG đánh giá trên ImageNet")["mode"] == "insufficient_evidence"

    # B2: Empty blocks.jsonl with valid hash + non-empty ledger -> invalid, 0 events
    b2_blk = tmp_path / "b2_blocks.jsonl"
    b2_blk.write_text("", encoding="utf-8")
    b2_man = tmp_path / "b2_man.json"
    m2 = json.loads(man_v12.read_text())
    m2["ledger_path"] = str(led_v12.resolve())
    m2["blocks_path"] = str(b2_blk)
    m2["blocks_sha256"] = hashlib.sha256(b2_blk.read_bytes()).hexdigest()
    b2_man.write_text(json.dumps(m2), encoding="utf-8")
    r2 = GraphRAG(g_v5, experiment_manifest=b2_man)
    assert r2.experiment_layer_status == "invalid"
    assert r2.all_verified_exp_events == []

    # B3 & B4: Paper-ID predicate & reversed direction checks
    r_norm = GraphRAG(g_v5, experiment_manifest=man_v12)
    b3 = r_norm.answer("Bài 2407.10112 có huấn luyện EmerG trên Taobao không?")
    assert b3["mode"] == "insufficient_evidence" and b3["query_plan"]["intent"] == "experiment_assertion_mismatch"
    b4 = r_norm.answer("Bài 2407.10112 đánh giá Taobao trên EmerG phải không?")
    assert b4["mode"] == "insufficient_evidence" and b4["query_plan"]["intent"] == "experiment_direction_mismatch"

    # AND with Paper ID
    r_and = r_norm.answer("Bài 2407.10112 có đánh giá EmerG trên Taobao và ImageNet không?")
    assert r_and["and_satisfied"] is False
    assert [p["dataset"] for p in r_and["pair_statuses"] if p["status"] == "verified"] == ["Taobao"]

    # Control structural queries untouched
    assert r_norm.answer("Xu hướng cs.IR năm 2024?")["category_trends"]["recent_papers"] == 55
    r7 = GraphRAG(g_v7)
    assert r7.answer("Xu hướng T10203 năm 2024?", start_year=2024, end_year=2024, max_hops=2)["openalex_trends"]["recent_papers"] == 44


def test_p0a_strict_lxml_oracle_layouts_sha_reject_and_mutations(tmp_path):
    cache_dir = Path("results/research_asia/v8/experiment_evidence/html_cache")
    meta_info, recs, skipped = build_strict_lxml_oracle(cache_dir)
    assert meta_info["sha_verified_files"] == 24
    # Check 2311.10501/S4.T4 CoWPiRec, 2406.08827/S5.T3 XSimGCL-Yelp, 2407.10112/S5.T1 EmerG-Taobao, and 2509.20904/S4.T11 skipped
    assert any(r["paper_id"] == "2311.10501" and r["figure_id"] == "S4.T4" and r["method"] == "CoWPiRec" for r in recs)
    assert any(r["paper_id"] == "2406.08827" and r["figure_id"] == "S5.T3" and r["method"] == "XSimGCL" and r["dataset"] == "Yelp" and r["cell_dom_id"] == "S5.T3.2.1.8.6" for r in recs)
    assert any(r["paper_id"] == "2407.10112" and r["figure_id"] == "S5.T1" and r["method"] == "EmerG" and r["dataset"] == "Taobao" and r["cell_dom_id"] == "S5.T1.2.42.2" for r in recs)
    assert any(s["paper_id"] == "2509.20904" and s["figure_id"] == "S4.T11" and s["reason"] == "config_or_ablation_axes_no_method" for s in skipped)

    # Tampered SHA in .meta.json -> 0 oracle records for that file
    t_cache = tmp_path / "cache"
    t_cache.mkdir()
    shutil.copy2(cache_dir / "2407.10112.html", t_cache / "2407.10112.html")
    m_bad = json.loads((cache_dir / "2407.10112.meta.json").read_text())
    m_bad["sha256"] = "0" * 64
    (t_cache / "2407.10112.meta.json").write_text(json.dumps(m_bad))
    t_info, t_recs, _ = build_strict_lxml_oracle(t_cache)
    assert t_info["sha_verified_files"] == 0 and len(t_recs) == 0

    # 7/7 single-field mutations caught
    blocks = {b["block_id"]: b for b in (json.loads(l) for l in Path("results/research_asia/v12/graphrag/experiment_evidence/blocks.jsonl").read_text().splitlines() if l.strip())}
    mut = run_single_field_mutations(recs, blocks)
    assert mut["good_passes"] is True and mut["all_caught"] is True


def test_kaggle_hardening_missing_sha_empty_split_and_partial_flag(tmp_path):
    in_zips = sorted(Path("kaggle_qwen35").glob("*.zip"))
    if not in_zips:
        pytest.skip("No Kaggle input ZIP")
    in_zip = in_zips[0]
    with ZipFile(in_zip) as zf:
        in_man_sha = hashlib.sha256(zf.read("manifest.json")).hexdigest()
        ext_dir = tmp_path / "in_ext"
        zf.extractall(ext_dir)
    test_rows = load_scier(ext_dir / "scier", "test")
    r_test = test_rows[0]
    cfg = {"input_manifest_sha256": in_man_sha, "mode": "cpu_hardening"}
    sig = json_digest(cfg)
    ckpt = {"schema": CHECKPOINT_SCHEMA, "signature": sig, "config": cfg, "records": {f"scier/{r_test['id']}": {"status": "valid"}}}
    pred_test = json.dumps({"id": r_test["id"], "prediction": {"entities": [], "relations": []}}) + "\n"

    # Missing SHA in outputs -> ValueError
    res_bad = tmp_path / "bad_outputs.zip"
    with ZipFile(res_bad, "w") as zf:
        zf.writestr("checkpoint.json", json.dumps(ckpt))
        zf.writestr("predictions_test.jsonl", pred_test)
        zf.writestr("run_manifest.json", json.dumps({
            "schema": "btl-qwen35-results-v1", "config": cfg, "checkpoint_signature": sig,
            "selected_ids": {"test": [r_test["id"]]},
            "outputs": {"checkpoint.json": hashlib.sha256(json.dumps(ckpt).encode()).hexdigest()},
        }))
    with pytest.raises(ValueError, match="SHA"):
        import_kaggle_results(in_zip, res_bad, tmp_path / "out_bad")

    # Partial subset -> full_split_score_ready is False
    res_ok = tmp_path / "ok_partial.zip"
    files = {"checkpoint.json": json.dumps(ckpt).encode(), "predictions_test.jsonl": pred_test.encode()}
    with ZipFile(res_ok, "w") as zf:
        for k, v in files.items():
            zf.writestr(k, v)
        zf.writestr("run_manifest.json", json.dumps({
            "schema": "btl-qwen35-results-v1", "config": cfg, "checkpoint_signature": sig,
            "selected_ids": {"test": [r_test["id"]]},
            "outputs": {k: hashlib.sha256(v).hexdigest() for k, v in files.items()},
        }))
    import_kaggle_results(in_zip, res_ok, tmp_path / "out_ok")
    sc_eval = json.loads((tmp_path / "out_ok/evaluation_scier_recomputed.json").read_text())
    assert sc_eval["scier_test"]["full_split_score_ready"] is False


def test_p2_portable_space_bundle_and_ui_kg_swap_invalidation(tmp_path):
    from streamlit.testing.v1 import AppTest

    space_dir = tmp_path / "demo copy with spaces"
    v5_dir = space_dir / "v5"
    ev_dir = space_dir / "bundle"
    v5_dir.mkdir(parents=True)
    ev_dir.mkdir(parents=True)
    kg_target = v5_dir / "knowledge_graph.json.gz"
    shutil.copy2("results/research_asia/v5/collab/knowledge_graph.json.gz", kg_target)
    src_ev = Path("results/research_asia/v12/graphrag/experiment_evidence")
    for fn in ("experiment_manifest.json", "experiment_events.jsonl", "blocks.jsonl"):
        shutil.copy2(src_ev / fn, ev_dir / fn)

    old_out = os.environ.get("RESEARCH_OUTPUT")
    old_man = os.environ.get("RESEARCH_EXPERIMENT_MANIFEST")
    os.environ["RESEARCH_OUTPUT"] = str(v5_dir.resolve())
    os.environ["RESEARCH_EXPERIMENT_MANIFEST"] = str((ev_dir / "experiment_manifest.json").resolve())
    try:
        at = AppTest.from_file(str(Path("app.py").resolve()), default_timeout=25)
        at.run()
        assert not at.exception
        q_box = next(ti for ti in at.text_input if "Câu hỏi" in ti.label)
        submit_btn = next(b for b in at.button if "Phân tích" in b.label)
        q_box.set_value("EmerG đánh giá trên Taobao như thế nào?").run()
        submit_btn.click().run()
        assert at.session_state["rag_answer"]["sources"][0]["paper_id"] == "2407.10112"

        # Swap KG at the SAME path -> stale answer/download button hidden until re-submitted
        shutil.copy2("results/research_asia/v7/openalex/cs_ir/knowledge_graph.json.gz", kg_target)
        at.run()
        assert any("làm mới kết quả" in info.value for info in at.info)
        assert not any("Tải JSON câu trả lời" in b.label for b in at.button)
    finally:
        if old_out is None:
            os.environ.pop("RESEARCH_OUTPUT", None)
        else:
            os.environ["RESEARCH_OUTPUT"] = old_out
        if old_man is None:
            os.environ.pop("RESEARCH_EXPERIMENT_MANIFEST", None)
        else:
            os.environ["RESEARCH_EXPERIMENT_MANIFEST"] = old_man
