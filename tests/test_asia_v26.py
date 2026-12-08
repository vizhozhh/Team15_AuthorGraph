"""Tests for v26: Round-1 official B2-GPU archive, repair_mode=True salvage, and Round-2 bundle (323 IDs)."""
from __future__ import annotations

import ast
import json
import shutil
from collections import Counter
from pathlib import Path
from zipfile import ZipFile

import pytest

from kaggle_qwen35.btl_eval import load_asia, load_scier
from kaggle_qwen35.btl_runner import (
    ASIA_REPAIR_HINT,
    CHECKPOINT_SCHEMA,
    GENERIC_PLATFORM_PHRASE_RE,
    SCIER_REPAIR_HINT,
    _is_generic_dataset_phrase,
    find_repair_manifest,
    json_digest,
    run_rows,
    validate_reply,
)
from kaggle_qwen35.repair_grounding import GENERIC_PLATFORM_PHRASE_RE as RG_PLATFORM_RE, is_generic_dataset_phrase
from scripts.finalize_kaggle_b2 import finalize_b2
from scripts.import_kaggle_qwen35 import _verify_asia_record, _verify_scier_record

ROOT = Path(__file__).resolve().parent.parent
INPUT_BUNDLE = ROOT / "kaggle_qwen35" / "btl_qwen35_inputs.zip"


def test_v26_generic_platform_phrase_zero_gold_collisions(tmp_path):
    assert GENERIC_PLATFORM_PHRASE_RE.match("online insurance platform")
    assert RG_PLATFORM_RE.match("real-world e-commerce system")
    assert _is_generic_dataset_phrase("online insurance platform") is True
    assert is_generic_dataset_phrase("online insurance platform") is True

    with ZipFile(INPUT_BUNDLE) as zf:
        zf.extractall(tmp_path)
    asia_rows = load_asia(tmp_path)
    asia_golds = [ds for r in asia_rows for ds in r.get("gold_datasets", [])]
    assert len(asia_golds) == 14
    assert [ds for ds in asia_golds if _is_generic_dataset_phrase(ds)] == []

    scier_dataset_total = 0
    scier_hits = []
    for sp in ("dev", "test", "test_ood"):
        for r in load_scier(tmp_path / "scier", sp):
            for ent in r.get("gold_entities", []):
                if ent[0] == "Dataset":
                    scier_dataset_total += 1
                    if _is_generic_dataset_phrase(ent[1]):
                        scier_hits.append(ent[1])
            for rel in r.get("gold_relations", []):
                if rel[0] == "Evaluated-With" and _is_generic_dataset_phrase(rel[4]):
                    scier_hits.append(rel[4])
    assert scier_dataset_total > 0
    assert scier_hits == []


def test_v26_repair_mode_salvages_round1_errors_and_passes_verifier(tmp_path):
    row_scier = {
        "id": "sc1",
        "text": "Earlier systems use RNN. In experiments, we evaluate GraphFormer on Amazon-Book for recommendation.",
    }
    # Deliberate Round-1 errors combined: prefixed id, extra trailing text, whitespace padding,
    # repeated entity mention missing occurrence? No - here RNN occurs once, GraphFormer once,
    # quote covers only "on Amazon-Book" (missing head GraphFormer), reversed direction (Dataset -> Method),
    # duplicate entity entry, plus one dangling invalid relation (tail="missing").
    noisy_scier_reply = (
        json.dumps({
            "items": [{
                "id": "scier_test/sc1",
                "entities": [
                    {"id": "d1", "type": "Dataset", "text": " Amazon-Book "},
                    {"id": "m1", "type": "Method", "text": "GraphFormer"},
                    {"id": "m1_dup", "type": "Method", "text": "GraphFormer"},
                    {"id": "t1", "type": "Task", "text": "recommendation"},
                ],
                "relations": [
                    {"head": "d1", "tail": "m1_dup", "label": "Evaluated-With", "quote": "on Amazon-Book"},
                    {"head": "t1", "tail": "m1", "label": "Used-For", "quote": "GraphFormer on Amazon-Book for recommendation"},
                    {"head": "m1", "tail": "missing_id", "label": "Used-For", "quote": "recommendation"},
                ],
            }]
        })
        + "\nExplanation: extracted cleanly."
    )

    # Strict mode rejects this noisy reply; repair_mode=True salvages valid relations & guarantees strict verifier parity.
    acc_strict, err_strict = validate_reply(noisy_scier_reply, [row_scier], "scier", repair_mode=False)
    assert not acc_strict and "sc1" in err_strict

    acc_rep, err_rep = validate_reply(noisy_scier_reply, [row_scier], "scier", repair_mode=True)
    assert "sc1" in acc_rep and not err_rep
    pred_sc = acc_rep["sc1"]
    assert {(r["head"], r["tail"], r["label"]) for r in pred_sc["relations"]} == {
        ("m1", "d1", "Evaluated-With"),
        ("m1", "t1", "Used-For"),
    }
    ok_sc, reason_sc = _verify_scier_record(pred_sc, row_scier["text"])
    assert ok_sc is True and reason_sc is None

    # Asia salvage: keeps CIFAR-10, drops generic "online insurance platform" and unsupported entry in same paper
    row_asia = {
        "id": "p_asia_1",
        "fields": {
            "title": "Demo",
            "abstract": "We run on an online insurance platform. Finally, we evaluate ModelX on CIFAR-10.",
        },
    }
    noisy_asia_reply = (
        json.dumps({
            "items": [{
                "id": "asia/p_asia_1",
                "datasets": [
                    {"dataset": "online insurance platform", "field": "abstract", "quote": "online insurance platform."},
                    {"dataset": "bad ds", "field": "abstract", "quote": "missing text"},
                    {"dataset": "CIFAR-10", "field": "abstract", "quote": "we evaluate ModelX on CIFAR-10."},
                ],
            }]
        })
        + " trailing note"
    )
    acc_a_strict, err_a_strict = validate_reply(noisy_asia_reply, [row_asia], "asia", repair_mode=False)
    assert not acc_a_strict and "p_asia_1" in err_a_strict

    acc_a_rep, err_a_rep = validate_reply(noisy_asia_reply, [row_asia], "asia", repair_mode=True)
    assert "p_asia_1" in acc_a_rep and not err_a_rep
    ok_as, reason_as, norm_as = _verify_asia_record(acc_a_rep["p_asia_1"], row_asia)
    assert ok_as is True and reason_as is None
    assert [d["dataset"] for d in norm_as["datasets"]] == ["CIFAR-10"]

    # run_rows propagates repair_mode=True cleanly
    state = {"schema": CHECKPOINT_SCHEMA, "signature": "sig", "config": {}, "records": {}}
    preds = run_rows([row_scier], "scier", lambda _m, _b: noisy_scier_reply, state, tmp_path / "ckpt.json", 1, 1024, repair_mode=True)
    assert "sc1" in preds
    assert "Example:" in SCIER_REPAIR_HINT and "Supported example:" in ASIA_REPAIR_HINT


def test_v26_round1_official_merge_and_round2_bundle_contract(tmp_path):
    rep1_path = ROOT / "results/research_asia/v24/b2_final_review/b2_final_kaggle_report.json"
    rep1 = json.loads(rep1_path.read_text(encoding="utf-8"))
    ma1 = rep1["merge_audit"]
    assert ma1["base_valid_count"] == 1147
    assert ma1["repaired_record_count"] == 48
    assert ma1["remaining_rejected_total"] == 323
    assert ma1["merged_valid_count"] == 1195
    assert ma1["original_digest_preserved"] is True
    assert ma1["scier_filtered_removed_total"] == 3
    assert abs(rep1["asia_merged_summary"]["filtered_strict"]["f1"] - (16 / 35)) < 1e-9

    bundle = ROOT / "results/research_asia/v26/kaggle_round2_bundle"
    upload = bundle / "kaggle_dataset_upload"
    nb_path = bundle / "BTL_Qwen35_Repair_Round2_v26.ipynb"
    assert (upload / "btl_qwen35_inputs.zip").is_file()
    manifest_323 = upload / "rejected_323_manifest.jsonl"
    assert manifest_323.is_file()
    assert (upload / "dataset-metadata.json").is_file()

    # Preferred manifest resolution selects 323-manifest even alongside a 371-manifest
    mix_dir = tmp_path / "kag_mix"
    (mix_dir / "r1").mkdir(parents=True)
    (mix_dir / "r2").mkdir(parents=True)
    shutil.copyfile(ROOT / "results/research_asia/v24/kaggle_standalone_bundle/kaggle_dataset_upload/rejected_371_manifest.jsonl", mix_dir / "r1/rejected_371_manifest.jsonl")
    shutil.copyfile(manifest_323, mix_dir / "r2/rejected_323_manifest.jsonl")
    assert find_repair_manifest(mix_dir, preferred_name="rejected_323_manifest.jsonl") == mix_dir / "r2/rejected_323_manifest.jsonl"

    rows_323 = [json.loads(ln) for ln in manifest_323.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert Counter(r["split"] for r in rows_323) == {"scier_test": 241, "scier_test_ood": 63, "asia": 19}

    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    code_cells = [c for c in nb["cells"] if c.get("cell_type") == "code"]
    assert len(code_cells) == 8
    for idx, cell in enumerate(code_cells):
        ast.parse("".join(cell["source"]), filename=f"round2_cell_{idx}")
    cfg_src = "".join(code_cells[0]["source"])
    for expected in [
        'RUN_MODE = "repair"',
        'REPAIR_TAG = "v26-repair"',
        "PREFERRED_REPAIR_MANIFEST = 'rejected_323_manifest.jsonl'",
        "BATCH_ITEMS = 1",
        "MAX_NEW_TOKENS = 1024",
    ]:
        assert expected in cfg_src

    audit = json.loads((bundle / "round2_prep_audit.json").read_text(encoding="utf-8"))
    cpu = audit["cpu_simulation"]
    assert cpu["auto_selected_323_manifest"] is True
    assert cpu["selected_repair_counts"] == {"test": 241, "test_ood": 63, "asia84": 19}
    assert cpu["original_digest_preserved"] is True

    sim_r2_zip = bundle / "cpu_round2_simulation" / "btl_qwen35_v26-repair_results.zip"
    chained = finalize_b2(
        [ROOT / "btl_qwen35_v24-repair_results.zip", sim_r2_zip],
        input_bundle=upload / "btl_qwen35_inputs.zip",
        output_dir=tmp_path / "chained_out",
    )
    mc = chained["merge_audit"]
    assert mc["original_digest_preserved"] is True
    assert len(mc["per_round_repaired_counts"]) == 2
    assert mc["repaired_record_count"] == 52
    assert mc["merged_valid_count"] == 1199


def test_v26_round2_official_final_report():
    rep2_path = ROOT / "results/research_asia/v26/b2_round2_final/b2_final_kaggle_report.json"
    rep2 = json.loads(rep2_path.read_text(encoding="utf-8"))
    ma = rep2["merge_audit"]
    assert ma["base_valid_count"] == 1147
    assert ma["repaired_record_count"] == 363
    assert ma["merged_valid_count"] == 1510
    assert ma["remaining_rejected_total"] == 8
    assert ma["original_digest_preserved"] is True
    assert [r["checkpoint_repaired"] for r in ma["per_round_repaired_counts"]] == [48, 315]

    asia = rep2["asia_merged_summary"]
    assert asia["full_split_score_ready"] is True
    assert asia["from_base"] == 64
    assert asia["from_repair"] == 20
    assert abs(asia["filtered_strict"]["f1"] - (20 / 37)) < 1e-9

    scier = rep2["scier_merged_summary"]
    assert scier["scier_test"]["from_base"] == 578
    assert scier["scier_test"]["from_repair"] == 269
    assert scier["scier_test_ood"]["from_base"] == 505
    assert scier["scier_test_ood"]["from_repair"] == 74
    assert scier["scier_test"]["filtered_strict"]["Evaluated-With"]["tp"] == 40
    assert scier["scier_test"]["filtered_strict"]["Used-For"]["tp"] == 44
