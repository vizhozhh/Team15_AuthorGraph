"""Tests for v23 B2 Kaggle repair unblocking, post-filter scoring, and merge audit pipeline."""
from __future__ import annotations

import ast
import csv
import json
import subprocess
import sys
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from kaggle_qwen35.btl_eval import load_asia, load_scier
from kaggle_qwen35.btl_runner import CHECKPOINT_SCHEMA, InvalidOutput, _validate_scier, file_digest, json_digest
from scripts.import_kaggle_qwen35 import import_kaggle_results, merge_repair_zips


def test_validate_scier_deferred_unique_quote_resolution():
    row = {
        "id": "scier-defer-1",
        "text": "Earlier work introduced BERT embeddings. In experiments, we evaluate BERT on GLUE cleanly.",
    }
    item = {
        "id": "scier-defer-1",
        "entities": [
            {"id": "m1", "type": "Method", "text": "BERT"},
            {"id": "d1", "type": "Dataset", "text": "GLUE"},
        ],
        "relations": [
            {"head": "m1", "tail": "d1", "label": "Evaluated-With", "quote": "evaluate BERT on GLUE"}
        ],
    }
    out = _validate_scier(item, row)
    by_id = {e["id"]: e for e in out["entities"]}
    assert "candidates" not in by_id["m1"]
    assert row["text"][by_id["m1"]["start"]:by_id["m1"]["end"]] == "BERT"
    assert by_id["m1"]["start"] > row["text"].index("experiments")
    assert len(out["relations"]) == 1


def test_validate_scier_still_rejects_ambiguous_repeated_mentions():
    row = {
        "id": "scier-ambig-1",
        "text": "BERT outperforms baselines. We compare BERT on GLUE, where BERT helps.",
    }
    # Standalone repeated entity without relation quote must fail
    item_no_rel = {
        "id": "scier-ambig-1",
        "entities": [{"id": "m1", "type": "Method", "text": "BERT"}],
        "relations": [],
    }
    with pytest.raises(InvalidOutput, match="cụm từ lặp"):
        _validate_scier(item_no_rel, row)

    # Quote containing repeated mention twice is also still ambiguous
    item_double_in_quote = {
        "id": "scier-ambig-1",
        "entities": [
            {"id": "m1", "type": "Method", "text": "BERT"},
            {"id": "d1", "type": "Dataset", "text": "GLUE"},
        ],
        "relations": [
            {"head": "m1", "tail": "d1", "label": "Evaluated-With", "quote": "compare BERT on GLUE, where BERT helps"}
        ],
    }
    with pytest.raises(InvalidOutput, match="cụm từ lặp"):
        _validate_scier(item_double_in_quote, row)


def test_validate_scier_rejects_generic_dataset_evaluated_with():
    row = {
        "id": "scier-gen-1",
        "text": "We evaluate OurModel on real-world datasets for classification.",
    }
    item = {
        "id": "scier-gen-1",
        "entities": [
            {"id": "m1", "type": "Method", "text": "OurModel"},
            {"id": "d1", "type": "Dataset", "text": "real-world datasets"},
        ],
        "relations": [
            {"head": "m1", "tail": "d1", "label": "Evaluated-With", "quote": "evaluate OurModel on real-world datasets"}
        ],
    }
    with pytest.raises(InvalidOutput, match="cụm mô tả chung"):
        _validate_scier(item, row)


def test_kaggle_notebook_repair_config_and_select_jobs(tmp_path: Path):
    nb_path = ROOT / "kaggle_qwen35" / "BTL_Qwen35_Kaggle.ipynb"
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    code_cells = [c for c in nb["cells"] if c["cell_type"] == "code"]
    for c in code_cells:
        ast.parse("".join(c["source"]))

    all_src = "\n\n".join("".join(c["source"]) for c in code_cells)
    assert 'EFFECTIVE_BATCH = 1 if RUN_MODE == "repair" else BATCH_ITEMS' in all_src
    assert 'EFFECTIVE_NEW_TOKENS = max(MAX_NEW_TOKENS, 896) if RUN_MODE == "repair" else MAX_NEW_TOKENS' in all_src
    assert 'REPAIR_TAG = "v23-repair"' in all_src
    assert "bỏ qua checkpoint/RESUME_ZIP lệch chữ ký" in all_src

    # Verify select_jobs on rejected_371_manifest selects exact {test: 276, test_ood: 75, asia84: 20}
    manifest_path = tmp_path / "rejected.jsonl"
    out_dir = tmp_path / "imp"
    input_bundle = ROOT / "kaggle_qwen35" / "btl_qwen35_inputs.zip"
    base_zip = ROOT / "btl_qwen35_results.zip"
    audit = import_kaggle_results(input_bundle, base_zip, out_dir, export_repair_manifest_path=manifest_path)
    assert audit["rejected_total"] == 371
    lines = [json.loads(ln) for ln in manifest_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(lines) == 371

    # Extract select_jobs function source from notebook cell
    jobs_cell_src = "".join(
        next(c["source"] for c in code_cells if "def select_jobs():" in "".join(c["source"]))
    )
    select_fn_src = jobs_cell_src[: jobs_cell_src.index("\n\nif RUN_MODE != \"dry_run\":")]

    in_extract = tmp_path / "in_root"
    with ZipFile(input_bundle) as zf:
        zf.extractall(in_extract)
    ns = {
        "Path": Path,
        "json": json,
        "RUN_MODE": "repair",
        "REPAIR_MANIFEST_PATH": str(manifest_path),
        "FULL_SCIER_SPLITS": ("test", "test_ood"),
        "RUN_ASIA": True,
        "PILOT_DEV_ROWS": 24,
        "PILOT_ASIA_PAPERS": 8,
        "scier_rows": {sp: load_scier(in_extract / "scier", sp) for sp in ("dev", "test", "test_ood")},
        "asia_rows": load_asia(in_extract),
    }
    exec(select_fn_src, ns)
    jobs = ns["select_jobs"]()
    counts = {name: len(rows) for _task, name, rows, _tot in jobs}
    assert counts == {"test": 276, "test_ood": 75, "asia84": 20}

    # Test empty-split repair skips empty cohorts
    asia_only_manifest = tmp_path / "asia_only.jsonl"
    asia_only_lines = [ln for ln in lines if ln["split"] == "asia"]
    asia_only_manifest.write_text("\n".join(json.dumps(x) for x in asia_only_lines) + "\n", encoding="utf-8")
    ns["REPAIR_MANIFEST_PATH"] = str(asia_only_manifest)
    jobs_asia_only = ns["select_jobs"]()
    assert [(t, n, len(r)) for t, n, r, _ in jobs_asia_only] == [("asia", "asia84", 20)]


def test_import_filtered_asia_and_merge_missing_base_task(tmp_path: Path):
    input_bundle = ROOT / "kaggle_qwen35" / "btl_qwen35_inputs.zip"
    base_zip = ROOT / "btl_qwen35_results.zip"
    out_dir = tmp_path / "base_review"
    manifest_path = tmp_path / "rejected_manifest.jsonl"

    subprocess.run(
        [
            sys.executable,
            "-m",
            "scripts.import_kaggle_qwen35",
            "--input-bundle",
            str(input_bundle),
            "--results-zip",
            str(base_zip),
            "--export-repair-manifest",
            str(manifest_path),
            "--output",
            str(out_dir),
        ],
        cwd=str(ROOT),
        check=True,
    )
    audit = json.loads((out_dir / "import_audit.json").read_text(encoding="utf-8"))
    assert audit["splits"]["asia"]["filtered_asia"]["strict"]["f1"] > audit["splits"]["asia"]["status_counts"]["valid"] * 0
    assert audit["splits"]["asia"]["filtered_asia"]["removed_generic_candidates"] == 20
    assert abs(audit["splits"]["asia"]["filtered_asia"]["strict"]["f1"] - (16 / 35)) < 1e-9

    # Build a synthetic base ZIP (with test_ood pending -> not in base_preds_by_task) and a synthetic repair ZIP (only test_ood invalid->valid)
    import hashlib
    in_root = tmp_path / "in_unpacked"
    with ZipFile(input_bundle) as zf:
        in_manifest_sha = hashlib.sha256(zf.read("manifest.json")).hexdigest()
        zf.extractall(in_root)
    ood_row = load_scier(in_root / "scier", "test_ood")[0]
    asia_row = load_asia(in_root)[0]

    def _build_synth_zip(path: Path, cfg: dict, selected: dict, records: dict, pred_rows_by_split: dict):
        d = tmp_path / f"work_{path.stem}"
        d.mkdir(parents=True, exist_ok=True)
        ckpt = {"schema": CHECKPOINT_SCHEMA, "signature": json_digest(cfg), "config": cfg, "records": records}
        (d / "checkpoint.json").write_text(json.dumps(ckpt, ensure_ascii=False), encoding="utf-8")
        names = ["checkpoint.json"]
        for sp, prows in pred_rows_by_split.items():
            fn = f"predictions_{sp}.jsonl"
            (d / fn).write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in prows) + "\n", encoding="utf-8")
            names.append(fn)
        man = {
            "schema": "btl-qwen35-results-v1",
            "mode": "synthetic",
            "model": {"id": "synth-model"},
            "config": cfg,
            "checkpoint_signature": ckpt["signature"],
            "selected_ids": selected,
            "outputs": {fn: file_digest(d / fn) for fn in names},
        }
        (d / "run_manifest.json").write_text(json.dumps(man, ensure_ascii=False), encoding="utf-8")
        names.append("run_manifest.json")
        with ZipFile(path, "w", compression=ZIP_DEFLATED) as out_zf:
            for fn in names:
                out_zf.write(d / fn, arcname=fn)

    cfg = {"input_manifest_sha256": in_manifest_sha, "tag": "synth"}
    base_rec = {
        f"asia/{asia_row['id']}": {"status": "valid", "prediction": []},
        f"scier/{ood_row['id']}": {"status": "invalid", "error": "err"},
    }
    base_p = tmp_path / "synth_base.zip"
    _build_synth_zip(
        base_p,
        cfg,
        {"asia84": [asia_row["id"]], "test_ood": [ood_row["id"]]},
        base_rec,
        {
            "asia84": [{"id": asia_row["id"], "status": "valid", "prediction": []}],
            "test_ood": [{"id": ood_row["id"], "status": "invalid", "error": "err"}],
        },
    )
    rep_rec = {
        f"scier/{ood_row['id']}": {"status": "valid", "prediction": {"entities": [], "relations": []}},
    }
    rep_p = tmp_path / "synth_rep.zip"
    _build_synth_zip(
        rep_p,
        cfg,
        {"test_ood": [ood_row["id"]]},
        rep_rec,
        {
            "test_ood": [{"id": ood_row["id"], "status": "valid", "prediction": {"entities": [], "relations": []}}],
        },
    )

    merge_out = tmp_path / "merged_synth"
    m_audit = merge_repair_zips(input_bundle, base_p, rep_p, merge_out)
    assert m_audit["original_digest_preserved"] is True
    assert m_audit["repaired_record_count"] == 1
    # Ensure scier_test_ood was NOT dropped even though base had 0 valid scier_test_ood items
    assert m_audit["provenance_counts"]["scier_test_ood"] == {"from_base": 0, "from_repair": 1}
    with (merge_out / "merged_comparison.csv").open("r", encoding="utf-8") as cf:
        comp_rows = list(csv.DictReader(cf))
    assert any(r["task"] == "scier_test_ood" for r in comp_rows)
    assert (merge_out / "merged_candidate_asia_edges.jsonl").is_file()


def test_v23_generated_artifacts_integrity():
    v23 = ROOT / "results" / "research_asia" / "v23"
    before = json.loads((v23 / "b2_before_audit.json").read_text(encoding="utf-8"))
    after = json.loads((v23 / "b2_after_audit.json").read_text(encoding="utf-8"))
    assert before["invalid_breakdown"]["total_rejected"] == 371
    assert before["scier_gold_generic_safety"]["generic_phrase_hits"] == 0
    assert after["pipeline_probes_after"]["repeated_mention_unique_quote"]["accepted"] is True
    assert after["pipeline_probes_after"]["truly_ambiguous_repeated_mention_rejected"] is True

    merge_audit = json.loads((v23 / "merged_openrouter_review" / "merge_audit.json").read_text(encoding="utf-8"))
    assert merge_audit["original_digest_preserved"] is True
    assert merge_audit["base_valid_count"] == 1147
    assert (v23 / "kaggle_repair_ready" / "rejected_371_manifest.jsonl").is_file()
    assert (v23 / "kaggle_repair_ready" / "BTL_Qwen35_Kaggle.ipynb").is_file()
    assert (v23 / "repair_openrouter_v23.zip").is_file()
