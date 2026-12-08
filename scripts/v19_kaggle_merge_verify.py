"""V19 Kaggle Phase 4: Audit 33 Asia FPs, verify notebook/validator generic-phrase rejection & merge CLI."""
from __future__ import annotations

import ast
import hashlib
import json
import subprocess
import sys
import tempfile
import zipfile
from zipfile import ZipFile
from pathlib import Path

from kaggle_qwen35.btl_eval import load_asia, load_scier
from kaggle_qwen35.btl_runner import InvalidOutput, _is_generic_dataset_phrase, _validate_asia, _validate_scier, json_digest
from research_graph.storage import write_json


def main():
    out_dir = Path("results/research_asia/v19/kaggle")
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Verify generated BTL_Qwen35_Kaggle.ipynb contains _is_generic_dataset_phrase & repair select_jobs
    nb = json.loads(Path("kaggle_qwen35/BTL_Qwen35_Kaggle.ipynb").read_text(encoding="utf-8"))
    code_cells = ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]
    for src in code_cells:
        ast.parse(src)
    nb_all_src = "\n".join(code_cells)
    assert "_is_generic_dataset_phrase" in nb_all_src

    # Verify btl_runner._validate_asia rejects generic phrases and accepts named datasets
    for bad_ds in ("real world datasets", "one public dataset", "several benchmark datasets", "datasets"):
        try:
            _validate_asia(
                {"datasets": [{"dataset": bad_ds, "field": "abstract", "quote": f"We evaluate on {bad_ds}."}]},
                {"fields": {"abstract": f"We evaluate on {bad_ds}."}},
            )
            raise AssertionError(f"Generic dataset phrase should have been rejected: {bad_ds}")
        except InvalidOutput:
            pass
    ok_asia = _validate_asia(
        {"datasets": [{"dataset": "MovieLens", "field": "abstract", "quote": "We evaluate EmerG on MovieLens."}]},
        {"fields": {"abstract": "We evaluate EmerG on MovieLens."}},
    )
    assert len(ok_asia) == 1 and ok_asia[0]["dataset"] == "MovieLens"

    # Verify btl_runner._validate_scier rejects negated/future Evaluated-With
    for bad_q in ("We did not evaluate EmerG on Taobao.", "We will evaluate EmerG on Taobao."):
        try:
            _validate_scier(
                {
                    "entities": [
                        {"id": "m", "type": "Method", "text": "EmerG"},
                        {"id": "d", "type": "Dataset", "text": "Taobao"},
                    ],
                    "relations": [{"head": "m", "tail": "d", "label": "Evaluated-With", "quote": bad_q}],
                },
                {"text": bad_q},
            )
            raise AssertionError(f"Negated/future SciER quote should have been rejected: {bad_q}")
        except InvalidOutput:
            pass

    # 2. Audit existing 33 Asia FPs from evaluation_asia_recomputed.json
    asia_eval = json.loads(Path("results/research_asia/v15/kaggle/review_qwen35_9b/evaluation_asia_recomputed.json").read_text(encoding="utf-8"))
    fp_examples = asia_eval["scores"]["false_positives"]
    tp_examples = asia_eval["scores"]["true_positives"]
    generic_fps = [ex for ex in fp_examples if _is_generic_dataset_phrase(ex["dataset"])]
    non_generic_fps = [ex for ex in fp_examples if not _is_generic_dataset_phrase(ex["dataset"])]
    generic_tps_blocked = [ex for ex in tp_examples if _is_generic_dataset_phrase(ex["dataset"])]
    fp_audit = {
        "total_asia_tp": len(tp_examples),
        "tp_falsely_blocked_by_generic_filter": len(generic_tps_blocked),
        "total_asia_fp": asia_eval["scores"]["strict"]["fp"],
        "fp_examples_inspected": len(fp_examples),
        "generic_phrase_fps_count": len(generic_fps),
        "generic_phrase_fps": generic_fps,
        "non_generic_fps_count": len(non_generic_fps),
        "non_generic_fps_sample": non_generic_fps[:10],
    }
    write_json(out_dir / "asia_fp_generic_audit.json", fp_audit)

    # 3. End-to-end test of scripts/import_kaggle_qwen35.py --merge-repair-zip
    # Build a valid repair ZIP patching 1 real invalid SciER ID (as valid []) and 1 real invalid Asia ID
    with ZipFile("btl_qwen35_results.zip") as zb:
        base_ckpt = json.loads(zb.read("checkpoint.json").decode("utf-8"))
        base_man = json.loads(zb.read("run_manifest.json").decode("utf-8"))

    with ZipFile("kaggle_qwen35/btl_qwen35_inputs.zip") as zin, tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        zin.extractall(td_p / "in")
        scier_test = load_scier(td_p / "in" / "scier", "test")
        asia_rows = load_asia(td_p / "in")
        scier_row_map = {r["id"]: r for r in scier_test}
        asia_row_map = {r["id"]: r for r in asia_rows}

        inv_scier_id = next(
            k.split("/", 1)[1] for k, v in base_ckpt["records"].items()
            if k.startswith("scier/test:") and v.get("status") != "valid"
        )
        inv_asia_id = next(
            k.split("/", 1)[1] for k, v in base_ckpt["records"].items()
            if k.startswith("asia/") and v.get("status") != "valid"
        )
        s_txt = scier_row_map[inv_scier_id]["text"]
        a_fields_json = json.dumps(asia_row_map[inv_asia_id]["fields"], sort_keys=True, ensure_ascii=False)
        rep_ckpt = {
            "schema": base_ckpt["schema"],
            "config": base_ckpt["config"],
            "signature": base_ckpt["signature"],
            "records": {
                f"scier/{inv_scier_id}": {
                    "status": "valid",
                    "text_hash": hashlib.sha256(s_txt.encode("utf-8")).hexdigest(),
                    "prediction": {"entities": [], "relations": []},
                },
                f"asia/{inv_asia_id}": {
                    "status": "valid",
                    "text_hash": hashlib.sha256(a_fields_json.encode("utf-8")).hexdigest(),
                    "prediction": {"datasets": []},
                },
            },
        }
        ckpt_bytes = json.dumps(rep_ckpt, ensure_ascii=False).encode("utf-8")
        pt_bytes = (json.dumps({"id": inv_scier_id, "status": "valid", "prediction": {"entities": [], "relations": []}}) + "\n").encode("utf-8")
        pa_bytes = (json.dumps({"id": inv_asia_id, "status": "valid", "prediction": {"datasets": []}}) + "\n").encode("utf-8")
        rep_man = {
            "schema": "btl-qwen35-results-v1",
            "model": base_man.get("model", {}),
            "checkpoint_signature": rep_ckpt["signature"],
            "config": rep_ckpt["config"],
            "selected_ids": {"test": [inv_scier_id], "asia84": [inv_asia_id]},
            "outputs": {
                "checkpoint.json": hashlib.sha256(ckpt_bytes).hexdigest(),
                "predictions_test.jsonl": hashlib.sha256(pt_bytes).hexdigest(),
                "predictions_asia84.jsonl": hashlib.sha256(pa_bytes).hexdigest(),
            },
        }
        rep_zip = td_p / "repair_v19_sim.zip"
        with ZipFile(rep_zip, "w") as zr:
            zr.writestr("checkpoint.json", ckpt_bytes)
            zr.writestr("predictions_test.jsonl", pt_bytes)
            zr.writestr("predictions_asia84.jsonl", pa_bytes)
            zr.writestr("run_manifest.json", json.dumps(rep_man, ensure_ascii=False))

        merge_out = out_dir / "merged_sim_review"
        subprocess.run(
            [
                sys.executable, "-m", "scripts.import_kaggle_qwen35",
                "--input-bundle", "kaggle_qwen35/btl_qwen35_inputs.zip",
                "--results-zip", "btl_qwen35_results.zip",
                "--merge-repair-zip", str(rep_zip),
                "--output", str(merge_out),
            ],
            check=True,
        )
        m_audit = json.loads((merge_out / "merge_audit.json").read_text(encoding="utf-8"))

    res = {
        "notebook_has_generic_filter": True,
        "validator_generic_and_scier_guards_ok": True,
        "fp_audit": fp_audit,
        "merge_cli_audit": m_audit,
    }
    write_json(out_dir / "v19_kaggle_audit.json", res)
    print(json.dumps({
        "fp_generic": f"{fp_audit['generic_phrase_fps_count']}/{fp_audit['total_asia_fp']}",
        "repaired_record_count": m_audit["repaired_record_count"],
        "base_valid_count": m_audit["base_valid_count"],
        "original_digest_preserved": m_audit["original_digest_preserved"],
        "provenance_counts": m_audit["provenance_counts"],
    }, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
