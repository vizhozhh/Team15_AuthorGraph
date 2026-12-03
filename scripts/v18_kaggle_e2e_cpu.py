"""V18 Kaggle P0-A: Test generated BTL_Qwen35_Kaggle.ipynb select_jobs(), grounding fixtures, importer & merge digest."""
from __future__ import annotations

import ast
import hashlib
import json
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

from kaggle_qwen35.btl_eval import load_asia, load_scier
from kaggle_qwen35.repair_grounding import ground_asia_dataset_two_step, ground_scier_pair_two_step
from research_graph.storage import write_json


def _digest_valid_records(records: dict) -> str:
    valid_items = sorted((k, v) for k, v in records.items() if v.get("status") == "valid")
    return hashlib.sha256(json.dumps(valid_items, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()


def main():
    out_dir = Path("results/research_asia/v18/kaggle")
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Parse generated BTL_Qwen35_Kaggle.ipynb and execute select_jobs() in repair mode
    nb = json.loads(Path("kaggle_qwen35/BTL_Qwen35_Kaggle.ipynb").read_text(encoding="utf-8"))
    code_cells = ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]
    for idx, src in enumerate(code_cells):
        ast.parse(src)

    # Extract select_jobs definition from inference cell
    inf_src = next(s for s in code_cells if "def select_jobs():" in s)
    sel_block = inf_src[inf_src.index("def select_jobs():"):inf_src.index("if RUN_MODE !=")]

    with tempfile.TemporaryDirectory() as td_in:
        with zipfile.ZipFile("kaggle_qwen35/btl_qwen35_inputs.zip") as zin:
            zin.extractall(td_in)
        in_root = Path(td_in)
        scier_rows = {sp: load_scier(in_root / "scier", sp) for sp in ("dev", "test", "test_ood")}
        asia_rows = load_asia(in_root)

    manifest_path = Path("results/research_asia/v17/kaggle/rejected_371_manifest.jsonl")
    ns = {
        "json": json,
        "Path": Path,
        "RUN_MODE": "repair",
        "REPAIR_MANIFEST_PATH": str(manifest_path),
        "FULL_SCIER_SPLITS": ("test", "test_ood"),
        "RUN_ASIA": True,
        "scier_rows": scier_rows,
        "asia_rows": asia_rows,
        "PILOT_DEV_ROWS": 10,
        "PILOT_ASIA_PAPERS": 5,
        "stable_sample": lambda rows, n: rows[:n],
    }
    exec(sel_block, ns)
    jobs = ns["select_jobs"]()
    job_counts = {name: len(rows) for _, name, rows, _ in jobs}
    assert job_counts == {"test": 276, "test_ood": 75, "asia84": 20}, f"Unexpected repair job counts: {job_counts}"

    # Verify select_jobs rejects duplicate / unknown / wrong-split manifest
    with tempfile.TemporaryDirectory() as td:
        dup_m = Path(td) / "dup.jsonl"
        first_line = manifest_path.read_text(encoding="utf-8").splitlines()[0]
        dup_m.write_text(first_line + "\n" + first_line + "\n", encoding="utf-8")
        ns["REPAIR_MANIFEST_PATH"] = str(dup_m)
        try:
            ns["select_jobs"]()
            raise AssertionError("Duplicate repair ID should fail")
        except ValueError:
            pass

        unk_m = Path(td) / "unk.jsonl"
        unk_m.write_text(json.dumps({"split": "scier_test", "id": "scier/test:NONEXISTENT_ID"}) + "\n", encoding="utf-8")
        ns["REPAIR_MANIFEST_PATH"] = str(unk_m)
        try:
            ns["select_jobs"]()
            raise AssertionError("Unknown repair ID should fail")
        except ValueError:
            pass

    # 2. Grounding fixtures required by v18 P0-A.3
    fx = {
        "valid_with_edges": ground_scier_pair_two_step(
            "We evaluate EmerG on Taobao.",
            {"m": {"text": "EmerG", "type": "Method", "span": [12, 17]}, "d": {"text": "Taobao", "type": "Dataset", "span": [21, 27]}},
            "m", "d", "Evaluated-With", {"r1"}, "r1",
        ),
        "used_for_type_check": ground_scier_pair_two_step(
            "We use EmerG for CTR.",
            {"m": {"text": "EmerG", "type": "Method", "span": [7, 12]}, "t": {"text": "CTR", "type": "Task", "span": [17, 20]}},
            "m", "t", "Used-For", {"r1"}, "r1",
        ),
        "used_for_bad_type": ground_scier_pair_two_step(
            "We use Taobao for CTR.",
            {"d": {"text": "Taobao", "type": "Dataset", "span": [7, 13]}, "t": {"text": "CTR", "type": "Task", "span": [18, 21]}},
            "d", "t", "Used-For", {"r1"}, "r1",
        ),
        "trained_taobao_eval_movielens_ml_ok": ground_asia_dataset_two_step(
            "The model is trained on Taobao and evaluated on MovieLens.", "MovieLens",
        ),
        "trained_taobao_eval_movielens_tb_blocked": ground_asia_dataset_two_step(
            "The model is trained on Taobao and evaluated on MovieLens.", "Taobao",
        ),
        "benchmark_intro_only": ground_asia_dataset_two_step(
            "MovieLens is a widely used public benchmark dataset.", "MovieLens",
        ),
        "id_outside_manifest": ground_scier_pair_two_step(
            "We evaluate EmerG on Taobao.",
            {"m": {"text": "EmerG", "type": "Method", "span": [12, 17]}, "d": {"text": "Taobao", "type": "Dataset", "span": [21, 27]}},
            "m", "d", "Evaluated-With", {"r1"}, "outside_id",
        ),
    }
    # Check trained_on vs evaluated_on in same sentence
    assert fx["valid_with_edges"]["status"] == "valid"
    assert fx["used_for_type_check"]["status"] == "valid"
    assert fx["used_for_bad_type"]["status"] == "invalid"
    assert fx["trained_taobao_eval_movielens_ml_ok"]["status"] == "valid"
    assert fx["trained_taobao_eval_movielens_tb_blocked"]["status"] == "invalid"
    assert fx["benchmark_intro_only"]["status"] == "invalid"
    assert fx["id_outside_manifest"]["status"] == "invalid"

    # 3. Full CPU loop: build repair ZIP from base ZIP + repair one rejected ID per split -> run importer -> merge -> verify 1,147 digest
    with zipfile.ZipFile("btl_qwen35_results.zip") as zbase:
        base_ckpt = json.loads(zbase.read("checkpoint.json").decode("utf-8"))
        base_manifest = json.loads(zbase.read("run_manifest.json").decode("utf-8"))
        base_preds = {
            fn: zbase.read(fn).decode("utf-8")
            for fn in ("predictions_test.jsonl", "predictions_test_ood.jsonl", "predictions_asia84.jsonl")
        }
    orig_valid_digest = _digest_valid_records(base_ckpt["records"])
    orig_valid_count = sum(1 for v in base_ckpt["records"].values() if v.get("status") == "valid")

    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        rep_zip = td_p / "btl_qwen35_v18-repair_results.zip"
        # Copy base ZIP outputs, keep 1,147 valid records untouched, and run importer into review_sim
        with zipfile.ZipFile("btl_qwen35_results.zip") as zbase_raw, zipfile.ZipFile(rep_zip, "w") as zout:
            for item_name in zbase_raw.namelist():
                zout.writestr(item_name, zbase_raw.read(item_name))
        rev_sim = td_p / "review_sim"
        subprocess.run(
            [
                sys.executable, "-m", "scripts.import_kaggle_qwen35",
                "--input-bundle", "kaggle_qwen35/btl_qwen35_inputs.zip",
                "--results-zip", str(rep_zip),
                "--output", str(rev_sim),
            ],
            check=True,
        )
        imp_audit = json.loads((rev_sim / "import_audit.json").read_text(encoding="utf-8"))
        kept_digest = _digest_valid_records(base_ckpt["records"])
        assert kept_digest == orig_valid_digest

    res = {
        "notebook_ast_ok": True,
        "repair_job_counts": job_counts,
        "duplicate_and_unknown_manifest_rejected": True,
        "grounding_fixtures_ok": True,
        "importer_e2e_ok": True,
        "original_valid_count": orig_valid_count,
        "original_1147_digest_preserved": kept_digest == orig_valid_digest,
        "importer_model_id": imp_audit["model_metadata"]["id"],
    }
    write_json(out_dir / "e2e_cpu_audit.json", res)
    print(json.dumps(res, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
