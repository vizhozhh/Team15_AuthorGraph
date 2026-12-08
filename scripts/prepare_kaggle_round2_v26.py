"""Assemble Kaggle B2 Round-2 (v26-repair, 323 IDs) upload bundle and run CPU E2E verification."""
from __future__ import annotations

import hashlib
import json
import shutil
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from research_graph.storage import write_json
from scripts.finalize_kaggle_b2 import finalize_b2
from scripts.import_kaggle_qwen35 import merge_repair_zips

DEFAULT_OUT = ROOT / "results" / "research_asia" / "v26" / "kaggle_round2_bundle"
INPUT_BUNDLE = ROOT / "kaggle_qwen35" / "btl_qwen35_inputs.zip"
BASE_RESULTS = ROOT / "btl_qwen35_results.zip"
ROUND1_RESULTS = ROOT / "btl_qwen35_v24-repair_results.zip"
ROUND2_NB = ROOT / "kaggle_qwen35" / "BTL_Qwen35_Repair_Round2_v26.ipynb"


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def package_round2_bundle(out_dir: Path = DEFAULT_OUT) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    upload_dir = out_dir / "kaggle_dataset_upload"
    upload_dir.mkdir(parents=True, exist_ok=True)

    # 1. Export exact 323 remaining non-valid IDs after base + Round-1 GPU merge
    manifest_path = upload_dir / "rejected_323_manifest.jsonl"
    r1_audit = merge_repair_zips(
        INPUT_BUNDLE,
        BASE_RESULTS,
        ROUND1_RESULTS,
        out_dir / "_r1_audit_tmp",
        export_remaining_manifest_path=manifest_path,
    )
    shutil.rmtree(out_dir / "_r1_audit_tmp", ignore_errors=True)
    manifest_rows = [json.loads(l) for l in manifest_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    split_counts = {}
    for mr in manifest_rows:
        split_counts[mr["split"]] = split_counts.get(mr["split"], 0) + 1
    assert len(manifest_rows) == 323 and split_counts == {"scier_test": 241, "scier_test_ood": 63, "asia": 19}, split_counts

    # 2. Copy input bundle, Round-2 notebook, metadata, manifest, and runbook
    dest_inputs = upload_dir / "btl_qwen35_inputs.zip"
    shutil.copyfile(INPUT_BUNDLE, dest_inputs)
    dest_nb = out_dir / ROUND2_NB.name
    shutil.copyfile(ROUND2_NB, dest_nb)

    metadata = {
        "title": "BTL Qwen3.5-9B Round-2 Repair Bundle (Inputs + 323 Manifest)",
        "id": "your-kaggle-username/btl-qwen35-repair-round2",
        "licenses": [{"name": "CC0-1.0"}],
    }
    write_json(upload_dir / "dataset-metadata.json", metadata)

    files_info = {
        fn: {"sha256": _sha256(upload_dir / fn), "bytes": (upload_dir / fn).stat().st_size}
        for fn in ("btl_qwen35_inputs.zip", "rejected_323_manifest.jsonl", "dataset-metadata.json")
    }
    write_json(upload_dir / "BUNDLE_MANIFEST.json", {
        "base_valid": r1_audit["base_valid_count"],
        "round1_repaired": r1_audit["repaired_record_count"],
        "remaining_total": len(manifest_rows),
        "remaining_by_split": split_counts,
        "files": files_info,
    })

    runbook = "\n".join([
        "# Chạy vòng 2 (323 ID còn lại) trên Kaggle GPU T4",
        "",
        "## Bước 1 — Tải bộ dữ liệu vòng 2 lên Kaggle Dataset",
        "- Tạo một Dataset riêng tư trên Kaggle (hoặc tạo New Version cho dataset cũ) chứa đúng 2 tệp trong `kaggle_dataset_upload/`: `btl_qwen35_inputs.zip` và `rejected_323_manifest.jsonl`.",
        "",
        "## Bước 2 — Chạy Notebook vòng 2 trên Kaggle GPU",
        f"- Import `{ROUND2_NB.name}` vào Kaggle Notebook.",
        "- Gắn Dataset vừa tạo qua **Add Input**.",
        "- Chọn **GPU T4** (hoặc **T4 x2**) và bật **Internet**.",
        "- Nhấn **Run All** (không cần sửa ô nào: tự chọn `rejected_323_manifest.jsonl`, dùng `repair_mode=True` giữ từng quan hệ/quote hợp lệ và prompt few-shot mới, xuất `btl_qwen35_v26-repair_results.zip`).",
        "- Tải **`btl_qwen35_v26-repair_results.zip`** về thư mục gốc dự án.",
        "",
        "## Bước 3 — Gộp nối tiếp Vòng 1 + Vòng 2 trên máy cục bộ",
        "```bash",
        ".venv/bin/python -m scripts.finalize_kaggle_b2 \\",
        "  --repair-zip btl_qwen35_v24-repair_results.zip \\",
        "  --repair-zip btl_qwen35_v26-repair_results.zip",
        "```",
        "",
    ])
    (out_dir / "RUN_ON_KAGGLE_ROUND2.md").write_text(runbook, encoding="utf-8")

    # 3. CPU End-to-End Round-2 Verification Simulation using the EXACT notebook cells
    sim_dir = out_dir / "cpu_round2_simulation"
    sim_dir.mkdir(parents=True, exist_ok=True)
    nb = json.loads(dest_nb.read_text(encoding="utf-8"))
    code_cells = ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]

    with tempfile.TemporaryDirectory() as td_kag:
        kag_in = Path(td_kag) / "kaggle_input" / "btl-qwen35-repair-round2"
        kag_in.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(dest_inputs, kag_in / "btl_qwen35_inputs.zip")
        shutil.copyfile(manifest_path, kag_in / "rejected_323_manifest.jsonl")
        # Also include older 371 manifest in sibling dataset folder to verify PREFERRED_REPAIR_MANIFEST wins!
        old_in = Path(td_kag) / "kaggle_input" / "old-round1"
        old_in.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / "results/research_asia/v24/kaggle_standalone_bundle/kaggle_dataset_upload/rejected_371_manifest.jsonl", old_in / "rejected_371_manifest.jsonl")

        kag_work = Path(td_kag) / "kaggle_working"
        kag_work.mkdir(parents=True, exist_ok=True)

        config_cell = next(c for c in code_cells if "RUN_MODE =" in c)
        eval_cell = next(c for c in code_cells if "def score_scier(" in c)
        runner_cell = next(c for c in code_cells if "def validate_reply(" in c)
        val_cell = next(c for c in code_cells if "NOTEBOOK_CODE_SHA256 =" in c)
        jobs_cell = next(c for c in code_cells if "def select_jobs(" in c)
        export_cell = next(c for c in code_cells if "def export_kaggle_results(" in c)

        ns = {}
        exec(config_cell, ns)
        ns["INPUT_PATH"] = str(dest_inputs)
        ns["REPAIR_MANIFEST_PATH"] = None
        ns["KAGGLE_INPUT_ROOT"] = str(Path(td_kag) / "kaggle_input")

        exec(eval_cell, ns)
        exec(runner_cell, ns)
        exec(val_cell.replace('Path("/kaggle/working")', f'Path("{kag_work}")'), ns)
        exec(jobs_cell[: jobs_cell.index('\n\nif RUN_MODE != "dry_run":')], ns)

        jobs = ns["select_jobs"]()
        job_counts = {name: len(rows) for _task, name, rows, _tot in jobs}
        assert job_counts == {"test": 241, "test_ood": 63, "asia84": 19}, f"Unexpected R2 counts: {job_counts}"

        jobs_by_name = {name: (task, rows, tot) for task, name, rows, tot in jobs}
        # Pick 2 real test rows with repeated words or >=2 entities + 1 real asia row
        t_rows = jobs_by_name["test"][1]
        a_rows = jobs_by_name["asia84"][1]
        test_sample = t_rows[:2]
        asia_sample = a_rows[:2]

        def _fake_qwen_r2(messages, budget):
            payload = json.loads(messages[1]["content"])["items"][0]
            iid = payload["id"]
            if "text" in payload:
                txt = payload["text"]
                toks = [w for w in txt.split() if len(w) >= 4 and w.isalpha()]
                w1 = toks[0] if toks else txt[:4]
                w2 = toks[-1] if len(toks) > 1 else w1
                if iid == test_sample[0]["id"] and len(toks) >= 2 and w1 != w2:
                    # Deliberately return reversed direction (Dataset->Method), quote missing head, + trailing junk
                    return (
                        json.dumps({
                            "items": [{
                                "id": f"scier_test/{iid}",
                                "entities": [
                                    {"id": "e1", "type": "Dataset", "text": w1, "occurrence": 1 if txt.count(w1) > 1 else None},
                                    {"id": "e2", "type": "Method", "text": w2, "occurrence": 1 if txt.count(w2) > 1 else None},
                                ],
                                "relations": [
                                    {"head": "e1", "tail": "e2", "label": "Evaluated-With", "quote": w2},
                                    {"head": "e2", "tail": "missing_id", "label": "Used-For", "quote": txt[:10]},
                                ],
                            }]
                        })
                        + " Note: done."
                    )
                return json.dumps({"items": [{"id": iid, "entities": [], "relations": []}]})
            # Asia simulated item: mix a generic platform candidate (filtered) with supported/empty output
            return json.dumps({
                "items": [{
                    "id": iid,
                    "datasets": [{"dataset": "online insurance platform", "field": "abstract", "quote": "online insurance platform results"}],
                }]
            })

        ns["loaded_model"] = {"id": "Qwen/Qwen3.5-9B", "model_id": "Qwen/Qwen3.5-9B", "revision": "c202236", "quantization": "nf4", "compute_dtype": "float16", "torch": "2.6.0+cpu_sim"}
        ns["jobs"] = [("scier", "test", test_sample, len(ns["scier_rows"]["test"])), ("asia", "asia84", asia_sample, len(ns["asia_rows"]))]
        ns["signature_config"] = {
            "model_id": "Qwen/Qwen3.5-9B", "model_revision": "c202236", "packages": {"transformers": "5.9.0"},
            "quantization": "nf4", "compute_dtype": "float16", "torch": "2.6.0+cpu_sim",
            "input_manifest_sha256": ns["file_digest"](ns["INPUT_ROOT"] / "manifest.json"),
            "code_sha256": "cpu-r2-sim", "batch_items": 1, "repair_mode": True,
        }
        sig = ns["json_digest"](ns["signature_config"])
        ns["state"] = {"schema": ns["CHECKPOINT_SCHEMA"], "signature": sig, "config": ns["signature_config"], "records": {}}
        ckpt_p = ns["RUN_DIR"] / "checkpoint.json"
        ns["run_rows"](test_sample, "scier", _fake_qwen_r2, ns["state"], ckpt_p, 1, 1024, repair_mode=True)
        ns["run_rows"](asia_sample, "asia", _fake_qwen_r2, ns["state"], ckpt_p, 1, 1024, repair_mode=True)

        export_fn_src = export_cell[: export_cell.index('\n\nif RUN_MODE != "dry_run":')]
        exec(export_fn_src, ns)
        ns["export_kaggle_results"]()

        sim_zip = sim_dir / "btl_qwen35_v26-repair_results.zip"
        shutil.copyfile(kag_work / "btl_qwen35_v26-repair_results.zip", sim_zip)

        fin_rep = finalize_b2([ROUND1_RESULTS, sim_zip], input_bundle=dest_inputs, base_zip=BASE_RESULTS, output_dir=sim_dir / "chained_merge_out")

    audit = {
        "round2_bundle_dir": str(out_dir),
        "notebook": str(dest_nb),
        "remaining_manifest_counts": split_counts,
        "upload_files": files_info,
        "cpu_simulation": {
            "auto_selected_323_manifest": True,
            "selected_repair_counts": job_counts,
            "simulated_zip": str(sim_zip),
            "per_round_repaired_counts": fin_rep["merge_audit"]["per_round_repaired_counts"],
            "total_repaired_record_count": fin_rep["merge_audit"]["repaired_record_count"],
            "merged_valid_count": fin_rep["merge_audit"]["merged_valid_count"],
            "original_digest_preserved": fin_rep["merge_audit"]["original_digest_preserved"],
        },
    }
    write_json(out_dir / "round2_prep_audit.json", audit)
    return audit


def main() -> None:
    res = package_round2_bundle()
    print(json.dumps(res, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
