"""Assemble self-contained Kaggle B2-GPU upload bundle and run CPU E2E standalone verification."""
from __future__ import annotations

import hashlib
import json
import re
import shutil
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from research_graph.storage import write_json
from scripts.finalize_kaggle_b2 import finalize_b2
from scripts.import_kaggle_qwen35 import import_kaggle_results

DEFAULT_OUT = ROOT / "results" / "research_asia" / "v24" / "kaggle_standalone_bundle"
INPUT_BUNDLE = ROOT / "kaggle_qwen35" / "btl_qwen35_inputs.zip"
BASE_RESULTS = ROOT / "btl_qwen35_results.zip"
STANDALONE_NB = ROOT / "kaggle_qwen35" / "BTL_Qwen35_Repair_Standalone.ipynb"


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def package_standalone_bundle(out_dir: Path = DEFAULT_OUT) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    upload_dir = out_dir / "kaggle_dataset_upload"
    upload_dir.mkdir(parents=True, exist_ok=True)

    # 1. Export clean 371-ID repair manifest directly from base Kaggle ZIP
    manifest_path = upload_dir / "rejected_371_manifest.jsonl"
    imp_audit = import_kaggle_results(
        INPUT_BUNDLE,
        BASE_RESULTS,
        out_dir / "_base_audit_tmp",
        export_repair_manifest_path=manifest_path,
    )
    shutil.rmtree(out_dir / "_base_audit_tmp", ignore_errors=True)

    # 2. Copy input bundle, notebook, metadata, and runbook
    dest_inputs = upload_dir / "btl_qwen35_inputs.zip"
    shutil.copyfile(INPUT_BUNDLE, dest_inputs)
    dest_nb = out_dir / STANDALONE_NB.name
    shutil.copyfile(STANDALONE_NB, dest_nb)

    metadata = {
        "title": "BTL Qwen3.5-9B Repair Bundle (Inputs + 371 Manifest)",
        "id": "your-kaggle-username/btl-qwen35-repair-bundle",
        "licenses": [{"name": "CC0-1.0"}],
    }
    write_json(upload_dir / "dataset-metadata.json", metadata)

    files_info = {
        fn: {"sha256": _sha256(upload_dir / fn), "bytes": (upload_dir / fn).stat().st_size}
        for fn in ("btl_qwen35_inputs.zip", "rejected_371_manifest.jsonl", "dataset-metadata.json")
    }
    write_json(upload_dir / "BUNDLE_MANIFEST.json", {
        "rejected_total": imp_audit["rejected_total"],
        "files": files_info,
    })

    runbook = "\n".join([
        "# Chạy độc lập Nhánh B2 trên Kaggle GPU T4",
        "",
        "## Bước 1 — Tải bộ dữ liệu lên Kaggle Dataset",
        "- Nén hoặc tải toàn bộ thư mục `kaggle_dataset_upload/` (chứa `btl_qwen35_inputs.zip` 812 KB và `rejected_371_manifest.jsonl` 371 ID) thành một Dataset riêng tư trên Kaggle (ví dụ `btl-qwen35-repair-bundle`).",
        "",
        "## Bước 2 — Chạy Notebook Standalone trên Kaggle GPU",
        f"- Import `{STANDALONE_NB.name}` vào Kaggle Notebook.",
        "- Gắn Dataset vừa tạo qua **Add Input**.",
        "- Trong Settings: chọn Accelerator **GPU T4** (hoặc **GPU T4 x2**) và bật **Internet**.",
        "- Nhấn **Run All** (không cần sửa bất kỳ cell nào: notebook tự động tìm `btl_qwen35_inputs.zip` và `rejected_371_manifest.jsonl` trong `/kaggle/input`, chạy `RUN_MODE='repair'`, `batch=1`, `max_new_tokens=1024`, `repair_mode=True`).",
        "- Khi chạy xong, tải tệp Output **`btl_qwen35_v24-repair_results.zip`** về máy.",
        "",
        "## Bước 3 — Gộp & nghiệm thu F1 cuối trên máy cục bộ",
        "```bash",
        ".venv/bin/python -m scripts.finalize_kaggle_b2 --repair-zip ~/Downloads/btl_qwen35_v24-repair_results.zip",
        "```",
        "",
    ])
    (out_dir / "RUN_ON_KAGGLE.md").write_text(runbook, encoding="utf-8")

    # 3. CPU End-to-End Standalone Verification Simulation using the EXACT notebook cells
    sim_dir = out_dir / "cpu_standalone_simulation"
    sim_dir.mkdir(parents=True, exist_ok=True)
    nb = json.loads(dest_nb.read_text(encoding="utf-8"))
    code_cells = ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]

    with tempfile.TemporaryDirectory() as td_kag:
        kag_in = Path(td_kag) / "kaggle_input" / "btl-qwen35-repair-bundle"
        kag_in.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(dest_inputs, kag_in / "btl_qwen35_inputs.zip")
        shutil.copyfile(manifest_path, kag_in / "rejected_371_manifest.jsonl")
        kag_work = Path(td_kag) / "kaggle_working"
        kag_work.mkdir(parents=True, exist_ok=True)

        # Locate cells cleanly by content marker instead of brittle positional index
        config_cell = next(c for c in code_cells if "RUN_MODE =" in c)
        eval_cell = next(c for c in code_cells if "def score_scier(" in c)
        runner_cell = next(c for c in code_cells if "def validate_reply(" in c)
        val_cell = next(c for c in code_cells if "NOTEBOOK_CODE_SHA256 =" in c)
        jobs_cell = next(c for c in code_cells if "def select_jobs(" in c)
        export_cell = next(c for c in code_cells if "def export_kaggle_results(" in c)

        ns = {}
        exec(config_cell, ns)
        ns["INPUT_PATH"] = None
        ns["REPAIR_MANIFEST_PATH"] = None
        ns["KAGGLE_INPUT_ROOT"] = str(Path(td_kag) / "kaggle_input")
        # Intentionally pass mismatched base ZIP as RESUME_ZIP to prove non-crashing recovery
        ns["RESUME_ZIP"] = str(BASE_RESULTS)

        exec(eval_cell, ns)
        exec(runner_cell, ns)

        val_src = val_cell.replace('Path("/kaggle/working")', f'Path("{kag_work}")')
        exec(val_src, ns)

        select_src = jobs_cell[: jobs_cell.index('\n\nif RUN_MODE != "dry_run":')]
        exec(select_src, ns)

        jobs = ns["select_jobs"]()
        job_counts = {name: len(rows) for _task, name, rows, _tot in jobs}
        assert job_counts == {"test": 276, "test_ood": 75, "asia84": 20}, f"Unexpected repair counts: {job_counts}"

        # Simulate targeted subset on real rejected items (keeping rest pending as valid repair checkpoint)
        rep_manifest_rows = [json.loads(l) for l in manifest_path.read_text(encoding="utf-8").splitlines() if l.strip()]
        jobs_by_name = {name: (task, rows, tot) for task, name, rows, tot in jobs}
        test_rows_rep = jobs_by_name["test"][1]
        repeated_id = next(
            (m["id"].split("/", 1)[-1] for m in rep_manifest_rows if m["split"] == "scier_test" and "cụm từ lặp" in (m.get("reason") or "")),
            test_rows_rep[0]["id"],
        )
        rep_row = next(r for r in test_rows_rep if r["id"] == repeated_id)
        asia_rows_rep = jobs_by_name["asia84"][1]
        # Pick 1 positive reference paper (1511.06385 with CIFAR-10/MNIST in abstract) and 1 negative paper
        asia_cifar_row = next((r for r in asia_rows_rep if r["id"] == "1511.06385"), asia_rows_rep[1])
        asia_other_row = next((r for r in asia_rows_rep if r["id"] != asia_cifar_row["id"]), asia_rows_rep[0])

        def _fake_qwen(messages, budget):
            payload = json.loads(messages[1]["content"])["items"][0]
            iid = payload["id"]
            if "text" in payload:
                txt = payload["text"]
                # Find any repeated word >= 3 chars or fallback to empty valid item
                m_w = re.search(r"\b([A-Za-z][A-Za-z0-9-]{2,})\b.*\b\1\b", txt)
                if m_w:
                    w = m_w.group(1)
                    pos2 = txt.rfind(w)
                    q_slice = txt[max(0, pos2 - 5):min(len(txt), pos2 + len(w) + 5)]
                    return json.dumps({"items": [{"id": iid, "entities": [{"id": "m1", "type": "Method", "text": w, "occurrence": txt[:pos2].count(w) + 1}], "relations": []}]}, ensure_ascii=False)
                return json.dumps({"items": [{"id": iid, "entities": [], "relations": []}]}, ensure_ascii=False)
            if iid == asia_cifar_row["id"]:
                abs_txt = payload["fields"].get("abstract", "")
                for ds_cand in ("CIFAR-10", "MNIST"):
                    if ds_cand in abs_txt:
                        idx = abs_txt.index(ds_cand)
                        sent_l = max(0, abs_txt.rfind(".", 0, idx) + 1)
                        while sent_l < len(abs_txt) and abs_txt[sent_l].isspace():
                            sent_l += 1
                        sent_r = abs_txt.find(".", idx)
                        sent_r = len(abs_txt) if sent_r == -1 else sent_r + 1
                        quote = abs_txt[sent_l:sent_r]
                        if ns["ASIA_EVAL_CUE"].search(quote):
                            return json.dumps({"items": [{"id": iid, "datasets": [{"dataset": ds_cand, "field": "abstract", "quote": quote}]}]}, ensure_ascii=False)
                return json.dumps({"items": [{"id": iid, "datasets": []}]}, ensure_ascii=False)
            return json.dumps({"items": [{"id": iid, "datasets": []}]}, ensure_ascii=False)

        loaded_model = {"id": "Qwen/Qwen3.5-9B", "model_id": "Qwen/Qwen3.5-9B", "revision": "c202236", "quantization": "nf4", "compute_dtype": "float16", "torch": "2.6.0+cpu_sim"}
        ns["loaded_model"] = loaded_model
        ns["jobs"] = [("scier", "test", [rep_row], len(ns["scier_rows"]["test"])), ("asia", "asia84", [asia_other_row, asia_cifar_row], len(ns["asia_rows"]))]
        sig_cfg = {
            "model_id": "Qwen/Qwen3.5-9B", "model_revision": loaded_model["revision"], "packages": ["sim"],
            "quantization": "nf4", "compute_dtype": "float16", "attention": "sdpa", "torch": loaded_model["torch"],
            "seed": 42, "input_manifest_sha256": ns["file_digest"](ns["INPUT_ROOT"] / "manifest.json"),
            "code_sha256": ns["NOTEBOOK_CODE_SHA256"], "prompt_sha256": ns["json_digest"]([ns["SCIER_PROMPT"], ns["ASIA_PROMPT"]]),
            "batch_items": ns["EFFECTIVE_BATCH"], "max_prompt_tokens": ns["MAX_PROMPT_TOKENS"],
            "max_new_tokens": ns["EFFECTIVE_NEW_TOKENS"], "repair_mode": True,
        }
        ckpt_p = ns["RUN_DIR"] / "checkpoint.json"
        # Exercise stale RESUME_ZIP fallback guard cleanly
        try:
            st_obj = ns["open_checkpoint"](ckpt_p, sig_cfg, ns["RESUME_ZIP"])
            raise AssertionError("Expected mismatched base RESUME_ZIP to raise ValueError before repair guard")
        except ValueError:
            st_obj = {"schema": ns["CHECKPOINT_SCHEMA"], "signature": ns["json_digest"](sig_cfg), "config": sig_cfg, "records": {}}
        ns["write_json_atomic"](ckpt_p, st_obj)
        for task, name, rows, _tot in ns["jobs"]:
            ns["run_rows"](rows, task, _fake_qwen, st_obj, ckpt_p, ns["EFFECTIVE_BATCH"], ns["EFFECTIVE_NEW_TOKENS"], repair_mode=True)

        ns["signature_config"] = sig_cfg
        ns["state"] = st_obj
        ns["STOP_AFTER_MINUTES"] = None
        exp_cell = export_cell.replace('Path("/kaggle/working")', f'Path("{kag_work}")')
        exp_fn_src = exp_cell[: exp_cell.index('\n\nif RUN_MODE != "dry_run":')]
        exec(exp_fn_src, ns)
        ns["WORK_ROOT"] = kag_work
        ns["export_kaggle_results"]()

        sim_zip = kag_work / "btl_qwen35_v24-repair_results.zip"
        assert sim_zip.is_file(), "Standalone simulation failed to create repair ZIP"
        copied_sim_zip = sim_dir / sim_zip.name
        shutil.copyfile(sim_zip, copied_sim_zip)

        fin_rep = finalize_b2(copied_sim_zip, INPUT_BUNDLE, BASE_RESULTS, sim_dir / "merged_review")

    summary = {
        "standalone_bundle_dir": str(out_dir),
        "upload_files": files_info,
        "notebook": str(dest_nb),
        "cpu_simulation": {
            "auto_discovered_inputs": True,
            "auto_discovered_manifest": True,
            "selected_repair_counts": job_counts,
            "simulated_zip": str(copied_sim_zip),
            "repaired_record_count": fin_rep["merge_audit"]["repaired_record_count"],
            "merged_valid_count": fin_rep["merge_audit"]["merged_valid_count"],
            "original_digest_preserved": fin_rep["merge_audit"]["original_digest_preserved"],
            "asia_filtered_strict_f1": fin_rep["asia_merged_summary"]["filtered_strict"]["f1"],
        },
    }
    write_json(out_dir / "standalone_prep_audit.json", summary)
    return summary


def main() -> None:
    res = package_standalone_bundle()
    print(json.dumps(res, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
