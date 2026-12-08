"""B2 (v23) audit, Kaggle repair readiness packager, and live <=9B OpenRouter repair runner."""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import platform
import shutil
import subprocess
import sys
import tempfile
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from kaggle_qwen35.btl_eval import load_asia, load_scier, score_asia, score_scier
from kaggle_qwen35.btl_runner import (
    ASIA_PROMPT,
    CHECKPOINT_SCHEMA,
    SCIER_PROMPT,
    InvalidOutput,
    _is_generic_dataset_phrase,
    _validate_scier,
    export_rows,
    file_digest,
    json_digest,
    make_messages,
    open_checkpoint,
    predictions_for,
    run_rows,
    write_json_atomic,
    write_jsonl,
)
from research_graph.slm import OpenRouterSLM, SLMError, SLMRateLimitError
from research_graph.storage import write_json
from scripts.import_kaggle_qwen35 import (
    _verify_asia_record,
    _verify_scier_record,
    import_kaggle_results,
    merge_repair_zips,
)

DEFAULT_INPUT_BUNDLE = ROOT / "kaggle_qwen35" / "btl_qwen35_inputs.zip"
DEFAULT_RESULTS_ZIP = ROOT / "btl_qwen35_results.zip"
DEFAULT_OUT_DIR = ROOT / "results" / "research_asia" / "v23"
NOTEBOOK_PATH = ROOT / "kaggle_qwen35" / "BTL_Qwen35_Kaggle.ipynb"


def _probe_runtime() -> dict:
    info = {
        "platform": platform.platform(),
        "machine": platform.machine(),
        "python": sys.version.split()[0],
        "kaggle_cli": shutil.which("kaggle") is not None,
    }
    for pkg in ("torch", "transformers", "mlx"):
        info[f"has_{pkg}"] = importlib.util.find_spec(pkg) is not None
    try:
        slm = OpenRouterSLM(timeout=15)
        info["openrouter_configured"] = slm.configured
        info["openrouter_model"] = slm.model
        info["openrouter_metadata"] = slm.metadata()
    except Exception as exc:  # pragma: no cover - defensive probe
        info["openrouter_configured"] = False
        info["openrouter_error"] = str(exc)
    return info


def _extract_bundle_and_results(input_bundle: Path, results_zip: Path):
    with ZipFile(input_bundle) as in_zf, tempfile.TemporaryDirectory() as tmp_in:
        in_manifest_sha = hashlib.sha256(in_zf.read("manifest.json")).hexdigest()
        in_zf.extractall(tmp_in)
        in_root = Path(tmp_in)
        scier_splits = {sp: load_scier(in_root / "scier", sp) for sp in ("dev", "test", "test_ood")}
        asia_rows = load_asia(in_root)
        baseline_asia = json.loads((in_root / "baseline" / "asia_v5_metrics.json").read_text(encoding="utf-8"))
        baseline_scier = json.loads((in_root / "baseline" / "scier_v7_metrics.json").read_text(encoding="utf-8"))
    with ZipFile(results_zip) as res_zf:
        checkpoint = json.loads(res_zf.read("checkpoint.json").decode("utf-8"))
        run_manifest = json.loads(res_zf.read("run_manifest.json").decode("utf-8"))
    return {
        "in_manifest_sha": in_manifest_sha,
        "scier_splits": scier_splits,
        "asia_rows": asia_rows,
        "baseline_asia": baseline_asia,
        "baseline_scier": baseline_scier,
        "checkpoint": checkpoint,
        "run_manifest": run_manifest,
    }


def _collect_invalid_breakdown(checkpoint: dict, run_manifest: dict, scier_splits: dict, asia_rows: list[dict]) -> dict:
    records = checkpoint.get("records") or {}
    sel = run_manifest.get("selected_ids") or {}
    by_split = {}
    error_totals = Counter()
    rejected_ids_by_split = {}
    scier_rows_by_id = {
        sp: {r["id"]: r for r in rows} for sp, rows in scier_splits.items()
    }
    asia_by_id = {r["id"]: r for r in asia_rows}

    for sp, selected_ids in sel.items():
        prefix = "asia" if sp == "asia84" else "scier"
        tname = "asia" if sp == "asia84" else f"scier_{sp}"
        err_counts = Counter()
        status_counts = Counter()
        repeated_mention_sentences = 0
        for iid in selected_ids:
            rec = records.get(f"{prefix}/{iid}") or {}
            st = rec.get("status", "pending")
            status_counts[st] += 1
            if st != "valid":
                err = rec.get("error") or st
                err_counts[err] += 1
                error_totals[f"{tname}:{err}"] += 1
                rejected_ids_by_split.setdefault(tname, []).append({"id": iid, "split": tname, "status": st, "reason": err})
                if sp != "asia84" and "khi cụm từ lặp" in err:
                    row = scier_rows_by_id[sp][iid]
                    if len(row["text"].split()) != len(set(row["text"].split())):
                        repeated_mention_sentences += 1
        by_split[tname] = {
            "total_selected": len(selected_ids),
            "status_counts": dict(status_counts),
            "error_counts": dict(err_counts.most_common()),
            "repeated_token_error_sentences": repeated_mention_sentences,
        }
    return {
        "by_split": by_split,
        "top_errors": error_totals.most_common(20),
        "rejected_ids_by_split": rejected_ids_by_split,
        "total_rejected": sum(len(v) for v in rejected_ids_by_split.values()),
    }


def _extract_valid_predictions(checkpoint: dict, run_manifest: dict, scier_splits: dict, asia_rows: list[dict]) -> dict:
    records = checkpoint.get("records") or {}
    sel = run_manifest.get("selected_ids") or {}
    out = {}
    for sp, selected_ids in sel.items():
        if sp == "asia84":
            asia_by_id = {r["id"]: r for r in asia_rows}
            preds = {}
            for iid in selected_ids:
                rec = records.get(f"asia/{iid}") or {}
                if rec.get("status") == "valid":
                    ok, _, norm = _verify_asia_record(rec.get("prediction"), asia_by_id[iid])
                    if ok and norm is not None:
                        preds[iid] = norm
            out["asia"] = preds
        else:
            row_map = {r["id"]: r for r in scier_splits[sp]}
            preds = {}
            for iid in selected_ids:
                rec = records.get(f"scier/{iid}") or {}
                if rec.get("status") == "valid":
                    ok, _ = _verify_scier_record(rec.get("prediction"), row_map[iid]["text"])
                    if ok:
                        preds[iid] = rec["prediction"]
            out[f"scier_{sp}"] = preds
    return out


def _filter_asia_generic(preds: dict[str, dict]) -> tuple[dict[str, dict], list[dict]]:
    filtered = {}
    removed = []
    for iid, pred in preds.items():
        clean = []
        for item in pred.get("datasets", []):
            name = item.get("dataset", "")
            if _is_generic_dataset_phrase(name):
                removed.append({"id": iid, "dataset": name, "quote": item.get("quote", "")})
            else:
                clean.append(item)
        filtered[iid] = {"datasets": clean}
    return filtered, removed


def _filter_scier_generic_eval(preds: dict[str, dict]) -> tuple[dict[str, dict], list[dict]]:
    filtered = {}
    removed = []
    for iid, pred in preds.items():
        ents = {e["id"]: e for e in pred.get("entities", [])}
        kept_rels = []
        for rel in pred.get("relations", []):
            tail = ents.get(rel.get("tail"), {})
            if rel.get("label") == "Evaluated-With" and _is_generic_dataset_phrase(tail.get("text", "")):
                removed.append({"id": iid, "tail": tail.get("text", ""), "quote": rel.get("quote", "")})
            else:
                kept_rels.append(rel)
        filtered[iid] = {"entities": pred.get("entities", []), "relations": kept_rels}
    return filtered, removed


def _scier_gold_generic_safety(scier_splits: dict, input_bundle: Path) -> dict:
    with ZipFile(input_bundle) as zf, tempfile.TemporaryDirectory() as td:
        zf.extractall(td)
        train_rows = load_scier(Path(td) / "scier", "train")
    all_splits = {"train": train_rows, **scier_splits}
    total_eval_tails = 0
    hits = []
    for sp, rows in all_splits.items():
        for row in rows:
            for pair in row.get("gold_relations", []):
                if pair[0] == "Evaluated-With":
                    total_eval_tails += 1
                    tail_text = pair[4]
                    if _is_generic_dataset_phrase(tail_text):
                        hits.append({"split": sp, "id": row["id"], "tail": tail_text})
    return {"total_scier_evaluated_with_gold": total_eval_tails, "generic_phrase_hits": len(hits), "examples": hits[:10]}


def _probe_pipeline_behaviors(input_bundle: Path, results_zip: Path, in_manifest_sha: str, runtime: dict) -> dict:
    probe = {}
    # Probe 1: RESUME_ZIP crash if code SHA / batch_items changes vs btl_qwen35_results.zip
    with tempfile.TemporaryDirectory() as td:
        tmp_ckpt = Path(td) / "checkpoint.json"
        new_cfg = {
            "model_id": "Qwen/Qwen3.5-9B",
            "input_manifest_sha256": in_manifest_sha,
            "code_sha256": "v23_changed_hash",
            "prompt_sha256": json_digest([SCIER_PROMPT, ASIA_PROMPT]),
            "batch_items": 1,
            "max_prompt_tokens": 3072,
            "max_new_tokens": 896,
        }
        try:
            open_checkpoint(tmp_ckpt, new_cfg, results_zip)
            probe["resume_zip_signature_mismatch"] = {"raised": False, "error": None}
        except ValueError as exc:
            probe["resume_zip_signature_mismatch"] = {"raised": True, "error": str(exc)}

    # Probe 2: repeated entity mention without occurrence but with unique disambiguating relation quote
    sample_row = {
        "id": "probe-repeated",
        "text": "We first discuss BERT embeddings, and later evaluate BERT on GLUE cleanly.",
    }
    sample_item = {
        "id": "probe-repeated",
        "entities": [
            {"id": "m1", "type": "Method", "text": "BERT"},
            {"id": "d1", "type": "Dataset", "text": "GLUE"},
        ],
        "relations": [
            {"head": "m1", "tail": "d1", "label": "Evaluated-With", "quote": "evaluate BERT on GLUE"}
        ],
    }
    try:
        validated = _validate_scier(sample_item, sample_row)
        probe["repeated_mention_unique_quote"] = {"accepted": True, "resolved_entities": validated["entities"], "error": None}
    except InvalidOutput as exc:
        probe["repeated_mention_unique_quote"] = {"accepted": False, "resolved_entities": None, "error": str(exc)}

    # Probe 3: genuinely ambiguous repeated entity mention without any disambiguating quote MUST still fail
    ambiguous_item = {
        "id": "probe-ambiguous",
        "entities": [{"id": "m1", "type": "Method", "text": "BERT"}],
        "relations": [],
    }
    try:
        _validate_scier(ambiguous_item, sample_row)
        probe["truly_ambiguous_repeated_mention_rejected"] = False
    except InvalidOutput:
        probe["truly_ambiguous_repeated_mention_rejected"] = True

    # Probe 4: generated notebook RUN_MODE='repair' effective settings, stale RESUME_ZIP fallback & select_jobs(manifest)
    if NOTEBOOK_PATH.is_file():
        nb = json.loads(NOTEBOOK_PATH.read_text(encoding="utf-8"))
        code_src = "\n\n".join("".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code")
        probe["notebook_has_repair_effective_batch_1"] = (
            'EFFECTIVE_BATCH = 1 if RUN_MODE == "repair" else BATCH_ITEMS' in code_src
        )
        probe["notebook_has_repair_stale_resume_guard"] = (
            "bỏ qua checkpoint/RESUME_ZIP lệch chữ ký" in code_src
        )
        probe["notebook_has_repair_tag_v23"] = 'REPAIR_TAG = "v23-repair"' in code_src
    return probe


def _score_snapshot(scier_splits: dict, asia_rows: list[dict], preds_by_task: dict) -> dict:
    asia_raw = score_asia(asia_rows, preds_by_task["asia"])
    asia_filt_preds, asia_removed = _filter_asia_generic(preds_by_task["asia"])
    asia_filt = score_asia(asia_rows, asia_filt_preds)

    scier_out = {}
    for sp in ("test", "test_ood"):
        tname = f"scier_{sp}"
        raw_sc = score_scier(scier_splits[sp], preds_by_task[tname])
        filt_preds, removed_sc = _filter_scier_generic_eval(preds_by_task[tname])
        filt_sc = score_scier(scier_splits[sp], filt_preds)
        scier_out[tname] = {
            "raw": raw_sc,
            "post_filtered_eval_with": filt_sc,
            "removed_generic_eval_with": removed_sc,
        }
    return {
        "asia_raw": asia_raw,
        "asia_post_filtered_generic": asia_filt,
        "asia_removed_generic": asia_removed,
        "scier": scier_out,
    }


def run_before(input_bundle: Path, results_zip: Path, out_dir: Path) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    runtime = _probe_runtime()
    data = _extract_bundle_and_results(input_bundle, results_zip)
    breakdown = _collect_invalid_breakdown(data["checkpoint"], data["run_manifest"], data["scier_splits"], data["asia_rows"])
    valid_preds = _extract_valid_predictions(data["checkpoint"], data["run_manifest"], data["scier_splits"], data["asia_rows"])
    scores = _score_snapshot(data["scier_splits"], data["asia_rows"], valid_preds)
    gold_safety = _scier_gold_generic_safety(data["scier_splits"], input_bundle)
    probes = _probe_pipeline_behaviors(input_bundle, results_zip, data["in_manifest_sha"], runtime)

    audit = {
        "phase": "before",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "runtime": runtime,
        "input_bundle": str(input_bundle),
        "results_zip": str(results_zip),
        "baselines": {
            "asia_v5": data["baseline_asia"],
            "scier_v7": data["baseline_scier"],
        },
        "invalid_breakdown": breakdown,
        "scores": scores,
        "scier_gold_generic_safety": gold_safety,
        "pipeline_probes": probes,
    }
    write_json(out_dir / "b2_before_audit.json", audit)
    return audit


def _package_kaggle_repair_ready(input_bundle: Path, results_zip: Path, out_dir: Path) -> Path:
    ready_dir = out_dir / "kaggle_repair_ready"
    ready_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = ready_dir / "rejected_371_manifest.jsonl"
    subprocess.run(
        [
            sys.executable,
            "-m",
            "scripts.import_kaggle_qwen35",
            "--input-bundle",
            str(input_bundle),
            "--results-zip",
            str(results_zip),
            "--export-repair-manifest",
            str(manifest_path),
            "--output",
            str(ready_dir / "base_import_check"),
        ],
        cwd=str(ROOT),
        check=True,
    )
    if NOTEBOOK_PATH.is_file():
        shutil.copyfile(NOTEBOOK_PATH, ready_dir / NOTEBOOK_PATH.name)
    readme = {
        "purpose": "Ready-to-upload Kaggle T4 repair bundle generated after v23 pipeline fixes.",
        "notebook": NOTEBOOK_PATH.name,
        "manifest": manifest_path.name,
        "kaggle_settings": {
            "RUN_MODE": "repair",
            "REPAIR_MANIFEST_PATH": "/kaggle/input/<repair-dataset>/rejected_371_manifest.jsonl",
            "REPAIR_TAG": "v23-repair",
            "MODEL_VARIANT": "9b",
            "RESUME_ZIP": None,
        },
    }
    write_json(ready_dir / "kaggle_repair_instructions.json", readme)
    return manifest_path


def _deterministic_repair_slice(manifest_rows: list[dict], asia_limit: int = 20, scier_test_limit: int = 20, scier_ood_limit: int = 10) -> dict[str, list[str]]:
    by_sp = {"asia": [], "scier_test": [], "scier_test_ood": []}
    for row in manifest_rows:
        sp = row.get("split")
        if sp in by_sp:
            raw_id = row["id"].split("/", 1)[-1]
            by_sp[sp].append(raw_id)
    return {
        "asia": by_sp["asia"][:asia_limit],
        "test": sorted(by_sp["scier_test"], key=lambda x: json_digest(x))[:scier_test_limit],
        "test_ood": sorted(by_sp["scier_test_ood"], key=lambda x: json_digest(x))[:scier_ood_limit],
    }


def _run_openrouter_repair(
    input_bundle: Path,
    base_zip: Path,
    manifest_path: Path,
    out_dir: Path,
    asia_limit: int = 8,
    scier_test_limit: int = 6,
    scier_ood_limit: int = 4,
    min_interval: float = 4.5,
    reset_checkpoint: bool = False,
) -> dict:
    repair_dir = out_dir / "openrouter_repair_run"
    repair_dir.mkdir(parents=True, exist_ok=True)
    slm = OpenRouterSLM(timeout=60)
    meta = slm.check_available()
    data = _extract_bundle_and_results(input_bundle, base_zip)
    manifest_rows = [json.loads(ln) for ln in manifest_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    slice_ids = _deterministic_repair_slice(manifest_rows, asia_limit, scier_test_limit, scier_ood_limit)

    scier_test_rows = [r for r in data["scier_splits"]["test"] if r["id"] in set(slice_ids["test"])]
    scier_ood_rows = [r for r in data["scier_splits"]["test_ood"] if r["id"] in set(slice_ids["test_ood"])]
    asia_target_rows = [r for r in data["asia_rows"] if r["id"] in set(slice_ids["asia"])]

    sig_cfg = {
        "model_id": meta["model"],
        "model_parameters": meta["parameters"],
        "provider": "OpenRouter",
        "free_only": True,
        "input_manifest_sha256": data["in_manifest_sha"],
        "prompt_sha256": json_digest([SCIER_PROMPT, ASIA_PROMPT]),
        "batch_items": 1,
        "max_prompt_tokens": 3072,
        "max_new_tokens": 2400,
        "slice": slice_ids,
    }
    ckpt_path = repair_dir / "checkpoint.json"
    if reset_checkpoint and ckpt_path.exists():
        ckpt_path.unlink()
    try:
        state = open_checkpoint(ckpt_path, sig_cfg)
    except ValueError:
        if ckpt_path.exists():
            ckpt_path.unlink()
        state = open_checkpoint(ckpt_path, sig_cfg)

    usage_totals = {
        "prompt_tokens": 0,
        "completion_tokens": 0,
        "calls": 0,
        "slm_errors": {},
        "rate_limited": False,
    }
    last_call = [0.0]

    def generate(messages, budget):
        if min_interval > 0 and last_call[0] > 0:
            wait_s = min_interval - (time.monotonic() - last_call[0])
            if wait_s > 0:
                time.sleep(wait_s)
        last_call[0] = time.monotonic()
        system = messages[0]["content"]
        user_payload = json.loads(messages[1]["content"])
        try:
            obj, info = slm.complete_json(system, user_payload, max_tokens=max(2400, budget))
            u = info.get("usage") or {}
            usage_totals["prompt_tokens"] += int(u.get("prompt_tokens") or 0)
            usage_totals["completion_tokens"] += int(u.get("completion_tokens") or 0)
            usage_totals["calls"] += 1
            return json.dumps(obj, ensure_ascii=False)
        except SLMRateLimitError:
            usage_totals["rate_limited"] = True
            raise
        except SLMError as exc:
            err_key = str(exc)
            usage_totals["slm_errors"][err_key] = usage_totals["slm_errors"].get(err_key, 0) + 1
            # Feed non-JSON / incomplete completion back through validate_reply so single failure triggers retry cleanly
            return json.dumps({"invalid_slm_completion": err_key}, ensure_ascii=False)

    jobs = [
        ("asia", "asia84", asia_target_rows, len(data["asia_rows"])),
        ("scier", "test", scier_test_rows, len(data["scier_splits"]["test"])),
        ("scier", "test_ood", scier_ood_rows, len(data["scier_splits"]["test_ood"])),
    ]
    for task, name, rows, _total in jobs:
        if usage_totals["rate_limited"]:
            break
        try:
            run_rows(rows, task, generate, state, ckpt_path, batch_size=1, max_new_tokens=2400)
        except SLMRateLimitError:
            write_json_atomic(ckpt_path, state)
            break

    # Package verified repair ZIP conforming strictly to btl-qwen35-results-v1 contract
    names = ["checkpoint.json"]
    selected_cohorts = {}
    evaluations = {"scier": {}, "asia": {}}
    edge_rows = []
    for task, name, rows, total in jobs:
        preds = predictions_for(rows, task, state)
        selected_cohorts[name] = [r["id"] for r in rows]
        metrics = score_scier(rows, preds) if task == "scier" else score_asia(rows, preds)
        metrics["runtime_statuses"] = dict(Counter(r["status"] for r in export_rows(rows, task, state)))
        metrics["dataset_total"] = total
        metrics["entire_dataset_split"] = False
        metrics["full_split_score_ready"] = False
        evaluations[task][name] = metrics
        pred_file = f"predictions_{name}.jsonl"
        write_jsonl(repair_dir / pred_file, export_rows(rows, task, state))
        names.append(pred_file)
        if task == "asia":
            for row in rows:
                for ev in preds.get(row["id"], []):
                    edge_rows.append({
                        "source": f'paper:{row["paper_id"]}',
                        "relation": "EVALUATED_ON",
                        "target_type": "Dataset",
                        "target_name": ev["dataset"],
                        "paper_id": row["paper_id"],
                        "field": ev["field"],
                        "quote": ev["quote"],
                        "start": ev["start"],
                        "end": ev["end"],
                        "model_id": meta["model"],
                        "status": "candidate_requires_evaluation",
                    })
    for task, res in evaluations.items():
        fn = f"evaluation_{task}.json"
        write_json_atomic(repair_dir / fn, res)
        names.append(fn)
    write_jsonl(repair_dir / "candidate_asia_edges.jsonl", edge_rows)
    names.append("candidate_asia_edges.jsonl")
    write_json_atomic(
        repair_dir / "run_manifest.json",
        {
            "schema": "btl-qwen35-results-v1",
            "created_at_utc": datetime.now(timezone.utc).isoformat(),
            "mode": "repair_openrouter_slm",
            "model": {"id": meta["model"], **meta},
            "config": sig_cfg,
            "checkpoint_signature": state["signature"],
            "selected_ids": selected_cohorts,
            "outputs": {fn: file_digest(repair_dir / fn) for fn in names},
        },
    )
    names.append("run_manifest.json")
    repair_zip = out_dir / "repair_openrouter_v23.zip"
    with ZipFile(repair_zip, "w", compression=ZIP_DEFLATED) as zf:
        for fn in names:
            zf.write(repair_dir / fn, arcname=fn)

    merged_dir = out_dir / "merged_openrouter_review"
    merge_audit = merge_repair_zips(input_bundle, base_zip, repair_zip, merged_dir)
    return {
        "model_metadata": meta,
        "slice_counts": {k: len(v) for k, v in slice_ids.items()},
        "usage_totals": usage_totals,
        "repair_zip": str(repair_zip),
        "merged_dir": str(merged_dir),
        "merge_audit": merge_audit,
        "repair_split_statuses": {
            f"{task}_{name}": dict(Counter(r["status"] for r in export_rows(rows, task, state)))
            for task, name, rows, _ in jobs
        },
    }


def run_after(
    input_bundle: Path,
    results_zip: Path,
    out_dir: Path,
    live: bool,
    asia_limit: int,
    scier_test_limit: int,
    scier_ood_limit: int,
    min_interval: float = 4.5,
    reset_checkpoint: bool = False,
) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = _package_kaggle_repair_ready(input_bundle, results_zip, out_dir)
    base_review_dir = out_dir / "base_postfilter_review"
    base_import_audit = import_kaggle_results(input_bundle, results_zip, base_review_dir)

    runtime = _probe_runtime()
    data = _extract_bundle_and_results(input_bundle, results_zip)
    probes = _probe_pipeline_behaviors(input_bundle, results_zip, data["in_manifest_sha"], runtime)

    live_summary = None
    if live:
        live_summary = _run_openrouter_repair(
            input_bundle,
            results_zip,
            manifest_path,
            out_dir,
            asia_limit=asia_limit,
            scier_test_limit=scier_test_limit,
            scier_ood_limit=scier_ood_limit,
            min_interval=min_interval,
            reset_checkpoint=reset_checkpoint,
        )

    after_audit = {
        "phase": "after",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "runtime": runtime,
        "pipeline_probes_after": probes,
        "kaggle_repair_ready_dir": str(out_dir / "kaggle_repair_ready"),
        "base_postfilter_review_dir": str(base_review_dir),
        "base_import_summary": {
            sp: {
                "status_counts": info["status_counts"],
                "asia_raw_vs_filtered": info.get("filtered_asia"),
            }
            for sp, info in base_import_audit["splits"].items()
        },
        "live_openrouter_repair": live_summary,
    }
    write_json(out_dir / "b2_after_audit.json", after_audit)
    return after_audit


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase", choices=("before", "after"), required=True)
    parser.add_argument("--input-bundle", type=Path, default=DEFAULT_INPUT_BUNDLE)
    parser.add_argument("--results-zip", type=Path, default=DEFAULT_RESULTS_ZIP)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--live", action="store_true", help="Run live hosted <=9B OpenRouter repair slice")
    parser.add_argument("--asia-limit", type=int, default=8)
    parser.add_argument("--scier-test-limit", type=int, default=6)
    parser.add_argument("--scier-ood-limit", type=int, default=4)
    parser.add_argument("--min-interval", type=float, default=4.5)
    parser.add_argument("--reset-live-checkpoint", action="store_true")
    args = parser.parse_args()

    if args.phase == "before":
        res = run_before(args.input_bundle, args.results_zip, args.out_dir)
        print(json.dumps({
            "phase": "before",
            "total_rejected": res["invalid_breakdown"]["total_rejected"],
            "asia_raw_f1": res["scores"]["asia_raw"]["strict"]["f1"],
            "asia_filtered_f1": res["scores"]["asia_post_filtered_generic"]["strict"]["f1"],
            "probes": res["pipeline_probes"],
        }, ensure_ascii=False, indent=2))
    else:
        res = run_after(
            args.input_bundle,
            args.results_zip,
            args.out_dir,
            live=args.live,
            asia_limit=args.asia_limit,
            scier_test_limit=args.scier_test_limit,
            scier_ood_limit=args.scier_ood_limit,
            min_interval=args.min_interval,
            reset_checkpoint=args.reset_live_checkpoint,
        )
        print(json.dumps({
            "phase": "after",
            "probes": res["pipeline_probes_after"],
            "live_ran": res["live_openrouter_repair"] is not None,
        }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
