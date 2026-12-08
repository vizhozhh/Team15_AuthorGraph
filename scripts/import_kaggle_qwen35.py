"""Import, audit, and locally recompute metrics from Kaggle Qwen3.5 result ZIPs."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
import tempfile
from collections import Counter
from pathlib import Path
from zipfile import ZipFile

from kaggle_qwen35.btl_eval import load_asia, load_scier, score_asia, score_scier
from kaggle_qwen35.btl_runner import CHECKPOINT_SCHEMA, _is_generic_dataset_phrase, json_digest
from research_graph.storage import write_json


def _safe_zip_members(zf: ZipFile) -> list[str]:
    names = []
    seen = set()
    for info in zf.infolist():
        name = info.filename
        if name.endswith("/"):
            continue
        if name.startswith(("/", "\\")) or ".." in Path(name).parts or "\\" in name:
            raise ValueError(f"Đường dẫn không an toàn trong ZIP: {name}")
        if name in seen:
            raise ValueError(f"Trùng tên thành viên trong ZIP: {name}")
        seen.add(name)
        names.append(name)
    return names


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _verify_scier_record(pred: dict, source_text: str) -> tuple[bool, str | None]:
    if not isinstance(pred, dict):
        return False, "prediction_not_dict"
    ents = pred.get("entities", [])
    rels = pred.get("relations", [])
    if not isinstance(ents, list) or not isinstance(rels, list):
        return False, "missing_entities_or_relations_list"
    ent_by_id = {}
    for e in ents:
        eid = e.get("id")
        if not eid or eid in ent_by_id:
            return False, f"duplicate_or_missing_entity_id:{eid}"
        st, en, txt = e.get("start"), e.get("end"), e.get("text", "")
        if not isinstance(st, int) or not isinstance(en, int) or not (0 <= st < en <= len(source_text)):
            return False, f"invalid_entity_offset:{eid}"
        if source_text[st:en] != txt:
            return False, f"entity_offset_mismatch:{eid}"
        ent_by_id[eid] = e

    seen_rels = set()
    for r in rels:
        h, t, lbl = r.get("head"), r.get("tail"), r.get("label")
        if h not in ent_by_id or t not in ent_by_id:
            return False, f"missing_endpoint:{h}->{t}"
        he, te = ent_by_id[h], ent_by_id[t]
        expected = {"Evaluated-With": ("Method", "Dataset"), "Used-For": ("Method", "Task")}.get(lbl)
        if expected != (he.get("type"), te.get("type")):
            return False, f"invalid_direction_or_type:{lbl}"
        q_st, q_en, quote = r.get("start"), r.get("end"), r.get("quote", "")
        if not isinstance(q_st, int) or not isinstance(q_en, int) or not (0 <= q_st < q_en <= len(source_text)):
            return False, f"invalid_quote_offset:{h}->{t}"
        if source_text[q_st:q_en] != quote:
            return False, f"quote_offset_mismatch:{h}->{t}"
        if not (q_st <= he["start"] and he["end"] <= q_en and q_st <= te["start"] and te["end"] <= q_en):
            return False, f"quote_missing_endpoint:{h}->{t}"
        rkey = (lbl, he.get("type"), he["text"].lower(), te.get("type"), te["text"].lower())
        if rkey in seen_rels:
            return False, f"duplicate_relation:{rkey}"
        seen_rels.add(rkey)
    return True, None


def _verify_asia_record(pred, row: dict) -> tuple[bool, str | None, dict | None]:
    if isinstance(pred, list):
        datasets = pred
    elif isinstance(pred, dict) and isinstance(pred.get("datasets"), list):
        datasets = pred["datasets"]
    else:
        return False, "invalid_asia_prediction", None
    for item in datasets:
        if not isinstance(item, dict):
            return False, "invalid_asia_item", None
        field = item.get("field")
        text = row["fields"].get(field, "")
        st, en, quote = item.get("start"), item.get("end"), item.get("quote", "")
        if not isinstance(st, int) or not isinstance(en, int) or not (0 <= st < en <= len(text)):
            return False, f"invalid_asia_offset:{field}", None
        if text[st:en] != quote:
            return False, f"asia_quote_mismatch:{field}", None
        ds_name = item.get("dataset") or item.get("name")
        if not isinstance(ds_name, str) or not ds_name.strip():
            return False, "asia_missing_dataset_field", None
        if ds_name not in quote:
            return False, "asia_dataset_not_in_quote", None
    return True, None, {"datasets": datasets}


def import_kaggle_results(
    input_bundle: Path,
    results_zip: Path,
    output_dir: Path,
    export_repair_manifest_path: Path | None = None,
) -> dict:
    output_dir.mkdir(parents=True, exist_ok=True)
    with ZipFile(input_bundle) as in_zf:
        _safe_zip_members(in_zf)
        in_manifest_bytes = in_zf.read("manifest.json")
        in_manifest_sha = _sha256_bytes(in_manifest_bytes)
        in_manifest = json.loads(in_manifest_bytes.decode("utf-8"))

        with tempfile.TemporaryDirectory() as tmp:
            in_zf.extractall(tmp)
            tmp_root = Path(tmp)
            scier_splits = {sp: load_scier(tmp_root / "scier", sp) for sp in ("dev", "test", "test_ood")}
            asia_rows = load_asia(tmp_root)

    with ZipFile(results_zip) as res_zf:
        members = _safe_zip_members(res_zf)
        for req in ("run_manifest.json", "checkpoint.json"):
            if req not in members:
                raise ValueError(f"ZIP kết quả thiếu thành viên bắt buộc: {req}")

        run_manifest = json.loads(res_zf.read("run_manifest.json").decode("utf-8"))
        checkpoint = json.loads(res_zf.read("checkpoint.json").decode("utf-8"))

        # Verify output SHA-256 hashes declared in run_manifest.json
        declared_outputs = run_manifest.get("outputs") or {}
        if not declared_outputs:
            raise ValueError("run_manifest.json thiếu bảng outputs SHA-256")
        for m_name, expected_sha in declared_outputs.items():
            if m_name not in members:
                raise ValueError(f"Thiếu tệp đầu ra được khai báo trong run_manifest: {m_name}")
            actual_sha = _sha256_bytes(res_zf.read(m_name))
            if actual_sha != expected_sha:
                raise ValueError(f"Sai SHA-256 ở {m_name}: {actual_sha} != {expected_sha}")

        # Verify input_manifest_sha256 and checkpoint signature
        cfg = checkpoint.get("config") or run_manifest.get("config") or {}
        if cfg.get("input_manifest_sha256") != in_manifest_sha:
            raise ValueError(f"Lệch input_manifest_sha256: {cfg.get('input_manifest_sha256')} != {in_manifest_sha}")
        if checkpoint.get("schema") != CHECKPOINT_SCHEMA or checkpoint.get("signature") != json_digest(cfg):
            raise ValueError("Sai checkpoint_signature hoặc schema")
        if run_manifest.get("checkpoint_signature") and run_manifest["checkpoint_signature"] != checkpoint.get("signature"):
            raise ValueError("Lệch checkpoint_signature giữa run_manifest và checkpoint")

        records = checkpoint.get("records") or {}
        scier_eval = {}
        asia_eval = {}
        comparison_rows = []
        review_rows = []
        split_audits = {}
        rejected_manifest_rows = []

        # Normalize both btl-qwen35-results-v1 (selected_ids dict) and legacy (tasks dict)
        allowed_splits = {"dev", "test", "test_ood", "asia84"}
        tasks_to_process = []
        if run_manifest.get("schema") == "btl-qwen35-results-v1" or "selected_ids" in run_manifest:
            sel_map = run_manifest.get("selected_ids") or {}
            if not isinstance(sel_map, dict) or not sel_map:
                raise ValueError("run_manifest.json không có split hợp lệ trong selected_ids")
            for sp, s_ids in sel_map.items():
                if sp not in allowed_splits:
                    raise ValueError(f"Split không hợp lệ: {sp}")
                tasks_to_process.append({
                    "task_name": "asia" if sp == "asia84" else f"scier_{sp}",
                    "ckpt_prefix": "asia" if sp == "asia84" else "scier",
                    "split": sp,
                    "selected_ids": s_ids or [],
                    "predictions_file": f"predictions_{sp}.jsonl",
                })
        elif run_manifest.get("tasks"):
            for tname, tinfo in (run_manifest.get("tasks") or {}).items():
                sp = "asia84" if tname == "asia" else tinfo.get("split", tname.replace("scier_", ""))
                tasks_to_process.append({
                    "task_name": tname,
                    "ckpt_prefix": tname,
                    "split": sp,
                    "selected_ids": tinfo.get("selected_ids") or [],
                    "predictions_file": tinfo.get("predictions_file"),
                })
        if not tasks_to_process:
            raise ValueError("ZIP kết quả không chứa split hoặc task hợp lệ nào")

        if "checkpoint.json" not in declared_outputs:
            raise ValueError("run_manifest.outputs thiếu SHA bắt buộc cho checkpoint.json")
        for task_spec in tasks_to_process:
            task_name = task_spec["task_name"]
            ckpt_prefix = task_spec["ckpt_prefix"]
            sp = task_spec["split"]
            selected_ids = task_spec["selected_ids"]
            if not selected_ids:
                raise ValueError(f"Cohort selected_ids rỗng trong {task_name}")
            if len(selected_ids) != len(set(selected_ids)):
                raise ValueError(f"selected_ids bị trùng trong {task_name}")
            pred_file = task_spec["predictions_file"]
            if not pred_file or pred_file not in members:
                raise ValueError(f"Thiếu predictions file cho {task_name}: {pred_file}")
            if pred_file not in declared_outputs:
                raise ValueError(f"run_manifest.outputs thiếu SHA bắt buộc cho {pred_file}")

            pred_lines = [json.loads(ln) for ln in res_zf.read(pred_file).decode("utf-8").splitlines() if ln.strip()]
            pred_ids = [r.get("id") for r in pred_lines]
            if len(pred_ids) != len(set(pred_ids)):
                raise ValueError(f"Trùng ID trong {pred_file}")
            if set(pred_ids) != set(selected_ids):
                raise ValueError(f"Tập ID trong {pred_file} không khớp selected_ids ở {task_name}")

            row_map = {r["id"]: r for r in asia_rows} if sp == "asia84" else {r["id"]: r for r in scier_splits[sp]}
            unknown = set(selected_ids) - set(row_map)
            if unknown:
                raise ValueError(f"ID không tồn tại trong đầu vào {task_name}: {sorted(unknown)[:5]}")

            status_counts = Counter()
            valid_preds = {}
            invalid_details = []
            pred_by_id = {r["id"]: r for r in pred_lines}

            for iid in selected_ids:
                ckpt_rec = records.get(f"{ckpt_prefix}/{iid}") or records.get(f"{task_name}/{iid}") or {}
                st = ckpt_rec.get("status", pred_by_id[iid].get("status", "pending"))
                if st in ("invalid", "oom", "prompt_too_long", "pending"):
                    status_counts[st] += 1
                    invalid_details.append({"id": iid, "status": st, "reason": ckpt_rec.get("error")})
                    continue
                if st != "valid":
                    status_counts["pending"] += 1
                    continue
                row = row_map[iid]
                if "text_hash" in ckpt_rec:
                    src_txt = row["text"] if sp != "asia84" else json.dumps(row["fields"], sort_keys=True, ensure_ascii=False)
                    if _sha256_bytes(src_txt.encode("utf-8")) != ckpt_rec["text_hash"]:
                        status_counts["invalid"] += 1
                        invalid_details.append({"id": iid, "status": "invalid", "reason": "text_hash_mismatch"})
                        continue
                raw_pred = pred_by_id[iid].get("prediction", ckpt_rec.get("prediction"))
                if sp == "asia84":
                    ok, err, norm_pred = _verify_asia_record(raw_pred, row)
                    pred_obj = norm_pred
                else:
                    ok, err = _verify_scier_record(raw_pred, row["text"])
                    pred_obj = raw_pred
                if not ok:
                    status_counts["invalid"] += 1
                    invalid_details.append({"id": iid, "status": "invalid", "reason": err})
                    continue
                status_counts["valid"] += 1
                valid_preds[iid] = pred_obj
                review_rows.append({"task": task_name, "split": sp, "id": iid, "prediction": pred_obj})

            for entry in invalid_details:
                rejected_manifest_rows.append({
                    "id": f"{ckpt_prefix}/{entry['id']}",
                    "split": task_name,
                    "status": entry["status"],
                    "reason": entry.get("reason"),
                })

            cohort_rows = [row_map[iid] for iid in selected_ids]
            is_complete = (status_counts["valid"] == len(selected_ids)) and (len(selected_ids) == len(row_map))
            filtered_asia_info = None
            if sp == "asia84":
                sc = score_asia(cohort_rows, valid_preds)
                filt_preds, removed_generic = _filter_asia_map(valid_preds)
                sc_filt = score_asia(cohort_rows, filt_preds)
                filtered_asia_info = {
                    "strict": sc_filt["strict"],
                    "completed_only": sc_filt["completed_only"],
                    "removed_generic_candidates": removed_generic,
                }
                m_strict = sc["strict"]
                asia_eval = {
                    "full_split_score_ready": is_complete,
                    "complete_split": is_complete,
                    "status_counts": dict(status_counts),
                    "scores": sc,
                    "filtered_scores": sc_filt,
                    "removed_generic_candidates": removed_generic,
                }
                comparison_rows.append({
                    "task": task_name, "label": "EVALUATED_ON",
                    "tp": m_strict["tp"], "fp": m_strict["fp"], "fn": m_strict["fn"],
                    "precision": m_strict["precision"] if is_complete else None,
                    "recall": m_strict["recall"] if is_complete else None,
                    "f1": m_strict["f1"] if is_complete else None,
                    "f1_completed": sc["completed_only"]["f1"],
                    "complete_split": is_complete,
                })
            else:
                sc = score_scier(cohort_rows, valid_preds)
                scier_eval[task_name] = {"full_split_score_ready": is_complete, "complete_split": is_complete, "status_counts": dict(status_counts), "scores": sc}
                for lbl, m in sc["strict"]["by_label"].items():
                    comparison_rows.append({
                        "task": task_name, "label": lbl,
                        "tp": m["tp"], "fp": m["fp"], "fn": m["fn"],
                        "precision": m["precision"] if is_complete else None,
                        "recall": m["recall"] if is_complete else None,
                        "f1": m["f1"] if is_complete else None,
                        "f1_completed": sc["completed_only"]["by_label"][lbl]["f1"],
                        "complete_split": is_complete,
                    })

            split_audit_entry = {
                "selected_count": len(selected_ids),
                "full_split_count": len(row_map),
                "complete_split": is_complete,
                "status_counts": dict(status_counts),
                "invalid_details": invalid_details[:20],
            }
            if filtered_asia_info is not None:
                split_audit_entry["filtered_asia"] = filtered_asia_info
            split_audits[task_name] = split_audit_entry

        audit = {
            "input_bundle": str(input_bundle),
            "input_manifest_sha256": in_manifest_sha,
            "results_zip": str(results_zip),
            "model_metadata": run_manifest.get("model", {}),
            "checkpoint_signature": checkpoint.get("signature"),
            "rejected_total": len(rejected_manifest_rows),
            "splits": split_audits,
        }
        if export_repair_manifest_path is not None:
            export_repair_manifest_path.parent.mkdir(parents=True, exist_ok=True)
            with export_repair_manifest_path.open("w", encoding="utf-8") as mf:
                for mr in rejected_manifest_rows:
                    mf.write(json.dumps(mr, ensure_ascii=False) + "\n")
            audit["exported_repair_manifest"] = str(export_repair_manifest_path)
        write_json(output_dir / "import_audit.json", audit)
        write_json(output_dir / "evaluation_scier_recomputed.json", scier_eval)
        write_json(output_dir / "evaluation_asia_recomputed.json", asia_eval)
        with (output_dir / "comparison.csv").open("w", encoding="utf-8", newline="") as f:
            fields = ["task", "label", "tp", "fp", "fn", "precision", "recall", "f1", "f1_completed", "complete_split"]
            w = csv.DictWriter(f, fieldnames=fields)
            w.writeheader()
            w.writerows(comparison_rows)
        with (output_dir / "candidate_review.jsonl").open("w", encoding="utf-8") as f:
            for r in review_rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        summary_lines = [
            f"# Kaggle Import Summary ({run_manifest.get('model', {}).get('id') or run_manifest.get('model', {}).get('model_id', 'unknown')})",
            f"- Input manifest SHA-256: `{in_manifest_sha}`",
            f"- Checkpoint signature: `{checkpoint.get('signature')}`",
            "## Split Audits",
        ]
        for k, v in split_audits.items():
            summary_lines.append(f"- `{k}`: {v['status_counts']} (complete={v['complete_split']})")
        (output_dir / "run_summary.md").write_text("\n".join(summary_lines) + "\n", encoding="utf-8")
        return audit


def _filter_asia_map(pred_map: dict[str, dict]) -> tuple[dict[str, dict], int]:
    """Strip generic unidentifiable dataset phrases from predicted Asia items."""
    filtered: dict[str, dict] = {}
    removed = 0
    for iid, p_obj in pred_map.items():
        datasets = p_obj.get("datasets") or []
        clean_ds = [d for d in datasets if not _is_generic_dataset_phrase(d.get("dataset", ""))]
        removed += len(datasets) - len(clean_ds)
        filtered[iid] = {"datasets": clean_ds}
    return filtered, removed


def _filter_scier_map(pred_map: dict[str, dict]) -> tuple[dict[str, dict], int]:
    """Strip generic dataset phrases from SciER Evaluated-With relations."""
    filtered: dict[str, dict] = {}
    removed = 0
    for iid, p_obj in pred_map.items():
        ents = {e.get("id"): e for e in (p_obj.get("entities") or []) if isinstance(e, dict)}
        kept_rels = []
        for rel in (p_obj.get("relations") or []):
            tail = ents.get(rel.get("tail"), {})
            if rel.get("label") == "Evaluated-With" and _is_generic_dataset_phrase(tail.get("text", "")):
                removed += 1
            else:
                kept_rels.append(rel)
        filtered[iid] = {"entities": p_obj.get("entities") or [], "relations": kept_rels}
    return filtered, removed


def _valid_digest(records: dict) -> tuple[int, str]:
    valid_items = sorted((k, v) for k, v in records.items() if v.get("status") == "valid")
    digest = hashlib.sha256(json.dumps(valid_items, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()
    return len(valid_items), digest


def merge_repair_zips(
    input_bundle: Path,
    base_zip: Path,
    repair_zip: Path | list[Path] | tuple[Path, ...],
    output_dir: Path,
    export_remaining_manifest_path: Path | None = None,
) -> dict:
    """Validate base + >=1 repair ZIPs sequentially, keeping base digest intact, and rescore."""
    repair_zips = [Path(repair_zip)] if isinstance(repair_zip, (str, Path)) else [Path(p) for p in repair_zip]
    if not repair_zips:
        raise ValueError("Cần ít nhất một repair ZIP để hợp nhất.")
    output_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        tmp_p = Path(tmp)
        base_audit = import_kaggle_results(input_bundle, base_zip, tmp_p / "base_review")
        base_rev_rows = [json.loads(l) for l in (tmp_p / "base_review" / "candidate_review.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
        rep_runs = []
        for r_idx, rz in enumerate(repair_zips):
            r_dir = tmp_p / f"repair_review_{r_idx}"
            r_audit = import_kaggle_results(input_bundle, rz, r_dir)
            r_rows = [json.loads(l) for l in (r_dir / "candidate_review.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
            with ZipFile(rz) as zr:
                r_ckpt = json.loads(zr.read("checkpoint.json").decode("utf-8"))
            rep_runs.append((rz, r_audit, r_rows, r_ckpt))

    with ZipFile(input_bundle) as in_zf, tempfile.TemporaryDirectory() as td_in:
        in_zf.extractall(td_in)
        in_root = Path(td_in)
        scier_splits = {sp: load_scier(in_root / "scier", sp) for sp in ("dev", "test", "test_ood")}
        asia_rows = load_asia(in_root)

    with ZipFile(base_zip) as zb:
        base_ckpt = json.loads(zb.read("checkpoint.json").decode("utf-8"))

    base_records = base_ckpt.get("records") or {}
    base_valid_count, base_valid_digest = _valid_digest(base_records)

    base_preds_by_task: dict[str, dict[str, dict]] = {}
    for row in base_rev_rows:
        base_preds_by_task.setdefault(row["task"], {})[row["id"]] = row["prediction"]

    merged_records = json.loads(json.dumps(base_records))
    merged_preds: dict[str, dict[str, dict]] = {t: dict(m) for t, m in base_preds_by_task.items()}
    repaired_ids: list[str] = []
    skipped_generic = 0
    repair_origin_ids: dict[str, set[str]] = {}
    per_round_repaired_counts = []
    latest_invalid: dict[tuple[str, str], dict] = {}
    for tname, sp_info in (base_audit.get("splits") or {}).items():
        for inv in sp_info.get("invalid_details") or []:
            latest_invalid[(tname, inv["id"])] = inv

    for rz, r_audit, r_rows, r_ckpt in rep_runs:
        rep_records = r_ckpt.get("records") or {}
        round_ckpt_repaired = []
        for k, rrec in rep_records.items():
            if rrec.get("status") == "valid" and merged_records.get(k, {}).get("status") != "valid":
                merged_records[k] = rrec
                repaired_ids.append(k)
                round_ckpt_repaired.append(k)
            elif rrec.get("status") != "valid" and merged_records.get(k, {}).get("status") != "valid":
                merged_records[k] = rrec

        rep_preds_by_task: dict[str, dict[str, dict]] = {}
        for row in r_rows:
            rep_preds_by_task.setdefault(row["task"], {})[row["id"]] = row["prediction"]

        round_by_task: dict[str, int] = {}
        for tname, rep_map in rep_preds_by_task.items():
            combined = merged_preds.setdefault(tname, {})
            repaired_set = repair_origin_ids.setdefault(tname, set())
            added = 0
            for iid, pred in rep_map.items():
                if iid not in combined:
                    if tname == "asia":
                        clean_ds = [d for d in (pred.get("datasets") or []) if not _is_generic_dataset_phrase(d.get("dataset", ""))]
                        skipped_generic += len(pred.get("datasets") or []) - len(clean_ds)
                        pred = {"datasets": clean_ds}
                    combined[iid] = pred
                    repaired_set.add(iid)
                    added += 1
            round_by_task[tname] = added
        for tname, sp_info in (r_audit.get("splits") or {}).items():
            for inv in sp_info.get("invalid_details") or []:
                latest_invalid[(tname, inv["id"])] = inv
        per_round_repaired_counts.append({
            "repair_zip": rz.name,
            "model": (r_audit.get("model_metadata") or {}).get("id"),
            "checkpoint_repaired": len(round_ckpt_repaired),
            "by_task": round_by_task,
        })

    kept_orig_count, kept_orig_digest = _valid_digest(
        {k: v for k, v in merged_records.items() if base_records.get(k, {}).get("status") == "valid"}
    )
    if kept_orig_count != base_valid_count or kept_orig_digest != base_valid_digest:
        raise ValueError("Digest mismatch: merge modified original valid records!")

    provenance_counts = {
        tname: {
            "from_base": len(base_preds_by_task.get(tname, {})),
            "from_repair": len(merged_preds[tname]) - len(base_preds_by_task.get(tname, {})),
        }
        for tname in sorted(merged_preds)
    }
    repair_audit = rep_runs[-1][1]

    scier_merged_eval = {}
    merged_comparison_rows = []
    scier_filtered_removed_total = 0
    for sp in ("test", "test_ood"):
        tname = f"scier_{sp}"
        if tname in merged_preds:
            rows_sp = scier_splits[sp]
            sc_base = score_scier(rows_sp, base_preds_by_task.get(tname, {}))
            sc = score_scier(rows_sp, merged_preds[tname])
            filt_sc_map, removed_sc = _filter_scier_map(merged_preds[tname])
            sc_filt = score_scier(rows_sp, filt_sc_map)
            scier_filtered_removed_total += removed_sc
            complete = (len(merged_preds[tname]) == len(rows_sp))
            scier_merged_eval[tname] = {
                "full_split_score_ready": complete,
                "from_base": provenance_counts[tname]["from_base"],
                "from_repair": provenance_counts[tname]["from_repair"],
                "removed_generic_eval_with": removed_sc,
                "scores": sc,
                "filtered_scores": sc_filt,
            }
            for lbl, m in sc["strict"]["by_label"].items():
                mb = sc_base["strict"]["by_label"][lbl]
                mf = sc_filt["strict"]["by_label"][lbl]
                merged_comparison_rows.append({
                    "task": tname, "label": lbl,
                    "base_tp": mb["tp"], "base_fp": mb["fp"], "base_fn": mb["fn"],
                    "base_f1_strict": mb["f1"], "base_f1_completed": sc_base["completed_only"]["by_label"][lbl]["f1"],
                    "merged_tp": m["tp"], "merged_fp": m["fp"], "merged_fn": m["fn"],
                    "merged_f1_strict": m["f1"], "merged_f1_completed": sc["completed_only"]["by_label"][lbl]["f1"],
                    "filtered_tp": mf["tp"], "filtered_fp": mf["fp"], "filtered_fn": mf["fn"],
                    "filtered_f1_strict": mf["f1"], "filtered_f1_completed": sc_filt["completed_only"]["by_label"][lbl]["f1"],
                    "from_base": provenance_counts[tname]["from_base"],
                    "from_repair": provenance_counts[tname]["from_repair"],
                    "full_split_score_ready": complete,
                })

    asia_merged_eval = {}
    asia_filtered_removed_total = 0
    candidate_edges = []
    if "asia" in merged_preds:
        sc_a_base = score_asia(asia_rows, base_preds_by_task.get("asia", {}))
        sc_a = score_asia(asia_rows, merged_preds["asia"])
        filt_asia_map, removed_asia = _filter_asia_map(merged_preds["asia"])
        sc_a_filt = score_asia(asia_rows, filt_asia_map)
        asia_filtered_removed_total = removed_asia
        complete_a = (len(merged_preds["asia"]) == len(asia_rows))
        asia_merged_eval = {
            "full_split_score_ready": complete_a,
            "from_base": provenance_counts["asia"]["from_base"],
            "from_repair": provenance_counts["asia"]["from_repair"],
            "removed_generic_asia_total": removed_asia,
            "scores": sc_a,
            "filtered_scores": sc_a_filt,
        }
        ma = sc_a["strict"]
        mab = sc_a_base["strict"]
        maf = sc_a_filt["strict"]
        merged_comparison_rows.append({
            "task": "asia", "label": "EVALUATED_ON",
            "base_tp": mab["tp"], "base_fp": mab["fp"], "base_fn": mab["fn"],
            "base_f1_strict": mab["f1"], "base_f1_completed": sc_a_base["completed_only"]["f1"],
            "merged_tp": ma["tp"], "merged_fp": ma["fp"], "merged_fn": ma["fn"],
            "merged_f1_strict": ma["f1"], "merged_f1_completed": sc_a["completed_only"]["f1"],
            "filtered_tp": maf["tp"], "filtered_fp": maf["fp"], "filtered_fn": maf["fn"],
            "filtered_f1_strict": maf["f1"], "filtered_f1_completed": sc_a_filt["completed_only"]["f1"],
            "from_base": provenance_counts["asia"]["from_base"],
            "from_repair": provenance_counts["asia"]["from_repair"],
            "full_split_score_ready": complete_a,
        })
        asia_row_by_id = {r["id"]: r for r in asia_rows}
        for iid, pred_obj in filt_asia_map.items():
            row = asia_row_by_id[iid]
            prov = "repair" if iid in repair_origin_ids.get("asia", set()) else "base"
            for ev in pred_obj.get("datasets", []):
                candidate_edges.append({
                    "source": f'paper:{row["paper_id"]}',
                    "relation": "EVALUATED_ON",
                    "target_type": "Dataset",
                    "target_name": ev["dataset"],
                    "paper_id": row["paper_id"],
                    "url": row.get("url"),
                    "year": row.get("year"),
                    "field": ev["field"],
                    "quote": ev["quote"],
                    "start": ev["start"],
                    "end": ev["end"],
                    "source_text_sha256": row.get("text_sha256"),
                    "provenance": prov,
                    "status": "candidate_requires_evaluation",
                })

    merged_comp_path = output_dir / "merged_comparison.csv"
    comp_fields = [
        "task", "label",
        "base_tp", "base_fp", "base_fn", "base_f1_strict", "base_f1_completed",
        "merged_tp", "merged_fp", "merged_fn", "merged_f1_strict", "merged_f1_completed",
        "filtered_tp", "filtered_fp", "filtered_fn", "filtered_f1_strict", "filtered_f1_completed",
        "from_base", "from_repair", "full_split_score_ready",
    ]
    with merged_comp_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=comp_fields)
        writer.writeheader()
        writer.writerows(merged_comparison_rows)

    edges_path = output_dir / "merged_candidate_asia_edges.jsonl"
    with edges_path.open("w", encoding="utf-8") as f:
        for edge in candidate_edges:
            f.write(json.dumps(edge, ensure_ascii=False) + "\n")

    remaining_rows = []
    for sp, tname, cprefix, rows_src in (
        ("test", "scier_test", "scier", scier_splits["test"]),
        ("test_ood", "scier_test_ood", "scier", scier_splits["test_ood"]),
        ("asia84", "asia", "asia", asia_rows),
    ):
        if tname not in merged_preds:
            continue
        cur_valid = merged_preds[tname]
        for row in rows_src:
            iid = row["id"]
            if iid in cur_valid:
                continue
            ckpt_rec = merged_records.get(f"{cprefix}/{iid}") or {}
            inv_info = latest_invalid.get((tname, iid)) or {}
            st = ckpt_rec.get("status")
            if not st or st == "valid":
                st = inv_info.get("status") or "invalid"
            remaining_rows.append({
                "id": f"{cprefix}/{iid}",
                "split": tname,
                "status": st,
                "reason": ckpt_rec.get("error") or inv_info.get("reason"),
            })

    if export_remaining_manifest_path is not None:
        export_remaining_manifest_path.parent.mkdir(parents=True, exist_ok=True)
        with export_remaining_manifest_path.open("w", encoding="utf-8") as mf:
            for mr in remaining_rows:
                mf.write(json.dumps(mr, ensure_ascii=False) + "\n")

    merge_audit = {
        "input_bundle": str(input_bundle),
        "base_zip": str(base_zip),
        "repair_zip": str(repair_zips[-1]),
        "repair_zips": [str(p) for p in repair_zips],
        "per_round_repaired_counts": per_round_repaired_counts,
        "base_valid_count": base_valid_count,
        "base_valid_digest": base_valid_digest,
        "original_digest_preserved": (kept_orig_digest == base_valid_digest),
        "repaired_record_count": len(repaired_ids),
        "remaining_rejected_total": len(remaining_rows),
        "merged_valid_count": sum(v["from_base"] + v["from_repair"] for v in provenance_counts.values()),
        "skipped_generic_asia_candidates": skipped_generic,
        "asia_filtered_removed_total": asia_filtered_removed_total,
        "scier_filtered_removed_total": scier_filtered_removed_total,
        "provenance_counts": provenance_counts,
        "base_model": base_audit.get("model_metadata", {}).get("id"),
        "repair_model": repair_audit.get("model_metadata", {}).get("id"),
        "merged_comparison_csv": str(merged_comp_path),
        "merged_candidate_asia_edges_jsonl": str(edges_path),
    }
    if export_remaining_manifest_path is not None:
        merge_audit["exported_remaining_manifest"] = str(export_remaining_manifest_path)
    write_json(output_dir / "merge_audit.json", merge_audit)
    write_json(output_dir / "evaluation_scier_merged.json", scier_merged_eval)
    write_json(output_dir / "evaluation_asia_merged.json", asia_merged_eval)
    return merge_audit


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-bundle", type=Path, required=True)
    parser.add_argument("--results-zip", type=Path, required=True)
    parser.add_argument("--merge-repair-zip", type=Path, action="append", help="Optional repair ZIP(s) to merge invalid->valid sequentially onto --results-zip")
    parser.add_argument("--export-repair-manifest", type=Path, help="Optional JSONL path to export all rejected IDs for RUN_MODE='repair'")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.merge_repair_zip:
        rep_arg = args.merge_repair_zip if len(args.merge_repair_zip) > 1 else args.merge_repair_zip[0]
        audit = merge_repair_zips(args.input_bundle, args.results_zip, rep_arg, args.output)
        print(json.dumps({"repaired_record_count": audit["repaired_record_count"], "original_digest_preserved": audit["original_digest_preserved"]}, ensure_ascii=False))
    else:
        audit = import_kaggle_results(
            args.input_bundle,
            args.results_zip,
            args.output,
            export_repair_manifest_path=args.export_repair_manifest,
        )
        print(json.dumps({
            "splits": {k: v["status_counts"] for k, v in audit["splits"].items()},
            "rejected_total": audit.get("rejected_total"),
            "exported_repair_manifest": audit.get("exported_repair_manifest"),
        }, ensure_ascii=False))


if __name__ == "__main__":
    main()
