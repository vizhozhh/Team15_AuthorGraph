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
from kaggle_qwen35.btl_runner import CHECKPOINT_SCHEMA, json_digest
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


def import_kaggle_results(input_bundle: Path, results_zip: Path, output_dir: Path) -> dict:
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

            cohort_rows = [row_map[iid] for iid in selected_ids]
            is_complete = (status_counts["valid"] == len(selected_ids)) and (len(selected_ids) == len(row_map))
            if sp == "asia84":
                sc = score_asia(cohort_rows, valid_preds)
                m_strict = sc["strict"]
                asia_eval = {"full_split_score_ready": is_complete, "complete_split": is_complete, "status_counts": dict(status_counts), "scores": sc}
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

            split_audits[task_name] = {
                "selected_count": len(selected_ids),
                "full_split_count": len(row_map),
                "complete_split": is_complete,
                "status_counts": dict(status_counts),
                "invalid_details": invalid_details[:20],
            }

        audit = {
            "input_bundle": str(input_bundle),
            "input_manifest_sha256": in_manifest_sha,
            "results_zip": str(results_zip),
            "model_metadata": run_manifest.get("model", {}),
            "checkpoint_signature": checkpoint.get("signature"),
            "splits": split_audits,
        }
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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-bundle", type=Path, required=True)
    parser.add_argument("--results-zip", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    audit = import_kaggle_results(args.input_bundle, args.results_zip, args.output)
    print(json.dumps({k: v["status_counts"] for k, v in audit["splits"].items()}, ensure_ascii=False))


if __name__ == "__main__":
    main()
