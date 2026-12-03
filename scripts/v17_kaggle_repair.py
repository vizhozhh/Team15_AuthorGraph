"""V17 Kaggle repair manifest (reading real checkpoint `error`), tightened CPU fixtures, and closed-loop merge simulation."""
from __future__ import annotations

import hashlib
import json
import tempfile
import zipfile
from collections import Counter
from pathlib import Path

from kaggle_qwen35.repair_grounding import ground_asia_dataset_two_step, ground_scier_pair_two_step
from research_graph.storage import write_json


def _digest_valid_records(records: dict) -> str:
    valid_items = sorted(
        (k, v) for k, v in records.items() if v.get("status") == "valid"
    )
    return hashlib.sha256(json.dumps(valid_items, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()


def main():
    out_dir = Path("results/research_asia/v17/kaggle")
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Extract 371 rejected IDs reading `error` first, fallback `reason`
    with zipfile.ZipFile("btl_qwen35_results.zip") as zf:
        ckpt = json.loads(zf.read("checkpoint.json").decode("utf-8"))

    rejected_rows = []
    reason_counts = {"scier_test": Counter(), "scier_test_ood": Counter(), "asia": Counter()}
    for full_key, rec in sorted(ckpt.get("records", {}).items()):
        if rec.get("status") != "valid":
            if full_key.startswith("scier/test_ood:"):
                sp = "scier_test_ood"
            elif full_key.startswith("scier/test:"):
                sp = "scier_test"
            else:
                sp = "asia"
            err = rec.get("error") or rec.get("reason") or "unknown"
            reason_counts[sp][err] += 1
            rejected_rows.append({"split": sp, "id": full_key, "status": rec.get("status"), "error": err})

    with (out_dir / "rejected_371_manifest.jsonl").open("w", encoding="utf-8") as fh:
        for r in rejected_rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    write_json(out_dir / "error_breakdown.json", {
        "total_rejected": len(rejected_rows),
        "unknown_count": sum(1 for r in rejected_rows if r["error"] == "unknown"),
        "by_split": {k: sum(v.values()) for k, v in reason_counts.items()},
        "errors_by_split": {k: dict(v.most_common()) for k, v in reason_counts.items()},
    })

    # 2. Expanded CPU grounding fixtures
    txt = "We propose EmerG v1.0 for CTR. We evaluate EmerG v1.0 on Taobao and Criteo. Unlike MovieLens, we evaluate on Taobao."
    ents = {
        "e1": {"text": "EmerG v1.0", "type": "Method", "span": [11, 21]},
        "e2": {"text": "EmerG v1.0", "type": "Method", "span": [43, 53]},
        "e3": {"text": "Taobao", "type": "Dataset", "span": [57, 63]},
        "e4": {"text": "CTR", "type": "Task", "span": [26, 29]},
        "e_bad_off": {"text": "EmerG v1.0", "type": "Method", "span": [-1, 10]},
        "e_off1": {"text": "EmerG v1.0", "type": "Method", "span": [44, 53]},
    }
    fx = {
        "exact_pos_dots_in_name": ground_scier_pair_two_step(txt, ents, "e2", "e3", "Evaluated-With", {"r1"}, "r1"),
        "wrong_occurrence_rep": ground_scier_pair_two_step(txt, ents, "e1", "e3", "Evaluated-With", {"r1"}, "r1"),
        "negative_offset": ground_scier_pair_two_step(txt, ents, "e_bad_off", "e3", "Evaluated-With", {"r1"}, "r1"),
        "off_by_one_trim": ground_scier_pair_two_step(txt, ents, "e_off1", "e3", "Evaluated-With", {"r1"}, "r1"),
        "used_for_wrong_type": ground_scier_pair_two_step(txt, ents, "e3", "e4", "Used-For", {"r1"}, "r1"),
        "negation_rejected": ground_scier_pair_two_step("We did not evaluate EmerG on Taobao.", {"m": {"text": "EmerG", "type": "Method", "span": [20, 25]}, "d": {"text": "Taobao", "type": "Dataset", "span": [29, 35]}}, "m", "d", "Evaluated-With", {"r1"}, "r1"),
        "future_rejected": ground_scier_pair_two_step("We will evaluate EmerG on Taobao.", {"m": {"text": "EmerG", "type": "Method", "span": [17, 22]}, "d": {"text": "Taobao", "type": "Dataset", "span": [26, 32]}}, "m", "d", "Evaluated-With", {"r1"}, "r1"),
        "prior_work_rejected": ground_asia_dataset_two_step("As reported in prior work, EmerG was evaluated on Taobao.", "Taobao"),
        "contrastive_other_ds_rejected": ground_asia_dataset_two_step("Unlike MovieLens, we evaluate on Taobao.", "MovieLens"),
        "unicode_valid": ground_asia_dataset_two_step("Chúng tôi đánh giá EmerG trên tập dữ liệu Taobao.", "Taobao"),
        "generic_filtered": ground_asia_dataset_two_step("We evaluate on real world datasets.", "real world datasets"),
    }
    all_fx_ok = (
        fx["exact_pos_dots_in_name"]["status"] == "valid"
        and txt[fx["exact_pos_dots_in_name"]["quote_start"]:fx["exact_pos_dots_in_name"]["quote_end"]] == fx["exact_pos_dots_in_name"]["quote"]
        and fx["wrong_occurrence_rep"]["status"] == "invalid"
        and fx["negative_offset"]["status"] == "invalid"
        and fx["off_by_one_trim"]["status"] == "invalid"
        and fx["used_for_wrong_type"]["status"] == "invalid"
        and fx["negation_rejected"]["status"] == "invalid"
        and fx["future_rejected"]["status"] == "invalid"
        and fx["prior_work_rejected"]["status"] == "invalid"
        and fx["contrastive_other_ds_rejected"]["status"] == "invalid"
        and fx["unicode_valid"]["status"] == "valid"
        and fx["generic_filtered"]["status"] == "candidate_generic"
    )

    # 3. Closed-loop CPU simulation: runner -> repair ZIP -> merge preserving 1,147 original valid records
    orig_valid_digest = _digest_valid_records(ckpt["records"])
    orig_valid_count = sum(1 for v in ckpt["records"].values() if v.get("status") == "valid")
    with tempfile.TemporaryDirectory() as td:
        repair_zip = Path(td) / "repair_sim.zip"
        repaired_rec = {"status": "valid", "repair_tag": "v17-cpu-sim", "evidence": fx["exact_pos_dots_in_name"]}
        target_id = rejected_rows[0]["id"]
        with zipfile.ZipFile(repair_zip, "w") as zout:
            zout.writestr("repair_predictions.jsonl", json.dumps({"id": target_id, "record": repaired_rec}) + "\n")
            zout.writestr("repair_manifest.json", json.dumps({"tag": "v17-cpu-sim", "input_rejected_count": len(rejected_rows)}))
        with zipfile.ZipFile(repair_zip, "r") as zin:
            rep_rows = [json.loads(l) for l in zin.read("repair_predictions.jsonl").decode("utf-8").splitlines() if l.strip()]
        merged = json.loads(json.dumps(ckpt["records"]))
        repaired_applied = 0
        for rr in rep_rows:
            rid = rr["id"]
            if rid in merged and merged[rid].get("status") != "valid" and rr["record"].get("status") == "valid":
                merged[rid] = rr["record"]
                repaired_applied += 1
        # Check all 1,147 original valid records remain bit-for-bit identical
        kept_orig_digest = _digest_valid_records({k: v for k, v in merged.items() if ckpt["records"][k].get("status") == "valid"})
        digest_preserved = (kept_orig_digest == orig_valid_digest)

    audit = {
        "rejected_count": len(rejected_rows),
        "unknown_error_count": sum(1 for r in rejected_rows if r["error"] == "unknown"),
        "all_cpu_fixtures_passed": all_fx_ok,
        "closed_loop_sim": {
            "original_valid_count": orig_valid_count,
            "original_valid_digest": orig_valid_digest,
            "repaired_applied_in_sim": repaired_applied,
            "original_1147_digest_preserved": digest_preserved,
        },
        "fixtures": fx,
    }
    write_json(out_dir / "closed_loop_cpu_audit.json", audit)
    print(json.dumps({
        "rejected_count": len(rejected_rows),
        "unknown_error_count": audit["unknown_error_count"],
        "all_cpu_fixtures_passed": all_fx_ok,
        "original_valid_count": orig_valid_count,
        "original_1147_digest_preserved": digest_preserved,
    }, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
