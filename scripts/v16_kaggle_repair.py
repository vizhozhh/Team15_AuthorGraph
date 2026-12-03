"""Extract 371 rejected Kaggle IDs, run CPU 2-step grounding fixtures, and verify v16 importer summary."""
from __future__ import annotations

import json
import subprocess
import sys
import zipfile
from collections import Counter
from pathlib import Path

from kaggle_qwen35.repair_grounding import ground_asia_dataset_two_step, ground_scier_pair_two_step
from research_graph.storage import write_json


def main():
    out_dir = Path("results/research_asia/v16/kaggle")
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Extract 371 rejected IDs from btl_qwen35_results.zip checkpoint
    with zipfile.ZipFile("btl_qwen35_results.zip") as zf:
        ckpt = json.loads(zf.read("checkpoint.json").decode("utf-8"))

    rejected_rows = []
    reason_counts = {"scier_test": Counter(), "scier_test_ood": Counter(), "asia": Counter()}
    for full_key, rec in sorted(ckpt.get("records", {}).items()):
        if rec.get("status") != "valid":
            split_prefix = full_key.split("/", 1)[0]
            if full_key.startswith("scier/test_ood:"):
                sp = "scier_test_ood"
            elif full_key.startswith("scier/test:"):
                sp = "scier_test"
            else:
                sp = "asia"
            reason = rec.get("reason") or "unknown"
            reason_counts[sp][reason] += 1
            rejected_rows.append({"split": sp, "id": full_key, "status": rec.get("status"), "reason": reason})
    reason_counts = {k: dict(v.most_common()) for k, v in reason_counts.items()}

    with (out_dir / "rejected_371_manifest.jsonl").open("w", encoding="utf-8") as fh:
        for r in rejected_rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    write_json(out_dir / "error_breakdown.json", {
        "total_rejected": len(rejected_rows),
        "by_split": {k: sum(v.values()) for k, v in reason_counts.items()},
        "reasons_by_split": reason_counts,
    })

    # 2. CPU fixture checks for 2-step grounding
    scier_text = "We propose EmerG for CTR prediction. We evaluate EmerG on Taobao and MovieLens benchmarks. EmerG outperforms DeepFM on Taobao."
    entities = {
        "e1": {"text": "EmerG", "type": "Method", "span": [11, 16]},
        "e2": {"text": "EmerG", "type": "Method", "span": [48, 53]},
        "e3": {"text": "Taobao", "type": "Dataset", "span": [57, 63]},
        "e4": {"text": "DeepFM", "type": "Method", "span": [107, 113]},
    }
    fx = {
        "scier_exact_occurrence_valid": ground_scier_pair_two_step(scier_text, entities, "e2", "e3", "Evaluated-With", {"r1"}, "r1"),
        "scier_wrong_occurrence_rejected": ground_scier_pair_two_step(scier_text, entities, "e1", "e3", "Evaluated-With", {"r1"}, "r1"),
        "scier_wrong_type_rejected": ground_scier_pair_two_step(scier_text, entities, "e2", "e4", "Evaluated-With", {"r1"}, "r1"),
        "scier_batch_id_mismatch_rejected": ground_scier_pair_two_step(scier_text, entities, "e2", "e3", "Evaluated-With", {"r1"}, "r99"),
        "asia_named_dataset_valid": ground_asia_dataset_two_step(scier_text, "Taobao"),
        "asia_generic_phrase_filtered": ground_asia_dataset_two_step("We evaluate on real world datasets and one public dataset.", "real world datasets"),
        "asia_missing_verbatim_rejected": ground_asia_dataset_two_step("We evaluate on MovieLens.", "Taobao"),
    }
    cpu_ok = (
        fx["scier_exact_occurrence_valid"]["status"] == "valid"
        and fx["scier_wrong_occurrence_rejected"]["status"] == "invalid"
        and fx["scier_wrong_type_rejected"]["status"] == "invalid"
        and fx["scier_batch_id_mismatch_rejected"]["status"] == "invalid"
        and fx["asia_named_dataset_valid"]["status"] == "valid"
        and fx["asia_generic_phrase_filtered"]["status"] == "candidate_generic"
        and fx["asia_missing_verbatim_rejected"]["status"] == "invalid"
    )
    write_json(out_dir / "cpu_fixture_audit.json", {"all_passed": cpu_ok, "fixtures": fx})

    # 3. Re-run importer to verify model.id in run_summary.md
    rev_dir = out_dir / "review_qwen35_9b"
    subprocess.run(
        [sys.executable, "-m", "scripts.import_kaggle_qwen35", "--input-bundle", "kaggle_qwen35/btl_qwen35_inputs.zip", "--results-zip", "btl_qwen35_results.zip", "--output", str(rev_dir)],
        check=True,
    )
    print(json.dumps({
        "total_rejected": len(rejected_rows),
        "by_split": {k: sum(v.values()) for k, v in reason_counts.items()},
        "cpu_fixtures_passed": cpu_ok,
        "summary_header": (rev_dir / "run_summary.md").read_text(encoding="utf-8").splitlines()[0],
    }, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
