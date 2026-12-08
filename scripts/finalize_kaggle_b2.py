"""One-command local verifier & merger after downloading Kaggle repair ZIP for B2-GPU."""
from __future__ import annotations

import argparse
import csv
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from research_graph.storage import write_json
from scripts.import_kaggle_qwen35 import merge_repair_zips

DEFAULT_INPUT_BUNDLE = ROOT / "kaggle_qwen35" / "btl_qwen35_inputs.zip"
DEFAULT_BASE_ZIP = ROOT / "btl_qwen35_results.zip"
DEFAULT_OUTPUT = ROOT / "results" / "research_asia" / "v24" / "b2_final_review"


def finalize_b2(
    repair_zip: Path | list[Path] | tuple[Path, ...],
    input_bundle: Path = DEFAULT_INPUT_BUNDLE,
    base_zip: Path = DEFAULT_BASE_ZIP,
    output_dir: Path = DEFAULT_OUTPUT,
    export_remaining_manifest_path: Path | None = None,
) -> dict:
    repair_zips = [Path(repair_zip)] if isinstance(repair_zip, (str, Path)) else [Path(p) for p in repair_zip]
    output_dir.mkdir(parents=True, exist_ok=True)
    merge_audit = merge_repair_zips(
        input_bundle,
        base_zip,
        repair_zips if len(repair_zips) > 1 else repair_zips[0],
        output_dir,
        export_remaining_manifest_path=export_remaining_manifest_path,
    )
    if not merge_audit.get("original_digest_preserved"):
        raise RuntimeError("Merge audit failed: original 1,147 valid record digest changed!")

    with ZipFile(input_bundle) as zf:
        asia_v5 = json.loads(zf.read("baseline/asia_v5_metrics.json").decode("utf-8"))
        scier_v7 = json.loads(zf.read("baseline/scier_v7_metrics.json").decode("utf-8"))

    with (output_dir / "merged_comparison.csv").open("r", encoding="utf-8") as cf:
        comparison_rows = list(csv.DictReader(cf))

    asia_merged = json.loads((output_dir / "evaluation_asia_merged.json").read_text(encoding="utf-8"))
    scier_merged = json.loads((output_dir / "evaluation_scier_merged.json").read_text(encoding="utf-8"))

    report = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "base_zip": str(base_zip),
        "repair_zip": str(repair_zips[-1]),
        "repair_zips": [str(p) for p in repair_zips],
        "input_bundle": str(input_bundle),
        "merge_audit": merge_audit,
        "baselines": {
            "asia_v5_evaluated_on": asia_v5.get("by_relation", {}).get("EVALUATED_ON"),
            "scier_v7_test": scier_v7.get("splits", {}).get("test", {}).get("by_relation"),
            "scier_v7_test_ood": scier_v7.get("splits", {}).get("test_ood", {}).get("by_relation"),
        },
        "comparison_rows": comparison_rows,
        "asia_merged_summary": {
            "full_split_score_ready": asia_merged.get("full_split_score_ready"),
            "from_base": asia_merged.get("from_base"),
            "from_repair": asia_merged.get("from_repair"),
            "raw_strict": (asia_merged.get("scores") or {}).get("strict"),
            "raw_completed": (asia_merged.get("scores") or {}).get("completed_only"),
            "filtered_strict": (asia_merged.get("filtered_scores") or {}).get("strict"),
            "filtered_completed": (asia_merged.get("filtered_scores") or {}).get("completed_only"),
        },
        "scier_merged_summary": {
            k: {
                "full_split_score_ready": v.get("full_split_score_ready"),
                "from_base": v.get("from_base"),
                "from_repair": v.get("from_repair"),
                "raw_strict": (v.get("scores") or {}).get("strict", {}).get("by_label"),
                "filtered_strict": (v.get("filtered_scores") or {}).get("strict", {}).get("by_label"),
            }
            for k, v in scier_merged.items()
        },
    }
    write_json(output_dir / "b2_final_kaggle_report.json", report)

    zip_names = ", ".join(f"`{p.name}`" for p in repair_zips)
    round_notes = "; ".join(
        f"{r['repair_zip']}: +{r['checkpoint_repaired']}"
        for r in (merge_audit.get("per_round_repaired_counts") or [])
    )
    md_lines = [
        "# B2 Kaggle Repair Merge Report",
        "",
        f"- Base ZIP: `{base_zip.name}` (`{merge_audit['base_valid_count']}` valid, digest preserved: `{merge_audit['original_digest_preserved']}`)",
        f"- Repair ZIP(s): {zip_names} (`model={merge_audit.get('repair_model')}`, `repaired={merge_audit['repaired_record_count']}`, rounds: {round_notes})",
        f"- Merged Total Valid: `{merge_audit['merged_valid_count']}` · Remaining Rejected: `{merge_audit.get('remaining_rejected_total')}`",
        "",
        "| Task | Label | Base F1 (strict) | Merged F1 (strict) | Filtered F1 (strict) | From Base | From Repair | Ready |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |",
    ]
    for r in comparison_rows:
        md_lines.append(
            f"| {r['task']} | {r['label']} | {float(r['base_f1_strict']):.4f} | {float(r['merged_f1_strict']):.4f} | "
            f"{float(r['filtered_f1_strict']):.4f} | {r['from_base']} | {r['from_repair']} | {r['full_split_score_ready']} |"
        )
    (output_dir / "b2_final_kaggle_report.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repair-zip", type=Path, action="append", required=True, help="Path(s) to repair ZIP(s) downloaded from Kaggle (pass multiple --repair-zip flags for multi-round merge)")
    parser.add_argument("--base-zip", type=Path, default=DEFAULT_BASE_ZIP)
    parser.add_argument("--input-bundle", type=Path, default=DEFAULT_INPUT_BUNDLE)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--export-remaining-manifest", type=Path, default=None)
    args = parser.parse_args()
    rep = finalize_b2(args.repair_zip, args.input_bundle, args.base_zip, args.output, export_remaining_manifest_path=args.export_remaining_manifest)
    ma = rep["merge_audit"]
    print(json.dumps({
        "repaired_record_count": ma["repaired_record_count"],
        "remaining_rejected_total": ma["remaining_rejected_total"],
        "merged_valid_count": ma["merged_valid_count"],
        "original_digest_preserved": ma["original_digest_preserved"],
        "asia_filtered_strict_f1": (rep["asia_merged_summary"].get("filtered_strict") or {}).get("f1"),
        "report": str(args.output / "b2_final_kaggle_report.json"),
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
