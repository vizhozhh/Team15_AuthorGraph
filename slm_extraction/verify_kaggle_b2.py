"""Verify the finalized Kaggle Qwen3.5-9B (v26) extraction artifacts in Research-Atlas-Public."""
from __future__ import annotations

import json
from pathlib import Path
import zipfile

ROOT = Path(__file__).resolve().parent
ZIPS_DIR = ROOT / "results_zips"
FINAL_DIR = ROOT / "b2_round2_final"

EXPECTED_ZIPS = (
    "btl_qwen35_results.zip",
    "btl_qwen35_v24-repair_results.zip",
    "btl_qwen35_v26-repair_results.zip",
)


def verify() -> dict:
    zip_stats = {}
    for name in EXPECTED_ZIPS:
        path = ZIPS_DIR / name
        if not path.is_file():
            raise FileNotFoundError(f"Missing Kaggle ZIP: {path}")
        with zipfile.ZipFile(path, "r") as zf:
            bad = zf.testzip()
            if bad is not None:
                raise ValueError(f"Corrupted member {bad} in {name}")
            zip_stats[name] = {"entries": len(zf.namelist()), "bytes": path.stat().st_size}

    report_path = FINAL_DIR / "b2_final_kaggle_report.json"
    if not report_path.is_file():
        raise FileNotFoundError(f"Missing v26 report: {report_path}")
    report = json.loads(report_path.read_text(encoding="utf-8"))
    audit = report["merge_audit"]
    asia = report["asia_merged_summary"]

    assert audit["original_digest_preserved"] is True
    assert audit["merged_valid_count"] == 1510
    assert audit["remaining_rejected_total"] == 8
    assert asia["full_split_score_ready"] is True
    f1 = float(asia["filtered_strict"]["f1"])
    assert abs(f1 - (20 / 37)) < 1e-6

    return {
        "status": "verified",
        "zips": zip_stats,
        "merged_valid_count": audit["merged_valid_count"],
        "remaining_rejected_total": audit["remaining_rejected_total"],
        "asia_filtered_strict_f1": round(f1, 4),
        "original_digest_preserved": audit["original_digest_preserved"],
        "full_split_score_ready": asia["full_split_score_ready"],
    }


if __name__ == "__main__":
    print(json.dumps(verify(), ensure_ascii=False, indent=2))
