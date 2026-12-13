"""Verify the finalized Kaggle Qwen3.5-9B (v26) extraction artifacts."""
from __future__ import annotations

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "slm_extraction")]

from verify_kaggle_b2 import verify


def test_kaggle_v26_artifacts_verified():
    result = verify()
    assert result["status"] == "verified"
    assert result["merged_valid_count"] == 1510
    assert result["remaining_rejected_total"] == 8
    assert result["asia_filtered_strict_f1"] == 0.5405
    assert result["original_digest_preserved"] is True
    assert result["full_split_score_ready"] is True
    assert len(result["zips"]) == 3
