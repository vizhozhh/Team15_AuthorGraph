"""Score labelled samples: precision, Wilson 95% interval, pass/fail, inter-annotator agreement.

Usage: python eval_score.py            (every eval/samples/*_test*.csv with labels)
Output: results/accuracy.md

Pass = Wilson lower bound >= 90%. An item counts as correct when label_a is 1; where both annotators
labelled and disagree, the item must be settled in label_a and is reported here until then.
"""
import csv
import math

from common import EVAL, RESULTS, write_text_atomic

THRESHOLD = 0.90


def wilson(correct, n, z=1.96):
    """Wilson score interval for a proportion."""
    if n == 0:
        return 0.0, 0.0
    p = correct / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return centre - half, centre + half


def agreement(pairs):
    """Percent agreement, Cohen's kappa and Gwet's AC1 for two annotators on binary labels."""
    n = len(pairs)
    if n == 0:
        return None
    po = sum(a == b for a, b in pairs) / n
    pa = sum(a for a, _ in pairs) / n
    pb = sum(b for _, b in pairs) / n
    pe_kappa = pa * pb + (1 - pa) * (1 - pb)
    kappa = (po - pe_kappa) / (1 - pe_kappa) if pe_kappa < 1 else 1.0
    pi = (pa + pb) / 2
    pe_ac1 = 2 * pi * (1 - pi)
    ac1 = (po - pe_ac1) / (1 - pe_ac1) if pe_ac1 < 1 else 1.0
    return po, kappa, ac1


def score_file(path):
    with path.open(encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    labelled = [r for r in rows if r["label_a"].strip() in ("0", "1")]
    correct = sum(r["label_a"].strip() == "1" for r in labelled)
    pairs = [(int(r["label_a"]), int(r["label_b"])) for r in labelled if r["label_b"].strip() in ("0", "1")]
    return {"total": len(rows), "n": len(labelled), "correct": correct, "pairs": pairs,
            "disagree": sum(a != b for a, b in pairs)}


def main():
    lines = ["# Độ chính xác đo trên mẫu gán nhãn tay", "",
             "Đạt khi cận dưới Wilson 95% ≥ 90% (với 150 mục là ≥ 143 đúng).", "",
             "| Lớp | Đã gán | Đúng | Precision | Wilson 95% | Kết quả | Agreement | Kappa | AC1 | Bất đồng |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    for path in sorted((EVAL / "samples").glob("*_test*.csv")):
        s = score_file(path)
        if s["n"] == 0:
            lines.append(f"| {path.stem} | 0/{s['total']} | | | | chưa gán nhãn | | | | |")
            continue
        low, high = wilson(s["correct"], s["n"])
        verdict = "ĐẠT" if low >= THRESHOLD and s["n"] == s["total"] else ("KHÔNG ĐẠT" if s["n"] == s["total"] else "dở dang")
        ag = agreement(s["pairs"])
        extra = f"{ag[0]:.1%} | {ag[1]:.2f} | {ag[2]:.2f} | {s['disagree']}" if ag else " | | | "
        lines.append(f"| {path.stem} | {s['n']}/{s['total']} | {s['correct']} | {s['correct'] / s['n']:.1%} | "
                     f"{low:.1%}–{high:.1%} | {verdict} | {extra} |")
    write_text_atomic(RESULTS / "accuracy.md", "\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
