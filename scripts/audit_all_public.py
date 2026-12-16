"""Master release audit script for Research-Atlas-Public (P4 + P5)."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
PYTHON = sys.executable


def _sanitize(text: str) -> str:
    return text.replace(str(ROOT), ".").replace(str(ROOT.parent), "..")


def run_step(name: str, cmd: list[str]) -> dict:
    proc = subprocess.run(
        cmd,
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"},
    )
    display_cmd = " ".join(["python", *cmd[1:]]) if cmd and cmd[0] == PYTHON else " ".join(cmd)
    return {
        "step": name,
        "cmd": display_cmd,
        "returncode": proc.returncode,
        "passed": proc.returncode == 0,
        "stdout_tail": [_sanitize(line) for line in proc.stdout.strip().splitlines()[-10:]],
        "stderr_tail": [_sanitize(line) for line in proc.stderr.strip().splitlines()[-10:]],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--live", action="store_true", help="Also run the Qwen and embedding benchmarks using Ollama.")
    args = parser.parse_args()
    steps = [
        ("pytest_public_suite", [PYTHON, "-m", "pytest", "tests/", "-q", "-p", "no:cacheprovider"]),
        ("pagerank_focus3155", [PYTHON, "scripts/run_pagerank_focus3155.py", "--verify"]),
        ("audit_semantic", [PYTHON, "scripts/audit_semantic.py"]),
        ("audit_social", [PYTHON, "scripts/audit_social.py"]),
        ("audit_insights", [PYTHON, "scripts/audit_insights_v2.py"]),
        ("audit_forecast", [PYTHON, "scripts/audit_forecast_v2.py"]),
        ("audit_graph_forecast", [PYTHON, "scripts/audit_graph_forecast_v2.py"]),
        ("graphrag_bm25", [PYTHON, "scripts/audit_answer_v2.py"]),
        ("passages_and_multihop_offline", [PYTHON, "scripts/audit_passage_multihop_v2.py"]),
    ]
    if args.live:
        steps.extend([
            ("graphrag_qwen", [PYTHON, "scripts/audit_answer_v2.py", "--live"]),
            ("passages_and_multihop_qwen", [PYTHON, "scripts/audit_passage_multihop_v2.py", "--live"]),
        ])

    results = []
    for name, cmd in steps:
        print(f"Running {name}...", flush=True)
        res = run_step(name, cmd)
        results.append(res)
        status = "PASS" if res["passed"] else "FAIL"
        print(f"  -> {status} (exit={res['returncode']})", flush=True)
        if not res["passed"]:
            for line in res["stderr_tail"] or res["stdout_tail"]:
                print("     ", line, flush=True)

    summary = {
        "release": "Research-Atlas-Public",
        "all_passed": all(r["passed"] for r in results),
        "passed_count": sum(1 for r in results if r["passed"]),
        "total_steps": len(results),
        "steps": results,
    }
    out_path = ROOT / "reports/release_audit.json"
    out_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Saved release audit -> {out_path} (all_passed={summary['all_passed']})")
    if not summary["all_passed"]:
        sys.exit(1)


if __name__ == "__main__":
    main()
