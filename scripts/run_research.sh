#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
PYTHON=.venv/bin/python
if [ ! -f "$PYTHON" ]; then PYTHON=python3; fi
mode="${1:-cached-api}"
case "$mode" in
  baseline|rules|cached-api) ;;
  *) echo "Chọn baseline, rules hoặc cached-api. Chạy extract-batch riêng cho thí nghiệm API có giới hạn." >&2; exit 1 ;;
esac
"$PYTHON" -m research_graph analyse --exact-distances
"$PYTHON" -m research_graph robustness
"$PYTHON" -m research_graph build --mode "$mode" --skip-analysis
"$PYTHON" -m research_graph benchmark
"$PYTHON" -m research_graph experiments
"$PYTHON" -m research_graph report
echo "Kết quả: results/research/REPORT.md"
echo "Ứng dụng: .venv/bin/streamlit run app.py"
