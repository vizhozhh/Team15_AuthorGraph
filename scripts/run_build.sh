#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"

if [ -f "../.venv/bin/python" ]; then
    PY="../.venv/bin/python"
elif [ -f "../.venv/Scripts/python.exe" ]; then
    PY="../.venv/Scripts/python.exe"
else
    PY="python3"
fi

# The historical 09_extract_keywords.py downloads a local embedding model.
# Hosted GraphRAG now lives in `python -m research_graph`; do not download AI weights here.
$PY -u 09b_author_keywords.py
$PY -u 10_link_citations.py
$PY -u 11_build_edges.py
$PY -u check_edges.py
$PY -u 12_load_neo4j.py
$PY -u 13_graph_stats.py
$PY -u 14_check_gds_ready.py
$PY -u 15_graph_preview.py
$PY -u 16_graph_view.py
echo "Build finished. See results/ and http://localhost:7474"
