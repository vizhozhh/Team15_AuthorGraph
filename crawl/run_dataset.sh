#!/usr/bin/env bash
set -euo pipefail

if [ -f "../.venv/bin/python" ]; then
    P="../.venv/bin/python"
elif [ -f "../.venv/Scripts/python.exe" ]; then
    P="../.venv/Scripts/python.exe"
else
    P="python3"
fi

for step in 06_build_mentions.py 07_resolve_authors.py 08_resolve_orgs.py eval_identity.py export_dataset.py validate_dataset.py; do
    echo "Running $step"
    "$P" "$step" | tail -n 45
done
