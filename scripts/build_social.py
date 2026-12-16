"""Rebuild the 11 Focus projections using bundled data, optionally refreshing the registry subset."""

import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from research_atlas.social import build, registry_subset

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--registry-source", type=Path)
    args = parser.parse_args()
    if args.registry_source:
        registry_subset(args.registry_source)
    print(build())
