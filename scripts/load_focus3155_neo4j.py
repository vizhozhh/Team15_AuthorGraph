"""Load checked Focus3155 plus candidate layer. Use a dedicated Neo4j instance."""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from research_atlas.common import ROOT, write_json
from research_atlas.verification import sync_verification
from research_atlas.social_neo4j import sync_social, sync_html
from research_atlas.neo4j_graph import connect, load_focus3155, sync_semantic


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    driver, database = connect()
    with driver:
        driver.verify_connectivity()
        if not args.verify_only:
            load_focus3155(driver, database)
        report = sync_semantic(driver, database, check_only=args.verify_only)
        report.update(sync_social(driver, database, check_only=args.verify_only))
        report.update(sync_html(driver, database, check_only=args.verify_only))
        report.update(sync_verification(driver, database, check_only=args.verify_only))
    print(report)
    write_json(ROOT / "reports/neo4j_focus3155.json", report)


if __name__ == "__main__":
    main()
