"""Load data/focus3155 into the local Neo4j (docker compose up -d first). Safe to re-run."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from research_atlas.neo4j_graph import connect, load_focus3155, verify

if __name__ == "__main__":
    driver, database = connect()
    with driver:
        driver.verify_connectivity()
        print("Đã nạp:", load_focus3155(driver, database))
