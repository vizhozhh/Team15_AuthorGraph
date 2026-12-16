"""Remove from Neo4j the relation types the agent does not use (12 types, 415.151 edges).

Default is a dry run: it only counts what would go. Pass --execute to delete, by type and in batches.
Nothing is lost for good: the data files keep every edge, and the loaders in this repo reload what they keep.
Run the fixed loaders first (sync_semantic / sync_social no longer write these types), then this script,
then `python scripts/load_focus3155_neo4j.py --verify-only`.
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from research_atlas.neo4j_graph import KEEP_RELATIONS, SCOPE, connect

DROP = (
    "FORMER_SAME_ORG", "COLLEAGUE_OF", "CROSS_ORG_COAUTHOR", "INTERNATIONAL_COAUTHOR", "CO_CITED", "MUTUAL_CITES",
    "FIRST_WITH_LAST", "SELF_CITES", "FREQUENT_COAUTHOR", "CANDIDATE_USED_FOR", "CANDIDATE_MENTION",
    "CANDIDATE_USES_DATASET",
)
BATCH = 20000
assert not set(DROP) & KEEP_RELATIONS, "a kept relation is on the drop list"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--execute", action="store_true", help="delete (default: dry run, count only)")
    args = parser.parse_args()
    driver, database = connect()
    with driver, driver.session(database=database) as session:
        driver.verify_connectivity()
        total = 0
        for kind in DROP:
            n = session.run(f"MATCH ({{scope:$s}})-[r:{kind}]->({{scope:$s}}) RETURN count(r)", s=SCOPE).single()[0]
            total += n
            print(f"{kind}: {n}")
        print(f"total to remove: {total}")
        if not args.execute:
            print("dry run, nothing deleted (add --execute to delete)")
            return
        for kind in DROP:
            removed = 0
            while True:
                n = session.run(
                    f"MATCH ({{scope:$s}})-[r:{kind}]->({{scope:$s}}) WITH r LIMIT $n DELETE r RETURN count(*)",
                    s=SCOPE, n=BATCH).single()[0]
                removed += n
                if n < BATCH:
                    break
            print(f"deleted {kind}: {removed}")
        left = session.run("MATCH ()-[r]->() WHERE type(r) IN $d RETURN count(r)", d=list(DROP)).single()[0]
        print(f"left of the dropped types: {left}")


if __name__ == "__main__":
    main()
