"""Phase 7b: load edges/*.csv into Neo4j (replaces whatever the database holds).

Uses LOAD CSV with batched transactions. The CSV folder is mounted read-only at /import in Docker.
Undirected relations are stored once; GDS projects them as UNDIRECTED later.

Output: results/phase_7_load.md
"""
import os

import pandas as pd
from neo4j import GraphDatabase

from common import EDGES, RESULTS, load_env, write_text_atomic

BATCH = 5000
SPLIT_LIST = "CASE WHEN row.{col} IS NULL THEN [] ELSE split(row.{col}, ';') END"

# relation -> {property: Cypher expression over `row`}
NUM = "toInteger(row.{})"
FLOAT = "toFloat(row.{})"
TEXT = "row.{}"
RELATIONS = {
    "COAUTHOR_WITH": {"weight": NUM, "fractionalWeight": FLOAT, "firstYear": NUM, "lastYear": NUM},
    "FREQUENT_COAUTHOR": {"weight": NUM, "nYears": NUM},
    "FIRST_WITH_LAST": {"weight": NUM},
    "COLLEAGUE_OF": {"rorId": TEXT, "orgName": TEXT, "overlapYears": NUM},
    "FORMER_SAME_ORG": {"rorId": TEXT, "orgName": TEXT, "gapYears": NUM},
    "CROSS_ORG_COAUTHOR": {"weight": NUM, "orgPairs": TEXT},
    "INTERNATIONAL_COAUTHOR": {"weight": NUM, "countryPairs": TEXT},
    "CITES": {"weight": NUM, "citationSource": TEXT},
    "SELF_CITES": {"weight": NUM},
    "MUTUAL_CITES": {"weightAB": NUM, "weightBA": NUM},
    "CO_CITED": {"weight": NUM},
    "AFFILIATED_WITH": {"weight": NUM, "firstYear": NUM, "lastYear": NUM, "isLatest": "row.{} = 'True'", "sources": TEXT},
    "PART_OF": {},
    "COLLABORATES_WITH": {"weight": NUM},
}
HAS_EVIDENCE = set(RELATIONS) - {"PART_OF"}
AUTHOR, ORG = ("Author", "authorId"), ("Organization", "rorId")
# relation -> (source node, target node); everything else connects two authors
ENDPOINTS = {"AFFILIATED_WITH": (AUTHOR, ORG), "PART_OF": (ORG, ORG), "COLLABORATES_WITH": (ORG, ORG)}


def run(session, query):
    # consume() so failures surface here and the transaction batch finishes
    return session.run(query).consume()


def main():
    load_env()
    driver = GraphDatabase.driver("bolt://localhost:7687", auth=("neo4j", os.environ["NEO4J_PASSWORD"]))
    with driver.session() as s:
        run(s, "MATCH (n) CALL (n) { DETACH DELETE n } IN TRANSACTIONS OF 5000 ROWS")
        run(s, "CREATE CONSTRAINT author_id IF NOT EXISTS FOR (a:Author) REQUIRE a.authorId IS UNIQUE")
        # Not unique: a person can hold several ORCIDs, and two clusters can share one when their names conflict
        run(s, "DROP CONSTRAINT author_orcid IF EXISTS")
        run(s, "CREATE CONSTRAINT org_ror IF NOT EXISTS FOR (o:Organization) REQUIRE o.rorId IS UNIQUE")
        lists = {c: SPLIT_LIST.format(col=c) for c in ("nameVariants", "orcids", "emails", "orgs", "countries", "topics")}
        run(s, f"""
            LOAD CSV WITH HEADERS FROM 'file:///authors.csv' AS row
            CALL (row) {{
              CREATE (a:Author {{authorId: row.authorId, name: row.name,
                nameVariants: {lists['nameVariants']}, orcids: {lists['orcids']}, emails: {lists['emails']}, orgs: {lists['orgs']},
                countries: {lists['countries']}, topics: {lists['topics']},
                nPapers: toInteger(row.nPapers), firstYear: toInteger(row.firstYear), lastYear: toInteger(row.lastYear)}})
            }} IN TRANSACTIONS OF {BATCH} ROWS""")
        run(s, f"""
            LOAD CSV WITH HEADERS FROM 'file:///organizations.csv' AS row
            CALL (row) {{
              CREATE (o:Organization {{rorId: row.rorId, name: row.name, topRor: row.topRor, country: row.country,
                types: {SPLIT_LIST.format(col='types')}, isTopLevel: row.isTopLevel = 'True',
                nAuthors: toInteger(row.nAuthors)}})
            }} IN TRANSACTIONS OF {BATCH} ROWS""")
        for rel, props in RELATIONS.items():
            if not (EDGES / f"{rel}.csv").exists() or (EDGES / f"{rel}.csv").stat().st_size < 3:
                print(f"{rel}: empty, skipped", flush=True)
                continue
            fields = [f"{name}: {template.format(name)}" for name, template in props.items()]
            if rel in HAS_EVIDENCE:
                fields.append(f"evidence: {SPLIT_LIST.format(col='evidence')}")
            (src_label, src_key), (dst_label, dst_key) = ENDPOINTS.get(rel, (AUTHOR, AUTHOR))
            run(s, f"""
                LOAD CSV WITH HEADERS FROM 'file:///{rel}.csv' AS row
                CALL (row) {{
                  MATCH (a:{src_label} {{{src_key}: row.source}}), (b:{dst_label} {{{dst_key}: row.target}})
                  CREATE (a)-[:{rel} {{{', '.join(fields)}}}]->(b)
                }} IN TRANSACTIONS OF {BATCH} ROWS""")
            print(f"{rel}: loaded", flush=True)

        nodes = s.run("MATCH (a:Author) RETURN count(a) AS c").single()["c"]
        org_count = s.run("MATCH (o:Organization) RETURN count(o) AS c").single()["c"]
        labels = [r["label"] for r in s.run("CALL db.labels() YIELD label RETURN label")]
        db_counts = {r["t"]: r["c"] for r in s.run("MATCH ()-[r]->() RETURN type(r) AS t, count(r) AS c")}
    driver.close()

    csv_nodes = len(pd.read_csv(EDGES / "authors.csv", usecols=["authorId"]))
    csv_orgs = len(pd.read_csv(EDGES / "organizations.csv", usecols=["rorId"]))
    rows, all_match = [], nodes == csv_nodes and org_count == csv_orgs
    for rel in RELATIONS:
        path = EDGES / f"{rel}.csv"
        csv_count = len(pd.read_csv(path, usecols=["source"])) if path.stat().st_size > 2 else 0
        db_count = db_counts.get(rel, 0)
        all_match &= csv_count == db_count
        rows.append(f"| {rel} | {csv_count} | {db_count} | {'khớp' if csv_count == db_count else 'LỆCH'} |")
    lines = [
        "# Phase 7: nạp Neo4j", "",
        f"- Nhãn node trong DB: {labels}",
        f"- Node Author: CSV {csv_nodes}, DB {nodes}",
        f"- Node Organization: CSV {csv_orgs}, DB {org_count}",
        f"- Tổng cạnh trong DB: {sum(db_counts.values())}",
        f"- Mọi số đếm khớp CSV: {'có' if all_match else 'KHÔNG'}", "",
        "| Quan hệ | CSV | Neo4j | |", "|---|---|---|---|", *rows, "",
    ]
    write_text_atomic(RESULTS / "phase_7_load.md", "\n".join(lines))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
