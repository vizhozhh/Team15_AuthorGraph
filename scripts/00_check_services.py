"""Phase 0 check: Neo4j + GDS and GROBID answer; saves the GDS procedure list for the report.

Output: results/gds_procedures.txt, results/phase_0.md
"""
import os

import requests
from neo4j import GraphDatabase

from common import RESULTS, load_env, write_text_atomic


def main():
    load_env()
    driver = GraphDatabase.driver("bolt://localhost:7687", auth=("neo4j", os.environ["NEO4J_PASSWORD"]))
    with driver.session() as s:
        neo4j_version = s.run("CALL dbms.components() YIELD name, versions, edition "
                              "RETURN name, versions[0] AS v, edition LIMIT 1").single()
        gds_version = s.run("RETURN gds.version() AS v").single()["v"]
        procs = [r["name"] for r in s.run("CALL gds.list() YIELD name RETURN name ORDER BY name")]
    driver.close()
    grobid = requests.get("http://localhost:8070/api/isalive", timeout=30)
    grobid_version = requests.get("http://localhost:8070/api/version", timeout=30).text.strip()

    write_text_atomic(RESULTS / "gds_procedures.txt", "\n".join(procs) + "\n")
    wanted = ["gds.localClusteringCoefficient.stats", "gds.triangleCount.stats", "gds.allShortestPaths.stream",
              "gds.allShortestPaths.dijkstra.stream", "gds.graph.generate", "gds.wcc.stats", "gds.leiden.stats",
              "gds.louvain.stats", "gds.pageRank.stats", "gds.betweenness.stats"]
    lines = [
        "# Phase 0: hạ tầng", "",
        f"- Neo4j: {neo4j_version['v']} ({neo4j_version['edition']})",
        f"- GDS: {gds_version}, {len(procs)} thủ tục (danh sách: `results/gds_procedures.txt`)",
        f"- GROBID: {grobid_version}, isalive={grobid.text.strip()}", "",
        "Thủ tục cần cho thuật toán cuối kỳ:", "",
        *[f"- `{w}`: {'có' if w in procs else 'KHÔNG'}" for w in wanted], "",
    ]
    write_text_atomic(RESULTS / "phase_0.md", "\n".join(lines))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
