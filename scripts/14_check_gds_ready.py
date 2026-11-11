"""Phase 8b: confirm the graph is ready for the final-term algorithms, without running any.

Creates each planned GDS projection, reports its size, and drops it again.

Output: results/phase_8_gds.md
"""
import os

from neo4j import GraphDatabase

from common import RESULTS, load_env, write_text_atomic

PROJECTIONS = {
    "coauthor": ("Author", {"COAUTHOR_WITH": {"orientation": "UNDIRECTED", "properties": "weight"}}),
    "strongTies": ("Author", {"FREQUENT_COAUTHOR": {"orientation": "UNDIRECTED", "properties": "weight"}}),
    "citation": ("Author", {"CITES": {"orientation": "NATURAL", "properties": "weight"}}),
    "coCited": ("Author", {"CO_CITED": {"orientation": "UNDIRECTED", "properties": "weight"}}),
    "orgNet": ("Organization", {"COLLABORATES_WITH": {"orientation": "UNDIRECTED", "properties": "weight"}}),
}


def main():
    load_env()
    driver = GraphDatabase.driver("bolt://localhost:7687", auth=("neo4j", os.environ["NEO4J_PASSWORD"]))
    lines = ["# Phase 8: kiểm tra GDS sẵn sàng", "",
             "Chỉ tạo rồi xoá projection, chưa chạy thuật toán.", "",
             "| Projection | Node | Quan hệ trong projection |", "|---|---|---|"]
    with driver.session() as s:
        present = {r["t"] for r in s.run("CALL db.relationshipTypes() YIELD relationshipType AS t RETURN t")}
        counted = {r["t"] for r in s.run("MATCH ()-[r]->() RETURN DISTINCT type(r) AS t")}
        for name, (label, rels) in PROJECTIONS.items():
            if not set(rels) <= (present & counted):
                lines.append(f"| `{name}` | | KHÔNG CÓ CẠNH: {', '.join(rels)} |")
                continue
            if s.run("CALL gds.graph.exists($n) YIELD exists", n=name).single()["exists"]:
                s.run("CALL gds.graph.drop($n)", n=name).consume()
            r = s.run("CALL gds.graph.project($n, $label, $rels) YIELD nodeCount, relationshipCount "
                      "RETURN nodeCount, relationshipCount", n=name, label=label, rels=rels).single()
            lines.append(f"| `{name}` | {r['nodeCount']} | {r['relationshipCount']} |")
            s.run("CALL gds.graph.drop($n)", n=name).consume()
    driver.close()
    lines.append("")
    write_text_atomic(RESULTS / "phase_8_gds.md", "\n".join(lines))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
