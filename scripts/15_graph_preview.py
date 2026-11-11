"""Draw a small preview of the graph for people who are not in Neo4j Browser: the most connected authors of the
co-author network, read from Neo4j, with one colour per kind of link. Names only, never emails.

Output: results/graph_preview.png, results/graph_queries.md
"""
import os

import matplotlib
import networkx as nx
from neo4j import GraphDatabase

from common import RESULTS, load_env, write_text_atomic

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

TOP_AUTHORS = 45
COLOURS = {"COAUTHOR_WITH": "#1f77b4", "COLLEAGUE_OF": "#2ca02c", "CITES": "#bbbbbb"}
QUERIES = {
    "Một tác giả và những người viết chung (đổi tên tuỳ ý)": """MATCH p = (a:Author)-[:COAUTHOR_WITH]-(b:Author)
WHERE a.nPapers >= 5
RETURN p LIMIT 100""",
    "Tác giả và tổ chức": """MATCH p = (a:Author)-[:AFFILIATED_WITH]->(o:Organization)
WHERE o.nAuthors >= 100
RETURN p LIMIT 150""",
    "Các tổ chức hợp tác": """MATCH p = (x:Organization)-[r:COLLABORATES_WITH]-(y:Organization)
WHERE r.weight >= 5
RETURN p LIMIT 150""",
    "Số cạnh theo từng quan hệ": """MATCH ()-[r]->()
RETURN type(r) AS quan_he, count(r) AS so_canh ORDER BY so_canh DESC""",
    "Tác giả nhiều bài nhất": """MATCH (a:Author)
RETURN a.name, a.nPapers, a.orgs ORDER BY a.nPapers DESC LIMIT 20""",
}


def main():
    load_env()
    driver = GraphDatabase.driver("bolt://localhost:7687", auth=("neo4j", os.environ["NEO4J_PASSWORD"]))
    with driver.session() as s:
        top = s.run("""MATCH (a:Author)-[:COAUTHOR_WITH]-()
                       WITH a, count(*) AS degree ORDER BY degree DESC, a.authorId LIMIT $n
                       RETURN a.authorId AS id, a.name AS name, degree""", n=TOP_AUTHORS).data()
        ids = [r["id"] for r in top]
        links = s.run("""MATCH (a:Author)-[r:COAUTHOR_WITH|COLLEAGUE_OF|CITES]->(b:Author)
                         WHERE a.authorId IN $ids AND b.authorId IN $ids
                         RETURN a.authorId AS a, b.authorId AS b, type(r) AS t""", ids=ids).data()
    driver.close()

    graph = nx.Graph()
    graph.add_nodes_from(ids)
    graph.add_edges_from((l["a"], l["b"]) for l in links if l["t"] == "COAUTHOR_WITH")
    position = nx.spring_layout(graph, seed=20261031, k=0.9)
    plt.figure(figsize=(16, 11))
    for kind in ("CITES", "COLLEAGUE_OF", "COAUTHOR_WITH"):
        edges = [(l["a"], l["b"]) for l in links if l["t"] == kind]
        nx.draw_networkx_edges(nx.DiGraph(edges), position, edge_color=COLOURS[kind], arrows=False,
                               width=1.6 if kind == "COAUTHOR_WITH" else 0.7, alpha=0.9 if kind == "COAUTHOR_WITH" else 0.5)
        plt.plot([], [], color=COLOURS[kind], label=f"{kind} ({len(edges)})")
    degree = {r["id"]: r["degree"] for r in top}
    nx.draw_networkx_nodes(graph, position, node_size=[12 * degree[i] for i in graph.nodes], node_color="#ff9f40")
    nx.draw_networkx_labels(graph, position, {r["id"]: r["name"] for r in top}, font_size=8)
    plt.title(f"{TOP_AUTHORS} tác giả có nhiều đồng tác giả nhất. Cỡ node theo số đồng tác giả; đây là một phần nhỏ của đồ thị")
    plt.legend(loc="lower right")
    plt.axis("off")
    plt.tight_layout()
    plt.savefig(RESULTS / "graph_preview.png", dpi=130)

    lines = ["# Câu lệnh xem đồ thị trong Neo4j Browser", "", "Mở http://localhost:7474, đăng nhập `neo4j`, mật khẩu là `NEO4J_PASSWORD` trong `.env`.", ""]
    for title, query in QUERIES.items():
        lines += [f"## {title}", "", "```cypher", query, "```", ""]
    write_text_atomic(RESULTS / "graph_queries.md", "\n".join(lines))
    print(f"{len(ids)} authors, {len(links)} links drawn")


if __name__ == "__main__":
    main()
