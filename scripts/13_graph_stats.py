"""Phase 8a: network statistics for the report, read from Neo4j and cross-checked with the CSVs.

Descriptive statistics only (sizes, degrees, components); the final-term algorithms are not run here.
Component counts use Python on the exported CSVs: no graph algorithm is run inside the database yet.

Output: results/phase_8_stats.md, results/degree_*.csv, results/degree_coauthor.png
"""
import os
from collections import Counter

import matplotlib
import pandas as pd
from neo4j import GraphDatabase
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from common import DATA, EDGES, RESULTS, load_env, write_text_atomic

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

UNDIRECTED = {"COAUTHOR_WITH", "FREQUENT_COAUTHOR", "COLLEAGUE_OF", "FORMER_SAME_ORG", "CROSS_ORG_COAUTHOR", "INTERNATIONAL_COAUTHOR",
              "MUTUAL_CITES", "CO_CITED"}
RELATIONS = ["COAUTHOR_WITH", "FREQUENT_COAUTHOR", "FIRST_WITH_LAST", "COLLEAGUE_OF", "FORMER_SAME_ORG", "CROSS_ORG_COAUTHOR",
             "INTERNATIONAL_COAUTHOR", "CITES", "SELF_CITES", "MUTUAL_CITES", "CO_CITED"]
ORG_RELATIONS = {"AFFILIATED_WITH": "Author→Organization", "PART_OF": "Organization→Organization",
                 "COLLABORATES_WITH": "Organization–Organization"}


def components(n, index, table):
    src = table["source"].map(index).to_numpy()
    dst = table["target"].map(index).to_numpy()
    graph = coo_matrix(([1] * len(src), (src, dst)), shape=(n, n))
    count, labels = connected_components(graph, directed=False)
    sizes = Counter(labels.tolist())
    return count, max(sizes.values()) if sizes else 0


def main():
    load_env()
    authors = pd.read_csv(EDGES / "authors.csv", dtype=str, keep_default_na=False)
    n = len(authors)
    index = {a: i for i, a in enumerate(authors["authorId"])}

    driver = GraphDatabase.driver("bolt://localhost:7687", auth=("neo4j", os.environ["NEO4J_PASSWORD"]))
    with driver.session() as s:
        db_nodes = s.run("MATCH (a:Author) RETURN count(a) AS c").single()["c"]
        db_orgs = s.run("MATCH (o:Organization) RETURN count(o) AS c").single()["c"]
        db_edges = {r["t"]: r["c"] for r in s.run("MATCH ()-[r]->() RETURN type(r) AS t, count(r) AS c")}
    driver.close()

    rows = []
    for rel in RELATIONS:
        if (EDGES / f"{rel}.csv").stat().st_size < 3:
            rows.append(f"| {rel} | 0 | 0 | | không có cạnh | | |")
            continue
        table = pd.read_csv(EDGES / f"{rel}.csv", usecols=["source", "target"], dtype=str)
        if rel == "SELF_CITES":
            rows.append(f"| {rel} | {len(table)} | {db_edges.get(rel, 0)} | có hướng (tự vòng) | {len(table)} tác giả tự trích dẫn | | |")
            continue
        count, largest = components(n, index, table)
        degree = pd.concat([table["source"], table["target"]]).value_counts()
        involved = len(degree)
        kind = "vô hướng" if rel in UNDIRECTED else "có hướng"
        mean_degree = 2 * len(table) / n
        rows.append(f"| {rel} | {len(table)} | {db_edges.get(rel, 0)} | {kind} | {involved} tác giả có cạnh | "
                    f"{mean_degree:.2f} / {int(degree.max()) if len(degree) else 0} | {largest} ({largest / n:.1%}) |")
        degree.rename("degree").rename_axis("authorId").reset_index().to_csv(RESULTS / f"degree_{rel}.csv", index=False)

    orgs = pd.read_csv(EDGES / "organizations.csv", dtype=str, keep_default_na=False)
    org_index = {o: i for i, o in enumerate(orgs["rorId"])}
    org_rows = []
    for rel, kind in ORG_RELATIONS.items():
        if (EDGES / f"{rel}.csv").stat().st_size < 3:
            org_rows.append(f"| {rel} | {kind} | 0 | 0 | |")
            continue
        table = pd.read_csv(EDGES / f"{rel}.csv", usecols=["source", "target"], dtype=str)
        note = ""
        if rel == "AFFILIATED_WITH":
            note = f"{table['source'].nunique()} tác giả, {table['target'].nunique()} tổ chức"
        elif rel == "COLLABORATES_WITH":
            _, largest = components(len(orgs), org_index, table)
            note = f"thành phần lớn nhất {largest} tổ chức ({largest / len(orgs):.1%})"
        org_rows.append(f"| {rel} | {kind} | {len(table)} | {db_edges.get(rel, 0)} | {note} |")

    co = pd.read_csv(EDGES / "COAUTHOR_WITH.csv", usecols=["source", "target"], dtype=str)
    degree = pd.concat([co["source"], co["target"]]).value_counts()
    dist = degree.value_counts().sort_index()
    plt.figure(figsize=(6, 4))
    plt.loglog(dist.index, dist.values, "o", markersize=3)
    plt.xlabel("Bậc đồng tác giả")
    plt.ylabel("Số tác giả")
    plt.title("Phân phối bậc COAUTHOR_WITH")
    plt.tight_layout()
    plt.savefig(RESULTS / "degree_coauthor.png", dpi=150)

    papers = pd.read_parquet(DATA / "papers.parquet")
    n_papers = pd.to_numeric(authors["nPapers"])
    lines = [
        "# Phase 8: thống kê mạng", "",
        f"- Bài nguồn: {len(papers)}",
        f"- Node Author: {n} (Neo4j: {db_nodes})",
        f"- Node Organization: {len(orgs)} (Neo4j: {db_orgs}), cấp cao nhất: {(orgs['isTopLevel'] == 'True').sum()}",
        f"- Tổng cạnh: {sum(db_edges.values())}; số loại quan hệ: {len(db_edges)}",
        f"- Tác giả có ORCID: {(authors['orcids'] != '').mean():.1%}; có email: {(authors['emails'] != '').mean():.1%}; "
        f"có tổ chức: {(authors['orgs'] != '').mean():.1%}; có chủ đề: {(authors['topics'] != '').mean():.1%}",
        f"- Tác giả có ≥ 2 bài trong tập: {(n_papers >= 2).sum()} ({(n_papers >= 2).mean():.1%})", "",
        "| Quan hệ | Cạnh (CSV) | Cạnh (Neo4j) | Hướng | Phủ | Bậc TB / lớn nhất | Thành phần lớn nhất |",
        "|---|---|---|---|---|---|---|", *rows, "",
        "Bậc trung bình tính trên toàn bộ node Author, kể cả tác giả không có cạnh loại đó.", "",
        "## Quan hệ có node Organization", "",
        "| Quan hệ | Nối | Cạnh (CSV) | Cạnh (Neo4j) | Ghi chú |", "|---|---|---|---|---|", *org_rows, "",
    ]
    write_text_atomic(RESULTS / "phase_8_stats.md", "\n".join(lines))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
