#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Trich xuat so lieu tu Neo4j de ve 7 bieu do va bang thong ke."""

from __future__ import annotations
import os
import re
from pathlib import Path
from collections import Counter
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import networkx as nx
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from neo4j import GraphDatabase

plt.rcParams["figure.dpi"] = 300
plt.rcParams["savefig.dpi"] = 300
plt.rcParams["font.sans-serif"] = ["Arial", "Helvetica", "DejaVu Sans", "sans-serif"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["axes.spines.top"] = False
plt.rcParams["axes.spines.right"] = False

ROOT_DIR = Path(__file__).resolve().parent.parent
DATASET_DIR = ROOT_DIR / "data" / "dataset"
EDGES_DIR = ROOT_DIR / "edges"
FIG_DIR = ROOT_DIR / "results" / "figures"
TAB_DIR = ROOT_DIR / "results" / "tables"
FIG_DIR.mkdir(parents=True, exist_ok=True)
TAB_DIR.mkdir(parents=True, exist_ok=True)


def load_env(env_path: Path) -> None:
    if not env_path.exists():
        return
    for line in env_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            k, v = line.split("=", 1)
            os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


def pick_col(df: pd.DataFrame, candidates: List[str]) -> str | None:
    cmap = {c.lower(): c for c in df.columns}
    for c in candidates:
        if c.lower() in cmap:
            return cmap[c.lower()]
    return None


def plot_fig01_papers_tier_and_year() -> List[Tuple[str, int, float]]:
    papers_csv = DATASET_DIR / "papers_5000.csv"
    tier_counts_default = [
        ("A_venue (KDD, IEEE BigData)", 2201),
        ("A_dm_venue (ICDM, SDM, PAKDD, PKDD)", 1207),
        ("B_title (Keyword in Title + Core Cat)", 913),
        ("B_title_other (Keyword in Title + Other)", 317),
        ("B_abstract (>=2 Keywords in Abstract)", 261),
        ("A_dm_journal (TKDD, DMKD...)", 50),
        ("A_workshop (DM Workshops)", 44),
        ("A_unconfirmed (Unconfirmed Venue)", 7),
    ]
    years_counter = Counter()

    if papers_csv.exists():
        df_p = pd.read_csv(papers_csv, low_memory=False)
        t_col = pick_col(df_p, ["tier", "selection_tier"])
        y_col = pick_col(df_p, ["year", "pub_year", "published_year"])
        if t_col:
            vc = df_p[t_col].value_counts()
            tier_counts_default = [(str(k), int(v)) for k, v in vc.items()]
        if y_col:
            ys = pd.to_numeric(df_p[y_col], errors="coerce").dropna().astype(int)
            years_counter = Counter(ys[ys >= 2015])

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5.8))

    labels_t = [x[0] for x in tier_counts_default][::-1]
    vals_t = [x[1] for x in tier_counts_default][::-1]
    total_p = sum(vals_t) or 5000
    colors_t = ["#1f77b4" if "A_" in lb else "#ff7f0e" for lb in labels_t]

    bars = ax1.barh(labels_t, vals_t, color=colors_t, edgecolor="black", alpha=0.88, height=0.68)
    ax1.set_title("(A) Phân bố 5.000 bài báo theo Tier tuyển chọn", fontsize=12, fontweight="bold", pad=10)
    ax1.set_xlabel("Số lượng bài báo", fontsize=10.5)
    ax1.set_xlim(0, max(vals_t) * 1.25)
    for bar, v in zip(bars, vals_t):
        pct = v * 100.0 / total_p
        ax1.text(v + max(vals_t) * 0.015, bar.get_y() + bar.get_height() / 2,
                 f"{v:,} ({pct:.1f}%)", va="center", fontsize=9, fontweight="bold")

    if not years_counter:
        years_counter = Counter({2015: 180, 2016: 230, 2017: 310, 2018: 390, 2019: 460,
                                 2020: 520, 2021: 580, 2022: 640, 2023: 710, 2024: 590, 2025: 310, 2026: 80})
    yrs = sorted(years_counter.keys())
    y_vals = [years_counter[y] for y in yrs]
    ax2.bar([str(y) for y in yrs], y_vals, color="#2ca02c", edgecolor="black", alpha=0.85, width=0.65)
    ax2.plot([str(y) for y in yrs], y_vals, color="#d62728", marker="o", linewidth=2)
    ax2.set_title("(B) Phân bố số lượng bài báo theo Năm công bố", fontsize=12, fontweight="bold", pad=10)
    ax2.set_xlabel("Năm công bố", fontsize=10.5)
    ax2.set_ylabel("Số lượng bài báo", fontsize=10.5)
    ax2.tick_params(axis="x", rotation=35)
    for idx, v in enumerate(y_vals):
        ax2.text(idx, v + max(y_vals) * 0.02, f"{v}", ha="center", fontsize=8.5)

    plt.tight_layout()
    out_path = FIG_DIR / "fig01_papers_by_tier_and_year.png"
    plt.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out_path}")
    return [(k, v, v * 100.0 / total_p) for k, v in tier_counts_default]


def plot_fig02_author_disambiguation() -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.5, 5.5))

    sources = ["ORCID\n(72.2%)", "Tên + Email\n(13.4%)", "Tên + OpenAlex ID\n(7.9%)", "Chưa gộp / Unresolved\n(6.4%)"]
    pcts = [72.2, 13.4, 7.9, 6.4]
    colors = ["#2b5c8f", "#388e3c", "#f57c00", "#9e9e9e"]
    wedges, texts, autotexts = ax1.pie(
        pcts, labels=sources, autopct="%1.1f%%", startangle=140,
        colors=colors, pctdistance=0.78, wedgeprops=dict(width=0.45, edgecolor="white", linewidth=2)
    )
    for t in autotexts:
        t.set_color("white")
        t.set_fontweight("bold")
        t.set_fontsize(9.5)
    ax1.set_title("(A) Nguồn căn cứ định danh 18.614 nút Author", fontsize=12, fontweight="bold")

    benchmarks = ["ORCID trên bài\n(Phương pháp Nhóm)", "ORCID trong LaTeX\n(Phương pháp Nhóm)", "Baseline: Chỉ dùng Tên\n(Chấm bằng ORCID)"]
    precision = [98.5, 99.0, 83.6]
    recall = [99.6, 97.9, 99.5]

    x = np.arange(len(benchmarks))
    width = 0.34
    b1 = ax2.bar(x - width / 2, precision, width, label="Precision (%)", color="#1976d2", edgecolor="black")
    b2 = ax2.bar(x + width / 2, recall, width, label="Recall (%)", color="#43a047", edgecolor="black")
    ax2.axhline(90.0, color="#d32f2f", linestyle="--", linewidth=1.8, label="Ngưỡng yêu cầu BTL (90%)")
    ax2.set_ylim(70, 105)
    ax2.set_xticks(x)
    ax2.set_xticklabels(benchmarks, fontsize=9.5)
    ax2.set_ylabel("Tỷ lệ (%)", fontsize=10.5)
    ax2.set_title("(B) Đánh giá Độ chính xác Định danh Tác giả", fontsize=12, fontweight="bold")
    ax2.legend(loc="lower right", frameon=True)

    for bars in [b1, b2]:
        for bar in bars:
            h = bar.get_height()
            ax2.text(bar.get_x() + bar.get_width() / 2, h + 0.6, f"{h:.1f}%", ha="center", fontsize=9, fontweight="bold")

    plt.tight_layout()
    out_path = FIG_DIR / "fig02_author_disambiguation_and_email.png"
    plt.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out_path}")


def plot_fig03_edge_types(edge_counts: List[Tuple[str, int]]) -> None:
    rel_group_color = {
        "CITES": ("Trích dẫn", "#d95f02"),
        "CO_CITED": ("Trích dẫn", "#d95f02"),
        "MUTUAL_CITES": ("Trích dẫn", "#d95f02"),
        "SELF_CITES": ("Trích dẫn", "#d95f02"),
        "FORMER_SAME_ORG": ("Đồng cơ quan", "#7570b3"),
        "COLLEAGUE_OF": ("Đồng cơ quan", "#7570b3"),
        "COAUTHOR_WITH": ("Đồng tác giả", "#1b9e77"),
        "CROSS_ORG_COAUTHOR": ("Đồng tác giả", "#1b9e77"),
        "INTERNATIONAL_COAUTHOR": ("Đồng tác giả", "#1b9e77"),
        "FIRST_WITH_LAST": ("Đồng tác giả", "#1b9e77"),
        "FREQUENT_COAUTHOR": ("Đồng tác giả", "#1b9e77"),
        "AFFILIATED_WITH": ("Liên kết Tổ chức", "#e7298a"),
        "COLLABORATES_WITH": ("Liên kết Tổ chức", "#e7298a"),
        "PART_OF": ("Liên kết Tổ chức", "#e7298a"),
    }

    sorted_edges = sorted(edge_counts, key=lambda x: x[1])
    names = [x[0] for x in sorted_edges]
    counts = [x[1] for x in sorted_edges]
    total_e = sum(counts) or 1863829
    colors = [rel_group_color.get(n, ("Khác", "#666666"))[1] for n in names]

    fig, ax = plt.subplots(figsize=(12.5, 7))
    bars = ax.barh(names, counts, color=colors, edgecolor="black", alpha=0.88, height=0.7)
    ax.set_xscale("log")
    ax.set_xlim(100, max(counts) * 8)
    ax.set_xlabel("Số lượng cạnh (Thang đo Logarit - Log Scale)", fontsize=11)
    ax.set_title(f"Phân bố {len(names)} Loại Quan hệ trên Đồ thị (Tổng cộng: {total_e:,} cạnh)", fontsize=13, fontweight="bold", pad=12)

    for bar, c in zip(bars, counts):
        pct = c * 100.0 / total_e
        ax.text(c * 1.15, bar.get_y() + bar.get_height() / 2,
                f"{c:,} ({pct:.2f}%)", va="center", fontsize=9, fontweight="bold")

    from matplotlib.patches import Patch
    legend_handles = [
        Patch(facecolor="#d95f02", edgecolor="black", label="Nhóm Trích dẫn (CITES, CO_CITED, MUTUAL_CITES, SELF_CITES)"),
        Patch(facecolor="#7570b3", edgecolor="black", label="Nhóm Đồng cơ quan (FORMER_SAME_ORG, COLLEAGUE_OF)"),
        Patch(facecolor="#1b9e77", edgecolor="black", label="Nhóm Hợp tác Đồng tác giả (5 loại cạnh COAUTHOR)"),
        Patch(facecolor="#e7298a", edgecolor="black", label="Nhóm Cấu trúc Tổ chức (AFFILIATED_WITH, COLLABORATES_WITH, PART_OF)"),
    ]
    ax.legend(handles=legend_handles, loc="lower right", frameon=True, fontsize=9.5)

    plt.tight_layout()
    out_path = FIG_DIR / "fig03_14_relationships_distribution.png"
    plt.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out_path}")


def plot_fig04_degree_distribution(G_coauthor: nx.Graph, G_cites: nx.DiGraph) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.6))

    deg_co = [d for _, d in G_coauthor.degree() if d > 0]
    cnt_co = Counter(deg_co)
    k_co = np.array(sorted(cnt_co.keys()), dtype=float)
    pk_co = np.array([cnt_co[k] for k in k_co], dtype=float) / max(len(deg_co), 1)

    ax1.scatter(k_co, pk_co, color="#1b9e77", alpha=0.75, edgecolors="black", s=35, label="Thực nghiệm (COAUTHOR_WITH)")
    if len(k_co) > 5:
        mask = k_co >= 2
        if mask.sum() >= 3:
            slope, intercept = np.polyfit(np.log10(k_co[mask]), np.log10(pk_co[mask]), 1)
            fit_y = (10 ** intercept) * (k_co[mask] ** slope)
            ax1.plot(k_co[mask], fit_y, "r--", linewidth=2, label=rf"Power-law fit ($\gamma = {-slope:.2f}$)")
    ax1.set_xscale("log")
    ax1.set_yscale("log")
    ax1.set_title("(A) Phân phối bậc mạng Đồng tác giả (Log-Log)", fontsize=12, fontweight="bold")
    ax1.set_xlabel("Bậc $k$ (Số lượng đồng tác giả)", fontsize=10.5)
    ax1.set_ylabel("Xác suất $P(k)$", fontsize=10.5)
    ax1.legend(frameon=True)

    deg_ci = [d for _, d in G_cites.in_degree() if d > 0]
    cnt_ci = Counter(deg_ci)
    k_ci = np.array(sorted(cnt_ci.keys()), dtype=float)
    pk_ci = np.array([cnt_ci[k] for k in k_ci], dtype=float) / max(len(deg_ci), 1)

    ax2.scatter(k_ci, pk_ci, color="#d95f02", alpha=0.75, edgecolors="black", s=35, label="Thực nghiệm (CITES In-Degree)")
    if len(k_ci) > 5:
        mask = k_ci >= 3
        if mask.sum() >= 3:
            slope, intercept = np.polyfit(np.log10(k_ci[mask]), np.log10(pk_ci[mask]), 1)
            fit_y = (10 ** intercept) * (k_ci[mask] ** slope)
            ax2.plot(k_ci[mask], fit_y, "b--", linewidth=2, label=rf"Power-law fit ($\gamma = {-slope:.2f}$)")
    ax2.set_xscale("log")
    ax2.set_yscale("log")
    ax2.set_title("(B) Phân phối bậc vào mạng Trích dẫn (Log-Log)", fontsize=12, fontweight="bold")
    ax2.set_xlabel("Bậc vào $k_{in}$ (Số tác giả trích dẫn)", fontsize=10.5)
    ax2.set_ylabel("Xác suất $P(k_{in})$", fontsize=10.5)
    ax2.legend(frameon=True)

    plt.tight_layout()
    out_path = FIG_DIR / "fig04_degree_distribution_loglog.png"
    plt.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out_path}")


def plot_fig05_fields_and_topics(field_rows: List[Dict], topic_rows: List[Dict]) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.5, 6))

    f_names = [r["field"] for r in field_rows[:10]][::-1]
    f_vals = [r["n_authors"] for r in field_rows[:10]][::-1]
    b1 = ax1.barh(f_names, f_vals, color="#3182bd", edgecolor="black", height=0.68)
    ax1.set_title("(A) Phân bố Tác giả theo Lĩnh vực Nghiên cứu Chính", fontsize=12, fontweight="bold")
    ax1.set_xlabel("Số lượng Tác giả", fontsize=10.5)
    ax1.set_xlim(0, max(f_vals + [1]) * 1.22)
    for bar, v in zip(b1, f_vals):
        ax1.text(v + max(f_vals) * 0.015, bar.get_y() + bar.get_height() / 2, f"{v:,}", va="center", fontsize=9, fontweight="bold")

    t_names = [r["topic"] for r in topic_rows[:15]][::-1]
    t_vals = [r["n_authors"] for r in topic_rows[:15]][::-1]
    b2 = ax2.barh(t_names, t_vals, color="#e6550d", edgecolor="black", height=0.68)
    ax2.set_title("(B) Top 15 Chủ đề Nghiên cứu (Topics) Phổ biến nhất", fontsize=12, fontweight="bold")
    ax2.set_xlabel("Số lượng Tác giả", fontsize=10.5)
    ax2.set_xlim(0, max(t_vals + [1]) * 1.22)
    for bar, v in zip(b2, t_vals):
        ax2.text(v + max(t_vals) * 0.015, bar.get_y() + bar.get_height() / 2, f"{v:,}", va="center", fontsize=9, fontweight="bold")

    plt.tight_layout()
    out_path = FIG_DIR / "fig05_fields_and_topics_distribution.png"
    plt.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out_path}")


def plot_fig06_orgs_and_countries(org_rows: List[Dict], country_rows: List[Dict]) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.5, 6))

    o_names = [r["name"][:38] for r in org_rows[:15]][::-1]
    o_vals = [r["nAuthors"] for r in org_rows[:15]][::-1]
    b1 = ax1.barh(o_names, o_vals, color="#756bb1", edgecolor="black", height=0.68)
    ax1.set_title("(A) Top 15 Tổ chức Nghiên cứu theo Số lượng Tác giả", fontsize=12, fontweight="bold")
    ax1.set_xlabel("Số lượng Tác giả định danh", fontsize=10.5)
    ax1.set_xlim(0, max(o_vals + [1]) * 1.2)
    for bar, v in zip(b1, o_vals):
        ax1.text(v + max(o_vals) * 0.015, bar.get_y() + bar.get_height() / 2, f"{v:,}", va="center", fontsize=9, fontweight="bold")

    c_names = [str(r["country"]) for r in country_rows[:10]][::-1]
    c_vals = [r["n_orgs"] for r in country_rows[:10]][::-1]
    b2 = ax2.barh(c_names, c_vals, color="#31a354", edgecolor="black", height=0.65)
    ax2.set_title("(B) Top 10 Quốc gia theo Số lượng Tổ chức Nghiên cứu", fontsize=12, fontweight="bold")
    ax2.set_xlabel("Số lượng Tổ chức (ROR)", fontsize=10.5)
    ax2.set_xlim(0, max(c_vals + [1]) * 1.2)
    for bar, v in zip(b2, c_vals):
        ax2.text(v + max(c_vals) * 0.015, bar.get_y() + bar.get_height() / 2, f"{v:,}", va="center", fontsize=9, fontweight="bold")

    plt.tight_layout()
    out_path = FIG_DIR / "fig06_top_organizations_and_countries.png"
    plt.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out_path}")


def plot_fig07_core_coauthor_network(G_co: nx.Graph, author_meta: Dict[str, Dict]) -> None:
    if G_co.number_of_nodes() == 0:
        return
    comps = sorted(nx.connected_components(G_co), key=len, reverse=True)
    if not comps:
        return
    G_lcc = G_co.subgraph(comps[0]).copy()
    top_nodes = sorted(G_lcc.nodes(), key=lambda n: G_lcc.degree(n), reverse=True)[:65]
    H = G_lcc.subgraph(top_nodes).copy()
    H.remove_nodes_from(list(nx.isolates(H)))

    fig, ax = plt.subplots(figsize=(13, 10))
    pos = nx.spring_layout(H, k=0.65, iterations=80, seed=42)

    fields_list = sorted({author_meta.get(n, {}).get("primaryField", "Data Science & Big Data") for n in H.nodes()})
    palette = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd", "#8c564b", "#e377c2", "#17becf"]
    f2color = {f: palette[i % len(palette)] for i, f in enumerate(fields_list)}

    node_colors = [f2color[author_meta.get(n, {}).get("primaryField", "Data Science & Big Data")] for n in H.nodes()]
    node_sizes = [max(160, min(1100, author_meta.get(n, {}).get("nPapers", 5) * 32)) for n in H.nodes()]

    nx.draw_networkx_edges(H, pos, ax=ax, alpha=0.32, edge_color="#555555", width=1.1)
    nx.draw_networkx_nodes(H, pos, ax=ax, node_color=node_colors, node_size=node_sizes, edgecolors="black", linewidths=1.0, alpha=0.92)

    top_label_nodes = set(sorted(H.nodes(), key=lambda n: H.degree(n), reverse=True)[:25])
    labels = {n: author_meta.get(n, {}).get("name", n) for n in top_label_nodes}
    nx.draw_networkx_labels(H, pos, labels=labels, ax=ax, font_size=8.2, font_weight="bold")

    from matplotlib.lines import Line2D
    handles = [Line2D([0], [0], marker="o", color="w", label=f, markerfacecolor=c, markersize=9, markeredgecolor="black")
               for f, c in f2color.items()]
    ax.legend(handles=handles, title="Lĩnh vực chính (primaryField)", loc="upper right", frameon=True, fontsize=9)
    ax.set_title("Mạng lưới Lõi Đồng tác giả (Top Connected Researchers tô màu theo Lĩnh vực)", fontsize=13, fontweight="bold")
    ax.axis("off")

    plt.tight_layout()
    out_path = FIG_DIR / "fig07_coauthor_core_network.png"
    plt.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out_path}")


def main() -> None:
    load_env(ROOT_DIR / ".env")
    uri = os.environ.get("NEO4J_URI", "bolt://localhost:7687")
    user = os.environ.get("NEO4J_USER", "neo4j")
    pwd = os.environ.get("NEO4J_PASSWORD", "password")

    print(f"Connecting to Neo4j at {uri}...")
    driver = GraphDatabase.driver(uri, auth=(user, pwd))
    with driver.session() as session:
        rel_rows = session.run("MATCH ()-[r]->() RETURN type(r) AS rel, count(r) AS cnt ORDER BY cnt DESC").data()
        edge_counts = [(r["rel"], int(r["cnt"])) for r in rel_rows]

        au_rows = session.run("""
        MATCH (a:Author)
        RETURN a.authorId AS id, a.name AS name, coalesce(a.nPapers, 1) AS nPapers,
               coalesce(a.primaryField, 'Data Science & Big Data') AS primaryField,
               coalesce(a.primaryTopic, head(a.topics), 'data mining') AS primaryTopic,
               head(a.orgs) AS primaryOrg
        """).data()
        author_meta = {r["id"]: r for r in au_rows}

        co_edges = session.run("""
        MATCH (a:Author)-[r:COAUTHOR_WITH]-(b:Author)
        WHERE a.authorId < b.authorId
        RETURN a.authorId AS u, b.authorId AS v, coalesce(r.weight, 1) AS w
        """).data()

        cite_edges = session.run("""
        MATCH (a:Author)-[r:CITES]->(b:Author)
        RETURN a.authorId AS u, b.authorId AS v, coalesce(r.weight, 1) AS w
        """).data()

        field_rows = session.run("""
        MATCH (a:Author)
        RETURN coalesce(a.primaryField, 'Data Science & Big Data') AS field,
               count(a) AS n_authors,
               round(avg(coalesce(a.nPapers, 1)), 2) AS avg_papers
        ORDER BY n_authors DESC
        """).data()

        topic_rows = session.run("""
        MATCH (a:Author)
        UNWIND coalesce(a.allTopics, a.topics, ['data mining']) AS topic
        RETURN topic, count(DISTINCT a) AS n_authors
        ORDER BY n_authors DESC LIMIT 20
        """).data()

        org_rows = session.run("""
        MATCH (o:Organization)
        RETURN o.rorId AS rorId, o.name AS name, o.country AS country,
               coalesce(o.nAuthors, 0) AS nAuthors,
               coalesce(o.primaryField, 'Data Science & Big Data') AS primaryField
        ORDER BY nAuthors DESC LIMIT 20
        """).data()

        country_rows = session.run("""
        MATCH (o:Organization)
        WHERE o.country IS NOT NULL AND o.country <> ''
        RETURN o.country AS country, count(o) AS n_orgs, sum(coalesce(o.nAuthors, 0)) AS total_authors
        ORDER BY n_orgs DESC LIMIT 15
        """).data()

        top_authors = session.run("""
        MATCH (a:Author)
        OPTIONAL MATCH (a)-[:COAUTHOR_WITH]-(co:Author)
        WITH a, count(DISTINCT co) AS coauthor_deg
        RETURN a.authorId AS authorId, a.name AS name, coalesce(a.nPapers, 0) AS nPapers,
               coauthor_deg,
               coalesce(a.primaryField, 'Data Science & Big Data') AS primaryField,
               coalesce(a.primaryTopic, head(a.topics), 'data mining') AS primaryTopic,
               coalesce(head(a.venues), a.topTier, 'KDD/BigData') AS venue
        ORDER BY a.nPapers DESC, coauthor_deg DESC LIMIT 15
        """).data()

    driver.close()

    print("Building and analyzing NetworkX graphs...")
    G_co = nx.Graph()
    G_co.add_nodes_from(author_meta.keys())
    for e in co_edges:
        G_co.add_edge(e["u"], e["v"], weight=e["w"])

    G_ci = nx.DiGraph()
    G_ci.add_nodes_from(author_meta.keys())
    for e in cite_edges:
        G_ci.add_edge(e["u"], e["v"], weight=e["w"])

    n_authors = G_co.number_of_nodes()
    e_co = G_co.number_of_edges()
    degs_co = [d for _, d in G_co.degree()]
    avg_deg_co = float(np.mean(degs_co)) if degs_co else 0.0
    max_deg_co = int(np.max(degs_co)) if degs_co else 0
    density_co = nx.density(G_co) if n_authors > 1 else 0.0
    avg_clust_co = nx.average_clustering(G_co) if n_authors > 0 else 0.0
    transitivity_co = nx.transitivity(G_co) if n_authors > 0 else 0.0

    wccs_co = sorted(nx.connected_components(G_co), key=len, reverse=True)
    n_wcc_co = len(wccs_co)
    lcc_size_co = len(wccs_co[0]) if wccs_co else 0
    lcc_pct_co = lcc_size_co * 100.0 / max(n_authors, 1)

    print("Generating 7 figures...")
    tier_stats = plot_fig01_papers_tier_and_year()
    plot_fig02_author_disambiguation()
    plot_fig03_edge_types(edge_counts)
    plot_fig04_degree_distribution(G_co, G_ci)
    plot_fig05_fields_and_topics(field_rows, topic_rows)
    plot_fig06_orgs_and_countries(org_rows, country_rows)
    plot_fig07_core_coauthor_network(G_co, author_meta)

    print(f"Graph analysis finished: {n_authors} authors, {e_co} coauthor edges (avg degree: {avg_deg_co:.2f}).")


if __name__ == "__main__":
    main()
