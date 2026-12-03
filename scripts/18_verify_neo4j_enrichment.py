#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Kiem tra do phu du lieu enrichment tren Neo4j."""

import os
from pathlib import Path
from neo4j import GraphDatabase

ROOT_DIR = Path(__file__).resolve().parent.parent
RESULTS_DIR = ROOT_DIR / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)


def load_env(env_path: Path) -> None:
    if not env_path.exists():
        return
    for line in env_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            k, v = line.split("=", 1)
            os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


def main() -> None:
    load_env(ROOT_DIR / ".env")
    uri = os.environ.get("NEO4J_URI", "bolt://localhost:7687")
    user = os.environ.get("NEO4J_USER", "neo4j")
    pwd = os.environ.get("NEO4J_PASSWORD", "password")

    driver = GraphDatabase.driver(uri, auth=(user, pwd))
    report_lines = [
        "# Bao cao kiem tra du lieu Neo4j va cac truong lam giau\n"
    ]

    with driver.session() as session:
        res_nodes = session.run("MATCH (n) RETURN head([label IN labels(n) WHERE label <> 'ResearchEntity']) AS label, count(n) AS cnt ORDER BY cnt DESC").data()
        report_lines.append("## 1. Thong ke so luong Node\n")
        report_lines.append("| Nhan Node | So luong |")
        report_lines.append("|---|---:|")
        total_nodes = 0
        for r in res_nodes:
            report_lines.append(f"| `{r['label']}` | {r['cnt']:,} |")
            total_nodes += r["cnt"]
        report_lines.append(f"| **Tong cong** | **{total_nodes:,}** |\n")

        res_rels = session.run("MATCH ()-[r]->() RETURN type(r) AS rel, count(r) AS cnt ORDER BY cnt DESC").data()
        report_lines.append("## 2. Thong ke so luong Canh theo cac quan he\n")
        report_lines.append("| STT | Quan he | So luong Canh |")
        report_lines.append("|---:|---|---:|")
        total_edges = 0
        for idx, r in enumerate(res_rels, 1):
            report_lines.append(f"| {idx} | `{r['rel']}` | {r['cnt']:,} |")
            total_edges += r["cnt"]
        report_lines.append(f"| - | **Tong cong ({len(res_rels)} loai)** | **{total_edges:,}** |\n")

        cov_au = session.run("""
        MATCH (a:Author)
        RETURN count(a) AS total,
               count(a.primaryField) AS has_primary_field,
               sum(CASE WHEN size(coalesce(a.fields, [])) > 0 THEN 1 ELSE 0 END) AS has_fields,
               sum(CASE WHEN size(coalesce(a.topics, [])) > 0 THEN 1 ELSE 0 END) AS has_orig_topics,
               sum(CASE WHEN size(coalesce(a.nlpTopics, [])) > 0 THEN 1 ELSE 0 END) AS has_nlp_topics,
               sum(CASE WHEN size(coalesce(a.allTopics, [])) > 0 THEN 1 ELSE 0 END) AS has_all_topics,
               sum(CASE WHEN size(coalesce(a.venues, [])) > 0 THEN 1 ELSE 0 END) AS has_venues,
               count(a.topTier) AS has_tier,
               count(a.primaryTopic) AS has_primary_topic,
               sum(CASE WHEN a.nFirstAuthorPapers > 0 THEN 1 ELSE 0 END) AS has_first_author,
               sum(CASE WHEN a.nLastAuthorPapers > 0 THEN 1 ELSE 0 END) AS has_last_author
        """).single()

        tot_a = max(cov_au["total"], 1)
        report_lines.append("## 3. Do phu tren Node Author\n")
        report_lines.append("| Thuoc tinh | So Author co du lieu | Ty le bao phu (%) |")
        report_lines.append("|---|---:|---:|")
        for field_key, label_desc in [
            ("has_primary_field", "`primaryField`"),
            ("has_fields", "`fields`"),
            ("has_orig_topics", "`topics`"),
            ("has_nlp_topics", "`nlpTopics`"),
            ("has_all_topics", "`allTopics`"),
            ("has_primary_topic", "`primaryTopic`"),
            ("has_venues", "`venues`"),
            ("has_tier", "`topTier`"),
            ("has_first_author", "`nFirstAuthorPapers > 0`"),
            ("has_last_author", "`nLastAuthorPapers > 0`"),
        ]:
            val = cov_au[field_key]
            report_lines.append(f"| {label_desc} | {val:,} / {tot_a:,} | {val * 100.0 / tot_a:.2f}% |")
        report_lines.append("")

        cov_org = session.run("""
        MATCH (o:Organization)
        RETURN count(o) AS total,
               count(o.primaryField) AS has_primary_field,
               sum(CASE WHEN size(coalesce(o.fields, [])) > 0 THEN 1 ELSE 0 END) AS has_fields,
               sum(CASE WHEN size(coalesce(o.topTopics, [])) > 0 THEN 1 ELSE 0 END) AS has_top_topics,
               sum(CASE WHEN size(coalesce(o.topVenues, [])) > 0 THEN 1 ELSE 0 END) AS has_top_venues,
               sum(CASE WHEN o.nPapers > 0 THEN 1 ELSE 0 END) AS has_papers
        """).single()
        tot_o = max(cov_org["total"], 1)
        report_lines.append("## 4. Do phu tren Node Organization\n")
        report_lines.append("| Thuoc tinh | So Organization co du lieu | Ty le bao phu (%) |")
        report_lines.append("|---|---:|---:|")
        for field_key, label_desc in [
            ("has_primary_field", "`primaryField`"),
            ("has_fields", "`fields`"),
            ("has_top_topics", "`topTopics`"),
            ("has_top_venues", "`topVenues`"),
            ("has_papers", "`nPapers > 0`"),
        ]:
            val = cov_org[field_key]
            report_lines.append(f"| {label_desc} | {val:,} / {tot_o:,} | {val * 100.0 / tot_o:.2f}% |")
        report_lines.append("")

        res_fields = session.run("""
        MATCH (a:Author)
        RETURN a.primaryField AS field, count(a) AS n_authors, round(avg(a.nPapers), 2) AS avg_papers
        ORDER BY n_authors DESC
        """).data()
        report_lines.append("## 5. Phan bo Tac gia theo primaryField\n")
        report_lines.append("| Lĩnh vực chính | Số lượng Tác giả | Tỷ lệ (%) | Số bài TB |")
        report_lines.append("|---|---:|---:|---:|")
        for r in res_fields:
            pct = r["n_authors"] * 100.0 / tot_a
            report_lines.append(f"| {r['field']} | {r['n_authors']:,} | {pct:.2f}% | {r['avg_papers']} |")
        report_lines.append("")

        res_topics = session.run("""
        MATCH (a:Author)
        UNWIND a.allTopics AS topic
        RETURN topic, count(DISTINCT a) AS n_authors
        ORDER BY n_authors DESC LIMIT 15
        """).data()
        report_lines.append("## 6. Top 15 Chu de allTopics pho bien nhat\n")
        report_lines.append("| Hang | Chu de | So luong Tac gia |")
        report_lines.append("|---:|---|---:|")
        for idx, r in enumerate(res_topics, 1):
            report_lines.append(f"| {idx} | `{r['topic']}` | {r['n_authors']:,} |")
        report_lines.append("")

    driver.close()
    out_file = RESULTS_DIR / "phase_8_enrichment_check.md"
    out_file.write_text("\n".join(report_lines), encoding="utf-8")
    print(f"Verified Neo4j enrichment: {out_file}")


if __name__ == "__main__":
    main()
