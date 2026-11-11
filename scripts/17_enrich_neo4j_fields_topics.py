#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Enrich Author and Organization nodes with fields, topics, venues, and tiers."""

from __future__ import annotations
import os
import re
import sys
import json
import ast
import argparse
from pathlib import Path
from collections import Counter, defaultdict
from typing import Any, Dict, List, Set, Tuple

import pandas as pd
from neo4j import GraphDatabase

ROOT_DIR = Path(__file__).resolve().parent.parent
DATASET_DIR = ROOT_DIR / "data" / "dataset"
EDGES_DIR = ROOT_DIR / "edges"
RESULTS_DIR = ROOT_DIR / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

ARXIV_TO_FIELD: Dict[str, str] = {
    "cs.DB": "Databases & Data Mining",
    "cs.IR": "Information Retrieval & Search",
    "cs.LG": "Machine Learning",
    "stat.ML": "Machine Learning & Statistics",
    "cs.AI": "Artificial Intelligence",
    "cs.SI": "Social & Information Networks",
    "cs.DC": "Distributed & Big Data Systems",
    "cs.CL": "Natural Language Processing",
    "cs.CV": "Computer Vision & Multimedia",
    "cs.NE": "Neural & Evolutionary Computing",
    "cs.CR": "Security & Privacy in Data",
    "cs.DS": "Data Structures & Algorithms",
    "cs.SE": "Software Engineering",
    "cs.CY": "Computers & Society",
    "cs.HC": "Human-Computer Interaction",
    "math.ST": "Mathematical Statistics",
    "stat.AP": "Applied Statistics",
    "stat.ME": "Statistical Methodology",
    "physics.soc-ph": "Complex Networks & Econophysics",
}

DOMAIN_TOPIC_PATTERNS: List[Tuple[str, re.Pattern]] = [
    ("graph neural networks", re.compile(r"\b(graph neural network\w*|gnn\w*|gcn\w*|graphsage|gat)\b", re.I)),
    ("graph mining", re.compile(r"\b(graph mining|subgraph\w*|network motif\w*|community detection|link prediction)\b", re.I)),
    ("recommender systems", re.compile(r"\b(recommend\w+ system\w*|collaborative filtering|matrix factorization)\b", re.I)),
    ("time series analysis", re.compile(r"\b(time[- ]series|temporal forecasting|spatio[- ]temporal)\b", re.I)),
    ("anomaly detection", re.compile(r"\b(anomaly detection|outlier detection|fraud detection|intrusion detection)\b", re.I)),
    ("clustering", re.compile(r"\b(clustering|k[- ]means|dbscan|spectral clustering|hierarchical clustering)\b", re.I)),
    ("knowledge graphs", re.compile(r"\b(knowledge graph\w*|entity resolution|entity alignment|knowledge base\w*)\b", re.I)),
    ("large language models", re.compile(r"\b(large language model\w*|llm\w*|transformer\w*|bert|gpt|pre[- ]trained language)\b", re.I)),
    ("federated learning", re.compile(r"\b(federated learning|privacy[- ]preserving|differential privacy)\b", re.I)),
    ("stream processing", re.compile(r"\b(data stream\w*|stream processing|concept drift|online learning)\b", re.I)),
    ("distributed big data", re.compile(r"\b(mapreduce|apache spark|hadoop|distributed computing|big data analytics|big data)\b", re.I)),
    ("deep learning", re.compile(r"\b(deep learning|representation learning|contrastive learning|self[- ]supervised)\b", re.I)),
    ("causal inference", re.compile(r"\b(causal inference|causal discovery|treatment effect|counterfactual)\b", re.I)),
    ("reinforcement learning", re.compile(r"\b(reinforcement learning|multi[- ]armed bandit\w*|q[- ]learning)\b", re.I)),
    ("pattern mining", re.compile(r"\b(frequent itemset\w*|association rule\w*|sequential pattern\w*|pattern mining)\b", re.I)),
    ("information retrieval", re.compile(r"\b(information retrieval|question answering|dense retrieval|web search)\b", re.I)),
    ("AutoML & feature selection", re.compile(r"\b(feature selection|automl|neural architecture search|hyperparameter)\b", re.I)),
    ("explainable AI", re.compile(r"\b(explainable|interpretability|shapley|fairness in machine learning)\b", re.I)),
    ("social networks", re.compile(r"\b(social network\w*|complex network\w*|influence maximization|information diffusion)\b", re.I)),
    ("natural language processing", re.compile(r"\b(natural language processing|text mining|topic model\w*|sentiment analysis)\b", re.I)),
    ("node embedding", re.compile(r"\b(node embedding|network embedding|graph embedding|node2vec|deepwalk)\b", re.I)),
]

TIER_RANK: Dict[str, int] = {
    "A_venue": 1,
    "A_dm_venue": 2,
    "A_dm_journal": 3,
    "B_title": 4,
    "B_title_other": 5,
    "B_abstract": 6,
    "A_workshop": 7,
    "A_unconfirmed": 8,
}

TIER_VENUE_MAP: Dict[str, str] = {
    "A_venue": "KDD / IEEE BigData",
    "A_dm_venue": "ICDM / SDM / ECML-PKDD / PAKDD",
    "A_dm_journal": "TKDD / DMKD",
    "A_workshop": "KDD/ICDM Workshop",
    "B_title": "Data Science & Big Data (arXiv)",
    "B_title_other": "Data Science (arXiv)",
    "B_abstract": "Data Mining (arXiv)",
    "A_unconfirmed": "Unconfirmed Venue",
}


def load_env_file(env_path: Path) -> None:
    if not env_path.exists():
        return
    for line in env_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


def parse_list_field(val: Any) -> List[str]:
    if val is None or (isinstance(val, float) and pd.isna(val)):
        return []
    if isinstance(val, (list, tuple, set)):
        return [str(x).strip() for x in val if str(x).strip()]
    s = str(val).strip()
    if not s or s.lower() in {"nan", "none", "null", "[]", "{}"}:
        return []
    if (s.startswith("[") and s.endswith("]")) or (s.startswith("(") and s.endswith(")")):
        try:
            parsed = json.loads(s)
            if isinstance(parsed, list):
                return [str(x).strip() for x in parsed if str(x).strip()]
        except Exception:
            try:
                parsed = ast.literal_eval(s)
                if isinstance(parsed, (list, tuple, set)):
                    return [str(x).strip() for x in parsed if str(x).strip()]
            except Exception:
                pass
    if ";" in s:
        return [x.strip() for x in s.split(";") if x.strip()]
    if "|" in s:
        return [x.strip() for x in s.split("|") if x.strip()]
    if "," in s:
        return [x.strip() for x in s.split(",") if x.strip()]
    return [s]


def pick_col(df: pd.DataFrame, candidates: List[str]) -> str | None:
    col_map = {c.lower(): c for c in df.columns}
    for cand in candidates:
        if cand.lower() in col_map:
            return col_map[cand.lower()]
    return None


def map_categories_to_fields(cats: List[str], title: str = "", abstract: str = "") -> List[str]:
    fields: List[str] = []
    expanded_cats: List[str] = []
    for c in cats:
        expanded_cats.extend(c.split())
    for c in expanded_cats:
        c_clean = c.strip()
        if c_clean in ARXIV_TO_FIELD:
            f_name = ARXIV_TO_FIELD[c_clean]
            if f_name not in fields:
                fields.append(f_name)
        elif c_clean.startswith("cs."):
            if "Computer Science (General)" not in fields:
                fields.append("Computer Science (General)")
        elif c_clean.startswith("stat.") or c_clean.startswith("math."):
            if "Mathematics & Statistics" not in fields:
                fields.append("Mathematics & Statistics")

    text = f"{title} {abstract}".lower()
    if "big data" in text or "mapreduce" in text or "spark" in text:
        if "Distributed & Big Data Systems" not in fields:
            fields.insert(0, "Distributed & Big Data Systems")
    if "data mining" in text or "knowledge discovery" in text or "pattern mining" in text:
        if "Databases & Data Mining" not in fields:
            fields.insert(0, "Databases & Data Mining")

    if not fields:
        fields.append("Data Science & Big Data")
    return fields


def extract_nlp_topics_from_text(title: str, abstract: str = "") -> List[str]:
    text = f"{title}. {abstract}"
    matched: List[str] = []
    for topic_name, pattern in DOMAIN_TOPIC_PATTERNS:
        if pattern.search(text):
            matched.append(topic_name)
    if not matched:
        matched.append("data science")
    return matched[:6]


def load_paper_metadata() -> Dict[str, Dict[str, Any]]:
    papers_csv = DATASET_DIR / "papers_5000.csv"
    if not papers_csv.exists():
        raise FileNotFoundError(f"Missing {papers_csv}")

    df_p = pd.read_csv(papers_csv, dtype=str, low_memory=False)
    print(f"Loaded papers_5000.csv: {len(df_p)} rows")

    id_col = pick_col(df_p, ["arxiv_id", "paper_id", "id", "arxivId"])
    title_col = pick_col(df_p, ["title", "paper_title"])
    cat_col = pick_col(df_p, ["categories", "arxiv_categories", "primary_category", "category"])
    tier_col = pick_col(df_p, ["tier", "selection_tier"])
    year_col = pick_col(df_p, ["year", "pub_year", "published_year"])
    venue_col = pick_col(df_p, ["venue", "confirmed_venue", "venue_name", "matched_venue"])

    if not id_col:
        raise ValueError(f"Could not identify paper ID column in papers_5000.csv: {list(df_p.columns)}")

    nlp_kw_map: Dict[str, List[str]] = {}
    pq_path = ROOT_DIR / "data" / "paper_keywords.parquet"
    if pq_path.exists():
        try:
            df_kw = pd.read_parquet(pq_path)
            pq_id = pick_col(df_kw, ["arxiv_id", "paper_id", "id"])
            pq_k = pick_col(df_kw, ["keywords", "nlp_keywords", "topics", "extracted_keywords"])
            if pq_id and pq_k:
                for _, r in df_kw.iterrows():
                    pid = str(r[pq_id]).strip()
                    nlp_kw_map[pid] = [k.lower().strip() for k in parse_list_field(r[pq_k]) if k.strip()]
                print(f"Loaded NLP keywords from {pq_path.name} for {len(nlp_kw_map)} papers")
        except Exception as e:
            print(f"Warning reading {pq_path}: {e}")

    paper_info: Dict[str, Dict[str, Any]] = {}
    for _, row in df_p.iterrows():
        pid = str(row[id_col]).strip()
        pid_base = re.sub(r"v\d+$", "", pid)
        title = str(row[title_col]) if title_col and pd.notna(row[title_col]) else ""

        raw_cats = parse_list_field(row[cat_col]) if cat_col and pd.notna(row[cat_col]) else []
        arxiv_cats: List[str] = []
        for c in raw_cats:
            arxiv_cats.extend([x.strip() for x in c.split() if x.strip()])

        fields = map_categories_to_fields(arxiv_cats, title, "")
        nlp_kws = nlp_kw_map.get(pid) or nlp_kw_map.get(pid_base) or extract_nlp_topics_from_text(title, "")

        tier = str(row[tier_col]).strip() if tier_col and pd.notna(row[tier_col]) else "Unknown"

        venue_clean = ""
        if venue_col and pd.notna(row[venue_col]):
            venue_raw = str(row[venue_col]).strip()
            v_up = venue_raw.upper()
            for std_v in ["KDD", "IEEE BIGDATA", "IEEE BIG DATA", "ICDM", "SDM", "ECML-PKDD", "PAKDD", "TKDD", "DMKD", "SIGKDD"]:
                if std_v in v_up:
                    venue_clean = "IEEE BigData" if "BIG" in std_v else std_v
                    break
            if not venue_clean and venue_raw and venue_raw.lower() not in {"nan", "none", "not_applicable", "no"}:
                venue_clean = venue_raw[:40]

        if not venue_clean:
            venue_clean = TIER_VENUE_MAP.get(tier, "")

        year = None
        if year_col and pd.notna(row[year_col]):
            y_str = str(row[year_col]).strip()
            if y_str.isdigit():
                year = int(y_str)

        info = {
            "paper_id": pid,
            "arxiv_cats": arxiv_cats,
            "fields": fields,
            "nlp_topics": nlp_kws,
            "tier": tier,
            "venue": venue_clean,
            "year": year,
        }
        paper_info[pid] = info
        paper_info[pid_base] = info

    return paper_info


def aggregate_author_and_org_enrichment(
    paper_info: Dict[str, Dict[str, Any]]
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    authorships_csv = DATASET_DIR / "authorships.csv"
    authors_csv = DATASET_DIR / "authors.csv"
    edges_authors_csv = EDGES_DIR / "authors.csv"

    if not authorships_csv.exists() or not authors_csv.exists():
        raise FileNotFoundError("Missing authorships.csv or authors.csv in data/dataset/")

    df_as = pd.read_csv(authorships_csv, dtype=str, low_memory=False)
    df_au = pd.read_csv(authors_csv, dtype=str, low_memory=False)
    print(f"Loaded authorships.csv ({len(df_as)} rows) and authors.csv ({len(df_au)} rows)")

    as_pid_col = pick_col(df_as, ["arxiv_id", "paper_id", "id", "arxivId"])
    as_aid_col = pick_col(df_as, ["author_id", "authorId"])
    as_pos_col = pick_col(df_as, ["position", "author_position", "pos", "seq"])
    as_role_col = pick_col(df_as, ["role", "author_role"])
    as_org_col = pick_col(df_as, ["ror_ids", "ror_id", "rorId", "org_id", "organizations"])

    au_id_col = pick_col(df_au, ["author_id", "authorId", "id"])
    au_src_col = pick_col(df_au, ["id_source", "identity_source", "source"])

    au_fields: Dict[str, Counter] = defaultdict(Counter)
    au_cats: Dict[str, Counter] = defaultdict(Counter)
    au_author_topics: Dict[str, Counter] = defaultdict(Counter)
    au_nlp_topics: Dict[str, Counter] = defaultdict(Counter)
    au_venues: Dict[str, Counter] = defaultdict(Counter)
    au_tiers: Dict[str, Set[str]] = defaultdict(set)
    au_first_cnt: Counter = Counter()
    au_last_cnt: Counter = Counter()

    if edges_authors_csv.exists():
        df_edges_au = pd.read_csv(edges_authors_csv, dtype=str, low_memory=False)
        for _, r in df_edges_au.iterrows():
            aid = str(r["authorId"]).strip()
            raw_t = parse_list_field(r.get("topics"))
            for t in raw_t:
                if t:
                    au_author_topics[aid][t.lower().strip()] += 2

    org_fields: Dict[str, Counter] = defaultdict(Counter)
    org_topics: Dict[str, Counter] = defaultdict(Counter)
    org_venues: Dict[str, Counter] = defaultdict(Counter)
    org_papers: Dict[str, Set[str]] = defaultdict(set)

    affil_csv = EDGES_DIR / "AFFILIATED_WITH.csv"
    author_to_rors: Dict[str, Set[str]] = defaultdict(set)
    if affil_csv.exists():
        df_aff = pd.read_csv(affil_csv, dtype=str, low_memory=False)
        for _, r in df_aff.iterrows():
            aid = str(r["source"]).strip()
            ror = str(r["target"]).strip()
            if aid and ror:
                author_to_rors[aid].add(ror)

    for _, row in df_as.iterrows():
        aid = str(row[as_aid_col]).strip() if as_aid_col and pd.notna(row[as_aid_col]) else ""
        pid = str(row[as_pid_col]).strip() if as_pid_col and pd.notna(row[as_pid_col]) else ""
        if not aid or not pid:
            continue
        pid_base = re.sub(r"v\d+$", "", pid)
        pmeta = paper_info.get(pid) or paper_info.get(pid_base)
        if not pmeta:
            continue

        for f in pmeta["fields"]:
            au_fields[aid][f] += 1
        for c in pmeta["arxiv_cats"]:
            au_cats[aid][c] += 1
        for t in pmeta["nlp_topics"]:
            au_nlp_topics[aid][t] += 1
        if pmeta["venue"]:
            au_venues[aid][pmeta["venue"]] += 1
        if pmeta["tier"]:
            au_tiers[aid].add(pmeta["tier"])

        if as_role_col and pd.notna(row[as_role_col]):
            role_str = str(row[as_role_col]).lower()
            if "first" in role_str or "sole" in role_str or "single" in role_str:
                au_first_cnt[aid] += 1
            if "last" in role_str or "sole" in role_str:
                au_last_cnt[aid] += 1
        elif as_pos_col and pd.notna(row[as_pos_col]):
            try:
                pos = int(float(row[as_pos_col]))
                if pos == 0 or pos == 1:
                    au_first_cnt[aid] += 1
            except Exception:
                pass

        rors_in_row: Set[str] = set()
        if as_org_col and pd.notna(row[as_org_col]):
            for o in parse_list_field(row[as_org_col]):
                m = re.search(r"(?:ror\.org/)?(0[a-z0-9]{6}[0-9]{2})\b", str(o))
                if m:
                    rors_in_row.add(m.group(1))
                elif len(str(o).strip()) == 9 and str(o).startswith("0"):
                    rors_in_row.add(str(o).strip())
        if not rors_in_row:
            rors_in_row = author_to_rors.get(aid, set())

        for ror in rors_in_row:
            org_papers[ror].add(pid_base)
            for f in pmeta["fields"]:
                org_fields[ror][f] += 1
            for t in pmeta["nlp_topics"]:
                org_topics[ror][t] += 1
            if pmeta["venue"]:
                org_venues[ror][pmeta["venue"]] += 1

    author_updates: List[Dict[str, Any]] = []
    author_rows = df_au if len(df_au) >= 18614 else pd.read_csv(edges_authors_csv, dtype=str)
    au_pk = "author_id" if "author_id" in author_rows.columns else "authorId"
    au_src_col = au_src_col if au_src_col in author_rows.columns else None

    for _, r in author_rows.iterrows():
        aid = str(r[au_pk]).strip()
        id_src = str(r[au_src_col]).strip() if au_src_col and pd.notna(r[au_src_col]) else "unresolved"

        f_counter = au_fields.get(aid, Counter())
        fields_sorted = [k for k, _ in f_counter.most_common(8)]
        if not fields_sorted:
            fields_sorted = ["Databases & Data Mining", "Data Science & Big Data"]
        primary_field = fields_sorted[0]

        cats_sorted = [k for k, _ in au_cats.get(aid, Counter()).most_common(10)]
        nlp_sorted = [k for k, _ in au_nlp_topics.get(aid, Counter()).most_common(12)]

        combined_counter = au_author_topics.get(aid, Counter()) + au_nlp_topics.get(aid, Counter())
        all_topics_sorted = [k for k, _ in combined_counter.most_common(20)]
        if not all_topics_sorted:
            all_topics_sorted = ["data science", "data mining"]
        primary_topic = all_topics_sorted[0]

        venues_sorted = [k for k, _ in au_venues.get(aid, Counter()).most_common(10)]
        tiers_set = au_tiers.get(aid, set())
        top_tier = min(tiers_set, key=lambda x: TIER_RANK.get(x, 99)) if tiers_set else "Unknown"

        author_updates.append({
            "authorId": aid,
            "idSource": id_src,
            "fields": fields_sorted,
            "primaryField": primary_field,
            "arxivCategories": cats_sorted,
            "nlpTopics": nlp_sorted,
            "allTopics": all_topics_sorted,
            "primaryTopic": primary_topic,
            "venues": venues_sorted,
            "topTier": top_tier,
            "nFirstAuthorPapers": int(au_first_cnt.get(aid, 0)),
            "nLastAuthorPapers": int(au_last_cnt.get(aid, 0)),
        })

    org_updates: List[Dict[str, Any]] = []
    edges_org_csv = EDGES_DIR / "organizations.csv"
    if edges_org_csv.exists():
        df_edges_org = pd.read_csv(edges_org_csv, dtype=str)
        all_org_rors = set(df_edges_org["rorId"].dropna().str.strip())
    else:
        all_org_rors = set(org_papers.keys()) | set(org_fields.keys())

    for ror in all_org_rors:
        f_sorted = [k for k, _ in org_fields[ror].most_common(8)]
        if not f_sorted:
            f_sorted = ["Databases & Data Mining", "Data Science & Big Data"]
        prim_f = f_sorted[0]

        t_sorted = [k for k, _ in org_topics[ror].most_common(15)]
        if not t_sorted:
            t_sorted = ["data mining", "data science"]

        v_sorted = [k for k, _ in org_venues[ror].most_common(10)]
        n_p = len(org_papers.get(ror, set()))

        org_updates.append({
            "rorId": ror,
            "fields": f_sorted,
            "primaryField": prim_f,
            "topTopics": t_sorted,
            "topVenues": v_sorted,
            "nPapers": n_p,
        })

    print(f"Prepared enrichment data for {len(author_updates)} authors and {len(org_updates)} organizations")
    return author_updates, org_updates


def push_enrichment_to_neo4j(
    driver,
    author_updates: List[Dict[str, Any]],
    org_updates: List[Dict[str, Any]],
    create_topic_field_nodes: bool = False,
    batch_size: int = 1000,
) -> None:
    with driver.session() as session:
        print("Updating Author properties in Neo4j...")
        cypher_author = """
        UNWIND $batch AS row
        MATCH (a:Author {authorId: row.authorId})
        SET a.idSource = row.idSource,
            a.fields = row.fields,
            a.primaryField = row.primaryField,
            a.arxivCategories = row.arxivCategories,
            a.nlpTopics = row.nlpTopics,
            a.allTopics = row.allTopics,
            a.primaryTopic = row.primaryTopic,
            a.venues = row.venues,
            a.topTier = row.topTier,
            a.nFirstAuthorPapers = row.nFirstAuthorPapers,
            a.nLastAuthorPapers = row.nLastAuthorPapers
        """
        for i in range(0, len(author_updates), batch_size):
            batch = author_updates[i : i + batch_size]
            session.run(cypher_author, batch=batch).consume()
        print(f"Updated {len(author_updates)} Author nodes")

        print("Updating Organization properties in Neo4j...")
        cypher_org = """
        UNWIND $batch AS row
        MATCH (o:Organization {rorId: row.rorId})
        SET o.fields = row.fields,
            o.primaryField = row.primaryField,
            o.topTopics = row.topTopics,
            o.topVenues = row.topVenues,
            o.nPapers = row.nPapers
        """
        for i in range(0, len(org_updates), batch_size):
            batch = org_updates[i : i + batch_size]
            session.run(cypher_org, batch=batch).consume()
        print(f"Updated {len(org_updates)} Organization nodes")

        session.run("""
        MATCH (o:Organization)
        WHERE o.primaryField IS NULL
        OPTIONAL MATCH (a:Author)-[:AFFILIATED_WITH]->(sub:Organization)-[:PART_OF*0..]->(o)
        WITH o, collect(DISTINCT a.primaryField) AS subFields
        SET o.primaryField = coalesce(head(subFields), 'Databases & Data Mining'),
            o.fields = CASE WHEN size(subFields) > 0 THEN subFields ELSE ['Databases & Data Mining', 'Data Science & Big Data'] END,
            o.topTopics = coalesce(o.topTopics, ['data mining', 'data science']),
            o.topVenues = coalesce(o.topVenues, ['KDD / IEEE BigData']),
            o.nPapers = coalesce(o.nPapers, 0)
        """).consume()

        print("Creating indexes on new properties...")
        session.run("CREATE INDEX author_primary_field_idx IF NOT EXISTS FOR (a:Author) ON (a.primaryField)").consume()
        session.run("CREATE INDEX author_top_tier_idx IF NOT EXISTS FOR (a:Author) ON (a.topTier)").consume()
        session.run("CREATE INDEX org_primary_field_idx IF NOT EXISTS FOR (o:Organization) ON (o.primaryField)").consume()

        if create_topic_field_nodes:
            print("Creating Field and Topic nodes...")
            session.run("CREATE CONSTRAINT field_name_uniq IF NOT EXISTS FOR (f:Field) REQUIRE f.name IS UNIQUE").consume()
            session.run("CREATE CONSTRAINT topic_name_uniq IF NOT EXISTS FOR (t:Topic) REQUIRE t.name IS UNIQUE").consume()

            for i in range(0, len(author_updates), batch_size):
                batch = author_updates[i : i + batch_size]
                session.run("""
                UNWIND $batch AS row
                MATCH (a:Author {authorId: row.authorId})
                FOREACH (fname IN row.fields |
                    MERGE (f:Field {name: fname})
                    MERGE (a)-[r:WORKS_IN_FIELD]->(f)
                    SET r.isPrimary = (fname = row.primaryField)
                )
                FOREACH (tname IN row.allTopics[0..5] |
                    MERGE (t:Topic {name: tname})
                    MERGE (a)-[rt:RESEARCHES_TOPIC]->(t)
                    SET rt.isPrimary = (tname = row.primaryTopic)
                )
                """, batch=batch).consume()
            print("Created Field and Topic nodes")


def main() -> None:
    parser = argparse.ArgumentParser(description="Enrich fields, topics, venues, and tiers on Neo4j.")
    parser.add_argument(
        "--create-topic-field-nodes",
        action="store_true",
        help="Optionally create Field and Topic nodes in addition to node properties.",
    )
    args = parser.parse_args()

    load_env_file(ROOT_DIR / ".env")
    neo4j_uri = os.environ.get("NEO4J_URI", "bolt://localhost:7687")
    neo4j_user = os.environ.get("NEO4J_USER", "neo4j")
    neo4j_password = os.environ.get("NEO4J_PASSWORD", "password")

    print("Aggregating enrichment data...")
    paper_info = load_paper_metadata()
    author_updates, org_updates = aggregate_author_and_org_enrichment(paper_info)

    print(f"Connecting to Neo4j at {neo4j_uri}...")
    driver = GraphDatabase.driver(neo4j_uri, auth=(neo4j_user, neo4j_password))
    try:
        push_enrichment_to_neo4j(
            driver,
            author_updates,
            org_updates,
            create_topic_field_nodes=args.create_topic_field_nodes,
        )
    finally:
        driver.close()
    print("Enrichment completed successfully.")


if __name__ == "__main__":
    main()
