"""Neo4j copy of the focus3155 graph, and the reasoning subgraph the chatbot reads from it.

The loader writes exactly the files of data/focus3155 (checked by the manifest in corpus.py).
The chatbot keeps its own verified in-memory answer; this module only fetches the nodes and
edges around the cited papers from Neo4j so the answer can be shown as a graph. Proof records
(byline, affiliation, topic quote) are still taken from the verified corpus.
"""
from __future__ import annotations

import csv
import json
import os
from pathlib import Path

from .common import ROOT, load_env, read_jsonl
from .evidence_graph import EvidenceGraph, authorship_proof, topic_proof

DATA = ROOT / "data" / "focus3155"
SCOPE = "focus3155"
BATCH = 2000
MAX_PAPERS = 6
AUTHORS_PER_PAPER = 3


class GraphUnavailable(RuntimeError):
    pass


def connect(uri=None, user=None, password=None, database=None, timeout=3.0):
    from neo4j import GraphDatabase
    load_env()
    uri = uri or os.getenv("NEO4J_URI", "bolt://127.0.0.1:7687")
    if not uri.startswith(("bolt://127.0.0.1", "bolt://localhost", "neo4j://127.0.0.1", "neo4j://localhost")):
        raise GraphUnavailable("Chỉ cho phép kết nối Neo4j cục bộ.")
    driver = GraphDatabase.driver(uri, auth=(user or os.getenv("NEO4J_USER", "neo4j"),
                                             password or os.getenv("NEO4J_PASSWORD", "")),
                                  connection_timeout=timeout, max_transaction_retry_time=timeout)
    return driver, database or os.getenv("NEO4J_DATABASE", "neo4j")


# ---------------------------------------------------------------- loader
def _chunks(rows):
    for start in range(0, len(rows), BATCH):
        yield rows[start:start + BATCH]


def load_focus3155(driver, database="neo4j", log=print):
    """Idempotent: MERGE on ids, so running twice does not duplicate anything."""
    papers = [{"id": p["paperId"], "title": p["title"], "year": p.get("year"), "venue": p.get("venue")}
              for p in read_jsonl(DATA / "papers.jsonl")]
    authors = [{"id": a["id"], "name": a["name"]} for a in read_jsonl(DATA / "authors.jsonl")]
    orgs = [{"id": o["id"], "name": o["name"], "country": o.get("country")}
            for o in read_jsonl(DATA / "organizations.jsonl")]
    authorships = read_jsonl(DATA / "authorships.jsonl")
    topics = read_jsonl(DATA / "paper_topics.jsonl")
    cites = read_jsonl(DATA / "citation_events.jsonl")
    with (DATA / "coauthor.csv").open(encoding="utf-8-sig", newline="") as stream:
        coauthors = [{"a": r["source"], "b": r["target"], "weight": int(r["weight"]),
                      "paper_ids": json.loads(r["paper_ids"])} for r in csv.DictReader(stream)]

    steps = [
        ("Paper", papers, "UNWIND $rows AS r MERGE (n:Paper {id:r.id}) SET n.title=r.title,n.year=r.year,n.venue=r.venue,n.scope=$scope"),
        ("Author", authors, "UNWIND $rows AS r MERGE (n:Author {id:r.id}) SET n.name=r.name,n.scope=$scope"),
        ("Organization", orgs, "UNWIND $rows AS r MERGE (n:Organization {id:r.id}) SET n.name=r.name,n.country=r.country,n.scope=$scope"),
        ("Topic", [{"id": t["topic_id"], "name": t["name"]} for t in {t["topic_id"]: t for t in topics}.values()],
         "UNWIND $rows AS r MERGE (n:Topic {id:r.id}) SET n.name=r.name,n.scope=$scope"),
        ("AUTHORED", [{"a": s["author_id"], "p": s["paper_id"], "position": s.get("position"), "authorship_id": s["authorship_id"]}
                      for s in authorships],
         "UNWIND $rows AS r MATCH (a:Author {id:r.a}),(p:Paper {id:r.p}) MERGE (a)-[e:AUTHORED {authorship_id:r.authorship_id}]->(p) SET e.position=r.position"),
        ("AFFILIATED_WITH", [{"a": s["author_id"], "o": o, "p": s["paper_id"]}
                             for s in authorships for o in s.get("organization_ids") or []],
         "UNWIND $rows AS r MATCH (a:Author {id:r.a}),(o:Organization {id:r.o}) MERGE (a)-[e:AFFILIATED_WITH {paper_id:r.p}]->(o)"),
        ("HAS_TOPIC", [{"p": t["paper_id"], "t": t["topic_id"], "quote": t.get("quote"), "field": t.get("field")} for t in topics],
         "UNWIND $rows AS r MATCH (p:Paper {id:r.p}),(t:Topic {id:r.t}) MERGE (p)-[e:HAS_TOPIC]->(t) SET e.quote=r.quote,e.field=r.field"),
        ("CITES", [{"a": c["citing_paper"], "b": c["cited_paper"], "id": c["citation_id"]} for c in cites],
         "UNWIND $rows AS r MATCH (a:Paper {id:r.a}),(b:Paper {id:r.b}) MERGE (a)-[e:CITES {citation_id:r.id}]->(b)"),
        ("COAUTHOR_WITH", coauthors,
         "UNWIND $rows AS r MATCH (a:Author {id:r.a}),(b:Author {id:r.b}) MERGE (a)-[e:COAUTHOR_WITH]->(b) SET e.weight=r.weight,e.paper_ids=r.paper_ids"),
    ]
    with driver.session(database=database) as session:
        for label in ("Paper", "Author", "Organization", "Topic"):
            session.run(f"CREATE CONSTRAINT {label.lower()}_id IF NOT EXISTS FOR (n:{label}) REQUIRE n.id IS UNIQUE").consume()
        for name, rows, query in steps:
            for chunk in _chunks(rows):
                session.run(query, rows=chunk, scope=SCOPE).consume()
            log(f"{name}: {len(rows)}")
    return verify(driver, database)


def verify(driver, database="neo4j"):
    with driver.session(database=database) as session:
        nodes = dict(session.run("MATCH (n) WHERE n.scope=$s RETURN labels(n)[0], count(*)", s=SCOPE).values())
        edges = dict(session.run("MATCH (a)-[r]->(b) WHERE a.scope=$s AND b.scope=$s RETURN type(r), count(*)", s=SCOPE).values())
    return {"nodes": nodes, "edges": edges}


# ---------------------------------------------------------------- reasoning subgraph
def _status(driver, database):
    with driver.session(database=database) as session:
        return session.run("MATCH (p:Paper {scope:$s}) RETURN count(p)", s=SCOPE).single()[0]


def reasoning_subgraph(driver, database, result, corpus):
    """Subgraph around the answer's cited papers, read from Neo4j. Returns None if nothing matches."""
    sources = [s for s in result.get("sources", []) if s.get("paper_id") in corpus.papers]
    if result.get("anchor") and result["anchor"].get("paper_id") in corpus.papers \
            and all(s["paper_id"] != result["anchor"]["paper_id"] for s in sources):
        sources.insert(0, result["anchor"])
    sources = sources[:MAX_PAPERS]
    if not sources:
        return None
    by_id = {s["paper_id"]: s for s in sources}
    pids = list(by_id)
    with driver.session(database=database) as session:
        rows = session.run(
            "UNWIND $pids AS pid MATCH (p:Paper {id:pid}) "
            "OPTIONAL MATCH (a:Author)-[w:AUTHORED]->(p) "
            "WITH p, a, w ORDER BY w.position, a.name "
            "WITH p, collect({id:a.id, name:a.name})[0..$k] AS authors "
            "OPTIONAL MATCH (p)-[:HAS_TOPIC]->(t:Topic) "
            "WITH p, authors, t ORDER BY t.name "
            "RETURN p.id AS pid, p.title AS title, authors, collect({id:t.id, name:t.name})[0..1] AS topics",
            pids=pids, k=AUTHORS_PER_PAPER).data()
        author_ids = sorted({a["id"] for r in rows for a in r["authors"] if a["id"]})
        orgs = session.run(
            "UNWIND $pids AS pid MATCH (a:Author)-[f:AFFILIATED_WITH {paper_id:pid}]->(o:Organization) "
            "WHERE a.id IN $aids RETURN a.id AS aid, pid, o.id AS oid, o.name AS oname ORDER BY oname",
            pids=pids, aids=author_ids).data()
        coauthors = session.run(
            "MATCH (a:Author)-[c:COAUTHOR_WITH]-(b:Author) WHERE a.id IN $aids AND b.id IN $aids AND a.id < b.id "
            "RETURN a.id AS a, b.id AS b, c.weight AS weight, c.paper_ids AS paper_ids",
            aids=author_ids).data()
        cites = session.run(
            "MATCH (p:Paper)-[:CITES]->(q:Paper) WHERE p.id IN $pids AND q.id IN $pids RETURN p.id AS a, q.id AS b",
            pids=pids).data()
    if not rows:
        return None

    graph = EvidenceGraph("Đồ thị suy luận truy vấn từ Neo4j")
    count = len(rows)
    for index, row in enumerate(rows):
        pid = row["pid"]
        source = by_id[pid]
        column = index / (count - 1) if count > 1 else .5
        graph.node(pid, row["title"], "paper", column, 1, focus=index == 0)
        authors = [a for a in row["authors"] if a["id"] and (pid, a["id"]) in corpus.authorship_evidence]
        for offset, author in enumerate(authors):
            shift = (offset - (len(authors) - 1) / 2) * min(.2, .8 / max(count, 1))
            graph.node(author["id"], author["name"], "author", min(1, max(0, column + shift)), 0)
            graph.edge(author["id"], pid, "AUTHORED", source, "Quan hệ AUTHORED đọc từ Neo4j.", step=1,
                       proofs=[authorship_proof(corpus, pid, author["id"])])
        for topic in row["topics"]:
            if topic["id"] and (pid, topic["name"]) in corpus.topic_evidence:
                graph.node(topic["id"], topic["name"], "topic", column, 2)
                graph.edge(pid, topic["id"], "HAS_TOPIC", source, "Quan hệ HAS_TOPIC đọc từ Neo4j.", step=2,
                           proofs=[topic_proof(corpus, pid, topic["name"])])
    seen_orgs = set()
    for row in orgs:
        if row["aid"] in graph.nodes and row["pid"] in by_id and row["aid"] not in seen_orgs \
                and row["aid"] in corpus.affiliations.get((row["pid"], row["oid"]), ()):
            seen_orgs.add(row["aid"])
            graph.node(row["oid"], row["oname"], "org", graph.nodes[row["aid"]]["column"], -.85)
            graph.edge(row["aid"], row["oid"], "AFFILIATED_WITH", by_id[row["pid"]],
                       "Cơ quan ghi cùng tên tác giả trên bài (đọc từ Neo4j).", related=True,
                       proofs=[authorship_proof(corpus, row["pid"], row["aid"], row["oid"])])
    for edge in coauthors:
        shared = next((p for p in edge["paper_ids"] if p in by_id
                       and (p, edge["a"]) in corpus.authorship_evidence and (p, edge["b"]) in corpus.authorship_evidence), None)
        if shared and edge["a"] in graph.nodes and edge["b"] in graph.nodes:
            graph.edge(edge["a"], edge["b"], "COAUTHOR_WITH", by_id[shared],
                       f'Đồng tác giả ({edge["weight"]} bài chung trong tập 3.155 bài), đọc từ Neo4j.',
                       related=True, curve=-24,
                       proofs=[authorship_proof(corpus, shared, a) for a in (edge["a"], edge["b"])])
    for edge in cites:
        source = by_id[edge["a"]]
        event = corpus.citation_events.get((edge["a"], edge["b"]))
        if event:
            from .evidence_graph import citation_proofs
            graph.edge(edge["a"], edge["b"], "CITES_PAPER", source, "Quan hệ CITES đọc từ Neo4j.",
                       related=True, proofs=citation_proofs(event))
    return graph if graph.edges else None
