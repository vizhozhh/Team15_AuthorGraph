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

from .aliases import canonical_id, canonical_entities, identity_report, ORG_ALIASES
from .common import ROOT, load_env, read_jsonl
from .evidence_graph import EvidenceGraph, authorship_proof, topic_proof
from .relation_graph import RELATIONS

DATA = ROOT / "data" / "focus3155"
SCOPE = "focus3155"
BATCH = 2000
MAX_PAPERS = 6
AUTHORS_PER_PAPER = 3
# The relation types Neo4j keeps: exactly the ones the agent reasons over (one place decides, relation_graph.RELATIONS).
KEEP_RELATIONS = frozenset(RELATIONS)
# Machine-candidate edges the old loader wrote and the agent never uses; sync_semantic refuses to run while they exist.
DROPPED_SEMANTIC = ("CANDIDATE_USED_FOR", "CANDIDATE_USES_DATASET", "CANDIDATE_MENTION")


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
    from .corpus import load_artifacts
    load_artifacts()
    with driver.session(database=database) as session:
        if session.run("MATCH (n) WHERE (n:Paper OR n:Author OR n:Organization OR n:Topic) "
                       "AND coalesce(n.scope,'') <> $s RETURN 1 LIMIT 1", s=SCOPE).single():
            raise GraphUnavailable("Hãy dùng Neo4j riêng cho Focus3155 để bảo vệ các scope cũ.")
    papers = [{"id": p["paperId"], "title": p["title"], "year": p.get("year"), "venue": p.get("venue")}
              for p in read_jsonl(DATA / "papers.jsonl")]
    people = read_jsonl(DATA / "authors.jsonl")
    ambiguous = {i for r in identity_report(people) for i in r["author_ids"]}
    authors = [{"id": a["id"], "name": a["name"], "aliases": a.get("nameVariants") or [],
                "review": bool(a.get("identity_flags") or a["id"] in ambiguous),
                "orcids": a.get("orcids") or [], "openalex_ids": a.get("openalex_ids") or []} for a in people]
    orgs = [{"id": o["id"], "name": o["name"], "country": o.get("country"), "aliases": list(ORG_ALIASES.get(o["id"],()))}
            for o in read_jsonl(DATA / "organizations.jsonl")]
    authorships = read_jsonl(DATA / "authorships.jsonl")
    topics = read_jsonl(DATA / "paper_topics.jsonl")
    cites = read_jsonl(DATA / "citation_events.jsonl")
    countries = sorted({o["country"] for o in orgs if o["country"]})
    venues = sorted({p["venue"] for p in papers if p["venue"]})
    with (DATA / "coauthor.csv").open(encoding="utf-8-sig", newline="") as stream:
        coauthors = [{"a": r["source"], "b": r["target"], "weight": int(r["weight"]),
                      "paper_ids": json.loads(r["paper_ids"])} for r in csv.DictReader(stream)]

    steps = [
        ("Paper", papers, "UNWIND $rows AS r MERGE (n:Paper {id:r.id}) SET n.title=r.title,n.year=r.year,n.venue=r.venue,n.scope=$scope"),
        ("Author", authors, "UNWIND $rows AS r MERGE (n:Author {id:r.id}) SET n.name=r.name,n.aliases=r.aliases,n.scope=$scope,n.orcids=r.orcids,n.openalex_ids=r.openalex_ids,n.identity_review_required=r.review"),
        ("Organization", orgs, "UNWIND $rows AS r MERGE (n:Organization {id:r.id}) SET n.name=r.name,n.country=r.country,n.aliases=r.aliases,n.scope=$scope"),
        ("Topic", [{"id": t["topic_id"], "name": t["name"]} for t in {t["topic_id"]: t for t in topics}.values()],
         "UNWIND $rows AS r MERGE (n:Topic {id:r.id}) SET n.name=r.name,n.scope=$scope"),
        ("Country", [{"id": f"country:{c}", "name": c} for c in countries],
         "UNWIND $rows AS r MERGE (n:Country {id:r.id}) SET n.name=r.name,n.scope=$scope"),
        ("Venue", [{"id": f"venue:{v}", "name": v} for v in venues],
         "UNWIND $rows AS r MERGE (n:Venue {id:r.id}) SET n.name=r.name,n.scope=$scope"),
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
        ("BASED_IN", [{"o": o["id"], "c": f"country:{o['country']}"} for o in orgs if o["country"]],
         "UNWIND $rows AS r MATCH (o:Organization {id:r.o}),(c:Country {id:r.c}) MERGE (o)-[:BASED_IN]->(c)"),
        ("PUBLISHED_IN", [{"p": p["id"], "v": f"venue:{p['venue']}"} for p in papers if p["venue"]],
         "UNWIND $rows AS r MATCH (p:Paper {id:r.p}),(v:Venue {id:r.v}) MERGE (p)-[:PUBLISHED_IN]->(v)"),
        ("COAUTHOR_WITH", coauthors,
         "UNWIND $rows AS r MATCH (a:Author {id:r.a}),(b:Author {id:r.b}) MERGE (a)-[e:COAUTHOR_WITH]->(b) SET e.weight=r.weight,e.paper_ids=r.paper_ids"),
    ]
    with driver.session(database=database) as session:
        for label in ("Paper", "Author", "Organization", "Topic", "Country", "Venue"):
            session.run(f"CREATE CONSTRAINT {label.lower()}_id IF NOT EXISTS FOR (n:{label}) REQUIRE n.id IS UNIQUE").consume()
        for name, rows, query in steps:
            for chunk in _chunks(rows):
                session.run(query, rows=chunk, scope=SCOPE).consume()
            log(f"{name}: {len(rows)}")
    return verify(driver, database)


def verify(driver, database="neo4j", *, strict=False):
    """Counts per label and relation type. strict=True also demands exactly the KEEP_RELATIONS types."""
    with driver.session(database=database) as session:
        nodes = dict(session.run("MATCH (n) WHERE n.scope=$s RETURN labels(n)[0], count(*)", s=SCOPE).values())
        edges = dict(session.run("MATCH (a)-[r]->(b) WHERE a.scope=$s AND b.scope=$s RETURN type(r), count(*)", s=SCOPE).values())
    if strict and set(edges) != KEEP_RELATIONS:
        raise ValueError(f"Relation types differ from the 12 kept: extra {sorted(set(edges) - KEEP_RELATIONS)}, "
                         f"missing {sorted(KEEP_RELATIONS - set(edges))}")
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


def semantic_edges(rows, legacy, *, original=False):
    """An evidence triple uses a shared paper_id, even when methods recur across papers."""
    edges = []
    entities = {}
    for row in rows:
        m,t = row["spans"]
        pid = row["paper_id"]
        props = {k:v for k,v in row.items() if k!="spans"}
        for prefix, span in zip(("method","target"),(m,t)):
            entities[span["id"]] = dict(id=span["id"],kind=span["kind"],name=span["name"])
            for k in ("start","end","name","confidence"):
                props[f"{prefix}_{k}"] = span[k]
        for a,b,rel in ((pid,m["id"],"MENTIONS_METHOD"), (pid,t["id"],"MENTIONS_"+t["kind"].upper()),
                        (m["id"],t["id"],row["relation"])):
            edges.append(dict(source=a,target=b,kind=rel,props=props))
    for item in legacy:
        entities[item["id"]] = {k:item[k] for k in ("id","kind","name")}
        edges.append(dict(source=item["paper_id"],target=item["id"],kind="CANDIDATE_MENTION",props=item))
    if original:
        return list(entities.values()), edges
    from .reviewed import evidence_index
    index = evidence_index(rows)
    for edge in edges:
        if edge["kind"] in ("CANDIDATE_USED_FOR","CANDIDATE_USES_DATASET"):
            edge["props"] = {**edge["props"],**index[edge["props"]["paper_id"]]}
    id_map = {s["id"]:canonical_id(s) for s in entities.values()}
    for e in edges:
        for key in ("source","target"):
            e[key] = id_map.get(e[key],e[key])
    return canonical_entities(rows,legacy), edges


def sync_semantic(driver, database, *, check_only=False):
    """One transaction for the candidate layer. Verify every stored node, edge and quote."""
    from .semantic import load_relations, load_mentions
    from .corpus import load_artifacts
    load_artifacts()
    papers = {p["paperId"]:p for p in read_jsonl(DATA/"papers.jsonl")}
    rows = load_relations(papers)
    mentions = load_mentions(papers)
    entities, edges = semantic_edges(rows, mentions)
    types = {"MENTIONS_METHOD": ("Paper","Method"), "MENTIONS_TASK": ("Paper","Task"),
             "MENTIONS_DATASET": ("Paper","Dataset")}
    edges = [e for e in edges if e["kind"] in types]   # the CANDIDATE_* edges are not stored any more
    layer = "scier-qwen-v2"
    with driver.session(database=database) as session:
        with session.begin_transaction() as tx:
            actual = dict(tx.run("MATCH (p:Paper {scope:$s}) RETURN p.id,p.title",s=SCOPE).values())
            if actual != {p:r["title"] for p,r in papers.items()}:
                raise ValueError("Load exact Focus3155 paper set first")
            left = tx.run("MATCH ({scope:$s})-[r]->() WHERE type(r) IN $dropped RETURN type(r) AS kind, count(*) AS n",
                          s=SCOPE,dropped=list(DROPPED_SEMANTIC)).data()
            if left:
                raise ValueError(f"Dropped candidate edges still in Neo4j {left}: run scripts/trim_neo4j_relations.py")
            # Migrate only an exact, reproducible machine snapshot. Never detach unrelated edges.
            old = "scier-qwen-v1"
            previous = tx.run("MATCH (n {scope:$s,layer:$layer}) RETURN n.id AS id, n.name AS name, "
                              "labels(n)[0] AS kind",s=SCOPE,layer=old).data()
            if previous:
                if tx.run("MATCH (n {scope:$s,layer:$layer}) WHERE size(keys(n))<>5 OR "
                          "size(labels(n))<>1 OR coalesce(n.status,'')<>'machine_candidate' RETURN n.id LIMIT 1",
                          s=SCOPE,layer=old).single():
                    raise ValueError("Unrecognized changes to original nodes")
                old_nodes,old_edges = semantic_edges(rows,mentions,original=True)
                links = tx.run("MATCH (a {scope:$s})-[r {layer:$layer}]->(b {scope:$s}) RETURN a.id AS source,"
                               "b.id AS target,type(r) AS kind,properties(r) AS props",s=SCOPE,layer=old).data()
                for e in links:
                    del e["props"]["layer"]
                def signature(items):
                    return sorted(json.dumps(r,sort_keys=True) for r in items)
                if check_only or signature(previous)!=signature(old_nodes) or signature(links)!=signature(old_edges):
                    raise ValueError("Previous machine layer is stale or modified")
                tx.run("MATCH (a {scope:$s})-[r {layer:$layer}]->(b {scope:$s}) DELETE r",s=SCOPE,layer=old).consume()
                tx.run("MATCH (n {scope:$s,layer:$layer,status:'machine_candidate'}) DELETE n",s=SCOPE,layer=old).consume()
            if not check_only:
                for label in ("Method","Dataset","Task"):
                    tx.run(f"UNWIND $items AS i MERGE (n:{label} {{id:i.id,scope:$s,layer:$layer}}) "
                           "SET n.name=i.name, n.status='machine_candidate', n.aliases=i.aliases, n.observed=i.observed, n.source_ids=i.source_ids",
                           items=[n for n in entities if n["kind"]==label],s=SCOPE,layer=layer).consume()
                for rel,(left,right) in types.items():
                    tx.run(f"UNWIND $items AS i MATCH (a:{left} {{id:i.source,scope:$s}}),"
                           f"(b:{right} {{id:i.target,scope:$s,layer:$layer}}) "
                           "WHERE a:Paper OR a.layer=$layer "
                           f"MERGE (a)-[r:{rel} {{paper_id:i.props.paper_id,layer:$layer}}]->(b) "
                           "SET r += i.props",items=[e for e in edges if e["kind"]==rel],s=SCOPE,layer=layer).consume()
            stored = tx.run("MATCH (a {scope:$s})-[r {layer:$layer}]->(b {scope:$s}) "
                            "RETURN a.id AS source,b.id AS target,type(r) AS kind,properties(r) AS props",
                            s=SCOPE,layer=layer).data()
            for e in stored:
                del e["props"]["layer"]
            key = lambda e: (e["props"]["paper_id"],e["kind"],e["target"],e["props"].get("match_start",0))
            nodes = tx.run("MATCH (n {scope:$s,layer:$layer,status:'machine_candidate'}) "
                           "RETURN n.id AS id,n.name AS name,labels(n)[0] AS kind,n.aliases AS aliases, "
                           "n.observed AS observed,n.source_ids AS source_ids",s=SCOPE,layer=layer).data()
            if (sorted(stored,key=key)!=sorted(edges,key=key) or
                    sorted(nodes,key=lambda n:n["id"])!=sorted(entities,key=lambda n:n["id"])):
                raise ValueError("Semantic layer differs from release. Use a clean Focus3155 database.")
            tx.commit()
    return {"verified_candidate_nodes":len(nodes), "verified_candidate_edges":len(stored),
            "paper_scoped_paths":len(rows), **verify(driver,database)}
