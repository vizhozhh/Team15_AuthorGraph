"""Idempotent, reversible sync: retain history and mark obsolete derivations inactive."""
from __future__ import annotations

import hashlib
import json
import os
import re
from collections import Counter, defaultdict

from neo4j import GraphDatabase

from .knowledge import graph_fingerprint
from .storage import load_env

LABELS = {"Author": "authorId", "Organization": "rorId", "Paper": "paperId", "Topic": "conceptId",
          "Method": "conceptId", "Task": "conceptId", "Dataset": "conceptId", "Community": "communityId",
          "ArxivCategory": "categoryId", "OpenAlexTopic": "topicId"}
RELATIONS = {"AUTHORED", "AFFILIATED_WITH", "HAS_AFFILIATION", "COAUTHOR_WITH", "RESEARCHES",
             "MEMBER_OF", "CITES_PAPER", "ABOUT", "MENTIONS", "USES_METHOD", "ADDRESSES", "EVALUATED_ON",
             "PRIMARY_ARXIV_CATEGORY", "CROSSLIST_ARXIV_CATEGORY", "HAS_OPENALEX_TOPIC"}


def properties(attrs):
    result = {}
    for key, value in attrs.items():
        if value is None:
            continue
        if isinstance(value, dict) or (isinstance(value, list) and any(isinstance(v, (dict, list)) for v in value)):
            result[key + "Json"] = json.dumps(value, ensure_ascii=False)
        else:
            result[key] = value
    return result


def _validate_graph(graph, batch_size):
    if not 1 <= batch_size <= 10000:
        raise ValueError("batch_size phải nằm trong 1..10000")
    if any(d.get("type") not in LABELS for _, d in graph.nodes(data=True)):
        raise ValueError("KG chứa loại node ngoài schema")
    if any(d.get("relation") not in RELATIONS for *_, d in graph.edges(data=True)):
        raise ValueError("KG chứa quan hệ ngoài schema")


def _configured_driver():
    load_env()
    if not os.getenv("NEO4J_PASSWORD"):
        raise ValueError("Thiếu NEO4J_PASSWORD")
    return GraphDatabase.driver(os.getenv("NEO4J_URI", "bolt://localhost:7687"),
                               auth=(os.getenv("NEO4J_USER", "neo4j"), os.environ["NEO4J_PASSWORD"]))


def sync_graph(graph, batch_size=1000, driver=None):
    _validate_graph(graph, batch_size)
    if graph.graph.get("geographic_scope"):
        raise ValueError("Đồ thị theo vùng cần sync-neo4j --scope để giữ riêng với mạng tổng thể")
    own_driver = driver is None
    driver = _configured_driver() if own_driver else driver
    snapshot_hash = hashlib.sha256()
    for a, b, k, edge in graph.edges(keys=True, data=True):
        snapshot_hash.update(json.dumps([a, b, k, edge], sort_keys=True).encode())
    snapshot = snapshot_hash.hexdigest()
    retired = 0
    try:
        with driver.session() as session:
            session.run("CREATE CONSTRAINT research_kg_id IF NOT EXISTS FOR (n:ResearchEntity) REQUIRE n.kgId IS UNIQUE").consume()
            for label, pk in LABELS.items():
                # Identifiers on Author/Organization match scripts/12_load_neo4j.py.
                rows = []
                for identity, attrs in graph.nodes(data=True):
                    if attrs["type"] != label:
                        continue
                    value = identity.split(":", 1)[1]
                    rows.append({"id": identity, "pk": value, "props": properties(attrs)})
                for i in range(0, len(rows), batch_size):
                    session.run(f"UNWIND $rows AS row MERGE (n:{label} {{{pk}: row.pk}}) "
                                "SET n:ResearchEntity, n.kgId = row.id, n += row.props, n.kgActive = true", rows=rows[i:i + batch_size]).consume()
            for relation in sorted(RELATIONS):
                rows = [{"source": a, "target": b, "props": properties(d)}
                        for a, b, d in graph.edges(data=True) if d["relation"] == relation]
                for i in range(0, len(rows), batch_size):
                    session.run(f"UNWIND $rows AS row MATCH (a:ResearchEntity {{kgId:row.source}}), "
                                f"(b:ResearchEntity {{kgId:row.target}}) MERGE (a)-[r:{relation}]->(b) "
                                "ON CREATE SET r.kgManaged = true, r.kgPipeline = 'academic-research-v1' "
                                "SET r += row.props, r.kgSnapshot = $snapshot, r.kgActive = true",
                                rows=rows[i:i + batch_size], snapshot=snapshot).consume()
            # Soft retirement is reversible. Original social relationships do not
            # carry this pipeline's ownership tag and are never retired here.
            session.run("MATCH ()-[r]->() WHERE r.kgPipeline = 'academic-research-v1' AND r.kgSnapshot <> $snapshot "
                        "SET r.kgActive = false, r.kgRetiredAtSnapshot = $snapshot",
                        snapshot=snapshot).consume()
            # Retain old concept nodes too; an active KG view filters kgActive=false.
            active = [n for n, d in graph.nodes(data=True) if d["type"] in {"Topic", "Method", "Task", "Dataset"}]
            row = session.run("MATCH (n:ResearchEntity) WHERE n.kgId =~ $pattern AND NOT n.kgId IN $active "
                              "SET n.kgActive = false, n.kgRetiredAtSnapshot = $snapshot RETURN count(*) AS retired",
                              pattern="(topic|method|task|dataset):[0-9a-f]{16}", active=active, snapshot=snapshot).single()
            retired = row["retired"] if row else 0
    finally:
        if own_driver:
            driver.close()
    return {"nodes": len(graph), "edges": graph.number_of_edges(), "snapshot": snapshot,
            "inactive_previous_concepts": retired, "mode": "reversible_merge_and_soft_retirement", "deleted_nodes_or_edges": 0}


def sync_scoped_graph(graph, scope, batch_size=1000, driver=None):
    """Publish one immutable graph in its own namespace, atomically and without duplicates."""
    _validate_graph(graph, batch_size)
    if not re.fullmatch(r"[a-z0-9][a-z0-9-]{0,62}", scope):
        raise ValueError("--scope cần 1..63 ký tự chữ thường, chữ số hoặc dấu gạch nối")
    snapshot = graph_fingerprint(graph)
    if graph.graph.get("snapshot_sha256", snapshot) != snapshot:
        raise ValueError("Hash hiện tại của KG không khớp snapshot đã lưu")

    nodes, edges = defaultdict(list), defaultdict(list)
    for identity, attrs in graph.nodes(data=True):
        nodes[attrs["type"]].append({"id": identity, "props": properties(attrs)})
    for a, b, key, attrs in graph.edges(keys=True, data=True):
        edges[attrs["relation"]].append({"source": a, "target": b, "id": key, "props": properties(attrs)})
    expected_nodes = Counter({label: len(rows) for label, rows in nodes.items()})
    expected_edges = Counter({kind: len(rows) for kind, rows in edges.items()})

    def publish(tx):
        version = tx.run("MERGE (s:ResearchGraphSnapshot {kgScope: $scope}) "
                         "ON CREATE SET s.snapshotSha256 = $snapshot, s.createdAt = datetime() "
                         "SET s.snapshotSha256 = s.snapshotSha256 RETURN s.snapshotSha256 AS hash",
                         scope=scope, snapshot=snapshot).single(strict=True)
        if version["hash"] != snapshot:
            raise ValueError(f"Phạm vi {scope} đã chứa snapshot khác. Dùng tên phạm vi mới.")

        for label, rows in nodes.items():
            for i in range(0, len(rows), batch_size):
                tx.run("UNWIND $rows AS row MERGE (n:ScopedResearchEntity {kgScope:$scope, kgId:row.id}) "
                       f"SET n:Scoped{label}, n += row.props",
                       rows=rows[i:i + batch_size], scope=scope).consume()
        for kind, rows in edges.items():
            for i in range(0, len(rows), batch_size):
                tx.run("UNWIND $rows AS row "
                       "MATCH (a:ScopedResearchEntity {kgScope:$scope, kgId:row.source}), "
                       "(b:ScopedResearchEntity {kgScope:$scope, kgId:row.target}) "
                       f"MERGE (a)-[r:SCOPED_{kind} {{kgEdgeId:row.id}}]->(b) "
                       "SET r += row.props, r.kgScope = $scope",
                       rows=rows[i:i + batch_size], scope=scope).consume()

        actual_nodes = dict(tx.run("MATCH (n:ScopedResearchEntity {kgScope:$scope}) "
                                   "RETURN n.type AS kind, count(*) AS number", scope=scope).values())
        actual_edges = dict(tx.run("MATCH (a:ScopedResearchEntity {kgScope:$scope})-[r]->"
                                   "(b:ScopedResearchEntity {kgScope:$scope}) WHERE r.kgScope=$scope "
                                   "RETURN type(r) AS kind, count(*) AS number", scope=scope).values())
        if actual_nodes != expected_nodes or actual_edges != {f"SCOPED_{k}": v for k, v in expected_edges.items()}:
            raise ValueError("Số nút hoặc cạnh theo loại khác snapshot cục bộ. Neo4j sẽ hủy giao dịch.")
        tx.run("MATCH (s:ResearchGraphSnapshot {kgScope:$scope}) "
               "SET s.nodes = $nodes, s.edges = $edges", scope=scope, nodes=len(graph),
               edges=graph.number_of_edges()).consume()

    own_driver = driver is None
    driver = _configured_driver() if own_driver else driver
    try:
        with driver.session(database=os.getenv("NEO4J_DATABASE") or None) as session:
            session.run("CREATE CONSTRAINT scoped_research_id IF NOT EXISTS FOR (n:ScopedResearchEntity) "
                        "REQUIRE (n.kgScope, n.kgId) IS UNIQUE").consume()
            session.run("CREATE CONSTRAINT research_snapshot_scope IF NOT EXISTS FOR (s:ResearchGraphSnapshot) "
                        "REQUIRE s.kgScope IS UNIQUE").consume()
            session.execute_write(publish)
    finally:
        if own_driver:
            driver.close()
    return {"scope": scope, "snapshot": snapshot, "nodes": len(graph), "edges": graph.number_of_edges(),
            "node_counts": dict(expected_nodes), "relation_counts": dict(expected_edges),
            "mode": "scoped_atomic_merge", "deleted_nodes_or_edges": 0}
