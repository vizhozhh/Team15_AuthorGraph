"""Restore the published Base5000 graph directly from its verified exchange ZIP."""
import argparse
from collections import defaultdict
import gzip
from itertools import islice
import json
import os
from pathlib import Path
import sys
import zipfile

from neo4j import GraphDatabase
from neo4j.exceptions import Neo4jError, ServiceUnavailable

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from research_atlas.common import load_env, sha256
from research_atlas.corpus import PUBLISHED_SCOPE

ARCHIVE_SHA256 = "f586222f8d8561cadf77a5f81026140f117c91b57a1cdd70dfe7d9b8e24f1c5b"
SNAPSHOT_SHA256 = "fc7d8c5f8b119a789f16771c54677286232b08e280a31196481bd522cff2e1c4"
ZIP_PREFIX = "BTL-V2/data/curated/base5000_v1/"
SCOPE = PUBLISHED_SCOPE
BATCH_SIZE = 3000
MARKER = "MATCH (s:ResearchGraphSnapshot {kgScope:$scope})"


def properties(attrs):
    """Use the original V2 mapping from JSON values to Neo4j properties."""
    props = {}
    for key, value in attrs.items():
        if value is None:
            continue
        if isinstance(value, dict) or (isinstance(value, list) and any(isinstance(v, (dict, list)) for v in value)):
            props[key + "Json"] = json.dumps(value, ensure_ascii=False)
        else:
            props[key] = value
    return props


def verify_database(session, counts):
    nodes = dict(session.run(
        "MATCH (n:ScopedResearchEntity {kgScope:$scope}) "
        "RETURN CASE WHEN size(labels(n))=2 "
        "THEN substring(head([label IN labels(n) WHERE label <> 'ScopedResearchEntity']), 6) "
        "ELSE 'invalid_labels' END, count(*)", scope=SCOPE).values())
    edges = dict(session.run(
        "MATCH (:ScopedResearchEntity {kgScope:$scope})-[r]->(b) WHERE r.kgScope=$scope "
        "RETURN CASE WHEN b:ScopedResearchEntity AND b.kgScope=$scope "
        "THEN substring(type(r), 7) ELSE 'invalid_target' END, count(*)", scope=SCOPE).values())
    if nodes != counts["node_counts"] or edges != counts["edge_counts"]:
        raise ValueError(f"Scope {SCOPE} có số đếm khác manifest. Nút {nodes}. Cạnh {edges}.")
    return {"scope": SCOPE, "snapshot_sha256": SNAPSHOT_SHA256, "nodes": sum(nodes.values()),
            "edges": sum(edges.values()), "node_types": len(nodes), "edge_types": len(edges)}


def write_batch(tx, rows, *, table, loaded, allowed_kinds):
    key = "nodeLoaded" if table == "nodes" else "edgeLoaded"
    current = tx.run(
        MARKER + " SET s.loadLock=coalesce(s.loadLock, 0)+1 RETURN s[$key] AS offset,s.status AS status",
        scope=SCOPE, key=key).single(strict=True)
    if current["offset"] != loaded or current["status"] != "loading":
        raise ValueError("Tiến trình khác đã đổi checkpoint. Chạy lại để tiếp tục.")

    groups = defaultdict(list)
    for row in rows:
        if table == "nodes":
            kind = row["type"]
            item = {"id": row["id"], "props": properties(row["properties"])}
        else:
            kind = row["relation"]
            item = {"id": row["id"], "source": row["source"], "target": row["target"],
                    "props": properties({**row["properties"], "context": row["context"]})}
        if kind not in allowed_kinds:
            raise ValueError(f"Loại {kind} không có trong manifest.")
        groups[kind].append(item)

    for kind, items in groups.items():
        if table == "nodes":
            query = (
                "UNWIND $rows AS row MERGE (n:ScopedResearchEntity {kgScope:$scope,kgId:row.id}) "
                f"SET n:Scoped{kind}, n += row.props RETURN count(*)"
            )
        else:
            query = (
                "UNWIND $rows AS row "
                "MATCH (a:ScopedResearchEntity {kgScope:$scope,kgId:row.source}),"
                "(b:ScopedResearchEntity {kgScope:$scope,kgId:row.target}) "
                f"CREATE (a)-[r:SCOPED_{kind}]->(b) "
                "SET r=row.props, r.kgScope=$scope, r.kgEdgeId=row.id RETURN count(*)"
            )
        matched = tx.run(query, rows=items, scope=SCOPE).single(strict=True)[0]
        if matched != len(items):
            raise ValueError(f"Thiếu đầu mút trong lô {kind} tại vị trí {loaded}.")
    tx.run(MARKER + " SET s[$key]=$offset, s[$cursor]=$last",
           scope=SCOPE, key=key, offset=loaded + len(rows),
           cursor="nodeCursor" if table == "nodes" else "edgeCursor", last=rows[-1]["id"]).consume()


def restore(session, archive, counts, *, verify_only):
    def metadata():
        row = session.run(MARKER + " RETURN properties(s)", scope=SCOPE).single()
        return row[0] if row else {}

    state = metadata()
    if state and state.get("snapshotSha256") != SNAPSHOT_SHA256:
        raise ValueError(f"Scope {SCOPE} đang chứa snapshot khác.")
    if state.get("status") == "published":
        return {**verify_database(session, counts), "already_published": True}
    if verify_only:
        raise ValueError(f"Scope {SCOPE} chưa published.")
    if state and state.get("status") != "loading":
        raise ValueError(f"Không thể tiếp tục scope có trạng thái {state.get('status')}.")

    session.run("CREATE CONSTRAINT scoped_research_id IF NOT EXISTS FOR (n:ScopedResearchEntity) "
                "REQUIRE (n.kgScope,n.kgId) IS UNIQUE").consume()
    session.run("CREATE CONSTRAINT research_snapshot_scope IF NOT EXISTS FOR (s:ResearchGraphSnapshot) "
                "REQUIRE s.kgScope IS UNIQUE").consume()
    state = session.run(
        "MERGE (s:ResearchGraphSnapshot {kgScope:$scope}) "
        "ON CREATE SET s.snapshotSha256=$hash, s.status='loading', s.nodeLoaded=0, s.edgeLoaded=0, "
        "s.nodeCursor='', s.edgeCursor='', s.createdAt=datetime() RETURN properties(s)",
        scope=SCOPE, hash=SNAPSHOT_SHA256).single(strict=True)[0]
    if state.get("snapshotSha256") != SNAPSHOT_SHA256 or state.get("status") != "loading":
        raise ValueError("Scope đã đổi trạng thái. Chạy lại để kiểm tra.")

    for table, count_key, kind_key in (("nodes", "nodeLoaded", "node_counts"), ("edges", "edgeLoaded", "edge_counts")):
        loaded = state[count_key]
        expected = counts[table]
        if not 0 <= loaded <= expected:
            raise ValueError(f"Checkpoint của {table} không hợp lệ.")
        if loaded == expected:
            continue
        with archive.open(ZIP_PREFIX + table + ".jsonl.gz") as member, gzip.GzipFile(fileobj=member) as stream:
            pending = islice(stream, loaded, None)
            while rows := list(map(json.loads, islice(pending, BATCH_SIZE))):
                session.execute_write(write_batch, rows, table=table, loaded=loaded, allowed_kinds=set(counts[kind_key]))
                loaded += len(rows)
                if loaded % (BATCH_SIZE * 10) == 0 or loaded == expected:
                    print(f"{table}: {loaded}/{expected}", flush=True)
        if loaded != expected:
            raise ValueError(f"Số dòng {table} không khớp manifest.")

    report = verify_database(session, counts)
    session.run(
        MARKER + " WHERE s.status='loading' SET s.status='published',s.nodes=$nodes,s.edges=$edges,s.publishedAt=datetime(),"
        "s.schemaVersion='base5000-v1',s.auditStatus='passed' REMOVE s.loadLock",
        scope=SCOPE, nodes=report["nodes"], edges=report["edges"]).consume()
    return {**report, "already_published": False}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check-archive", action="store_true", help="Verify the input ZIP without connecting to Neo4j.")
    mode.add_argument("--verify-only", action="store_true", help="Check the published scope without writing to Neo4j.")
    parser.add_argument("--env-file", type=Path, help="Load connection settings from this file.")
    args = parser.parse_args()
    try:
        if sha256(args.archive) != ARCHIVE_SHA256:
            raise ValueError("SHA256 của ZIP không khớp bản phát hành.")
        with zipfile.ZipFile(args.archive) as archive:
            manifest = json.loads(archive.read(ZIP_PREFIX + "manifest.json"))
            if manifest["snapshot_sha256"] != SNAPSHOT_SHA256:
                raise ValueError("Mã snapshot trong manifest không khớp.")
            counts = manifest["counts"]
            if args.check_archive:
                print(json.dumps({"archive_sha256": ARCHIVE_SHA256, "scope": SCOPE, **counts}, indent=2))
                return
            load_env(args.env_file)
            password = os.environ.get("NEO4J_PASSWORD")
            if not password:
                raise ValueError("Cần cấu hình NEO4J_PASSWORD trong .env hoặc môi trường.")
            uri = os.getenv("NEO4J_URI", "bolt://127.0.0.1:7687")
            with GraphDatabase.driver(uri, auth=(os.getenv("NEO4J_USER", "neo4j"), password)) as driver:
                with driver.session(database=os.getenv("NEO4J_DATABASE") or None) as session:
                    report = restore(session, archive, counts, verify_only=args.verify_only)
            print(json.dumps(report, indent=2))
    except (OSError, ValueError, zipfile.BadZipFile, Neo4jError, ServiceUnavailable) as exc:
        parser.exit(1, f"{exc}\n")


if __name__ == "__main__":
    main()
