"""Load and round-trip all projected evidence, independently of semantic and review labels."""

from collections import Counter
from hashlib import sha256
from itertools import islice
import json

from .neo4j_graph import SCOPE, verify
from .social import ORG_TYPES, TYPES, artifacts, rows

LAYER = "focus-social-v1"


def fingerprint(row):
    return sha256(json.dumps(row, sort_keys=True, separators=(",", ":")).encode()).digest()


def sync_social(driver, database, check_only=False):
    """Load only the social edges the agent uses (ORG_TYPES). data/social keeps all 11 types, hash-locked, but the
    other 9 are not stored in Neo4j."""
    info, extra = artifacts()
    kept = {k: n for k, n in info["edge_counts"].items() if k in ORG_TYPES}
    kept_total = sum(kept.values())
    expected = {}
    counts = Counter()
    with driver.session(database=database, fetch_size=2500) as session:
        if not check_only:
            session.run(
                "UNWIND $rows AS i MERGE (o:Organization {id:i.id,scope:$s}) "
                "SET o.name=i.name,o.country=i.country,o.registry_parent=true",
                rows=extra,
                s=SCOPE,
            ).consume()
        parents = session.run(
            "MATCH (o:Organization {scope:$s,registry_parent:true}) "
            "RETURN o.id AS id,o.name AS name,o.country AS country",
            s=SCOPE,
        ).data()
        if sorted(parents, key=lambda x: x["id"]) != extra:
            raise ValueError("Invalid organization ancestors")
        existing = session.run(
            "MATCH (a {scope:$s})-[r {layer:$l}]->(b {scope:$s}) RETURN count(r)", l=LAYER, s=SCOPE
        ).single()[0]
        if existing > kept_total:
            raise ValueError("Unexpected social layer size: run scripts/trim_neo4j_relations.py")
        if not check_only and existing:
            upgrade_org_weights(session)
        stream = rows()
        while batch := list(islice(stream, 3000)):
            grouped = {}
            for item in batch:
                kind = item["kind"]
                if kind not in TYPES:
                    raise ValueError("Invalid social projection")
                if kind not in ORG_TYPES:
                    continue
                seq = item["props"]["sequence"]
                if seq in expected:
                    raise ValueError("Invalid social projection")
                expected[seq] = fingerprint(item)
                grouped.setdefault(kind, []).append(item)
                counts[kind] += 1
            if not check_only and existing < kept_total:
                for kind, entries in grouped.items():
                    label = "Organization" if kind in ORG_TYPES else "Author"
                    query = (
                        f"UNWIND $rows AS i MATCH (a:{label} {{id:i.a,scope:$s}}),"
                        f"(b:{label} {{id:i.b,scope:$s}}) "
                        f"MERGE (a)-[r:{kind} {{layer:$l,sequence:i.props.sequence}}]->(b) "
                        "SET r += i.props RETURN count(r)"
                    )
                    n = session.run(query, rows=entries, s=SCOPE, l=LAYER).single()[0]
                    if n != len(entries):
                        raise ValueError(f"Missing endpoints for {kind}")
            if expected and len(expected) % 3000 == 0:
                print("Indexed", len(expected), flush=True)
        if dict(counts) != kept or len(expected) != kept_total:
            raise ValueError("Manifest count mismatch")
        stream = session.run(
            "MATCH (a)-[r {layer:$l}]->(b) WHERE a.scope=$s AND b.scope=$s "
            "RETURN type(r),a.id,b.id,properties(r)",
            l=LAYER,
            s=SCOPE,
        )
        for kind, a, b, props in stream:
            del props["layer"]
            key = props["sequence"]
            if expected.pop(key, None) != fingerprint(dict(kind=kind, a=a, b=b, props=props)):
                raise ValueError(f"Evidence mismatch or duplicate at {kind}/{key}")
        if expected:
            raise ValueError(f"Missing {len(expected)} projected edges")
    actual = verify(driver, database, strict=True)
    if any(actual["edges"].get(k) != n for k, n in counts.items()):
        raise ValueError("Unexpected duplicate relation types outside projection")
    return dict(
        verified_social_edges=kept_total,
        registry_parents=len(extra),
        scope=SCOPE,
        total_nodes=sum(actual["nodes"].values()),
        total_edges=sum(actual["edges"].values()),
        **actual,
    )


def sync_html(driver, database, check_only=False):
    """Expose only source links, hashes and author keywords on matching Focus papers."""
    from .common import sha256 as file_sha
    from .social import OUT, VIEW

    index = json.loads((OUT / "html_index.json").read_text(encoding="utf-8"))
    if index["focus_sha256"] != file_sha(VIEW / "manifest.json"):
        raise ValueError("HTML belongs to another snapshot")
    entries = index["entries"]
    expected = {e["paper_id"]: [e["url"], e["html_sha256"], e["keywords"]] for e in entries}
    if len(expected) != index["papers"] or len(expected) != len(entries):
        raise ValueError("Duplicate HTML entries")
    from .verification import documents
    entries = [dict(paper_id=k,url=v["url"],html_sha256=v["sha256"],keywords=v["keywords"])
               for k,v in documents().items() if v["format"]=="html"]
    expected = {e["paper_id"]: [e["url"], e["html_sha256"], e["keywords"]] for e in entries}
    with driver.session(database=database) as session, session.begin_transaction() as tx:
        if not check_only:
            tx.run(
                "UNWIND $entries AS e MATCH (p:Paper {scope:$s,id:e.paper_id}) "
                "SET p.html_url=e.url,p.html_sha256=e.html_sha256,p.author_keywords=e.keywords",
                s=SCOPE,
                entries=entries,
            ).consume()
        actual = {
            pid: [url, h, keys]
            for pid, url, h, keys in tx.run(
                "MATCH (p:Paper {scope:$s}) WHERE p.html_url IS NOT NULL "
                "RETURN p.id,p.html_url,p.html_sha256,p.author_keywords",
                s=SCOPE,
            )
        }
        if actual != expected:
            raise ValueError("Unexpected HTML metadata")
        tx.commit()
    return dict(
        html_papers=len(actual),
        papers_with_keywords=sum(bool(v[2]) for v in actual.values()),
        author_keywords=sum(len(v[2]) for v in actual.values()),
    )


def upgrade_org_weights(session):
    """Migrate only the exact preview edges that counted author events as weight."""
    with session.begin_transaction() as tx:
        old = tx.run(
            "MATCH (a:Organization {scope:$s})-[r:COLLABORATES_WITH {layer:$l}]->"
            "(b:Organization {scope:$s}) WHERE r.author_events IS NULL "
            "RETURN a.id,b.id,properties(r)",
            s=SCOPE,
            l=LAYER,
        ).values()
        if not old:
            return
        expected = {}
        for row in rows():
            if row["kind"] != "COLLABORATES_WITH":
                break
            props = row["props"]
            props["weight"] = props.pop("author_events")
            props["layer"] = LAYER
            expected[props["sequence"]] = [row["a"], row["b"], props]
        for a, b, props in old:
            if expected.pop(props["sequence"], None) != [a, b, props]:
                raise ValueError("Unrecognized collaboration edge, cannot migrate")
        updated = tx.run(
            "MATCH (a:Organization {scope:$s})-[r:COLLABORATES_WITH {layer:$l}]->"
            "(b:Organization {scope:$s}) WHERE r.author_events IS NULL "
            "WITH r,r.weight AS events SET r.author_events=events,r.weight=size(r.paper_ids) "
            "RETURN count(r)",
            s=SCOPE,
            l=LAYER,
        ).single()[0]
        if updated != len(old):
            raise ValueError("Changed collaboration edges during migration")
        tx.commit()
