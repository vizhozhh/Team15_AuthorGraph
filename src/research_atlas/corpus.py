"""Materialize a versioned paper-grounded view from the immutable SQLite release."""
from collections import Counter, defaultdict
import csv
from itertools import combinations
import json
import random
import sqlite3
from statistics import mean

import networkx as nx

from .common import ROOT, read_jsonl, sha256, write_json, write_jsonl
from .common import write_csv

SOURCE = ROOT / "data/curated/base5000_v1"
PUBLISHED_SCOPE = "btl-v2-base5000-fc7d8c5f8b11"
VIEW = ROOT / "data/focus3155"
REPORTS = ROOT / "reports"
TITLE_TOPICS = {"data-mining", "big-data", "data-science", "knowledge-discovery"}
VENUES = {"KDD", "IEEE BigData"}


def records(db, kind):
    for raw, in db.execute("SELECT props FROM records WHERE kind=? ORDER BY id", (kind,)):
        yield json.loads(raw)


def build():
    manifest_path = SOURCE / "manifest.json"
    upstream = json.loads(manifest_path.read_text(encoding="utf-8"))
    source_id_view = ROOT / "data/exports/base5000_core_source_ids"
    source_ids_manifest = json.loads((source_id_view / "manifest.json").read_text(encoding="utf-8"))
    source_hash = sha256(manifest_path)
    if source_ids_manifest["source_manifest_sha256"] != source_hash:
        raise ValueError("Source-ID projection was built for a different release")
    for row in source_ids_manifest["files"]:
        if sha256(source_id_view / row["path"]) != row["sha256"]:
            raise ValueError(f"Source-ID projection changed: {row['path']}")

    with sqlite3.connect(SOURCE.joinpath("graph.sqlite").as_uri() + "?mode=ro", uri=True) as db:
        fingerprint = db.execute("SELECT value FROM meta WHERE key='snapshot_sha256'").fetchone()[0]
        if fingerprint != upstream["snapshot_sha256"] or not fingerprint.startswith(PUBLISHED_SCOPE.rsplit("-", 1)[-1]):
            raise ValueError("SQLite does not match the published Base5000 snapshot")
        papers = {p["paperId"]: p for p in records(db, "papers")}
        topics = list(records(db, "paper_topics"))
        explicit_title = {
            row["paper_id"] for row in topics
            if row["field"] == "title" and row["topic_id"].split(":")[-1] in TITLE_TOPICS
        }
        selected = {}
        for paper_id, paper in papers.items():
            if paper["topic_status"] != "core":
                continue
            if paper["venue"] in VENUES:
                reason = "venue"
            elif paper_id in explicit_title:
                reason = "domain_keyword_in_title"
            else:
                continue
            selected[paper_id] = {**paper, "selection_reason": reason}
        write_jsonl(VIEW / "papers.jsonl", selected.values())

        authorships = [a for a in records(db, "authorships") if a["paper_id"] in selected]
        author_ids = {a["author_id"] for a in authorships}
        org_ids = {org for a in authorships for org in a["organization_ids"]}
        write_jsonl(VIEW / "authorships.jsonl", authorships)
        for kind, identities, filename in (
            ("Author", author_ids, "authors.jsonl"),
            ("Organization", org_ids, "organizations.jsonl"),
        ):
            write_jsonl(VIEW / filename, (
                {"id": identity, **json.loads(raw)}
                for identity, raw in db.execute("SELECT id,props FROM nodes WHERE kind=? ORDER BY id", (kind,))
                if identity in identities
            ))
        write_jsonl(VIEW / "paper_topics.jsonl", (t for t in topics if t["paper_id"] in selected))
        citation_count = 0

        def internal_citations():
            nonlocal citation_count
            for row in records(db, "citation_events"):
                if row["target_resolved"] and row["citing_paper"] in selected and row["cited_paper"] in selected:
                    citation_count += 1
                    yield row

        write_jsonl(VIEW / "citation_events.jsonl", internal_citations())

    edge_rows = []
    with (source_id_view / "coauthor.csv").open(encoding="utf-8-sig") as stream:
        for row in csv.DictReader(stream):
            evidence = sorted(set(json.loads(row["paper_ids"])) & selected.keys())
            if evidence:
                edge_rows.append({
                    "source": row["source"],
                    "target": row["target"],
                    "weight": len(evidence),
                    "paper_ids": json.dumps(evidence),
                })
    write_csv(VIEW / "coauthor.csv", edge_rows)
    graph = coauthor_graph()
    largest = max(nx.connected_components(graph), key=len)
    counts = Counter(p["selection_reason"] for p in selected.values())
    assert counts == {"venue": 1923, "domain_keyword_in_title": 1232}
    assert len(graph) == 10866 and graph.number_of_edges() == 41630
    assert len(largest) == 4233 and graph.subgraph(largest).number_of_edges() == 20419
    assert all(row["source"] in author_ids and row["target"] in author_ids for row in edge_rows)
    manifest = {
        "paper_count": len(selected),
        "selection_counts": dict(counts),
        "selection": "Core plus KDD/IEEE BigData venue or an explicit controlled domain keyword in the title",
        "topic_gold": "automatic candidate cohort; independent semantic labels pending",
        "source_scope": PUBLISHED_SCOPE,
        "source_snapshot_sha256": fingerprint,
        "source_manifest_sha256": source_hash,
        "coauthor_policy": "Unflagged source-ID authors. Weights and evidence count only selected papers.",
        "authors_with_edges": len(graph),
        "coauthor_edges": graph.number_of_edges(),
        "components_excluding_isolates": nx.number_connected_components(graph),
        "lcc_nodes": len(largest),
        "lcc_edges": graph.subgraph(largest).number_of_edges(),
        "resolved_internal_paper_citations": citation_count,
        "files": [{"path": p.name, "sha256": sha256(p)} for p in sorted(VIEW.iterdir()) if p.is_file() and p.name != "manifest.json"],
    }
    write_json(VIEW / "manifest.json", manifest)
    return manifest


def coauthor_graph():
    graph = nx.Graph()
    with (VIEW / "coauthor.csv").open(encoding="utf-8-sig") as stream:
        for row in csv.DictReader(stream):
            ids = json.loads(row["paper_ids"])
            graph.add_edge(row["source"], row["target"], weight=int(row["weight"]), paper_ids=ids)
    return graph


def load_artifacts():
    manifest = json.loads((VIEW / "manifest.json").read_text(encoding="utf-8"))
    source_manifest = SOURCE / "manifest.json"
    if source_manifest.exists() and sha256(source_manifest) != manifest["source_manifest_sha256"]:
        raise ValueError("The parent snapshot changed")
    for row in manifest["files"]:
        if sha256(VIEW / row["path"]) != row["sha256"]:
            raise ValueError(f"View hash mismatch: {row['path']}")
    return manifest


def small_world():
    from .small_world import small_world as measure

    manifest = load_artifacts()
    graph = coauthor_graph()
    print("Small-world: exact geodesic paths and 12 connected degree-preserving reference graphs", flush=True)
    metrics = measure(graph, sample_sources=None, random_graphs=12, seed=20261210, swaps_per_edge=5, reference_sources=1200)
    assert all(r["degree_preserved"] and r["nodes"] == manifest["lcc_nodes"] and r["edges"] == manifest["lcc_edges"]
               for r in metrics["random_baselines"])
    metrics["view_manifest_sha256"] = sha256(VIEW / "manifest.json")
    metrics["lcc_edges"] = manifest["lcc_edges"]
    metrics["source_role"] = "simple undirected coauthorship projection; finite comparisons on the LCC"
    metrics["reference_limitation"] = "Degree-preserving null does not preserve paper team sizes, so paper cliques can contribute to excess clustering."
    write_json(REPORTS / "small_world.json", metrics)
    return {key: metrics[key] for key in (
        "lcc_nodes", "lcc_edges", "lcc_fraction", "reachable_pair_fraction", "lcc_distances", "lcc_clustering",
        "C_random", "L_random", "clustering_ratio", "path_length_ratio", "sigma_estimate", "sigma_reference_range"
    )}


def team_null():
    """Test how much clustering is expected from author-team projection itself."""
    from .small_world import mean_distances

    load_artifacts()
    observed = coauthor_graph()
    members = max(nx.connected_components(observed), key=len)
    largest = observed.subgraph(members)
    teams = defaultdict(list)
    for row in read_jsonl(VIEW / "authorships.jsonl"):
        teams[row["paper_id"]].append(row["author_id"])
    original = [set(authors) & members for _, authors in sorted(teams.items()) if 2 <= len(authors) <= 50]
    original = [team for team in original if len(team) >= 2]

    def projection(paper_teams):
        graph = nx.Graph()
        graph.add_nodes_from(sorted(members))
        for authors in paper_teams:
            graph.add_edges_from(combinations(sorted(authors), 2))
        return graph

    def participation(paper_teams):
        return Counter(person for team in paper_teams for person in team)

    assert {frozenset(e) for e in projection(original).edges()} == {frozenset(e) for e in largest.edges()}
    by_author = participation(original)
    teams_per_size = Counter(map(len, original))
    slots = [(paper, author) for paper, authors in enumerate(original) for author in sorted(authors)]
    results = []
    for seed in range(20261221, 20261229):
        rng = random.Random(seed)
        papers = [team.copy() for team in original]
        joins = slots.copy()
        swaps = 0
        attempts = 10 * len(joins)
        for _ in range(attempts):
            i, j = rng.randrange(len(joins)), rng.randrange(len(joins))
            a, x = joins[i]
            b, y = joins[j]
            if a == b or x in papers[b] or y in papers[a]:
                continue
            papers[a].remove(x)
            papers[b].remove(y)
            papers[a].add(y)
            papers[b].add(x)
            joins[i], joins[j] = (a, y), (b, x)
            swaps += 1
        assert participation(papers) == by_author and list(map(len, papers)) == list(map(len, original))
        graph = projection(papers)
        random_lcc = graph.subgraph(max(nx.connected_components(graph), key=len))
        results.append({"seed": seed, "swaps": swaps, "attempts": attempts, "lcc_nodes": len(random_lcc),
                        "lcc_edges": random_lcc.number_of_edges(), "clustering": nx.average_clustering(random_lcc),
                        "distance": mean_distances(random_lcc, sample_sources=1200, seed=seed)})
        print(f"Team-size null: {len(results)}/8 references", flush=True)
    report = {"view_sha256": sha256(VIEW / "manifest.json"), "observed_clustering": nx.average_clustering(largest),
              "random_clustering": mean(r["clustering"] for r in results),
              "random_path_length": mean(r["distance"]["mean"] for r in results),
              "paper_team_sizes": dict(teams_per_size), "references": results,
              "policy": "Keep author paper counts and exact sizes of multi-author teams induced on the observed LCC. Random projected LCC sizes and degrees may differ. Treat as sensitivity, not a fixed-degree sigma reference."}
    write_json(REPORTS / "team_null.json", report)
    return {k: v for k, v in report.items() if k != "references"}
