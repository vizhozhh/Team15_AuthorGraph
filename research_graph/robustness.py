"""Sensitivity experiments and reviewable community/identity diagnostics."""
from __future__ import annotations

from collections import Counter, defaultdict
from itertools import combinations

import networkx as nx

from .analytics import load_projection, small_world
from .storage import csv_rows, normalise, read_json, write_csv, write_json


def adjusted_rand(first, second):
    if set(first) != set(second):
        raise ValueError("ARI cần cùng tập node")
    choose2 = lambda n: n * (n - 1) / 2
    n = len(first)
    if n < 2:
        return 1.0
    pairs = Counter((first[x], second[x]) for x in first)
    a, b = Counter(first.values()), Counter(second.values())
    cross = sum(choose2(v) for v in pairs.values())
    a2, b2 = sum(map(choose2, a.values())), sum(map(choose2, b.values()))
    expected = a2 * b2 / choose2(n)
    denominator = (a2 + b2) / 2 - expected
    return (cross - expected) / denominator if denominator else 1.0


def run_robustness(root, output, sources=512, random_graphs=5, swaps=(2, 10, 30), seeds=(42, 43, 44), resolutions=(.75, 1., 1.25)):
    graph = load_projection(root, "COAUTHOR_WITH")
    names = {r["authorId"]: r["name"] for r in csv_rows(root / "edges/authors.csv")}
    lcc_nodes = max(nx.connected_components(graph), key=len)
    baseline_metrics = {r["author_id"]: r for r in csv_rows(output / "author_metrics.csv")}
    baseline = {a: int(r["community_id"]) for a, r in baseline_metrics.items()}
    lcc = graph.subgraph(lcc_nodes)
    runs = []
    # Whole-graph ARI can be dominated by unchanged small disconnected components.
    # Also report ARI on LCC, where the substantive partition ambiguity lies.
    for resolution in resolutions:
        for seed in seeds:
            print(f"Louvain sensitivity resolution={resolution}, seed={seed}", flush=True)
            partition = nx.community.louvain_communities(graph, weight="weight", seed=seed, resolution=resolution)
            labels = {node: i for i, members in enumerate(partition) for node in members}
            restricted = [members & lcc_nodes for members in partition if members & lcc_nodes]
            runs.append({"seed": seed, "resolution": resolution, "community_count": len(partition),
                         "modularity_at_resolution": nx.community.modularity(graph, partition, weight="weight", resolution=resolution),
                         "standard_modularity": nx.community.modularity(graph, partition, weight="weight", resolution=1),
                         "lcc_modularity": nx.community.modularity(lcc, restricted, weight="weight", resolution=1),
                         "ari_full_vs_primary": adjusted_rand(baseline, labels),
                         "ari_lcc_vs_primary": adjusted_rand({a: baseline[a] for a in lcc_nodes}, {a: labels[a] for a in lcc_nodes})})
    write_json(output / "community_stability.json", {"primary": {"seed": 42, "resolution": 1}, "runs": runs,
               "scope": "structural stability, not semantic community accuracy; whole-graph modularity affected by disconnected components",
               "lcc_nodes": len(lcc), "criterion_source": "https://networkx.org/documentation/stable/reference/algorithms/generated/networkx.algorithms.community.louvain.louvain_communities.html"})
    # Export all local core numbers and all nucleus members, retaining five convenient representatives.
    communities = read_json(output / "communities.json", [])
    local_rows = []
    for row in communities:
        members = sorted(a for a in baseline if baseline[a] == row["community_id"])
        cores = nx.core_number(graph.subgraph(members))
        maximum = max(cores.values(), default=0)
        nucleus = sorted((a for a in members if cores[a] == maximum),
                         key=lambda a: (-float(baseline_metrics[a]["citation_pagerank"]), a))
        row["nucleus_members"] = [{"author_id": a, "name": names[a], "local_core": cores[a],
                                    "citation_pagerank": float(baseline_metrics[a]["citation_pagerank"])} for a in nucleus]
        row["nucleus_size"] = len(nucleus)
        row["nucleus"] = row["nucleus_members"][:5]
        row["nucleus_definition"] = "all vertices with maximum k-core number in induced community; may be entire clique/singleton"
        for a in members:
            local_rows.append({"author_id": a, "community_id": row["community_id"], "local_core": cores[a], "is_nucleus": cores[a] == maximum})
    write_json(output / "communities.json", communities)
    write_csv(output / "community_core_members.csv", local_rows)
    identity_diagnostics(root, output, graph, names)
    worlds = []
    for count in swaps:
        print(f"Small-world sensitivity: {random_graphs} references, swaps/edge={count}", flush=True)
        worlds.append(small_world(graph, sample_sources=sources, random_graphs=random_graphs, swaps_per_edge=count))
        write_json(output / "small_world_sensitivity.json", {"runs": worlds, "distance_sources": sources,
                   "note": "Source-sampled distances; sensitivity across finite rewiring settings, not a proof of null-model mixing.",
                   "all_settings_sigma_gt_one": all(r["sigma_estimate"] is not None and r["sigma_estimate"] > 1 for r in worlds)})
    # Preserve the original exact observed distances. References are explicitly sampled.
    analysis = read_json(output / "network_analysis.json", {})
    old = analysis.get("small_world", {})
    chosen = next((r for r in worlds if r["swaps_per_edge"] == 10), worlds[-1])
    for key in ("reachable_pair_distances", "lcc_distances", "whole_graph_aspl"):
        if key in old:
            chosen[key] = old[key]
    if chosen.get("L_random") and chosen["lcc_distances"]["mean"] is not None:
        chosen["path_length_ratio"] = chosen["lcc_distances"]["mean"] / chosen["L_random"]
        chosen["sigma_estimate"] = chosen["clustering_ratio"] / chosen["path_length_ratio"]
        chosen["interpretation"] = "evidence_on_lcc" if chosen["sigma_estimate"] > 1 else "inconclusive"
        sigmas = [(chosen["lcc_clustering"] / r["clustering"]) / (chosen["lcc_distances"]["mean"] / r["path_length"])
                  for r in chosen["random_baselines"] if r["clustering"] and r["path_length"]]
        chosen["sigma_reference_range"] = [min(sigmas), max(sigmas)] if sigmas else None
    chosen["observed_distance_note"] = "Retained prior exact distances; null-reference distances sampled independently"
    analysis["small_world"] = chosen
    write_json(output / "network_analysis.json", analysis)
    return {"community_runs": len(runs), "small_world_settings": len(worlds), "local_core_rows": len(local_rows)}


def identity_diagnostics(root, output, graph, names):
    buckets = defaultdict(list)
    for aid, name in names.items():
        buckets[normalise(name)].append(aid)
    organizations = defaultdict(set)
    for row in csv_rows(root / "edges/AFFILIATED_WITH.csv"):
        organizations[row["source"]].add(row["target"])
    rows = []
    for name, ids in sorted(buckets.items()):
        if len(ids) < 2:
            continue
        for a, b in combinations(sorted(ids), 2):
            common = set(graph[a]) & set(graph[b])
            orgs = organizations[a] & organizations[b]
            rows.append({"normalized_name": name, "author_a": a, "author_b": b,
                         "name_a": names[a], "name_b": names[b], "shared_coauthors": len(common),
                         "shared_organizations": len(orgs), "review_status": "pending_identity_review",
                         "reason": "same normalized name; overlap is a review signal, not proof of same person"})
    rows.sort(key=lambda r: (-r["shared_coauthors"], -r["shared_organizations"], r["normalized_name"]))
    write_csv(output / "identity_review.csv", rows, ["normalized_name", "author_a", "author_b", "name_a", "name_b", "shared_coauthors", "shared_organizations", "review_status", "reason"])
    write_json(output / "identity_audit.json", {"same_name_groups": sum(len(v) > 1 for v in buckets.values()),
               "candidate_pairs": len(rows), "automatic_merges": 0, "note": "Names can be homonyms; original IDs and edges preserved until evidence-based review."})
