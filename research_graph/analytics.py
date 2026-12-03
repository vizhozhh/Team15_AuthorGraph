"""Reproducible network algorithms on explicit, separate graph projections."""
from __future__ import annotations

import math
import random
from collections import Counter

import networkx as nx
import numpy as np
from scipy.sparse.csgraph import shortest_path

from .storage import csv_rows, fingerprint, write_csv, write_json


def load_projection(root, relation, directed=False):
    graph = nx.DiGraph() if directed else nx.Graph()
    graph.add_nodes_from(r["authorId"] for r in csv_rows(root / "edges/authors.csv"))
    for row in csv_rows(root / "edges" / f"{relation}.csv"):
        a, b = row["source"], row["target"]
        if a not in graph or b not in graph:
            raise ValueError(f"{relation}: endpoint không tồn tại: {a}, {b}")
        if a == b:
            continue
        weight = float(row.get("weight", 1))
        if not math.isfinite(weight) or weight <= 0:
            raise ValueError(f"{relation}: weight phải dương và hữu hạn")
        previous = graph.get_edge_data(a, b, {}).get("weight", 0)
        graph.add_edge(a, b, weight=previous + weight)
    return graph


def mean_distances(graph, sample_sources=None, seed=42):
    """Mean unweighted geodesic over reachable ordered pairs (never treat weight as distance).

    Source sampling is uniform. The ratio of estimated distance total to estimated reachable
    pair total handles disconnected graphs; an exact run visits every source in CSR batches.
    """
    nodes = sorted(graph)
    n = len(nodes)
    if n < 2:
        return {"mean": None, "method": "exact", "sources": n, "source_mean_ci95": None,
                "reachable_pairs": 0, "all_pairs": n * (n - 1)}
    k = min(n, sample_sources or n)
    indices = sorted(random.Random(seed).sample(range(n), k))
    # scipy's sparse csgraph interface expects 32-bit CSR indices on several supported versions.
    matrix = nx.to_scipy_sparse_array(graph, nodelist=nodes, weight=None, format="csr", dtype=float)
    matrix.indices = matrix.indices.astype(np.int32)
    matrix.indptr = matrix.indptr.astype(np.int32)
    distance_sum = reachable = 0
    means = []
    for offset in range(0, k, 64):
        block = shortest_path(matrix, directed=False, unweighted=True, method="D",
                              indices=indices[offset:offset + 64])
        for row in block:
            positive = row[np.isfinite(row) & (row > 0)]
            distance_sum += float(positive.sum())
            reachable += len(positive)
            if len(positive):
                means.append(float(positive.mean()))
    mean = distance_sum / reachable if reachable else None
    ci = None
    if k < n and len(means) > 1 and nx.is_connected(graph):
        margin = 1.96 * float(np.std(means, ddof=1)) / math.sqrt(k) * math.sqrt((n - k) / (n - 1))
        ci = [max(0, mean - margin), mean + margin]
    return {"mean": mean, "method": "exact" if k == n else "uniform_source_sampling",
            "sources": k, "source_mean_ci95": ci,
            "reachable_pairs": round(reachable * n / k), "all_pairs": n * (n - 1)}


def small_world(graph, sample_sources=256, random_graphs=3, seed=42, swaps_per_edge=2, reference_sources=None):
    if graph.is_directed() or nx.number_of_selfloops(graph):
        raise ValueError("Small-world projection phải vô hướng và không self-loop")
    components = sorted(nx.connected_components(graph), key=lambda c: (-len(c), min(c)))
    n = len(graph)
    pairs = sum(len(c) * (len(c) - 1) for c in components)
    # Subgraph views may iterate string sets in hash-dependent order. Canonicalise before
    # rewiring so the same seed also reproduces the random baseline in another process.
    largest = nx.Graph()
    if components:
        largest.add_nodes_from(sorted(components[0]))
        largest.add_edges_from(sorted((min(a, b), max(a, b)) for a, b in graph.subgraph(components[0]).edges()))
    global_paths = mean_distances(graph, sample_sources, seed)
    observed = mean_distances(largest, sample_sources, seed)
    clustering = nx.average_clustering(largest) if largest else 0
    baselines = []
    for i in range(random_graphs):
        if len(largest) < 4 or largest.number_of_edges() < 2:
            break
        reference = largest.copy()
        attempts = swaps_per_edge * reference.number_of_edges()
        # Preserves the degree of each individual node and connectivity. This is a null
        # approximation with finite swaps, not NetworkX's expensive sigma() estimator.
        successful = nx.connected_double_edge_swap(reference, nswap=attempts, seed=seed + i + 1)
        paths = mean_distances(reference, reference_sources if reference_sources is not None else sample_sources, seed + i + 1)
        baselines.append({"seed": seed + i + 1, "swaps_requested": attempts,
                          "swaps_completed": successful, "nodes": len(reference),
                          "edges": reference.number_of_edges(), "clustering": nx.average_clustering(reference),
                          "path_length": paths["mean"], "distance_method": paths["method"],
                          "distance_sources": paths["sources"], "source_mean_ci95": paths["source_mean_ci95"],
                          "degree_preserved": dict(reference.degree()) == dict(largest.degree())})
    cr = float(np.mean([r["clustering"] for r in baselines])) if baselines else None
    lr = float(np.mean([r["path_length"] for r in baselines])) if baselines else None
    c_ratio = clustering / cr if cr else None
    l_ratio = observed["mean"] / lr if lr and observed["mean"] is not None else None
    sigma = c_ratio / l_ratio if c_ratio is not None and l_ratio else None
    supported = bool(sigma and sigma > 1)
    individual = [(clustering / r["clustering"]) / (observed["mean"] / r["path_length"])
                  for r in baselines if r["clustering"] and r["path_length"] and observed["mean"]]
    return {"projection": "Author--COAUTHOR_WITH--Author", "weight_for_distance": None,
            "nodes": n, "edges": graph.number_of_edges(), "components": len(components),
            "component_sizes": [len(c) for c in components],
            "connected": len(components) == 1,
            "whole_graph_aspl": global_paths["mean"] if len(components) == 1 else None,
            "whole_graph_note": "ASPL toàn mạng không hữu hạn khi đồ thị không liên thông.",
            "reachable_pair_fraction": pairs / (n * (n - 1)) if n > 1 else 0,
            "reachable_pair_distances": global_paths,
            "lcc_nodes": len(largest), "lcc_fraction": len(largest) / n if n else 0,
            "lcc_distances": observed, "lcc_clustering": clustering,
            "random_reference": "connected degree-preserving edge swaps; finite mixing approximation",
            "random_baselines": baselines, "C_random": cr, "L_random": lr,
            "clustering_ratio": c_ratio, "path_length_ratio": l_ratio, "sigma_estimate": sigma,
            "interpretation": "evidence_on_lcc" if supported else "inconclusive",
            "decision_rule": "sigma > 1 on LCC; finite-rewiring estimate, not a global connectivity claim or statistical proof",
            "criterion_source": "https://networkx.org/documentation/stable/reference/algorithms/generated/networkx.algorithms.smallworld.sigma.html",
            "criterion_change": "Removed unsupported additional L/L_random <= 1.5 cutoff; all raw ratios retained. Previous criterion preserved in before_improvements/.",
            "sigma_reference_range": [min(individual), max(individual)] if individual else None,
            "swaps_per_edge": swaps_per_edge,
            "baseline_path_uncertainty": "Per-reference source-sampling CI is not a CI for sigma or a mixing convergence guarantee",
            "seed": seed}


def analyse(root, output, sample_sources=256, random_graphs=3, seed=42):
    print("Loading coauthor and directed citation projections...", flush=True)
    co = load_projection(root, "COAUTHOR_WITH")
    cites = load_projection(root, "CITES", directed=True)
    if not co:
        raise ValueError("Không có tác giả để phân tích")
    print("PageRank, Louvain and k-core...", flush=True)
    pr_co = nx.pagerank(co, alpha=0.85, weight="weight", tol=1e-10, max_iter=1000)
    pr_ci = nx.pagerank(cites, alpha=0.85, weight="weight", tol=1e-10, max_iter=1000)
    partition = nx.community.louvain_communities(co, seed=seed, weight="weight") if co.number_of_edges() else [{n} for n in co]
    partition = sorted(partition, key=lambda c: (-len(c), min(c)))
    community_of = {a: i for i, members in enumerate(partition) for a in members}
    cores = nx.core_number(co)
    names = {r["authorId"]: r["name"] for r in csv_rows(root / "edges/authors.csv")}
    summaries, core_members = [], []
    for i, members in enumerate(partition):
        subgraph = co.subgraph(members)
        local_core = nx.core_number(subgraph)
        maximum = max(local_core.values(), default=0)
        candidates = sorted(members, key=lambda a: (-local_core[a], -pr_ci[a], -pr_co[a], a))
        nucleus = [{"author_id": a, "name": names[a], "local_core": local_core[a],
                    "citation_pagerank": pr_ci[a]} for a in candidates if local_core[a] == maximum]
        core_members.extend({"author_id": a, "community_id": i, "local_core": local_core[a], "is_nucleus": local_core[a] == maximum} for a in sorted(members))
        summaries.append({"community_id": i, "size": len(members), "edges": subgraph.number_of_edges(),
                          "density": nx.density(subgraph), "max_core": maximum,
                          "nucleus": nucleus[:5], "nucleus_members": nucleus, "nucleus_size": len(nucleus),
                          "nucleus_definition": "all maximum-core vertices of induced community; may be entire clique/singleton"})
    metrics = [{"author_id": a, "name": names[a], "degree": co.degree(a), "core_number": cores[a],
                "community_id": community_of[a], "coauthor_pagerank": pr_co[a],
                "citation_pagerank": pr_ci[a], "citation_in_degree": cites.in_degree(a)} for a in co]
    metrics.sort(key=lambda r: (-r["citation_pagerank"], r["author_id"]))
    write_csv(output / "author_metrics.csv", metrics)
    write_json(output / "communities.json", summaries)
    write_csv(output / "community_core_members.csv", core_members)
    print("Shortest paths and degree-preserving random references...", flush=True)
    world = small_world(co, sample_sources, random_graphs, seed)
    modularity = nx.community.modularity(co, partition, weight="weight") if co.number_of_edges() else 0
    report = {"small_world": world, "community_algorithm": "weighted Louvain", "resolution": 1,
              "input_sha256": fingerprint([root / "edges" / name for name in ("authors.csv", "COAUTHOR_WITH.csv", "CITES.csv")]),
              "community_count": len(partition), "modularity": modularity,
              "pagerank": {"alpha": 0.85, "weight": "weight", "tolerance": 1e-10,
                           "citation_direction": "citing author -> cited author", "sum_citation": sum(pr_ci.values())},
              "core_definition": "unweighted simple coauthor graph; community nuclei use induced community k-core",
              "versions": {"networkx": nx.__version__}, "seed": seed}
    write_json(output / "network_analysis.json", report)
    return report
