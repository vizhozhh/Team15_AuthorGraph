"""Reproducible Small-World & mean geodesic distance utilities for Research Atlas."""
from __future__ import annotations

import math
import random

import networkx as nx
import numpy as np
from scipy.sparse.csgraph import shortest_path


def mean_distances(graph, sample_sources=None, seed=42):
    """Mean unweighted geodesic over reachable ordered pairs (never treat weight as distance)."""
    nodes = sorted(graph)
    n = len(nodes)
    if n < 2:
        return {
            "mean": None, "method": "exact", "sources": n, "source_mean_ci95": None,
            "reachable_pairs": 0, "all_pairs": n * (n - 1),
        }
    k = min(n, sample_sources or n)
    indices = sorted(random.Random(seed).sample(range(n), k))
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
    mean_val = distance_sum / reachable if reachable else None
    ci = None
    if k < n and len(means) > 1 and nx.is_connected(graph):
        margin = 1.96 * float(np.std(means, ddof=1)) / math.sqrt(k) * math.sqrt((n - k) / (n - 1))
        ci = [max(0, mean_val - margin), mean_val + margin]
    return {
        "mean": mean_val, "method": "exact" if k == n else "uniform_source_sampling",
        "sources": k, "source_mean_ci95": ci,
        "reachable_pairs": round(reachable * n / k), "all_pairs": n * (n - 1),
    }


def small_world(graph, sample_sources=256, random_graphs=3, seed=42, swaps_per_edge=2, reference_sources=None):
    if graph.is_directed() or nx.number_of_selfloops(graph):
        raise ValueError("Small-world projection phải vô hướng và không self-loop")
    components = sorted(nx.connected_components(graph), key=lambda c: (-len(c), min(c)))
    n = len(graph)
    pairs = sum(len(c) * (len(c) - 1) for c in components)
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
        successful = nx.connected_double_edge_swap(reference, nswap=attempts, seed=seed + i + 1)
        paths = mean_distances(reference, reference_sources if reference_sources is not None else sample_sources, seed + i + 1)
        baselines.append({
            "seed": seed + i + 1, "swaps_requested": attempts,
            "swaps_completed": successful, "nodes": len(reference),
            "edges": reference.number_of_edges(), "clustering": nx.average_clustering(reference),
            "path_length": paths["mean"], "distance_method": paths["method"],
            "distance_sources": paths["sources"], "source_mean_ci95": paths["source_mean_ci95"],
            "degree_preserved": dict(reference.degree()) == dict(largest.degree()),
        })
    cr = float(np.mean([r["clustering"] for r in baselines])) if baselines else None
    lr = float(np.mean([r["path_length"] for r in baselines])) if baselines else None
    c_ratio = clustering / cr if cr else None
    l_ratio = observed["mean"] / lr if lr and observed["mean"] is not None else None
    sigma = c_ratio / l_ratio if c_ratio is not None and l_ratio else None
    supported = bool(sigma and sigma > 1)
    individual = [
        (clustering / r["clustering"]) / (observed["mean"] / r["path_length"])
        for r in baselines if r["clustering"] and r["path_length"] and observed["mean"]
    ]
    return {
        "projection": "Author--COAUTHOR_WITH--Author", "weight_for_distance": None,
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
        "sigma_reference_range": [min(individual), max(individual)] if individual else None,
        "swaps_per_edge": swaps_per_edge,
        "seed": seed,
    }
