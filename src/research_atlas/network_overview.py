"""Whole-network SNA summary of the 3,155-paper coauthor graph (small world, Louvain, k-core)."""
import json

import networkx as nx

from .common import ROOT

SMALL_WORLD = ROOT / "reports/focus3155/small_world.json"


def network_summary(corpus, top=12):
    graph = corpus.graph
    sw = json.loads(SMALL_WORLD.read_text(encoding="utf-8"))
    if (sw["nodes"], sw["edges"]) != (len(graph), graph.number_of_edges()):
        raise ValueError("small_world.json không khớp đồ thị đồng tác giả đang nạp")
    communities = sorted(nx.community.louvain_communities(graph, weight="weight", seed=42),
                         key=lambda c: (-len(c), min(c)))
    strength = dict(graph.degree(weight="weight"))
    cores = nx.core_number(graph)
    max_core = max(cores.values())
    members = {a for a, k in cores.items() if k == max_core}
    return {
        "nodes": sw["nodes"], "edges": sw["edges"], "components": sw["components"],
        "lcc_nodes": sw["lcc_nodes"], "lcc_edges": sw["lcc_edges"], "lcc_fraction": sw["lcc_fraction"],
        "aspl": sw["lcc_distances"]["mean"], "clustering": sw["lcc_clustering"],
        "L_random": sw["L_random"], "C_random": sw["C_random"],
        "sigma": sw["sigma_estimate"], "sigma_range": sw["sigma_reference_range"],
        "random_graphs": len(sw["random_baselines"]),
        "baselines": [{"seed": r["seed"], "L": r["path_length"], "C": r["clustering"]} for r in sw["random_baselines"]],
        "communities": len(communities),
        "communities_3plus": sum(len(c) >= 3 for c in communities),
        "modularity": nx.community.modularity(graph, communities, weight="weight"),
        "top_communities": [{"lead": max(c, key=lambda a: (strength[a], a)), "size": len(c),
                             "edges": graph.subgraph(c).number_of_edges()} for c in communities[:top]],
        "max_core": max_core,
        "core_members": sorted(members, key=lambda a: (-strength[a], a)),
        # A large-team paper is a clique, so the top k-core can come from a single byline.
        "core_papers": sorted(p for p, byline in corpus.byline.items() if members <= byline),
    }
