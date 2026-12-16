"""A bounded community diagram backed by papers on each collaboration edge."""
from collections import Counter
from dataclasses import dataclass
import math

import altair as alt
import networkx as nx
import pandas as pd

from .common import vn_number

NODE_LIMITS = (12, 20, 35)
MAX_EDGES = 70
NUCLEUS = "#d97706"
MEMBER = "#0f766e"


@dataclass(frozen=True)
class CommunityMap:
    authors: tuple[str, ...]
    edges: tuple[tuple[str, str], ...]
    cores: dict[str, int]
    core_level: int = 0           # highest k-core inside the drawn component
    component_size: int = 0       # authors in the drawn component
    components: int = 1           # connected components of the scoped collaboration graph
    detached: tuple = ()          # (k, authors, papers) of a stronger core outside the drawn component

    @property
    def max_core(self):
        return self.core_level or max(self.cores.values(), default=0)


def scoped_collaboration(corpus, group, paper_ids):
    graph = nx.Graph()
    for a, b, _ in group.recent_edges:
        matches = paper_ids.intersection(corpus.graph[a][b]["paper_ids"])
        if matches:
            graph.add_edge(a, b, papers=frozenset(matches), weight=len(matches))
    return graph


def community_collaboration(corpus, members, paper_ids, recent_ids):
    """Co-authorship among a community's members over both periods the community was detected on.

    Louvain grouped these people through edges of either period, so drawing only the recent period splits
    a community that is in fact connected. Edges with no recent paper are kept and flagged recent=False.
    """
    graph = nx.Graph()
    for a, b in corpus.graph.subgraph(members).edges():
        matches = paper_ids.intersection(corpus.graph[a][b]["paper_ids"])
        if matches:
            graph.add_edge(a, b, papers=frozenset(matches), weight=len(matches), recent=bool(matches & recent_ids))
    return graph


def representative_map(graph, limit):
    """Draw the largest connected group so every drawn path is a real chain of co-authorships."""
    cores = nx.core_number(graph)
    if not graph:
        return CommunityMap((), (), cores)
    parts = list(nx.connected_components(graph))
    papers = {author: set().union(*(data["papers"] for data in graph[author].values())) for author in graph}
    ranked_all = sorted(graph, key=lambda author: (-len(papers[author]), -cores[author], -graph.degree(author, weight="weight"), author))
    rank_all = {author: index for index, author in enumerate(ranked_all)}
    main = min(parts, key=lambda part: (-len(part), min(rank_all[a] for a in part)))
    ranked = [author for author in ranked_all if author in main]
    rank = {author: index for index, author in enumerate(ranked)}
    level = max(cores[a] for a in main)
    nucleus = next(author for author in ranked if cores[author] == level)
    lead = ranked[0]
    peers = sorted((author for author in graph[nucleus] if cores[author] == level), key=rank.get)[:2]
    # The real chain between the most active author and the core keeps the small views connected.
    chain = nx.shortest_path(graph, lead, nucleus)
    visible = list(dict.fromkeys((lead, min(graph[lead], key=rank.get), *chain, *peers)))[:max(limit, 2)]
    remaining = set(ranked).difference(visible)
    neighbors = set().union(*(graph[author] for author in visible)) & remaining
    while remaining and len(visible) < limit:
        if not neighbors and len(visible) == limit - 1:
            break
        author = min(neighbors or remaining, key=rank.get)
        remaining.remove(author)
        visible.append(author)
        neighbors.discard(author)
        neighbors.update(remaining.intersection(graph[author]))

    induced = graph.subgraph(visible)
    edges = sorted((min(a, b), max(a, b)) for a, b in induced.edges())
    forest = {tuple(sorted((a, b))) for a, b in nx.maximum_spanning_edges(induced, data=False)}
    edges.sort(key=lambda pair: (pair not in forest, -induced.edges[pair]["weight"], pair))
    detached = ()
    top_outside = max((cores[a] for a in graph if a not in main), default=0)
    if top_outside > level:
        block = [a for a in graph if a not in main and cores[a] == top_outside]
        detached = (top_outside, len(block), len(set().union(*(papers[a] for a in block))))
    return CommunityMap(tuple(visible), tuple(edges[:min(2 * len(visible), MAX_EDGES)]), cores,
                        level, len(main), len(parts), detached)


def edge_id(pair):
    return "|".join(pair)


def author_display_labels(corpus, author_ids):
    """Return unique node labels for UI tables/maps when distinct author IDs share a surface name."""
    counts = Counter(corpus.names[a] for a in author_ids)
    labels = {}
    for a in author_ids:
        name = corpus.names[a]
        if counts[name] > 1:
            tag = a.rsplit(":", 1)[-1][-4:]
            labels[a] = f"{name} ({tag})"
        else:
            labels[a] = name
    return labels


def _spread_layout(shown):
    """Spread nodes across a landscape canvas and separate nearby labels deterministically."""
    nodes = list(shown.nodes())
    if not nodes:
        return {}
    if len(nodes) == 1:
        return {nodes[0]: (0.0, 0.0)}
    if nx.is_connected(shown) and 2 <= len(nodes) <= 35:
        raw = nx.kamada_kawai_layout(shown)
    else:
        raw = nx.spring_layout(shown, weight="weight", seed=42, iterations=380, k=2.4 / max(1, len(shown)) ** 0.5)

    xs = [float(raw[n][0]) for n in nodes]
    ys = [float(raw[n][1]) for n in nodes]
    cx, cy = sum(xs) / len(xs), sum(ys) / len(ys)
    rx = max(max(abs(x - cx) for x in xs), 1e-4)
    ry = max(max(abs(y - cy) for y in ys), 1e-4)
    pos = {n: [1.85 * (raw[n][0] - cx) / rx, (raw[n][1] - cy) / ry] for n in nodes}
    anchor = {n: list(pos[n]) for n in nodes}

    min_dx = 0.42 if len(nodes) <= 16 else 0.34
    min_dy = 0.28 if len(nodes) <= 16 else 0.24
    for _ in range(48):
        for i in range(len(nodes)):
            u = nodes[i]
            for j in range(i + 1, len(nodes)):
                v = nodes[j]
                dx = pos[u][0] - pos[v][0]
                dy = pos[u][1] - pos[v][1]
                nx_d, ny_d = dx / min_dx, dy / min_dy
                dist = math.hypot(nx_d, ny_d)
                if dist < 1.0:
                    if dist < 1e-4:
                        ux, uy = math.cos(i + 1.0), math.sin(j + 1.0)
                    else:
                        ux, uy = nx_d / dist, ny_d / dist
                    push = (1.0 - dist) * 0.16
                    pos[u][0] += ux * push * min_dx
                    pos[u][1] += uy * push * min_dy
                    pos[v][0] -= ux * push * min_dx
                    pos[v][1] -= uy * push * min_dy
        for n in nodes:
            pos[n][0] += (anchor[n][0] - pos[n][0]) * 0.04
            pos[n][1] += (anchor[n][1] - pos[n][1]) * 0.04
    return {n: (pos[n][0], pos[n][1]) for n in nodes}


def community_chart(corpus, graph, view, ranks, selected=None):
    """Precomputed landscape-spread layout drawn with Altair so every rerun redraws the current group."""
    shown = nx.Graph()
    shown.add_nodes_from(view.authors)
    shown.add_edges_from((a, b, {"weight": graph[a][b]["weight"]}) for a, b in view.edges)
    pos = _spread_layout(shown)
    labels_map = author_display_labels(corpus, view.authors)
    nucleus = view.max_core >= 2

    max_papers = max((len(set().union(*(d["papers"] for d in graph[a].values()))) for a in view.authors), default=1)
    node_rows = []
    for a in view.authors:
        p_count = len(set().union(*(d["papers"] for d in graph[a].values())))
        is_nuc = nucleus and view.cores[a] == view.max_core
        scaled = 190 + (p_count / max(1, max_papers)) * 610
        node_rows.append({
            "author": labels_map[a], "entity": a, "x": float(pos[a][0]), "y": float(pos[a][1]),
            "papers": p_count, "halo_size": scaled * 1.95, "is_nucleus": is_nuc,
            "core": view.cores[a], "pagerank_fmt": vn_number(ranks.get(a, 0.0), 4),
            "role": f"Hạt nhân (k = {view.max_core})" if is_nuc else "Thành viên",
        })
    nodes = pd.DataFrame(node_rows)

    edges = pd.DataFrame([{
        "edge": edge_id((a, b)), "x": float(pos[a][0]), "y": float(pos[a][1]),
        "x2": float(pos[b][0]), "y2": float(pos[b][1]),
        "mx": 0.5 * (float(pos[a][0]) + float(pos[b][0])),
        "my": 0.5 * (float(pos[a][1]) + float(pos[b][1])),
        "weight": graph[a][b]["weight"], "recent": graph[a][b].get("recent", True),
        "pair": f"{labels_map[a]} — {labels_map[b]}",
        "chosen": edge_id((a, b)) == selected,
    } for a, b in view.edges])

    hidden = alt.Axis(labels=False, ticks=False, domain=False, grid=False, title=None)
    span_x = max(float(nodes.x.max() - nodes.x.min()), 0.5)
    span_y = max(float(nodes.y.max() - nodes.y.min()), 0.5)
    pad_x, pad_y = span_x * 0.16, span_y * 0.18
    x = alt.X("x:Q", axis=hidden, scale=alt.Scale(domain=[float(nodes.x.min()) - pad_x, float(nodes.x.max()) + pad_x], nice=False))
    y = alt.Y("y:Q", axis=hidden, scale=alt.Scale(domain=[float(nodes.y.min()) - pad_y, float(nodes.y.max()) + pad_y], nice=False))

    pick = alt.selection_point(name="edge_pick", fields=["edge"], on="click", clear=False, toggle=False)
    links = alt.Chart(edges).mark_rule(cursor="pointer").encode(
        x=x, y=y, x2="x2:Q", y2="y2:Q",
        strokeWidth=alt.StrokeWidth("weight:Q", scale=alt.Scale(range=[1.6, 5.5]), legend=None),
        color=alt.condition("datum.chosen", alt.value(NUCLEUS), alt.value("#cbd5e1")),
        opacity=alt.condition("datum.chosen", alt.value(1), alt.value(0.84)),
        strokeDash=alt.condition("datum.recent", alt.value([1, 0]), alt.value([6, 4])),
        tooltip=[alt.Tooltip("pair:N", title="Cặp đồng tác giả"), alt.Tooltip("weight:Q", title="Số bài chung"),
                 alt.Tooltip("recent:N", title="Có bài kỳ gần đây")],
    ).add_params(pick)

    roles = [f"Hạt nhân (k = {view.max_core})", "Thành viên"] if nucleus else ["Thành viên"]
    halo = (
        alt.Chart(nodes)
        .transform_filter("datum.is_nucleus")
        .mark_circle(color=NUCLEUS, opacity=0.22, strokeWidth=0)
        .encode(x=x, y=y, size=alt.Size("halo_size:Q", scale=None, legend=None))
    )
    points = alt.Chart(nodes).mark_circle(stroke="white", strokeWidth=1.8, opacity=1).encode(
        x=x, y=y, size=alt.Size("papers:Q", scale=alt.Scale(range=[190, 800]), legend=None),
        color=alt.Color("role:N", title=None, scale=alt.Scale(domain=roles, range=[NUCLEUS, MEMBER][-len(roles):]),
                        legend=alt.Legend(orient="top", direction="horizontal", padding=6)),
        tooltip=[alt.Tooltip("author:N", title="Tác giả"), alt.Tooltip("entity:N", title="Mã thực thể"),
                 alt.Tooltip("papers:Q", title="Bài trong phạm vi"),
                 alt.Tooltip("core:Q", title="k-core"), alt.Tooltip("pagerank_fmt:N", title="PageRank trong cụm")])

    font_size = 11.5 if len(view.authors) <= 16 else 10
    label_halo = alt.Chart(nodes).mark_text(
        dy=-16, fontSize=font_size, fontWeight=600, stroke="white", strokeWidth=3.5, color="white",
    ).encode(x=x, y=y, text="author:N")
    label_text = alt.Chart(nodes).mark_text(
        dy=-16, fontSize=font_size, fontWeight=600, color="#0f172a",
    ).encode(x=x, y=y, text="author:N")

    layers = [links]
    if len(edges) <= 35 and not edges.empty and int(edges["weight"].max()) >= 2:
        edge_weights = (
            alt.Chart(edges)
            .transform_filter("datum.weight >= 2")
            .mark_text(fontSize=9.5, fontWeight=600, color="#475569", stroke="white", strokeWidth=2.5)
            .encode(x=alt.X("mx:Q", axis=hidden), y=alt.Y("my:Q", axis=hidden), text="weight:Q")
        )
        edge_weights_fg = (
            alt.Chart(edges)
            .transform_filter("datum.weight >= 2")
            .mark_text(fontSize=9.5, fontWeight=600, color="#475569")
            .encode(x=alt.X("mx:Q", axis=hidden), y=alt.Y("my:Q", axis=hidden), text="weight:Q")
        )
        layers.extend((edge_weights, edge_weights_fg))
    layers.extend((halo, points, label_halo, label_text))
    height = 440 if len(view.authors) <= 15 else 540
    return alt.layer(*layers).properties(height=height).configure_view(stroke=None)
