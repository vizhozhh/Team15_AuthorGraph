"""Bounded graph views; Graphviz labels are escaped as JSON strings."""
import json
from collections import deque

COLOURS = {"Author": "#60a5fa", "Paper": "#cbd5e1", "Organization": "#fbbf24", "Topic": "#34d399",
           "ArxivCategory": "#38bdf8", "OpenAlexTopic": "#a855f7",
           "Method": "#a78bfa", "Task": "#fb7185", "Dataset": "#22d3ee", "Community": "#f97316"}


def neighborhood(graph, centre, depth=1, max_nodes=70):
    seen, queue = {centre}, deque([(centre, 0)])
    while queue and len(seen) < max_nodes:
        node, level = queue.popleft()
        if level >= depth:
            continue
        neighbors = set(graph.successors(node)) | set(graph.predecessors(node))
        # Show papers and concepts before dense author-author relations.
        for other in sorted(neighbors, key=lambda n: (graph.nodes[n]["type"] == "Author", n)):
            if other not in seen:
                seen.add(other)
                queue.append((other, level + 1))
                if len(seen) >= max_nodes:
                    break
    return seen


def graph_dot(graph, nodes, path_edges=None, max_edges=150):
    nodes = set(nodes)
    lines = ['digraph G {', 'graph [rankdir=LR, bgcolor="transparent", overlap=false];',
             'node [shape=box, style="rounded,filled", fontname="Arial", fontsize=12, color="#64748b"];',
             'edge [fontname="Arial", fontsize=9, color="#64748b", fontcolor="#64748b"];']
    for n in sorted(nodes):
        attrs = graph.nodes[n]
        name = attrs["name"]
        label = name[:65] + ("…" if len(name) > 65 else "") + "\n" + attrs["type"]
        lines.append(f'{json.dumps(n)} [label={json.dumps(label, ensure_ascii=False)}, '
                     f'fillcolor="{COLOURS.get(attrs["type"], "#e2e8f0")}"];')
    edges = path_edges if path_edges is not None else [
        {"source": a, "target": b, **d} for a, b, d in graph.subgraph(nodes).edges(data=True)]
    seen = set()
    for edge in edges:
        a, b, rel = edge["source"], edge["target"], edge["relation"]
        if a not in nodes or b not in nodes or (a, b, rel) in seen:
            continue
        seen.add((a, b, rel))
        lines.append(f'{json.dumps(a)} -> {json.dumps(b)} [label={json.dumps(rel)}, '
                     f'dir={"none" if edge.get("undirected") else "forward"}];')
        if len(seen) >= max_edges:
            break
    lines.append("}")
    return "\n".join(lines)


def topic_map_dot(graph, view):
    """Four fixed columns make each representative paper and authorship easy to follow."""
    from textwrap import fill

    first_node = view["paths"][0]["nodes"][0] if view.get("paths") else ""
    first_type = graph.nodes.get(first_node, {}).get("type")
    first_label = {"ArxivCategory": "Danh mục arXiv", "OpenAlexTopic": "Chủ đề OpenAlex"}.get(first_type, "Chủ đề")
    layers = (first_label, "Bài báo", "Tác giả", "Cộng đồng")
    group_counts = {f"community:{g['community_id']}": g["relevant_papers"] for g in view["groups"]}
    lines = ['digraph G {', 'graph [rankdir=LR, bgcolor="transparent", nodesep=0.32, ranksep=0.70];',
             'node [shape=box, style="rounded,filled", fontname="Arial", fontsize=12, fontcolor="#142333", color="#64748b", margin="0.16,0.10"];',
             'edge [fontname="Arial", fontsize=9, color="#64748b", fontcolor="#64748b", arrowsize=0.58];']
    for i, layer in enumerate(layers):
        lines.append(f'col{i} [label={json.dumps(layer, ensure_ascii=False)}, shape=plaintext, style="", fontname="Arial", fontsize=13, fontcolor="#94a3b8"];')
        if i:
            lines.append(f'col{i-1} -> col{i} [style=invis];')
        members = sorted({path["nodes"][i] for path in view["paths"]})
        lines.append('{rank=same; col' + str(i) + '; ' + '; '.join(json.dumps(n) for n in members) + ';}')
        for n in members:
            attrs = graph.nodes[n]
            name = attrs["name"]
            if attrs["type"] == "Paper":
                name = (name[:78] + "…") if len(name) > 78 else name
                name = fill(name, 29) + f"\n{attrs['year']} · {attrs['paper_id']}"
            elif n in group_counts:
                name += f"\n{group_counts[n]} bài về chủ đề"
            else:
                name = fill(name, 23)
            lines.append(f'{json.dumps(n)} [label={json.dumps(name, ensure_ascii=False)}, fillcolor="{COLOURS[attrs["type"]]}"];')
    drawn = set()
    for path in view["paths"]:
        for a, b, edge in zip(path["nodes"], path["nodes"][1:], path["edges"]):
            if (a, b) in drawn:
                continue
            drawn.add((a, b))
            direction = "forward" if edge["source"] == a else "back"
            label = {
                "ABOUT": "về",
                "PRIMARY_ARXIV_CATEGORY": "chính",
                "CROSSLIST_ARXIV_CATEGORY": "cross-list",
                "HAS_OPENALEX_TOPIC": "chủ đề OpenAlex",
                "AUTHORED": "viết",
                "MEMBER_OF": "thuộc",
            }.get(edge["relation"], edge["relation"])
            lines.append(f'{json.dumps(a)} -> {json.dumps(b)} [dir={direction}, label={json.dumps(label, ensure_ascii=False)}];')
    return "\n".join([*lines, "}"])
