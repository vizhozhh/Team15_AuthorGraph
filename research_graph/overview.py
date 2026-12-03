"""Read-only topic and community projections backed by the final knowledge graph."""

from .trends import concept_papers, research_groups, topic_trends

TOPIC_LIMIT = 8
TOPIC_MIN = 10
GROUP_LIMIT = 5
GROUP_MIN = 3


def topic_overview(graph, end_year=None, window=2, minimum=TOPIC_MIN, limit=TOPIC_LIMIT):
    trends = topic_trends(graph, end_year=end_year, window=window, min_recent=minimum)
    rows = trends["topics"]
    eligible = [r for r in rows if r["recent_papers"] >= minimum and (r["share_change"] or 0) > 0]
    chosen = eligible[:limit]
    all_papers = {pid for r in rows for pid in r["paper_ids"]}
    selected = {pid for r in chosen for pid in r["paper_ids"]}
    return {"trends": trends, "topics": chosen, "eligible_topics": len(eligible),
            "recent_topic_nodes": sum(bool(r["recent_papers"]) for r in rows),
            "recent_labeled_papers": len(all_papers), "visible_distinct_papers": len(selected),
            "paper_coverage": len(selected) / len(all_papers) if all_papers else None,
            "minimum": minimum, "limit": limit}


def topic_community_view(graph, topic, start_year, end_year, minimum=GROUP_MIN, limit=GROUP_LIMIT, mapping=None):
    """Rank all groups by topic papers, then retain one traceable branch per visible group."""
    mapping = mapping if mapping is not None else concept_papers(graph, True, {"Topic"})
    candidates = {p for p in mapping.get(topic, ()) if start_year <= graph.nodes[p]["year"] <= end_year}
    groups = research_groups(graph, candidates, limit=None)
    visible = [group for group in groups if group["relevant_papers"] >= minimum][:limit]
    paths = []
    for group in visible:
        cid = group["community_id"]
        community = f"community:{cid}"
        if community not in graph:
            continue
        options = []
        for pid in group["paper_ids"]:
            paper = "paper:" + pid
            about = next(d for d in graph.get_edge_data(paper, topic).values() if d["relation"] == "ABOUT")
            for author, _, authorship in graph.in_edges(paper, data=True):
                if authorship["relation"] != "AUTHORED":
                    continue
                memberships = [d for d in graph.get_edge_data(author, community, default={}).values()
                               if d["relation"] == "MEMBER_OF"]
                if memberships:
                    priority = (about.get("source_field") != "title",
                                -graph.nodes[author].get(group["ranking_metric"], 0), -graph.nodes[paper]["year"], paper, author)
                    options.append((priority, paper, author, about, authorship, memberships[0]))
        if not options:
            continue
        _, paper, author, about, authorship, membership = min(options, key=lambda option: option[0])
        edges = [{"source": a, "target": b, **d} for a, b, d in
                 ((paper, topic, about), (author, paper, authorship), (author, community, membership))]
        publication = graph.nodes[paper]
        paths.append({"group": cid, "paper_id": publication["paper_id"], "title": publication["title"],
                      "url": publication["url"], "year": publication["year"], "author": graph.nodes[author]["name"],
                      "topic_evidence_field": about.get("source_field"), "nodes": [topic, paper, author, community],
                      "edges": edges})
    represented = {path["group"] for path in paths}
    visible = [group for group in visible if group["community_id"] in represented]
    supported = {pid for group in visible for pid in group["paper_ids"]}
    nodes = list(dict.fromkeys(n for p in paths for n in p["nodes"]))
    edges = list({(e["source"], e["target"], e["relation"]): e for p in paths for e in p["edges"]}.values())
    return {"topic": topic, "topic_name": graph.nodes[topic]["name"], "start_year": start_year, "end_year": end_year,
            "groups": visible, "paths": paths, "nodes": nodes, "edges": edges,
            "available_groups": len(groups), "topic_papers": len(candidates), "covered_distinct_papers": len(supported),
            "paper_coverage": len(supported) / len(candidates) if candidates else None}


def overview_summary(graph):
    overview = topic_overview(graph, end_year=graph.graph.get("geographic_scope", {}).get("complete_through_year"))
    trend = overview.pop("trends")
    recent = trend["recent_years"]
    mapping = concept_papers(graph, True, {"Topic"})
    views = [topic_community_view(graph, r["topic_id"], min(recent), max(recent), mapping=mapping) for r in overview["topics"]]
    focus = next((view for view in views if view["paths"]), views[0] if views else None)
    sensitivity = []
    for minimum in (3, 5, 10, 20):
        variants = topic_overview(graph, trend["end_year"], trend["window"], minimum)
        sensitivity.append({key: variants[key] for key in
                            ("minimum", "eligible_topics", "visible_distinct_papers", "paper_coverage")})
    return {**overview, "graph_snapshot": graph.graph.get("snapshot_sha256"), "recent_years": recent,
            "baseline_years": trend["baseline_years"], "recent_total": trend["recent_total"],
            "baseline_total": trend["baseline_total"], "focus": focus, "views": views,
            "threshold_sensitivity": sensitivity,
            "projection": "Topic ABOUT → Paper ← AUTHORED Author → MEMBER_OF Community, one supported branch per shown group"}
