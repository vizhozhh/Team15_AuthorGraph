"""Year-normalised topic trends within this selected corpus, not the whole research field."""
from __future__ import annotations

from collections import Counter, defaultdict

from .storage import write_csv, write_json

CONCEPT_TYPES = {"Topic", "Method", "Task", "Dataset"}


def concept_papers(graph, focus_only=False, entity_types=None):
    mapping = defaultdict(set)
    for a, b, attrs in graph.edges(data=True):
        if graph.nodes[a]["type"] == "Paper" and graph.nodes[b]["type"] in CONCEPT_TYPES:
            if entity_types and graph.nodes[b]["type"] not in entity_types:
                continue
            if focus_only and attrs["relation"] not in {"ABOUT", "USES_METHOD", "ADDRESSES", "EVALUATED_ON"}:
                continue
            mapping[b].add(a)
    return mapping


def topic_trends(graph, end_year=None, window=2, min_recent=3):
    if window < 1 or min_recent < 1:
        raise ValueError("window và min_recent phải dương")
    papers = {n: d for n, d in graph.nodes(data=True) if d["type"] == "Paper"}
    if not papers:
        return {"topics": [], "years": [], "recent_years": [], "baseline_years": []}
    end_year = end_year if end_year is not None else max(d["year"] for d in papers.values())
    recent_years = list(range(end_year - window + 1, end_year + 1))
    baseline_years = list(range(end_year - 2 * window + 1, end_year - window + 1))
    totals = Counter(d["year"] for d in papers.values())
    recent_total = sum(totals[y] for y in recent_years)
    baseline_total = sum(totals[y] for y in baseline_years)
    mapping, rows, series = concept_papers(graph, focus_only=True, entity_types={"Topic"}), [], []
    for topic, ids in mapping.items():
        by_year = Counter(papers[pid]["year"] for pid in ids)
        recent = sum(by_year[y] for y in recent_years)
        baseline = sum(by_year[y] for y in baseline_years)
        # Aggregate distinct papers per window. Unequal corpus volume is in the denominator.
        rshare = recent / recent_total if recent_total else None
        bshare = baseline / baseline_total if baseline_total else None
        growth = rshare / bshare - 1 if rshare is not None and bshare else None
        delta = rshare - bshare if rshare is not None and bshare is not None else None
        status = "insufficient_data"
        if recent_total and baseline_total and recent >= min_recent:
            status = "emerging" if baseline == 0 else "rising" if delta > 0 else "falling" if delta < 0 else "stable"
        rows.append({"topic_id": topic, "topic": graph.nodes[topic]["name"], "entity_type": graph.nodes[topic]["type"],
                     "recent_papers": recent, "baseline_papers": baseline,
                     "recent_share": rshare, "baseline_share": bshare, "share_change": delta,
                     "relative_growth": growth, "status": status,
                     "paper_ids": sorted(papers[p]["paper_id"] for p in ids if papers[p]["year"] in recent_years)})
        for year in sorted(totals):
            series.append({"topic_id": topic, "topic": graph.nodes[topic]["name"], "year": year,
                           "papers": by_year[year], "corpus_papers": totals[year], "share": by_year[year] / totals[year]})
    rows.sort(key=lambda r: (-(r["share_change"] if r["share_change"] is not None else -1), -r["recent_papers"], r["topic_id"]))
    return {"topics": rows, "series": series, "years": [{"year": y, "papers": c} for y, c in sorted(totals.items())],
            "end_year": end_year, "window": window, "recent_years": recent_years,
            "baseline_years": baseline_years, "min_recent": min_recent,
            "recent_total": recent_total, "baseline_total": baseline_total,
            "scope": "Selected arXiv corpus; title/abstract coverage, selection and extractor bias apply; Topic ABOUT edges only",
            "definition": "Distinct papers with Topic ABOUT, divided by all corpus papers in each year window. MENTIONS and non-Topic nodes excluded.",
            "partial_year_note": "Năm cuối có thể chưa đủ dữ liệu; đây là xu hướng trong mẫu, không dự báo tương lai."}


def research_groups(graph, paper_nodes, limit=10):
    """Rank by evidence volume, then by the PageRank relevant to this scope."""
    metric = "coauthor_pagerank" if graph.graph.get("geographic_scope") else "citation_pagerank"
    groups = defaultdict(lambda: {"papers": set(), "authors": set()})
    for paper in paper_nodes:
        for author, _, attrs in graph.in_edges(paper, data=True):
            if attrs["relation"] != "AUTHORED":
                continue
            cid = graph.nodes[author].get("community_id")
            if cid is not None:
                groups[cid]["papers"].add(paper)
                groups[cid]["authors"].add(author)
    rows = []
    for cid, items in groups.items():
        authors = sorted(items["authors"], key=lambda a: (-graph.nodes[a].get(metric, 0), a))
        rows.append({"community_id": cid, "relevant_papers": len(items["papers"]),
                     "relevant_authors": len(authors),
                     "ranking_metric": metric, f"{metric}_sum": sum(graph.nodes[a].get(metric, 0) for a in authors),
                     "leaders": [{"id": a, "name": graph.nodes[a]["name"],
                                  metric: graph.nodes[a].get(metric, 0)} for a in authors[:5]],
                     "paper_ids": sorted(graph.nodes[p]["paper_id"] for p in items["papers"])})
    return sorted(rows, key=lambda r: (-r["relevant_papers"], -r[f"{metric}_sum"], r["community_id"]))[:limit]


def export_trends(graph, output, **kwargs):
    result = topic_trends(graph, **kwargs)
    write_json(output / "trends.json", result)
    write_csv(output / "topic_trends.csv", [{k: v for k, v in r.items() if k != "paper_ids"} for r in result["topics"]])
    write_csv(output / "topic_years.csv", result.get("series", []))
    export_community_profiles(graph, output)
    return result


def export_community_profiles(graph, output):
    papers = {n: d for n, d in graph.nodes(data=True) if d["type"] == "Paper"}
    focus = concept_papers(graph, focus_only=True, entity_types={"Topic"})
    paper_topics = defaultdict(list)
    for topic, ids in focus.items():
        for pid in ids:
            paper_topics[pid].append(topic)
    groups, counts = defaultdict(set), defaultdict(set)
    for author, paper, edge in graph.edges(data=True):
        if edge["relation"] != "AUTHORED":
            continue
        cid = graph.nodes[author].get("community_id")
        if cid is None:
            continue
        year = papers[paper]["year"]
        groups[(cid, year)].add(paper)
        for topic in paper_topics[paper]:
            counts[(cid, year, topic)].add(paper)
    rows = [{"community_id": cid, "year": year, "topic_id": topic, "topic": graph.nodes[topic]["name"],
             "papers": len(ids), "community_papers": len(groups[(cid, year)]),
             "share": len(ids) / len(groups[(cid, year)])}
            for (cid, year, topic), ids in sorted(counts.items())]
    write_csv(output / "community_topic_years.csv", rows,
              ["community_id", "year", "topic_id", "topic", "papers", "community_papers", "share"])
    write_json(output / "community_profile_scope.json", {"communities": "Fixed whole-period Louvain partition; year rows describe its publication activity, not historical community membership",
               "ranking": "Whole-period PageRank, not as-of-year influence", "topic_definition": "Topic ABOUT only; distinct papers per community/year",
               "counting": "A cross-community paper may count once in each participating community; no additivity across communities",
               "rows": len(rows)})
