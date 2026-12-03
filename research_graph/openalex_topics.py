"""OpenAlex predicted topic enrichment, uncertainty-interval trends, and community queries."""
from __future__ import annotations

import re
from collections import Counter, defaultdict

from .knowledge import add_relation, graph_fingerprint
from .storage import normalise

OPENALEX_REL = "HAS_OPENALEX_TOPIC"
OPENALEX_PREFIX = "openalex-topic:"


def openalex_node_id(topic_id: str) -> str:
    tid = topic_id.split("/")[-1].strip()
    return f"{OPENALEX_PREFIX}{tid}"


def enrich_graph_with_openalex(graph, manifest: dict, pilot_results: dict, cache_sha256: str):
    """Add OpenAlexTopic nodes and HAS_OPENALEX_TOPIC edges deterministically from verified cache."""
    cohort_pids = {p["paper_id"] for p in manifest["papers"]}
    rec_by_pid = {r["paper_id"]: r for r in pilot_results["records"]}
    if set(rec_by_pid) != cohort_pids:
        raise ValueError("Tập paper_id trong pilot_results không khớp manifest 158 bài")

    matched = 0
    unmatched = []
    for pid in sorted(cohort_pids):
        r = rec_by_pid[pid]
        if r["status"] != "matched":
            unmatched.append({"paper_id": pid, "status": r["status"]})
            continue
        pnode = f"paper:{pid}"
        if pnode not in graph:
            raise ValueError(f"Thiếu node Paper {pnode} trong đồ thị nền")
        pt = r["primary_topic"]
        tid = pt["id"].split("/")[-1]
        tnode = openalex_node_id(tid)
        if tnode not in graph:
            graph.add_node(
                tnode,
                type="OpenAlexTopic",
                topic_id=tid,
                name=pt["display_name"],
                subfield=pt.get("subfield"),
                field=pt.get("field"),
                domain=pt.get("domain"),
                source="OpenAlex Work.primary_topic",
                display_label="Chủ đề dự đoán từ OpenAlex",
            )
        add_relation(
            graph,
            pnode,
            tnode,
            OPENALEX_REL,
            paper_ids=[pid],
            work_id=r["work_id"],
            topic_id=tid,
            match_method=r["match_method"],
            score=pt.get("score"),
            is_primary=True,
            retrieved_at=pilot_results.get("retrieved_at"),
            cache_sha256=cache_sha256,
            provenance_source="OpenAlex Work.primary_topic",
            display_label="Chủ đề dự đoán từ OpenAlex",
        )
        matched += 1

    graph.graph["node_counts"] = dict(sorted(Counter(d.get("type") for _, d in graph.nodes(data=True)).items()))
    graph.graph["relation_counts"] = dict(sorted(Counter(d.get("relation") for _, _, d in graph.edges(data=True)).items()))
    graph.graph["openalex_enrichment"] = {
        "cohort": "cs.IR primary 2022-2025 (158 papers)",
        "cohort_total": len(cohort_pids),
        "matched": matched,
        "unmatched": len(unmatched),
        "cache_sha256": cache_sha256,
        "retrieved_at": pilot_results.get("retrieved_at"),
    }
    graph.graph["snapshot_sha256"] = graph_fingerprint(graph)
    return graph, unmatched


def compute_openalex_topic_trends(
    graph,
    baseline_years=(2022, 2023),
    recent_years=(2024, 2025),
    tier: str | None = None,
    role: str = "primary",
) -> dict:
    """Compute topic share among matched cs.IR papers plus min/max uncertainty bounds from unmatched papers."""
    base_set = {int(y) for y in baseline_years}
    rec_set = {int(y) for y in recent_years}

    # Cohort papers are cs.IR primary papers in either window (crosslist_only is outside the 158-paper primary cohort)
    cohort_papers = {
        d["paper_id"]: d
        for _, d in graph.nodes(data=True)
        if role != "crosslist_only"
        and d.get("type") == "Paper"
        and d.get("primary_category") == "cs.IR"
        and int(d["year"]) in (base_set | rec_set)
        and (tier is None or d.get("tier") == tier)
    }
    topic_nodes = {
        d["topic_id"]: d
        for _, d in graph.nodes(data=True)
        if d.get("type") == "OpenAlexTopic"
    }
    paper_to_topic = {}
    for u, v, d in graph.edges(data=True):
        if d.get("relation") == OPENALEX_REL and graph.nodes[u].get("type") == "Paper" and graph.nodes[v].get("type") == "OpenAlexTopic":
            paper_to_topic[graph.nodes[u]["paper_id"]] = graph.nodes[v]["topic_id"]

    base_cohort = {pid for pid, d in cohort_papers.items() if int(d["year"]) in base_set}
    rec_cohort = {pid for pid, d in cohort_papers.items() if int(d["year"]) in rec_set}
    base_matched = {pid for pid in base_cohort if pid in paper_to_topic}
    rec_matched = {pid for pid in rec_cohort if pid in paper_to_topic}
    base_unmatched = len(base_cohort) - len(base_matched)
    rec_unmatched = len(rec_cohort) - len(rec_matched)

    rows = []
    for tid in sorted(topic_nodes):
        b_pids = sorted(pid for pid in base_matched if paper_to_topic[pid] == tid)
        r_pids = sorted(pid for pid in rec_matched if paper_to_topic[pid] == tid)
        b_n, r_n = len(b_pids), len(r_pids)
        b_m, r_m = len(base_matched), len(rec_matched)
        b_tot, r_tot = len(base_cohort), len(rec_cohort)

        b_share = b_n / b_m if b_m else None
        r_share = r_n / r_m if r_m else None
        diff_pp = 100.0 * (r_share - b_share) if (b_share is not None and r_share is not None) else None

        # Uncertainty bounds on cohort_total
        b_lo = b_n / b_tot if b_tot else None
        b_hi = (b_n + base_unmatched) / b_tot if b_tot else None
        r_lo = r_n / r_tot if r_tot else None
        r_hi = (r_n + rec_unmatched) / r_tot if r_tot else None
        iv_lo = 100.0 * (r_lo - b_hi) if (r_lo is not None and b_hi is not None) else None
        iv_hi = 100.0 * (r_hi - b_lo) if (r_hi is not None and b_lo is not None) else None
        undetermined = bool(iv_lo is not None and iv_hi is not None and iv_lo <= 0.0 <= iv_hi)

        rows.append({
            "topic_id": tid,
            "topic_name": topic_nodes[tid]["name"],
            "baseline_papers": b_n,
            "baseline_matched": b_m,
            "baseline_cohort_total": b_tot,
            "baseline_unmatched": base_unmatched,
            "baseline_matched_share": b_share,
            "recent_papers": r_n,
            "recent_matched": r_m,
            "recent_cohort_total": r_tot,
            "recent_unmatched": rec_unmatched,
            "recent_matched_share": r_share,
            "matched_share_change_pp": diff_pp,
            "uncertainty_interval_pp": [iv_lo, iv_hi],
            "direction_undetermined": undetermined,
            "low_support": (b_n + r_n) < 5,
            "recent_paper_ids": r_pids,
        })

    rows.sort(key=lambda x: (-x["recent_papers"], -(x["matched_share_change_pp"] or -999.0), x["topic_id"]))
    return {
        "scope": "158 bài có cs.IR là danh mục chính (2022–2023 và 2024–2025)",
        "baseline_years": sorted(base_set),
        "recent_years": sorted(rec_set),
        "baseline_matched": len(base_matched),
        "baseline_cohort_total": len(base_cohort),
        "recent_matched": len(rec_matched),
        "recent_cohort_total": len(rec_cohort),
        "topics": rows,
    }


def openalex_community_view(
    graph,
    topic_id: str,
    start_year: int = 2024,
    end_year: int = 2025,
    max_hops: int = 3,
    limit: int | None = None,
    years=None,
    tier: str | None = None,
    role: str = "primary",
) -> dict:
    tnode = openalex_node_id(topic_id)
    if tnode not in graph or role == "crosslist_only":
        return {"topic_id": topic_id, "unique_papers": 0, "total_groups": 0, "total_group_paper_pairs": 0, "groups": [], "paths": [], "nodes": [], "edges": []}

    year_set = {int(y) for y in years} if years is not None else None
    matching_papers = {}
    for u, _, key, edge in graph.in_edges(tnode, keys=True, data=True):
        if edge.get("relation") != OPENALEX_REL:
            continue
        pattrs = graph.nodes[u]
        if pattrs.get("type") != "Paper":
            continue
        if tier is not None and pattrs.get("tier") != tier:
            continue
        yr = int(pattrs["year"])
        if year_set is not None:
            if yr not in year_set:
                continue
        elif not (start_year <= yr <= end_year):
            continue
        matching_papers[pattrs["paper_id"]] = (u, key, edge)

    group_papers = defaultdict(set)
    for pid, (pnode, _, _) in matching_papers.items():
        for author, _, auth_edge in graph.in_edges(pnode, data=True):
            if auth_edge.get("relation") != "AUTHORED" or pid not in auth_edge.get("paper_ids", []):
                continue
            for _, com_node, mem_edge in graph.out_edges(author, data=True):
                if mem_edge.get("relation") == "MEMBER_OF":
                    cid = graph.nodes[com_node].get("community_id", com_node.replace("community:", ""))
                    group_papers[cid].add(pid)

    def _cid_sort(cid):
        return (0, int(cid)) if str(cid).isdigit() else (1, str(cid))

    metric = "coauthor_pagerank" if graph.graph.get("geographic_scope") else "citation_pagerank"
    sorted_cids = sorted(group_papers, key=lambda cid: (-len(group_papers[cid]), _cid_sort(cid)))
    all_groups = []
    for cid in sorted_cids:
        pids = sorted(group_papers[cid])
        com_authors = {}
        for pid in pids:
            for author, _, auth_edge in graph.in_edges(f"paper:{pid}", data=True):
                if auth_edge.get("relation") == "AUTHORED" and pid in auth_edge.get("paper_ids", []):
                    if any(d.get("relation") == "MEMBER_OF" for d in graph.get_edge_data(author, f"community:{cid}", default={}).values()):
                        com_authors[author] = float(graph.nodes[author].get(metric, 0.0))
        leaders = [
            {"id": a, "name": graph.nodes[a]["name"], "score": sc}
            for a, sc in sorted(com_authors.items(), key=lambda x: (-x[1], x[0]))[:3]
        ]
        all_groups.append({
            "community_id": cid,
            "relevant_papers": len(pids),
            "paper_ids": pids,
            "leaders": leaders,
            "ranking_metric": metric,
        })

    visible = all_groups[:limit] if limit is not None else all_groups
    paths = []
    if max_hops >= 3:
        for grp in visible:
            cid = grp["community_id"]
            com_node = f"community:{cid}"
            options = []
            for pid in grp["paper_ids"]:
                pnode, oa_key, oa_edge = matching_papers[pid]
                for author, _, auth_key, auth_edge in graph.in_edges(pnode, keys=True, data=True):
                    if auth_edge.get("relation") != "AUTHORED" or pid not in auth_edge.get("paper_ids", []):
                        continue
                    mem_edges = [(mk, md) for mk, md in graph.get_edge_data(author, com_node, default={}).items() if md.get("relation") == "MEMBER_OF"]
                    if mem_edges:
                        prio = (-float(graph.nodes[author].get(metric, 0.0)), -int(graph.nodes[pnode]["year"]), pid, author)
                        options.append((prio, pnode, author, (oa_key, oa_edge), (auth_key, auth_edge), mem_edges[0]))
            if not options:
                continue
            _, pnode, author, (oa_key, oa_edge), (auth_key, auth_edge), (mem_key, mem_edge) = min(options, key=lambda x: x[0])
            pattrs = graph.nodes[pnode]
            edges = [
                {"source": pnode, "target": tnode, "edge_id": oa_key, "direction": "in", **oa_edge},
                {"source": author, "target": pnode, "edge_id": auth_key, "direction": "in", **auth_edge},
                {"source": author, "target": com_node, "edge_id": mem_key, "direction": "out", **mem_edge},
            ]
            paths.append({
                "id": f"P{len(paths) + 1}",
                "group": cid,
                "paper_id": pattrs["paper_id"],
                "title": pattrs["title"],
                "url": pattrs["url"],
                "year": int(pattrs["year"]),
                "author": graph.nodes[author]["name"],
                "nodes": [tnode, pnode, author, com_node],
                "edges": edges,
                "hops": 3,
                "paper_ids": [pattrs["paper_id"]],
            })

    nodes = list(dict.fromkeys(n for p in paths for n in p["nodes"]))
    edges = list({(e["source"], e["target"], e["relation"]): e for p in paths for e in p["edges"]}.values())
    return {
        "topic_id": topic_id,
        "topic_name": graph.nodes[tnode]["name"],
        "ranking_metric": metric,
        "start_year": start_year,
        "end_year": end_year,
        "unique_papers": len(matching_papers),
        "total_groups": len(all_groups),
        "total_group_paper_pairs": sum(g["relevant_papers"] for g in all_groups),
        "groups": all_groups,
        "visible_groups": visible,
        "paths": paths,
        "nodes": nodes,
        "edges": edges,
    }


def resolve_openalex_query(graph, question: str) -> dict | None:
    existing = {
        d["topic_id"].upper(): d["topic_id"]
        for _, d in graph.nodes(data=True)
        if d.get("type") == "OpenAlexTopic"
    }
    id_matches = [m.group(1).upper() for m in re.finditer(r"\b(T\d{4,6})\b", question, re.I)]
    id_matches = list(dict.fromkeys(id_matches))
    if id_matches:
        if not existing:
            return {
                "topic_id": None,
                "topic_ids": [],
                "missing_topic_id": id_matches[0],
                "missing_layer": True,
                "match_mode": "missing_openalex_layer",
            }
        found = [existing[tid] for tid in id_matches if tid in existing]
        missing = [tid for tid in id_matches if tid not in existing]
        if found and not missing:
            return {
                "topic_id": found[0],
                "topic_ids": found,
                "match_mode": "explicit_openalex_id_compare" if len(found) > 1 else "explicit_openalex_id",
            }
        return {
            "topic_id": found[0] if found else None,
            "topic_ids": found,
            "missing_topic_id": missing[0] if missing else id_matches[0],
            "match_mode": "out_of_scope_openalex_id",
        }
    if not existing:
        return None
    norm_q = normalise(question)
    stats_intent = bool(re.search(r"\b(?:openalex|xu huong|trend|so sanh|compare|thong ke|cong dong|community|chu de|topic)\b", norm_q))
    if not stats_intent:
        return None
    matched_names = []
    for _, d in graph.nodes(data=True):
        if d.get("type") == "OpenAlexTopic":
            nm = normalise(d.get("name", ""))
            if nm and nm in norm_q:
                matched_names.append((d["topic_id"], nm))
    if matched_names:
        tids = list(dict.fromkeys(t[0] for t in matched_names))
        return {"topic_id": tids[0], "topic_ids": tids, "match_mode": f"openalex_name:{matched_names[0][1]}"}
    return None
