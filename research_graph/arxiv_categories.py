"""ArXiv category metadata enrichment, trend/sensitivity analysis, and community queries."""
from __future__ import annotations

import hashlib
import re
from collections import Counter, defaultdict
from pathlib import Path

from .knowledge import add_relation, graph_fingerprint
from .storage import csv_rows, normalise, paper_id, read_json

PRIMARY_REL = "PRIMARY_ARXIV_CATEGORY"
CROSSLIST_REL = "CROSSLIST_ARXIV_CATEGORY"
CATEGORY_PREFIX = "arxiv-category:"

DEFAULT_ALIASES = {
    "truy hoi thong tin": "cs.IR",
    "information retrieval": "cs.IR",
    "tri tue nhan tao": "cs.AI",
    "artificial intelligence": "cs.AI",
    "hoc may": "cs.LG",
    "machine learning": "cs.LG",
    "co so du lieu": "cs.DB",
    "databases": "cs.DB",
    "mang xa hoi va thong tin": "cs.SI",
    "social and information networks": "cs.SI",
    "tinh toan phan tan": "cs.DC",
    "distributed parallel and cluster computing": "cs.DC",
    "xu ly ngon ngu tu nhien": "cs.CL",
    "computation and language": "cs.CL",
    "thi giac may tinh": "cs.CV",
    "computer vision and pattern recognition": "cs.CV",
}


def category_node_id(code: str) -> str:
    return f"{CATEGORY_PREFIX}{code}"


def load_taxonomy(path: Path) -> dict:
    data = read_json(path)
    if not data or "categories" not in data:
        raise FileNotFoundError(f"Chưa có bảng danh mục arXiv hợp lệ tại {path}")
    return data


def read_papers_metadata(papers_csv: Path) -> dict:
    raw_bytes = papers_csv.read_bytes()
    csv_sha256 = hashlib.sha256(raw_bytes).hexdigest()
    rows = list(csv_rows(papers_csv))
    if not rows:
        raise ValueError(f"Tệp CSV rỗng: {papers_csv}")
    by_id = {}
    for row in rows:
        pid = paper_id(row["arxiv_id"])
        if pid in by_id:
            raise ValueError(f"Trùng arxiv_id sau chuẩn hóa: {pid}")
        primary = (row.get("primary_category") or "").strip()
        codes = (row.get("categories") or "").split()
        if not primary:
            raise ValueError(f"Thiếu primary_category ở bài {pid}")
        if primary not in codes:
            raise ValueError(f"primary_category '{primary}' không nằm trong categories ở bài {pid}")
        if len(codes) != len(set(codes)):
            raise ValueError(f"Trùng mã danh mục trong categories ở bài {pid}")
        by_id[pid] = {
            "paper_id": pid,
            "title": (row.get("title") or "").strip(),
            "year": int(row["year"]),
            "primary_category": primary,
            "categories": codes,
            "tier": (row.get("tier") or "").strip(),
        }
    return {"papers": by_id, "csv_sha256": csv_sha256}


def enrich_graph_with_categories(graph, meta: dict, taxonomy: dict, source_label: str = "papers_5000.csv"):
    papers_meta = meta["papers"]
    csv_sha256 = meta["csv_sha256"]
    graph_papers = {n: d for n, d in graph.nodes(data=True) if d.get("type") == "Paper"}
    graph_pids = {d["paper_id"] for d in graph_papers.values()}
    if graph_pids != set(papers_meta):
        missing = sorted(set(papers_meta) - graph_pids)[:5]
        extra = sorted(graph_pids - set(papers_meta))[:5]
        raise ValueError(f"Tập paper_id không khớp v3 (thiếu={missing}, dư={extra})")

    for pnode, attrs in graph_papers.items():
        pid = attrs["paper_id"]
        rec = papers_meta[pid]
        if int(attrs["year"]) != rec["year"] or (attrs.get("title") or "").strip() != rec["title"]:
            raise ValueError(f"Lệch năm hoặc tiêu đề với v3 ở bài {pid}")
        attrs["primary_category"] = rec["primary_category"]
        attrs["arxiv_categories"] = list(rec["categories"])
        attrs["tier"] = rec["tier"]

    cat_names = taxonomy.get("categories", {})
    source_url = taxonomy.get("source_url", "https://arxiv.org/category_taxonomy")
    all_codes = sorted({c for rec in papers_meta.values() for c in rec["categories"]})
    for code in all_codes:
        cnode = category_node_id(code)
        graph.add_node(cnode, type="ArxivCategory", code=code, name=cat_names.get(code, code), source_url=source_url)

    for pid, rec in sorted(papers_meta.items()):
        pnode = f"paper:{pid}"
        purl = graph.nodes[pnode].get("url", f"https://arxiv.org/abs/{pid}")
        primary = rec["primary_category"]
        add_relation(
            graph,
            pnode,
            category_node_id(primary),
            PRIMARY_REL,
            paper_ids=[pid],
            role="primary",
            csv_source=source_label,
            source_field="primary_category",
            input_sha256=csv_sha256,
            paper_url=purl,
        )
        for code in rec["categories"]:
            if code == primary:
                continue
            add_relation(
                graph,
                pnode,
                category_node_id(code),
                CROSSLIST_REL,
                paper_ids=[pid],
                role="crosslist",
                csv_source=source_label,
                source_field="categories",
                input_sha256=csv_sha256,
                paper_url=purl,
            )

    graph.graph["node_counts"] = dict(sorted(Counter(d.get("type") for _, d in graph.nodes(data=True)).items()))
    graph.graph["relation_counts"] = dict(sorted(Counter(d.get("relation") for _, _, d in graph.edges(data=True)).items()))
    graph.graph["arxiv_category_enrichment"] = {
        "csv_sha256": csv_sha256,
        "taxonomy_url": source_url,
        "taxonomy_retrieved_at": taxonomy.get("retrieved_at"),
        "taxonomy_html_sha256": taxonomy.get("html_sha256"),
        "category_count": len(all_codes),
    }
    graph.graph["snapshot_sha256"] = graph_fingerprint(graph)
    return graph


def audit_arxiv_categories(graph, meta: dict) -> dict:
    papers_meta = meta["papers"]
    expected = set()
    for pid, rec in papers_meta.items():
        expected.add((pid, rec["primary_category"], "primary"))
        for code in rec["categories"]:
            if code != rec["primary_category"]:
                expected.add((pid, code, "crosslist"))

    actual = []
    errors = []
    for u, v, d in graph.edges(data=True):
        rel = d.get("relation")
        if rel not in (PRIMARY_REL, CROSSLIST_REL):
            continue
        pid = graph.nodes[u].get("paper_id")
        code = graph.nodes[v].get("code")
        role = d.get("role")
        expected_role = "primary" if rel == PRIMARY_REL else "crosslist"
        if role != expected_role:
            errors.append(f"Sai vai trò ở {pid}->{code}: {role} != {expected_role}")
        actual.append((pid, code, role))

    actual_set = set(actual)
    duplicates = len(actual) - len(actual_set)
    missing = sorted(expected - actual_set)
    extra = sorted(actual_set - expected)
    primary_counts = Counter(pid for pid, _, role in actual if role == "primary")
    bad_primary = [pid for pid in papers_meta if primary_counts[pid] != 1]

    passed = not (errors or duplicates or missing or extra or bad_primary)
    return {
        "passed": passed,
        "expected_edges": len(expected),
        "actual_edges": len(actual),
        "primary_edges": sum(1 for _, _, r in actual if r == "primary"),
        "crosslist_edges": sum(1 for _, _, r in actual if r == "crosslist"),
        "duplicates": duplicates,
        "missing_sample": missing[:10],
        "extra_sample": extra[:10],
        "bad_primary_papers": bad_primary[:10],
        "errors": errors[:10],
    }


def _category_papers_by_role(graph, role: str = "primary") -> dict[str, set[str]]:
    allowed = {
        "primary": {PRIMARY_REL},
        "crosslist_only": {CROSSLIST_REL},
        "any_role": {PRIMARY_REL, CROSSLIST_REL},
    }
    if role not in allowed:
        raise ValueError(f"Vai trò danh mục không hợp lệ: {role}")
    rels = allowed[role]
    mapping = defaultdict(set)
    for u, v, d in graph.edges(data=True):
        if d.get("relation") in rels and graph.nodes[u].get("type") == "Paper" and graph.nodes[v].get("type") == "ArxivCategory":
            mapping[graph.nodes[v]["code"]].add(graph.nodes[u]["paper_id"])
    return mapping


def _window_stats(papers_by_id: dict, cat_pids: set[str], years: set[int], tier: str | None = None):
    denom_pids = {
        pid for pid, attrs in papers_by_id.items()
        if int(attrs["year"]) in years and (tier is None or attrs.get("tier") == tier)
    }
    num_pids = sorted(cat_pids & denom_pids)
    denom = len(denom_pids)
    num = len(num_pids)
    share = (num / denom) if denom else None
    return {"papers": num, "denominator": denom, "share": share, "paper_ids": num_pids}


def compute_category_trends(
    graph,
    baseline_years=(2022, 2023),
    recent_years=(2024, 2025),
    role: str = "primary",
    tier: str | None = None,
    include_tier_sensitivity: bool = True,
) -> dict:
    base_set = {int(y) for y in baseline_years}
    rec_set = {int(y) for y in recent_years}
    papers_by_id = {
        d["paper_id"]: d for _, d in graph.nodes(data=True) if d.get("type") == "Paper"
    }
    cat_nodes = {
        d["code"]: d for _, d in graph.nodes(data=True) if d.get("type") == "ArxivCategory"
    }
    mapping = _category_papers_by_role(graph, role=role)
    all_tiers = sorted({d.get("tier", "") for d in papers_by_id.values() if d.get("tier")})

    rows = []
    for code in sorted(cat_nodes):
        cat_pids = mapping.get(code, set())
        b = _window_stats(papers_by_id, cat_pids, base_set, tier=tier)
        r = _window_stats(papers_by_id, cat_pids, rec_set, tier=tier)
        if b["share"] is None or r["share"] is None:
            status = "insufficient_data"
            diff_pp = None
        else:
            diff_pp = 100.0 * (r["share"] - b["share"])
            if b["papers"] == 0 and r["papers"] > 0:
                status = "emerging"
            elif diff_pp > 0:
                status = "rising"
            elif diff_pp < 0:
                status = "falling"
            else:
                status = "stable"

        row = {
            "category_code": code,
            "category_name": cat_nodes[code].get("name", code),
            "role": role,
            "tier": tier or "ALL",
            "baseline_papers": b["papers"],
            "baseline_denominator": b["denominator"],
            "baseline_share": b["share"],
            "recent_papers": r["papers"],
            "recent_denominator": r["denominator"],
            "recent_share": r["share"],
            "share_change_pp": diff_pp,
            "status": status,
            "recent_paper_ids": r["paper_ids"],
        }

        if include_tier_sensitivity and tier is None:
            a_b = _window_stats(papers_by_id, cat_pids, base_set, tier="A_venue")
            a_r = _window_stats(papers_by_id, cat_pids, rec_set, tier="A_venue")
            a_diff = (100.0 * (a_r["share"] - a_b["share"])) if (a_b["share"] is not None and a_r["share"] is not None) else None

            tier_details = {}
            included_tiers, excluded_tiers = [], []
            for t in all_tiers:
                tb = _window_stats(papers_by_id, cat_pids, base_set, tier=t)
                tr = _window_stats(papers_by_id, cat_pids, rec_set, tier=t)
                if tb["denominator"] > 0 and tr["denominator"] > 0:
                    included_tiers.append(t)
                    tier_details[t] = {
                        "baseline_papers": tb["papers"],
                        "baseline_denominator": tb["denominator"],
                        "baseline_share": tb["share"],
                        "recent_papers": tr["papers"],
                        "recent_denominator": tr["denominator"],
                        "recent_share": tr["share"],
                    }
                else:
                    excluded_tiers.append(t)

            if included_tiers:
                total_pooled = sum(
                    tier_details[t]["baseline_denominator"] + tier_details[t]["recent_denominator"]
                    for t in included_tiers
                )
                std_base, std_rec = 0.0, 0.0
                for t in included_tiers:
                    td = tier_details[t]
                    w = (td["baseline_denominator"] + td["recent_denominator"]) / total_pooled
                    td["pooled_weight"] = w
                    std_base += w * td["baseline_share"]
                    std_rec += w * td["recent_share"]
                std_diff_pp = 100.0 * (std_rec - std_base)
                std_status = "ok"
            else:
                std_base = std_rec = std_diff_pp = None
                std_status = "insufficient_data"

            sign_flip = bool(diff_pp is not None and a_diff is not None and ((diff_pp > 0 and a_diff < 0) or (diff_pp < 0 and a_diff > 0)))
            row["sensitivity"] = {
                "a_venue": {
                    "baseline_papers": a_b["papers"],
                    "baseline_denominator": a_b["denominator"],
                    "baseline_share": a_b["share"],
                    "recent_papers": a_r["papers"],
                    "recent_denominator": a_r["denominator"],
                    "recent_share": a_r["share"],
                    "share_change_pp": a_diff,
                },
                "tier_standardized": {
                    "status": std_status,
                    "tiers_included": included_tiers,
                    "tiers_excluded": excluded_tiers,
                    "baseline_used_papers": sum(tier_details[t]["baseline_papers"] for t in included_tiers),
                    "baseline_used_denominator": sum(tier_details[t]["baseline_denominator"] for t in included_tiers),
                    "recent_used_papers": sum(tier_details[t]["recent_papers"] for t in included_tiers),
                    "recent_used_denominator": sum(tier_details[t]["recent_denominator"] for t in included_tiers),
                    "baseline_share": std_base,
                    "recent_share": std_rec,
                    "share_change_pp": std_diff_pp,
                    "tiers": tier_details,
                },
                "sign_flip_vs_a_venue": sign_flip,
                "sign_flip_note": (
                    "Dấu thay đổi đảo chiều giữa toàn mẫu và tầng A_venue do cơ cấu tuyển chọn ưu tiên một số hội nghị và từ khóa trong corpus."
                    if sign_flip else None
                ),
            }
        rows.append(row)

    rows.sort(key=lambda x: (-(x["share_change_pp"] if x["share_change_pp"] is not None else -999.0), -x["recent_papers"], x["category_code"]))
    base_total = sum(1 for d in papers_by_id.values() if int(d["year"]) in base_set and (tier is None or d.get("tier") == tier))
    rec_total = sum(1 for d in papers_by_id.values() if int(d["year"]) in rec_set and (tier is None or d.get("tier") == tier))
    return {
        "baseline_years": sorted(base_set),
        "recent_years": sorted(rec_set),
        "role": role,
        "tier": tier or "ALL",
        "baseline_total": base_total,
        "recent_total": rec_total,
        "categories": rows,
    }


def category_community_view(
    graph,
    category_code: str,
    start_year: int | None = None,
    end_year: int | None = None,
    role: str = "primary",
    tier: str | None = None,
    minimum: int = 1,
    limit: int | None = None,
    max_hops: int = 3,
    years: list[int] | set[int] | tuple[int, ...] | None = None,
) -> dict:
    cnode = category_node_id(category_code)
    if cnode not in graph:
        return {"category_code": category_code, "groups": [], "paths": [], "nodes": [], "edges": [], "unique_papers": 0}

    allowed_rels = {
        "primary": {PRIMARY_REL},
        "crosslist_only": {CROSSLIST_REL},
        "any_role": {PRIMARY_REL, CROSSLIST_REL},
    }[role]

    year_set = {int(y) for y in years} if years is not None else None
    matching_papers = {}
    for u, _, key, edge in graph.in_edges(cnode, keys=True, data=True):
        if edge.get("relation") not in allowed_rels:
            continue
        pattrs = graph.nodes[u]
        if pattrs.get("type") != "Paper":
            continue
        yr = int(pattrs["year"])
        if year_set is not None:
            if yr not in year_set:
                continue
        elif start_year is not None and end_year is not None and not (start_year <= yr <= end_year):
            continue
        if tier is not None and pattrs.get("tier") != tier:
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

    def _cid_sort_key(cid):
        return (0, int(cid)) if str(cid).isdigit() else (1, str(cid))

    sorted_cids = sorted(
        [cid for cid, pids in group_papers.items() if len(pids) >= minimum],
        key=lambda cid: (-len(group_papers[cid]), _cid_sort_key(cid)),
    )

    metric = "coauthor_pagerank" if graph.graph.get("geographic_scope") else "citation_pagerank"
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
            if com_node not in graph:
                continue
            options = []
            for pid in grp["paper_ids"]:
                pnode, cat_key, cat_edge = matching_papers[pid]
                for author, _, auth_key, auth_edge in graph.in_edges(pnode, keys=True, data=True):
                    if auth_edge.get("relation") != "AUTHORED" or pid not in auth_edge.get("paper_ids", []):
                        continue
                    mem_edges = [(mk, md) for mk, md in graph.get_edge_data(author, com_node, default={}).items() if md.get("relation") == "MEMBER_OF"]
                    if mem_edges:
                        prio = (
                            -float(graph.nodes[author].get(metric, 0.0)),
                            -int(graph.nodes[pnode]["year"]),
                            pid,
                            author,
                        )
                        options.append((prio, pnode, author, (cat_key, cat_edge), (auth_key, auth_edge), mem_edges[0]))
            if not options:
                continue
            _, pnode, author, (cat_key, cat_edge), (auth_key, auth_edge), (mem_key, mem_edge) = min(options, key=lambda x: x[0])
            pattrs = graph.nodes[pnode]
            edges = [
                {"source": pnode, "target": cnode, "edge_id": cat_key, "direction": "in", **cat_edge},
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
                "nodes": [cnode, pnode, author, com_node],
                "edges": edges,
                "hops": 3,
                "paper_ids": [pattrs["paper_id"]],
            })

    nodes = list(dict.fromkeys(n for p in paths for n in p["nodes"]))
    edges = list({(e["source"], e["target"], e["relation"]): e for p in paths for e in p["edges"]}.values())
    return {
        "category_code": category_code,
        "category_name": graph.nodes[cnode].get("name", category_code),
        "role": role,
        "tier": tier or "ALL",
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


def resolve_category_query(graph, question: str) -> dict | None:
    existing = {
        d["code"].lower(): d["code"]
        for _, d in graph.nodes(data=True)
        if d.get("type") == "ArxivCategory"
    }
    if not existing:
        return None
    # 1. Explicit arXiv category code pattern; prioritize codes present in KG over domains like arxiv.org
    candidates = [
        m.group(1)
        for m in re.finditer(r"\b([a-z]{2,8}(?:-[a-z]{2,8})?\.[a-z]{2,6})\b", question, re.I)
        if not m.group(1).lower().endswith((".org", ".com", ".net", ".edu", ".io", ".gov", ".vn"))
    ]
    matched = []
    missing = []
    for raw_code in candidates:
        canonical = existing.get(raw_code.lower())
        if canonical:
            if canonical not in matched:
                matched.append(canonical)
        else:
            missing.append(raw_code)
    if matched:
        return {
            "category_code": matched[0],
            "category_codes": matched,
            "match_mode": "explicit_code_compare" if len(matched) > 1 else "explicit_code",
        }
    if missing:
        return {"category_code": None, "category_codes": [], "missing_code": missing[0], "match_mode": "missing_explicit_code"}

    # 2. Aliases (only when question asks for category/trend/stats/compare, not general paper discovery)
    norm_q = normalise(question)
    cat_intent = bool(re.search(r"\b(?:danh muc|category|arxiv|xu huong|trend|so sanh|compare|ty trong|share|thong ke|cong dong|community)\b", norm_q))
    if not cat_intent:
        return None
    aliases = dict(DEFAULT_ALIASES)
    for _, d in graph.nodes(data=True):
        if d.get("type") == "ArxivCategory":
            aliases[normalise(d.get("name", ""))] = d["code"]
    for phrase, code in sorted(aliases.items(), key=lambda x: -len(x[0])):
        if phrase and re.search(rf"\b{re.escape(phrase)}\b", norm_q):
            if code.lower() in existing:
                return {"category_code": existing[code.lower()], "category_codes": [existing[code.lower()]], "match_mode": f"alias:{phrase}"}
    return None


def normalize_category_query_params(
    graph,
    question: str,
    start_year: int | None = None,
    end_year: int | None = None,
    role: str | None = None,
    tier: str | None = None,
    allow_partial_2026: bool | None = None,
) -> dict:
    """Normalize years (contiguous, discrete, or two-period comparison), role, tier, and 2026 scope."""
    norm_q = normalise(question)
    if role is None:
        role = (
            "crosslist_only"
            if re.search(r"\bcross[ -]?list\b", norm_q)
            else ("any_role" if re.search(r"\b(?:moi vai tro|any role|tat ca vai tro)\b", norm_q) else "primary")
        )
    if tier is None:
        known_tiers = sorted(
            {d.get("tier", "") for _, d in graph.nodes(data=True) if d.get("type") == "Paper" and d.get("tier")},
            key=len,
            reverse=True,
        )
        for t in known_tiers:
            if normalise(t) in norm_q or t.lower() in question.lower():
                tier = t
                break

    corpus_years = sorted({int(d["year"]) for _, d in graph.nodes(data=True) if d.get("type") == "Paper"})
    complete_max = int(graph.graph.get("geographic_scope", {}).get("complete_through_year", 2025))
    max_allowed = max(corpus_years) if allow_partial_2026 else min(complete_max, max(corpus_years))

    # Parse ranges ("2022–2023", "2022-2023", "từ 2023 đến 2025") on raw lowercased question before normalise strips dashes
    q_low = question.lower()
    tokens_with_pos = []
    for m in re.finditer(r"\b((?:19|20)\d{2})\s*(?:[–—-]|đến|den|to)\s*((?:19|20)\d{2})\b", q_low):
        a, b = int(m.group(1)), int(m.group(2))
        tokens_with_pos.append((m.start(), m.end(), tuple(range(min(a, b), max(a, b) + 1))))
    covered = [range(s, e) for s, e, _ in tokens_with_pos]
    for m in re.finditer(r"\b((?:19|20)\d{2})\b", q_low):
        if not any(m.start() in r for r in covered):
            tokens_with_pos.append((m.start(), m.end(), (int(m.group(1)),)))
    tokens_with_pos.sort(key=lambda x: x[0])
    q_periods = [t[2] for t in tokens_with_pos]
    explicit_years = [y for p in q_periods for y in p]

    is_compare = bool(re.search(r"\b(?:so sanh|voi|vs|thay doi|xu huong|tang|giam|trend|compare)\b", norm_q))
    has_cli_filter = start_year is not None or end_year is not None

    baseline_years = None
    focus_years = None
    empty_reason = None

    if len(q_periods) >= 2 and is_compare:
        baseline_years = list(q_periods[0])
        focus_years = list(q_periods[1])
    elif len(q_periods) >= 2 and not is_compare:
        # Discrete years like "năm 2023 và 2025"
        focus_years = sorted(set(explicit_years))
    elif len(q_periods) == 1:
        q_win = sorted(set(q_periods[0]))
        if q_win == [2024, 2025] and is_compare:
            baseline_years = [2022, 2023]
            focus_years = [2024, 2025]
        else:
            focus_years = q_win
    else:
        # No explicit years in question
        if has_cli_filter:
            lo = start_year if start_year is not None else min(corpus_years)
            hi = end_year if end_year is not None else max_allowed
            if is_compare and lo <= 2022 and hi >= 2025:
                baseline_years = [2022, 2023]
                focus_years = [2024, 2025]
            else:
                focus_years = list(range(lo, hi + 1)) if lo <= hi else []
        else:
            baseline_years = [2022, 2023]
            focus_years = [2024, 2025]

    # Apply explicit CLI/UI filter intersection (partial 2026 extends default upper bound only when end_year is None)
    if has_cli_filter:
        f_lo = start_year if start_year is not None else min(corpus_years)
        f_hi = end_year if end_year is not None else max_allowed
        if focus_years is not None:
            focus_years = [y for y in focus_years if f_lo <= y <= f_hi]
        if baseline_years is not None:
            baseline_years = [y for y in baseline_years if f_lo <= y <= f_hi]
            if not baseline_years:
                baseline_years = None
                empty_reason = "missing_baseline_after_filter"

    if not focus_years:
        empty_reason = "empty_focus_intersection"

    partial_2026 = bool(
        (focus_years and 2026 in focus_years)
        or (baseline_years and 2026 in baseline_years)
        or allow_partial_2026 is True
    )
    return {
        "baseline_years": baseline_years,
        "focus_years": focus_years or [],
        "requested_years": explicit_years,
        "role": role,
        "tier": tier,
        "partial_2026": partial_2026,
        "empty_reason": empty_reason,
    }
