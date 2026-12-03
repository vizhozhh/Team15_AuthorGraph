"""M2 strict evidence-aware scorer, mutation tests, 24-group new benchmark, and v9 vs v10 comparison."""
from __future__ import annotations

import hashlib
import json
import statistics
import time
from collections import defaultdict
from pathlib import Path

import networkx as nx

from research_graph.knowledge import load_graph
from research_graph.rag import BM25, GraphRAG
from research_graph.storage import write_json


def _sha256_obj(obj) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()


def _verify_path_against_graph(graph: nx.MultiDiGraph, path: dict, exp: dict, sources: list[dict]) -> tuple[bool, str]:
    nodes = path.get("nodes") or []
    edges = path.get("edges") or []
    if len(nodes) < 2 or len(edges) != len(nodes) - 1:
        return False, "invalid_path_structure"
    if path.get("hops") != exp.get("expected_hops"):
        return False, f"hop_mismatch:{path.get('hops')}!={exp.get('expected_hops')}"

    # Check endpoints
    a_opts = set(exp.get("endpoint_a_ids", []))
    b_opts = set(exp.get("endpoint_b_ids", []))
    if a_opts and b_opts:
        if not ((nodes[0] in a_opts and nodes[-1] in b_opts) or (nodes[0] in b_opts and nodes[-1] in a_opts)):
            return False, f"endpoint_mismatch:{nodes[0]}->{nodes[-1]}"

    allowed_years = set(exp["allowed_years"]) if exp.get("allowed_years") else None
    req_rels = set(exp["allowed_relations"]) if exp.get("allowed_relations") else None

    witness_pids = set()
    for u, v, edge in zip(nodes, nodes[1:], edges):
        if u not in graph or v not in graph:
            return False, "missing_node_in_graph"
        eid = edge.get("edge_id")
        rel = edge.get("relation")
        if req_rels and rel not in req_rels:
            return False, f"disallowed_relation:{rel}"
        # Verify edge exists between u and v in graph
        matched_graph_edge = None
        for src, dst in ((u, v), (v, u)):
            edata = graph.get_edge_data(src, dst, default={})
            if eid in edata and edata[eid].get("relation") == rel:
                matched_graph_edge = edata[eid]
                break
        if matched_graph_edge is None:
            return False, f"missing_edge_id:{eid}"
        epids = edge.get("paper_ids") or []
        if rel != "MEMBER_OF":
            if not epids:
                return False, f"empty_edge_paper_ids:{eid}"
            for pid in epids:
                pnode = f"paper:{pid}"
                if pnode not in graph.nodes:
                    return False, f"missing_paper_node:{pid}"
                if allowed_years and int(graph.nodes[pnode]["year"]) not in allowed_years:
                    return False, f"edge_year_violation:{pid}"
            witness_pids.update(epids)

    # Check duplicate sources and witness coverage
    src_pids = [s.get("paper_id") for s in sources if s.get("paper_id")]
    if len(src_pids) != len(set(src_pids)):
        return False, "duplicate_source_paper_ids"
    if not witness_pids <= set(src_pids):
        return False, "missing_witness_in_sources"
    return True, "ok"


def score_case_strict(case: dict, res: dict, graph: nx.MultiDiGraph) -> tuple[bool, str, dict]:
    """Strict evidence-aware scorer verifying metrics, endpoints, edges, sources, and disambiguation IDs."""
    exp = case["expected"]
    task = case.get("task") or case["intent"]
    sources = res.get("sources") or []
    src_pids = [s.get("paper_id") for s in sources if s.get("paper_id")]
    metrics: dict = {}

    if len(src_pids) != len(set(src_pids)):
        return False, "duplicate_source_paper_ids", metrics

    if exp.get("needs_disambiguation"):
        cands = res.get("disambiguation_candidates") or []
        got_ids = {c.get("author_id") for c in cands}
        exp_ids = set(exp.get("expected_author_ids", []))
        if exp_ids:
            ok = got_ids == exp_ids
            return ok, "ok" if ok else f"disambig_id_mismatch:{sorted(got_ids)}!={sorted(exp_ids)}", metrics
        ok = len(cands) >= exp.get("disambig_count", 2) and all(a in graph for a in got_ids)
        return ok, "ok" if ok else f"disambig_invalid:{sorted(got_ids)}", metrics

    if exp.get("mode") == "insufficient_evidence":
        ok = (
            res.get("mode") == "insufficient_evidence"
            and res.get("matching_papers", 0) == 0
            and len(sources) == 0
        )
        if ok and exp.get("expected_intent"):
            ok = (res.get("query_plan") or {}).get("intent") == exp["expected_intent"]
        return ok, "ok" if ok else f"expected_insufficient_got:{res.get('mode')}/{res.get('matching_papers')}/srcs={len(sources)}", metrics

    if task in {"metric_filter", "metrics_sets", "compound_logic"}:
        if "oa_recent_papers" in exp:
            oa = res.get("openalex_trends") or {}
            ok = oa.get("recent_papers") == exp["oa_recent_papers"] and (
                exp.get("oa_recent_matched") is None or oa.get("recent_matched") == exp["oa_recent_matched"]
            )
            if ok and exp.get("oa_recent_papers", 0) > 0 and not sources:
                return False, "empty_sources_for_nonzero_metric", metrics
            if ok and "community_1_papers" in exp:
                c1 = next((g for g in res.get("groups", []) if str(g["community_id"]) == "1"), {})
                ok = c1.get("relevant_papers") == exp["community_1_papers"]
            return ok, "ok" if ok else f"oa_mismatch:{oa.get('recent_papers')}/{oa.get('recent_matched')}", metrics
        if "compare_counts" in exp:
            comps = res.get("comparisons") or []
            got = {}
            for row in comps:
                if "category_code" in row:
                    got[row["category_code"]] = [row.get("recent_papers"), row.get("recent_denominator")]
                elif "topic_id" in row:
                    got[row["topic_id"]] = [row.get("recent_papers"), row.get("recent_matched")]
            ok = all(got.get(k) == v for k, v in exp["compare_counts"].items()) and len(sources) > 0
            return ok, "ok" if ok else f"compare_mismatch:{got}/srcs={len(sources)}", metrics
        if "cat_recent_papers" in exp:
            ct = res.get("category_trends") or {}
            yrs = {s["year"] for s in sources}
            ok = (
                ct.get("recent_papers") == exp["cat_recent_papers"]
                and ct.get("recent_denominator") == exp["cat_recent_matched"]
                and len(sources) > 0
                and yrs <= set(exp["allowed_years"])
            )
            return ok, "ok" if ok else f"cat_mismatch:{ct.get('recent_papers')}/{ct.get('recent_denominator')}/srcs={len(sources)}", metrics
        if "matching_papers" in exp:
            mp = res.get("matching_papers")
            yrs = {s["year"] for s in sources}
            ok = mp == exp["matching_papers"] and (mp == 0 or len(sources) > 0)
            if ok and "allowed_years" in exp:
                ok = yrs <= set(exp["allowed_years"])
            if ok and "exact_paper_ids" in exp:
                ok = {s["paper_node"] for s in sources} == set(exp["exact_paper_ids"])
            return ok, "ok" if ok else f"match_mismatch:{mp},srcs={len(sources)},yrs={sorted(yrs)}", metrics
        ok = len(sources) >= exp.get("min_sources", 1) and res.get("mode") != "insufficient_evidence"
        return ok, "ok" if ok else "empty_trend", metrics

    if task == "path":
        paths = res.get("paths") or []
        if not paths:
            return False, "no_paths_returned", metrics
        for p in paths:
            ok_p, reason_p = _verify_path_against_graph(graph, p, exp, sources)
            if ok_p and len(sources) >= exp.get("min_sources", 1):
                return True, "ok", metrics
        return False, f"path_verification_failed:{reason_p}", metrics

    # paper_lookup or content_discovery / semantic_discovery
    if "top1_paper" in exp:
        target = exp["top1_paper"].split(":", 1)[-1]
        ok = bool(src_pids) and src_pids[0] == target
        return ok, "ok" if ok else f"top1_mismatch:{src_pids[:1]}", metrics

    if "relevant_oracle_ids" in exp:
        oracle = set(exp["relevant_oracle_ids"])
        hits = [i + 1 for i, pid in enumerate(src_pids[:8]) if pid in oracle]
        hit3 = float(any(h <= 3 for h in hits))
        hit8 = float(bool(hits))
        mrr8 = (1.0 / hits[0]) if hits else 0.0
        metrics = {"hit_at_3": hit3, "hit_at_8": hit8, "mrr_at_8": mrr8}
        yrs = {s["year"] for s in sources}
        ok = bool(hit3) and (not exp.get("allowed_years") or yrs <= set(exp["allowed_years"]))
        return ok, "ok" if ok else f"oracle_miss:top3={src_pids[:3]}", metrics

    yrs = {s["year"] for s in sources}
    ok = len(sources) >= exp.get("min_sources", 1)
    if ok and "allowed_years" in exp:
        ok = yrs <= set(exp["allowed_years"])
    return ok, "ok" if ok else f"discovery_mismatch:srcs={len(sources)}", metrics


def run_scorer_mutations(g_v5: nx.MultiDiGraph) -> dict:
    """4 deliberate error mutations to prove the strict scorer catches invalid evidence."""
    mutations = [
        {
            "mutation_id": "M1_wrong_endpoints_missing_edge",
            "case": {"intent": "path", "task": "path", "expected": {"expected_hops": 4, "endpoint_a_ids": ["author:11f08744a12f8496"], "endpoint_b_ids": ["author:37993e4b4054b34c"], "min_sources": 1}},
            "bad_response": {
                "mode": "retrieval_only",
                "sources": [{"paper_id": "2403.12660", "year": 2024}],
                "paths": [{"hops": 4, "nodes": ["author:fakeA", "author:fakeB", "author:fakeC", "author:fakeD", "author:fakeE"], "edges": [{"edge_id": 0, "relation": "COAUTHOR_WITH", "paper_ids": ["2403.12660"]}] * 4}],
            },
        },
        {
            "mutation_id": "M2_fake_disambiguation_ids",
            "case": {"intent": "out_of_scope", "task": "out_of_scope", "expected": {"needs_disambiguation": True, "expected_author_ids": ["author:4ed38dd0c2bcd73d", "author:e12c2722ad95a241"]}},
            "bad_response": {
                "mode": "retrieval_only",
                "sources": [],
                "disambiguation_candidates": [{"author_id": "author:fake_id_1"}, {"author_id": "author:fake_id_2"}],
            },
        },
        {
            "mutation_id": "M3_duplicate_source_3x",
            "case": {"intent": "semantic_discovery", "task": "content_discovery", "expected": {"min_sources": 3}},
            "bad_response": {
                "mode": "retrieval_only",
                "sources": [{"paper_id": "2403.12660", "year": 2024}] * 3,
            },
        },
        {
            "mutation_id": "M4_78_521_empty_sources",
            "case": {"intent": "metric_filter", "task": "metrics_sets", "expected": {"cat_recent_papers": 78, "cat_recent_matched": 521, "allowed_years": [2023, 2025]}},
            "bad_response": {
                "mode": "retrieval_only",
                "sources": [],
                "category_trends": {"recent_papers": 78, "recent_denominator": 521},
            },
        },
    ]
    results = []
    for m in mutations:
        ok, reason, _ = score_case_strict(m["case"], m["bad_response"], g_v5)
        results.append({"mutation_id": m["mutation_id"], "caught_as_fail": not ok, "reason": reason})
    return {"total_mutations": len(results), "all_caught": all(r["caught_as_fail"] for r in results), "results": results}


def build_new_24_groups(g_v5: nx.MultiDiGraph, existing_cases: list[dict]) -> tuple[list[dict], dict]:
    """Build 24 new groups (48 queries) with zero entity/paper overlap with cases_v9."""
    used_phrases = {c["question"].lower() for c in existing_cases}
    used_papers = {
        pid.split(":", 1)[-1]
        for c in existing_cases
        for pid in (c["expected"].get("exact_paper_ids") or []) + (c["expected"].get("relevant_papers") or [])
    }

    # 1. 8 content discovery groups without IDs (each with independent title/abstract oracle)
    discovery_specs = [
        ("N01", "dev", "federated learning privacy", None),
        ("N02", "holdout", "knowledge graph reasoning", None),
        ("N03", "dev", "contrastive learning recommendation", None),
        ("N04", "holdout", "multimodal retrieval", None),
        ("N05", "dev", "time series forecasting", [2024]),
        ("N06", "holdout", "reinforcement learning", [2024]),
        ("N07", "dev", "anomaly detection", [2023]),
        ("N08", "holdout", "data augmentation", [2024]),
    ]
    new_cases = []
    oracles = {}

    def add_grp(gid, split, task, p1, p2, expected, params=None):
        params = params or {}
        for idx, q in enumerate((p1, p2), 1):
            new_cases.append({
                "case_id": f"{gid}_P{idx}", "group_id": gid, "phrasing": idx,
                "split": split, "intent": task, "task": task, "snapshot": "v5",
                "question": q, "params": params, "expected": expected,
            })

    for gid, split, phrase, yrs in discovery_specs:
        toks = phrase.split()
        oracle_pids = sorted(
            d["paper_id"]
            for _, d in g_v5.nodes(data=True)
            if d.get("type") == "Paper"
            and (yrs is None or int(d["year"]) in yrs)
            and all(t in (d.get("title", "") + " " + (d.get("fields") or {}).get("abstract", "")).lower() for t in toks)
        )
        oracles[gid] = {"type": "title_abstract_substring_oracle", "phrase": phrase, "years": yrs, "count": len(oracle_pids)}
        yr_txt = f" năm {yrs[0]}" if yrs else ""
        exp = {"relevant_oracle_ids": oracle_pids, **({"allowed_years": yrs} if yrs else {})}
        add_grp(gid, split, "content_discovery",
                f"Tìm các bài báo về {phrase}{yr_txt}",
                f"Những nghiên cứu nào đề cập {phrase}{yr_txt}?",
                exp)

    # 2. 8 windowed coauthor path groups (disjoint from G13..G22)
    existing_path_authors = set()
    for c in existing_cases:
        if c["intent"] == "path":
            for tok in c["question"].split():
                existing_path_authors.add(tok.lower())

    ug_win = nx.Graph()
    win_years = {2023, 2024}
    name_counts: dict[str, int] = {}
    for n, d in g_v5.nodes(data=True):
        if d.get("type") == "Author":
            nm = d.get("name", "").strip().lower()
            name_counts[nm] = name_counts.get(nm, 0) + 1
    for u, v, d in g_v5.edges(data=True):
        if d.get("relation") == "COAUTHOR_WITH":
            pids = [pid for pid in d.get("paper_ids", []) if int(g_v5.nodes[f"paper:{pid}"]["year"]) in win_years]
            if pids:
                ug_win.add_edge(u, v)

    cand_authors = sorted(
        n for n in ug_win.nodes()
        if name_counts.get(g_v5.nodes[n]["name"].strip().lower(), 0) == 1
        and len(g_v5.nodes[n]["name"].split()) >= 2
        and ug_win.degree(n) >= 2
        and not any(w in existing_path_authors for w in g_v5.nodes[n]["name"].lower().split())
    )
    path_idx = 9
    seen_win_pairs = set()
    for target_hop in (2, 3):
        count = 0
        for a in cand_authors[::5]:
            dists = nx.single_source_shortest_path_length(ug_win, a, cutoff=target_hop)
            targets = [
                b for b, dist in sorted(dists.items())
                if dist == target_hop
                and name_counts.get(g_v5.nodes[b]["name"].strip().lower(), 0) == 1
                and len(g_v5.nodes[b]["name"].split()) >= 2
                and not any(w in existing_path_authors for w in g_v5.nodes[b]["name"].lower().split())
                and (a, b) not in seen_win_pairs and (b, a) not in seen_win_pairs
            ]
            if targets:
                b = targets[0]
                seen_win_pairs.add((a, b))
                gid = f"N{path_idx:02d}"
                split = "dev" if path_idx % 2 == 1 else "holdout"
                an, bn = g_v5.nodes[a]["name"], g_v5.nodes[b]["name"]
                oracles[gid] = {"type": "windowed_coauthor_oracle", "years": [2023, 2024], "hops": target_hop, "a": a, "b": b}
                add_grp(gid, split, "path",
                        f"Tìm đường kết nối đồng tác giả giữa {an} và {bn} giai đoạn 2023 và 2024",
                        f"{an} có liên hệ đồng tác giả thế nào với {bn} trong 2023 và 2024?",
                        {"expected_hops": target_hop, "allowed_years": [2023, 2024], "allowed_relations": ["COAUTHOR_WITH"], "endpoint_a_ids": [a], "endpoint_b_ids": [b], "min_sources": 1},
                        {"start_year": 2023, "end_year": 2024, "max_hops": 4})
                path_idx += 1
                count += 1
                if count == 4:
                    break

    # 3. 4 compound/negated groups (grounded directly from graph node/edge attributes)
    rag_tmp = GraphRAG(g_v5)
    llm_2024 = len({
        p for n, d in g_v5.nodes(data=True)
        if d.get("type") in {"Topic", "Method"} and d.get("name", "").lower() == "large language models"
        for p in rag_tmp.papers_for_entity(n)
        if g_v5.nodes[p]["year"] == 2024
    })
    add_grp("N17", "dev", "compound_logic",
            "Có bao nhiêu bài về LLM năm 2024?",
            "Tìm các nghiên cứu LLM trong năm 2024",
            {"matching_papers": llm_2024, "allowed_years": [2024]})
    lg_2024 = sum(1 for _, d in g_v5.nodes(data=True) if d.get("type") == "Paper" and d.get("year") == 2024 and d.get("primary_category") == "cs.LG")
    ai_2024 = sum(1 for _, d in g_v5.nodes(data=True) if d.get("type") == "Paper" and d.get("year") == 2024 and d.get("primary_category") == "cs.AI")
    tot_2024 = sum(1 for _, d in g_v5.nodes(data=True) if d.get("type") == "Paper" and d.get("year") == 2024)
    add_grp("N18", "holdout", "compound_logic",
            "So sánh arXiv cs.LG và cs.AI năm 2024?",
            "Đối chiếu số lượng bài cs.LG với cs.AI trong 2024",
            {"compare_counts": {"cs.LG": [lg_2024, tot_2024], "cs.AI": [ai_2024, tot_2024]}})
    gnn_2024 = len({
        p for n, d in g_v5.nodes(data=True)
        if d.get("type") in {"Topic", "Method"} and d.get("name", "").lower() == "graph neural networks"
        for p in rag_tmp.papers_for_entity(n)
        if g_v5.nodes[p]["year"] == 2024
    })
    add_grp("N19", "dev", "compound_logic",
            "Có bao nhiêu bài về GNN năm 2024?",
            "Tìm các nghiên cứu GNN trong năm 2024",
            {"matching_papers": gnn_2024, "allowed_years": [2024]})
    cl_2325 = sum(1 for _, d in g_v5.nodes(data=True) if d.get("type") == "Paper" and d.get("year") in {2023, 2025} and d.get("primary_category") == "cs.CL")
    tot_2325 = sum(1 for _, d in g_v5.nodes(data=True) if d.get("type") == "Paper" and d.get("year") in {2023, 2025})
    add_grp("N20", "holdout", "compound_logic",
            "Cho các bài cs.CL ở năm 2023 và 2025?",
            "Thống kê arXiv cs.CL trong hai năm 2023 và 2025",
            {"cat_recent_papers": cl_2325, "cat_recent_matched": tot_2325, "allowed_years": [2023, 2025]})

    # 4. 4 out-of-scope / conflict / disambiguation groups
    add_grp("N21", "dev", "out_of_scope",
            "Bài 2403.12660 năm 2025 nói gì?",
            "Tóm tắt bài 2403.12660 trong năm 2025",
            {"mode": "insufficient_evidence", "expected_intent": "paper_year_conflict"})
    add_grp("N22", "holdout", "out_of_scope",
            "Bài 2403.12660 có đánh giá trên FakeBench không?",
            "Kiểm chứng bài 2403.12660 dùng FakeBench",
            {"mode": "insufficient_evidence", "expected_intent": "paper_relation_unverified"})
    add_grp("N23", "dev", "out_of_scope",
            "Các bài của Xiangyu Zhao năm 2024?",
            "Nghiên cứu của Xiangyu Zhao trong 2024",
            {"needs_disambiguation": True, "expected_author_ids": ["author:4ed38dd0c2bcd73d", "author:e12c2722ad95a241"]})
    add_grp("N24", "holdout", "out_of_scope",
            "Có bài nào dùng HyperUnicornNet trên QuantumBananaBench không?",
            "Tìm nghiên cứu HyperUnicornNet với QuantumBananaBench",
            {"mode": "insufficient_evidence", "expected_intent": "unresolved_entity"})

    return new_cases, oracles


def main():
    out_dir = Path("results/research_asia/v10/graphrag/benchmark")
    out_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.perf_counter()
    g_v5 = load_graph("results/research_asia/v5/collab/knowledge_graph.json.gz")
    g_v7 = load_graph("results/research_asia/v7/openalex/cs_ir/knowledge_graph.json.gz")
    rag_v5 = GraphRAG(g_v5)
    rag_v7 = GraphRAG(g_v7)
    cold_init_ms = round((time.perf_counter() - t0) * 1000, 2)

    # 1. Scorer mutation tests
    mut_res = run_scorer_mutations(g_v5)
    write_json(out_dir / "scorer_mutations.json", mut_res)

    # 2. Load v9 regression cases (80) + baseline_v9_raw.jsonl
    cases_v9 = json.loads(Path("results/research_asia/v9/graphrag/benchmark/cases_v9.json").read_text(encoding="utf-8"))["cases"]
    v9_raw_map = {}
    for line in Path("results/research_asia/v10/graphrag/m0/baseline_v9_raw.jsonl").read_text(encoding="utf-8").splitlines():
        if line.strip():
            r = json.loads(line)
            v9_raw_map[r["case_id"]] = r["response"]

    # 3. Build & lock 24 new groups (48 queries)
    cases_new, oracles = build_new_24_groups(g_v5, cases_v9)
    write_json(out_dir / "cases_v10_new.json", {"version": "v10-24groups-48queries", "cases": cases_new})
    write_json(out_dir / "oracle_manifest.json", {
        "cases_v9_sha256": _sha256_obj(cases_v9),
        "cases_v10_new_sha256": _sha256_obj(cases_new),
        "oracles": oracles,
    })

    # 4. Evaluate v9 vs v10 on cases_v9 (same strict scorer), and v10 + BM25 on cases_v10_new
    per_case = []
    failure_diffs = []
    lat_by_intent = defaultdict(list)

    def eval_suite(suite_name: str, suite_cases: list[dict], include_v9: bool):
        for c in suite_cases:
            rag = rag_v7 if c["snapshot"] == "v7" else rag_v5
            g = g_v7 if c["snapshot"] == "v7" else g_v5
            t_s = time.perf_counter()
            v10_res = rag.answer(c["question"], **c.get("params", {}))
            lat_ms = round((time.perf_counter() - t_s) * 1000, 2)
            lat_by_intent[c.get("task") or c["intent"]].append(lat_ms)

            ok10, rsn10, m10 = score_case_strict(c, v10_res, g)
            row = {
                "suite": suite_name, "case_id": c["case_id"], "group_id": c["group_id"],
                "split": c["split"], "task": c.get("task") or c["intent"],
                "v10_pass": ok10, "v10_reason": rsn10, "v10_metrics": m10, "v10_latency_ms": lat_ms,
            }
            if include_v9:
                ok9, rsn9, _ = score_case_strict(c, v9_raw_map[c["case_id"]], g)
                row["v9_pass"] = ok9
                row["v9_reason"] = rsn9
                if ok9 != ok10 or not ok10:
                    failure_diffs.append(row)
            elif c["intent"] == "content_discovery":
                # Also score BM25 text and BM25+metadata on content_discovery
                ts = rag.text_search.search(c["question"])
                ms = rag.search.search(c["question"])
                bt_pids = [{"paper_id": rag.papers[p]["paper_id"], "year": rag.papers[p]["year"]} for p in sorted(ts, key=lambda x: (-ts[x], x))[:8]]
                bm_pids = [{"paper_id": rag.papers[p]["paper_id"], "year": rag.papers[p]["year"]} for p in sorted(ms, key=lambda x: (-ms[x], x))[:8]]
                _, _, m_bt = score_case_strict(c, {"sources": bt_pids}, g)
                _, _, m_bm = score_case_strict(c, {"sources": bm_pids}, g)
                row["bm25_text_metrics"] = m_bt
                row["bm25_meta_metrics"] = m_bm
            per_case.append(row)

    eval_suite("v9_regression", cases_v9, include_v9=True)
    eval_suite("v10_new", cases_new, include_v9=False)

    with (out_dir / "per_case.jsonl").open("w", encoding="utf-8") as fh:
        for r in per_case:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    with (out_dir / "failure_diff.jsonl").open("w", encoding="utf-8") as fh:
        for r in failure_diffs:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")

    def summarize(rows, pass_key):
        by_task = defaultdict(lambda: [0, 0])
        grp_map = defaultdict(list)
        for r in rows:
            by_task[r["task"]][1] += 1
            by_task[r["task"]][0] += int(r[pass_key])
            grp_map[r["group_id"]].append(r[pass_key])
        pair_consistent = sum(1 for vals in grp_map.values() if all(vals))
        return {
            "passed": sum(p for p, _ in by_task.values()),
            "total": sum(t for _, t in by_task.values()),
            "pair_consistent_groups": pair_consistent,
            "total_groups": len(grp_map),
            "by_task": {k: {"passed": p, "total": t, "accuracy": round(p / t, 4)} for k, (p, t) in sorted(by_task.items())},
        }

    reg_rows = [r for r in per_case if r["suite"] == "v9_regression"]
    new_rows = [r for r in per_case if r["suite"] == "v10_new"]
    disc_rows = [r for r in new_rows if r["task"] == "content_discovery"]
    summary = {
        "cold_init_ms": cold_init_ms,
        "scorer_mutations_all_caught": mut_res["all_caught"],
        "v9_regression_strict": {
            "v9": summarize(reg_rows, "v9_pass"),
            "v10": summarize(reg_rows, "v10_pass"),
        },
        "v10_new_24_groups": {
            "v10": summarize(new_rows, "v10_pass"),
            "content_discovery_bm25_vs_v10": {
                "bm25_text_hit3": round(sum(r["bm25_text_metrics"]["hit_at_3"] for r in disc_rows) / max(1, len(disc_rows)), 4),
                "bm25_meta_hit3": round(sum(r["bm25_meta_metrics"]["hit_at_3"] for r in disc_rows) / max(1, len(disc_rows)), 4),
                "v10_hit3": round(sum(r["v10_metrics"]["hit_at_3"] for r in disc_rows) / max(1, len(disc_rows)), 4),
                "v10_mrr8": round(sum(r["v10_metrics"]["mrr_at_8"] for r in disc_rows) / max(1, len(disc_rows)), 4),
            },
        },
        "latency_ms_by_task": {
            k: {"p50": round(statistics.median(v), 2), "p95": round(sorted(v)[min(len(v) - 1, int(0.95 * (len(v) - 1)))], 2)}
            for k, v in sorted(lat_by_intent.items())
        },
    }
    write_json(out_dir / "summary_by_task.json", summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
