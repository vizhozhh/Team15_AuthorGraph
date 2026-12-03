"""M2 v11 benchmark: strengthened path/edge verifier, 7 mutation tests, oracle errata, fair BM25, and v10 vs v11 diff."""
from __future__ import annotations

import argparse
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
    if exp.get("expected_hops") is not None and path.get("hops") != exp.get("expected_hops"):
        return False, f"hop_mismatch:{path.get('hops')}!={exp.get('expected_hops')}"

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
        direction = edge.get("direction")
        if not eid:
            return False, "missing_edge_id"
        if direction not in {"out", "in"}:
            return False, f"missing_or_invalid_direction:{direction}"
        if req_rels and rel not in req_rels:
            return False, f"disallowed_relation:{rel}"

        # Direction-checked edge lookup in MultiDiGraph
        if direction == "out":
            edata = graph.get_edge_data(u, v, default={})
        else:
            edata = graph.get_edge_data(v, u, default={})
        matched_graph_edge = edata.get(eid)
        if not matched_graph_edge or matched_graph_edge.get("relation") != rel:
            return False, f"edge_id_or_direction_mismatch:{eid}/{direction}"

        epids = edge.get("paper_ids") or []
        actual_edge_pids = set(matched_graph_edge.get("paper_ids") or [])
        if rel != "MEMBER_OF":
            if not epids:
                return False, f"empty_edge_paper_ids:{eid}"
            for pid in epids:
                if actual_edge_pids and pid not in actual_edge_pids:
                    return False, f"paper_id_not_on_graph_edge:{pid}"
                pnode = f"paper:{pid}"
                if pnode not in graph.nodes:
                    return False, f"missing_paper_node:{pid}"
                if allowed_years and int(graph.nodes[pnode]["year"]) not in allowed_years:
                    return False, f"edge_year_violation:{pid}"
            witness_pids.update(epids)

    src_pids = [s.get("paper_id") for s in sources if s.get("paper_id")]
    if len(src_pids) != len(set(src_pids)):
        return False, "duplicate_source_paper_ids"
    if not witness_pids <= set(src_pids):
        return False, "missing_witness_in_sources"
    return True, "ok"


def score_case_v11(case: dict, res: dict, graph: nx.MultiDiGraph) -> tuple[bool, str, dict]:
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
        ok = (got_ids == exp_ids) if exp_ids else (len(cands) >= exp.get("disambig_count", 2) and all(a in graph for a in got_ids))
        return ok, "ok" if ok else f"disambig_mismatch:{sorted(got_ids)}", metrics

    if exp.get("mode") == "insufficient_evidence":
        ok = res.get("mode") == "insufficient_evidence" and res.get("matching_papers", 0) == 0 and len(sources) == 0
        if ok and exp.get("expected_intent"):
            ok = (res.get("query_plan") or {}).get("intent") == exp["expected_intent"]
        return ok, "ok" if ok else f"expected_insufficient_got:{res.get('mode')}/{res.get('matching_papers')}", metrics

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
            return ok, "ok" if ok else f"compare_mismatch:{got}", metrics
        if "cat_recent_papers" in exp:
            ct = res.get("category_trends") or {}
            yrs = {s["year"] for s in sources}
            ok = (
                ct.get("recent_papers") == exp["cat_recent_papers"]
                and ct.get("recent_denominator") == exp["cat_recent_matched"]
                and len(sources) > 0
                and yrs <= set(exp["allowed_years"])
            )
            return ok, "ok" if ok else f"cat_mismatch:{ct.get('recent_papers')}/{ct.get('recent_denominator')}", metrics
        if "matching_papers" in exp:
            mp = res.get("matching_papers")
            yrs = {s["year"] for s in sources}
            ok = mp == exp["matching_papers"] and (mp == 0 or len(sources) > 0)
            if ok and "allowed_years" in exp:
                ok = yrs <= set(exp["allowed_years"])
            if ok and "exact_paper_ids" in exp:
                ok = {s["paper_node"] for s in sources} == set(exp["exact_paper_ids"])
            return ok, "ok" if ok else f"match_mismatch:{mp}", metrics
        ok = len(sources) >= exp.get("min_sources", 1) and res.get("mode") != "insufficient_evidence"
        return ok, "ok" if ok else "empty_trend", metrics

    if task == "path":
        paths = res.get("paths") or []
        if not paths:
            return False, "no_paths_returned", metrics
        # Release gate: ALL displayed paths must verify!
        for idx, p in enumerate(paths):
            ok_p, reason_p = _verify_path_against_graph(graph, p, exp, sources)
            if not ok_p:
                return False, f"path_{idx}_failed:{reason_p}", metrics
        if len(sources) < exp.get("min_sources", 1):
            return False, "too_few_sources", metrics
        return True, "ok", metrics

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
    return ok, "ok" if ok else "discovery_mismatch", metrics


def run_v11_mutations(g_v5: nx.MultiDiGraph, rag_v5: GraphRAG) -> dict:
    """Run v10 4 mutations + 3 new v11 path/edge/direction mutations (7 total)."""
    # Get a real valid path from N09_P1
    real_cases = json.loads(Path("results/research_asia/v10/graphrag/benchmark/cases_v10_new.json").read_text())["cases"]
    n09 = next(c for c in real_cases if c["case_id"] == "N09_P1")
    real_res = rag_v5.answer(n09["question"], **n09.get("params", {}))
    real_path = real_res["paths"][0]
    real_sources = real_res["sources"]

    # M5: Replace edge paper_id with 2301.04850 (same year 2023, in sources, NOT on the graph edge)
    bad_pid_path = json.loads(json.dumps(real_path))
    bad_pid_path["edges"][0]["paper_ids"] = ["2301.04850"]
    bad_pid_sources = real_sources + [{"paper_id": "2301.04850", "year": 2023}]

    # M6: Flip direction field on edge 0
    flipped_dir_path = json.loads(json.dumps(real_path))
    flipped_dir_path["edges"][0]["direction"] = "in" if flipped_dir_path["edges"][0]["direction"] == "out" else "out"

    mutations = [
        ("M1_wrong_endpoints_missing_edge",
         {"intent": "path", "task": "path", "expected": {"expected_hops": 4, "endpoint_a_ids": ["author:11f08744a12f8496"], "endpoint_b_ids": ["author:37993e4b4054b34c"], "min_sources": 1}},
         {"mode": "retrieval_only", "sources": [{"paper_id": "2403.12660", "year": 2024}], "paths": [{"hops": 4, "nodes": ["author:fakeA", "author:fakeB", "author:fakeC", "author:fakeD", "author:fakeE"], "edges": [{"edge_id": 0, "direction": "out", "relation": "COAUTHOR_WITH", "paper_ids": ["2403.12660"]}] * 4}]}),
        ("M2_fake_disambiguation_ids",
         {"intent": "out_of_scope", "task": "out_of_scope", "expected": {"needs_disambiguation": True, "expected_author_ids": ["author:4ed38dd0c2bcd73d", "author:e12c2722ad95a241"]}},
         {"mode": "retrieval_only", "sources": [], "disambiguation_candidates": [{"author_id": "author:fake_1"}, {"author_id": "author:fake_2"}]}),
        ("M3_duplicate_source_3x",
         {"intent": "content_discovery", "task": "content_discovery", "expected": {"min_sources": 3}},
         {"mode": "retrieval_only", "sources": [{"paper_id": "2403.12660", "year": 2024}] * 3}),
        ("M4_78_521_empty_sources",
         {"intent": "metric_filter", "task": "metrics_sets", "expected": {"cat_recent_papers": 78, "cat_recent_matched": 521, "allowed_years": [2023, 2025]}},
         {"mode": "retrieval_only", "sources": [], "category_trends": {"recent_papers": 78, "recent_denominator": 521}}),
        ("M5_swapped_paper_2301_04850_not_on_edge", n09, {"mode": "retrieval_only", "sources": bad_pid_sources, "paths": [bad_pid_path]}),
        ("M6_flipped_edge_direction", n09, {"mode": "retrieval_only", "sources": real_sources, "paths": [flipped_dir_path]}),
        ("M7_mixed_valid_and_invalid_path", n09, {"mode": "retrieval_only", "sources": bad_pid_sources, "paths": [real_path, bad_pid_path]}),
    ]
    results = []
    for mid, case, bad_res in mutations:
        ok, reason, _ = score_case_v11(case, bad_res, g_v5)
        results.append({"mutation_id": mid, "caught_as_fail": not ok, "reason": reason})
    return {"total_mutations": len(results), "all_caught": all(r["caught_as_fail"] for r in results), "results": results}


def apply_oracle_errata(cases_v10: list[dict], g_v5: nx.MultiDiGraph) -> tuple[list[dict], list[dict]]:
    """Correct N17 (method:9c26adb26ee86916 -> 73) and N19 (method:2284455021c9d113 -> 47) directly from node edges."""
    errata = []
    corrected = json.loads(json.dumps(cases_v10))
    llm_2024 = sorted({u for u, _, d in g_v5.in_edges("method:9c26adb26ee86916", data=True) if g_v5.nodes[u].get("year") == 2024})
    gnn_2024 = sorted({u for u, _, d in g_v5.in_edges("method:2284455021c9d113", data=True) if g_v5.nodes[u].get("year") == 2024})
    for c in corrected:
        if c["group_id"] == "N17":
            errata.append({"case_id": c["case_id"], "old": c["expected"]["matching_papers"], "new": len(llm_2024), "source_node": "method:9c26adb26ee86916"})
            c["expected"]["matching_papers"] = len(llm_2024)
        elif c["group_id"] == "N19":
            errata.append({"case_id": c["case_id"], "old": c["expected"]["matching_papers"], "new": len(gnn_2024), "source_node": "method:2284455021c9d113"})
            c["expected"]["matching_papers"] = len(gnn_2024)
    # Add N25 true-zero case (year 2014 is outside 2015-2026 corpus)
    for idx, q in enumerate(("Có bao nhiêu bài về GNN năm 2014?", "Tìm các nghiên cứu GNN trong năm 2014"), 1):
        corrected.append({
            "case_id": f"N25_P{idx}", "group_id": "N25", "phrasing": idx,
            "split": "holdout", "intent": "compound_logic", "task": "compound_logic", "snapshot": "v5",
            "question": q, "params": {}, "expected": {"mode": "insufficient_evidence", "expected_intent": None},
        })
    return corrected, errata


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cases-v9", type=Path, default=Path("results/research_asia/v9/graphrag/benchmark/cases_v9.json"))
    parser.add_argument("--cases-v10", type=Path, default=Path("results/research_asia/v10/graphrag/benchmark/cases_v10_new.json"))
    parser.add_argument("--output", type=Path, default=Path("results/research_asia/v11/graphrag/benchmark"))
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)

    t0 = time.perf_counter()
    g_v5 = load_graph("results/research_asia/v5/collab/knowledge_graph.json.gz")
    g_v7 = load_graph("results/research_asia/v7/openalex/cs_ir/knowledge_graph.json.gz")
    rag_v5 = GraphRAG(g_v5)
    rag_v7 = GraphRAG(g_v7)
    cold_init_ms = round((time.perf_counter() - t0) * 1000, 2)

    # 1. 7 Mutation tests
    mut_res = run_v11_mutations(g_v5, rag_v5)
    write_json(args.output / "scorer_mutations.json", mut_res)

    # 2. Load v10 M0 raw responses
    v10_raw = {}
    for line in Path("results/research_asia/v11/graphrag/m0/baseline_v10_raw.jsonl").read_text(encoding="utf-8").splitlines():
        if line.strip():
            r = json.loads(line)
            v10_raw[(r["suite"], r["case_id"])] = r["response"]

    cases_v9 = json.loads(args.cases_v9.read_text(encoding="utf-8"))["cases"]
    cases_v10_orig = json.loads(args.cases_v10.read_text(encoding="utf-8"))["cases"]
    cases_v11_new, errata = apply_oracle_errata(cases_v10_orig, g_v5)

    with (args.output / "oracle_errata.jsonl").open("w", encoding="utf-8") as fh:
        for e in errata:
            fh.write(json.dumps(e, ensure_ascii=False) + "\n")
    write_json(args.output / "cases_v11_new.json", {"version": "v11-25groups-50queries", "cases": cases_v11_new})

    per_case = []
    before_after = []

    def eval_suite(suite_name: str, suite_cases: list[dict], check_v10: bool):
        for c in suite_cases:
            rag = rag_v7 if c["snapshot"] == "v7" else rag_v5
            g = g_v7 if c["snapshot"] == "v7" else g_v5
            v11_res = rag.answer(c["question"], **c.get("params", {}))
            ok11, rsn11, m11 = score_case_v11(c, v11_res, g)

            row = {
                "suite": suite_name, "case_id": c["case_id"], "group_id": c["group_id"],
                "split": c["split"], "task": c.get("task") or c["intent"],
                "v11_pass": ok11, "v11_reason": rsn11, "v11_metrics": m11,
            }
            if check_v10 and (suite_name, c["case_id"]) in v10_raw:
                ok10, rsn10, m10 = score_case_v11(c, v10_raw[(suite_name, c["case_id"])], g)
                row["v10_pass"] = ok10
                row["v10_reason"] = rsn10
                row["v10_metrics"] = m10
                if ok10 != ok11 or not ok11:
                    before_after.append(row)

            # Fair filtered BM25 comparison on content_discovery (same hard year filter + top_k=8)
            if row["task"] == "content_discovery":
                yrs = set(c["expected"].get("allowed_years") or [])
                ts = rag.text_search.search(c["question"])
                ms = rag.search.search(c["question"])
                filt_t = [p for p in sorted(ts, key=lambda x: (-ts[x], x)) if not yrs or rag.papers[p]["year"] in yrs][:8]
                filt_m = [p for p in sorted(ms, key=lambda x: (-ms[x], x)) if not yrs or rag.papers[p]["year"] in yrs][:8]
                _, _, m_bt = score_case_v11(c, {"sources": [{"paper_id": rag.papers[p]["paper_id"], "year": rag.papers[p]["year"]} for p in filt_t]}, g)
                _, _, m_bm = score_case_v11(c, {"sources": [{"paper_id": rag.papers[p]["paper_id"], "year": rag.papers[p]["year"]} for p in filt_m]}, g)
                row["bm25_text_filtered"] = m_bt
                row["bm25_concept_filtered"] = m_bm
            per_case.append(row)

    eval_suite("v9_regression", cases_v9, check_v10=True)
    eval_suite("v10_new", cases_v11_new, check_v10=True)

    with (args.output / "per_case.jsonl").open("w", encoding="utf-8") as fh:
        for r in per_case:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    with (args.output / "before_after.jsonl").open("w", encoding="utf-8") as fh:
        for r in before_after:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")

    def summarize(rows, pass_key):
        by_task = defaultdict(lambda: [0, 0])
        grp = defaultdict(list)
        for r in rows:
            if pass_key not in r:
                continue
            by_task[r["task"]][1] += 1
            by_task[r["task"]][0] += int(r[pass_key])
            grp[r["group_id"]].append(r[pass_key])
        return {
            "passed": sum(p for p, _ in by_task.values()),
            "total": sum(t for _, t in by_task.values()),
            "pair_consistent_groups": sum(1 for v in grp.values() if all(v)),
            "total_groups": len(grp),
            "by_task": {k: {"passed": p, "total": t, "accuracy": round(p / t, 4)} for k, (p, t) in sorted(by_task.items())},
        }

    reg_rows = [r for r in per_case if r["suite"] == "v9_regression"]
    new_rows_orig48 = [r for r in per_case if r["suite"] == "v10_new" and r["group_id"] != "N25"]
    new_rows_50 = [r for r in per_case if r["suite"] == "v10_new"]
    disc_rows = [r for r in new_rows_50 if r["task"] == "content_discovery"]

    summary = {
        "cold_init_ms": cold_init_ms,
        "scorer_mutations_all_caught": mut_res["all_caught"],
        "v9_regression_strict": {
            "v10": summarize(reg_rows, "v10_pass"),
            "v11": summarize(reg_rows, "v11_pass"),
        },
        "v10_new_errata_48": {
            "v10_on_errata_oracle": summarize(new_rows_orig48, "v10_pass"),
            "v11_on_errata_oracle": summarize(new_rows_orig48, "v11_pass"),
        },
        "v11_new_50_with_zero_case": summarize(new_rows_50, "v11_pass"),
        "content_discovery_fair_filtered": {
            "bm25_text_hit3": round(sum(r["bm25_text_filtered"]["hit_at_3"] for r in disc_rows) / max(1, len(disc_rows)), 4),
            "bm25_concept_hit3": round(sum(r["bm25_concept_filtered"]["hit_at_3"] for r in disc_rows) / max(1, len(disc_rows)), 4),
            "v11_hit3": round(sum(r["v11_metrics"]["hit_at_3"] for r in disc_rows) / max(1, len(disc_rows)), 4),
            "v11_mrr8": round(sum(r["v11_metrics"]["mrr_at_8"] for r in disc_rows) / max(1, len(disc_rows)), 4),
        },
    }
    write_json(args.output / "summary_by_task.json", summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
