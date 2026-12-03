"""P1 v12 benchmark: multi-condition G14/cohort scorer, 13 mutation tests, and v11 vs v12 evaluation."""
from __future__ import annotations

import argparse
import json
import time
from collections import defaultdict
from pathlib import Path

import networkx as nx

from research_graph.knowledge import load_graph
from research_graph.rag import GraphRAG
from research_graph.storage import write_json
from scripts.run_v11_benchmark import _verify_path_against_graph, run_v11_mutations, score_case_v11


def score_case_v12(case: dict, res: dict, graph: nx.MultiDiGraph) -> tuple[bool, str, dict]:
    """Strict v12 scorer enforcing multi-condition metric, work_id, cohort, community, and path checks."""
    ok, reason, metrics = score_case_v11(case, res, graph)
    if not ok:
        return ok, reason, metrics

    exp = case["expected"]
    sources = res.get("sources") or []

    # Multi-condition OpenAlex check (e.g. G14_P1: 44/55 + work_id + paths + community_1=15 + cohort membership)
    if "oa_recent_papers" in exp:
        oa = res.get("openalex_trends") or {}
        if oa.get("recent_papers") != exp["oa_recent_papers"] or (
            exp.get("oa_recent_matched") is not None and oa.get("recent_matched") != exp["oa_recent_matched"]
        ):
            return False, f"oa_ratio_mismatch:{oa.get('recent_papers')}/{oa.get('recent_matched')}", metrics
        valid_cohort = set(oa.get("recent_paper_ids") or [])
        for s in sources:
            if not s.get("work_id"):
                return False, f"missing_work_id:{s.get('paper_id')}", metrics
            if valid_cohort and s.get("paper_id") not in valid_cohort:
                return False, f"out_of_cohort_citation:{s.get('paper_id')}", metrics
            # Verify work_id matches actual graph edge
            pnode = f"paper:{s['paper_id']}"
            edge_wids = {d.get("work_id") for _, _, d in graph.out_edges(pnode, data=True) if d.get("relation") == "HAS_OPENALEX_TOPIC"}
            if edge_wids and s["work_id"] not in edge_wids:
                return False, f"swapped_work_id:{s['work_id']}", metrics
        if exp.get("expected_hops"):
            paths = res.get("paths") or []
            if not paths:
                return False, "missing_expected_paths", metrics
            for p in paths:
                if len(p.get("edges") or []) != p.get("hops"):
                    return False, "hops_len_edges_mismatch", metrics
                ok_p, r_p = _verify_path_against_graph(graph, p, {"expected_hops": exp["expected_hops"]}, sources)
                if not ok_p:
                    return False, f"oa_path_failed:{r_p}", metrics

    # Extra check: hops == len(edges) and edge source/target endpoints match path nodes on every path
    for p in res.get("paths") or []:
        nodes = p.get("nodes") or []
        edges = p.get("edges") or []
        if len(edges) != p.get("hops") or len(nodes) != len(edges) + 1:
            return False, "hops_len_edges_mismatch", metrics
        for u, v, edge in zip(nodes, nodes[1:], edges):
            if {edge.get("source"), edge.get("target")} != {u, v}:
                return False, f"corrupted_edge_endpoints:{edge.get('source')}->{edge.get('target')}!={u}/{v}", metrics

    # Verify OpenAlex cohort/work_id integrity whenever openalex_trends is present
    if res.get("openalex_trends"):
        oa = res["openalex_trends"]
        valid_cohort = set(oa.get("recent_paper_ids") or [])
        for s in sources:
            if valid_cohort and s.get("paper_id") not in valid_cohort:
                return False, f"out_of_cohort_citation:{s.get('paper_id')}", metrics
            pnode = f"paper:{s['paper_id']}"
            edge_wids = {d.get("work_id") for _, _, d in graph.out_edges(pnode, data=True) if d.get("relation") == "HAS_OPENALEX_TOPIC"}
            if edge_wids and s.get("work_id") not in edge_wids:
                return False, f"swapped_work_id:{s.get('work_id')}", metrics

    return True, "ok", metrics


def run_v12_mutations(g_v5: nx.MultiDiGraph, g_v7: nx.MultiDiGraph) -> dict:
    r5 = GraphRAG(g_v5)
    r7 = GraphRAG(g_v7)
    base_v11 = run_v11_mutations(g_v5, r5)
    results = list(base_v11["results"])

    cases_v9 = json.loads(Path("results/research_asia/v9/graphrag/benchmark/cases_v9.json").read_text())["cases"]
    g14 = json.loads(json.dumps(next(c for c in cases_v9 if c["case_id"] == "G14_P1")))
    g14["expected"].update({"oa_recent_papers": 44, "oa_recent_matched": 55, "community_1_papers": 15})
    g14_real = r7.answer(g14["question"], **g14.get("params", {}))

    # M8: 999/1 ratio
    m8 = json.loads(json.dumps(g14_real))
    m8["openalex_trends"]["recent_papers"] = 999
    m8["openalex_trends"]["recent_matched"] = 1

    # M9: Extra dummy source
    m9 = json.loads(json.dumps(g14_real))
    m9["sources"].append({"paper_id": "9999.99999", "year": 2024, "work_id": "W999"})

    # M10: Corrupted edge source
    m10 = json.loads(json.dumps(g14_real))
    m10["paths"][0]["edges"][0]["source"] = "paper:0000.00000"

    # M11: Truncated 1-edge path claiming hops=3
    m11 = json.loads(json.dumps(g14_real))
    m11["paths"][0]["edges"] = m11["paths"][0]["edges"][:1]
    m11["paths"][0]["hops"] = 3

    # M12: Swapped work_id
    m12 = json.loads(json.dumps(g14_real))
    m12["sources"][0]["work_id"] = "https://openalex.org/W0000000000"

    # M13: Out-of-cohort citation (2024 paper not in cs.IR T10203)
    m13 = json.loads(json.dumps(g14_real))
    m13["sources"][0]["paper_id"] = "2401.00001"

    for mid, bad in [
        ("M8_tampered_999_1_ratio", m8),
        ("M9_extra_dummy_source", m9),
        ("M10_corrupted_edge_source", m10),
        ("M11_truncated_1edge_claims_3hops", m11),
        ("M12_swapped_work_id", m12),
        ("M13_out_of_cohort_citation", m13),
    ]:
        ok, reason, _ = score_case_v12(g14, bad, g_v7)
        results.append({"mutation_id": mid, "caught_as_fail": not ok, "reason": reason})

    ok_orig, r_orig, _ = score_case_v12(g14, g14_real, g_v7)
    return {
        "total_mutations": len(results),
        "all_caught": all(r["caught_as_fail"] for r in results),
        "g14_original_valid": ok_orig,
        "g14_original_reason": r_orig,
        "results": results,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("results/research_asia/v12/graphrag/benchmark"))
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)

    t0 = time.perf_counter()
    g_v5 = load_graph("results/research_asia/v5/collab/knowledge_graph.json.gz")
    g_v7 = load_graph("results/research_asia/v7/openalex/cs_ir/knowledge_graph.json.gz")
    rag_v5 = GraphRAG(g_v5)
    rag_v7 = GraphRAG(g_v7)
    cold_ms = round((time.perf_counter() - t0) * 1000, 2)

    mut_res = run_v12_mutations(g_v5, g_v7)
    write_json(args.output / "scorer_mutations.json", mut_res)

    cases_v9 = json.loads(Path("results/research_asia/v9/graphrag/benchmark/cases_v9.json").read_text())["cases"]
    cases_v11 = json.loads(Path("results/research_asia/v11/graphrag/benchmark/cases_v11_new.json").read_text())["cases"]

    per_case = []
    for suite_name, cases in (("v9_regression", cases_v9), ("v11_new_50", cases_v11)):
        for c in cases:
            rag = rag_v7 if c["snapshot"] == "v7" else rag_v5
            g = g_v7 if c["snapshot"] == "v7" else g_v5
            res = rag.answer(c["question"], **c.get("params", {}))
            ok, reason, _ = score_case_v12(c, res, g)
            per_case.append({
                "suite": suite_name, "case_id": c["case_id"], "group_id": c["group_id"],
                "task": c.get("task") or c["intent"], "v12_pass": ok, "v12_reason": reason,
            })

    with (args.output / "per_case.jsonl").open("w", encoding="utf-8") as fh:
        for r in per_case:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")

    def summarize(rows):
        by_task = defaultdict(lambda: [0, 0])
        grp = defaultdict(list)
        for r in rows:
            by_task[r["task"]][1] += 1
            by_task[r["task"]][0] += int(r["v12_pass"])
            grp[r["group_id"]].append(r["v12_pass"])
        return {
            "passed": sum(p for p, _ in by_task.values()),
            "total": sum(t for _, t in by_task.values()),
            "pair_consistent_groups": sum(1 for v in grp.values() if all(v)),
            "total_groups": len(grp),
            "by_task": {k: {"passed": p, "total": t, "accuracy": round(p / t, 4)} for k, (p, t) in sorted(by_task.items())},
        }

    summary = {
        "cold_init_ms": cold_ms,
        "scorer_mutations_all_caught": mut_res["all_caught"],
        "g14_original_valid": mut_res["g14_original_valid"],
        "v9_regression_80": summarize([r for r in per_case if r["suite"] == "v9_regression"]),
        "v11_new_50": summarize([r for r in per_case if r["suite"] == "v11_new_50"]),
    }
    write_json(args.output / "summary_by_task.json", summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
