"""M2 offline benchmark: BM25 text, BM25 + metadata, GraphRAG v8 (from M0), and GraphRAG v9."""
from __future__ import annotations

import json
import statistics
import time
from collections import defaultdict
from pathlib import Path

from research_graph.knowledge import load_graph
from research_graph.rag import BM25, GraphRAG


def _score_case(case: dict, res: dict, system: str) -> tuple[bool, str]:
    exp = case["expected"]
    intent = case["intent"]

    if system in {"bm25_text", "bm25_meta"}:
        # Pure BM25 baselines cannot compute graph metrics, multi-hop paths, comparisons, or abstain cleanly on collisions
        if intent in {"metric_filter", "path"}:
            return False, "bm25_no_graph_or_metric_aggregation"
        if intent == "out_of_scope":
            return res.get("matching_papers", 0) == 0 and not exp.get("needs_disambiguation"), "bm25_false_positive_or_no_disambig"
        # semantic_discovery
        sids = [s.get("paper_id") for s in res.get("sources", [])]
        if "top1_paper" in exp:
            target = exp["top1_paper"].split(":", 1)[-1]
            ok = bool(sids) and sids[0] == target
            return ok, "ok" if ok else f"top1_mismatch:{sids[:1]}"
        ok = len(sids) >= exp.get("min_sources", 1)
        return ok, "ok" if ok else "too_few_sources"

    # GraphRAG v8 / v9 evaluation
    if exp.get("needs_disambiguation"):
        cands = res.get("disambiguation_candidates") or []
        ok = len(cands) >= exp.get("disambig_count", 2)
        return ok, "ok" if ok else f"missing_disambiguation:{len(cands)}"

    if exp.get("mode") == "insufficient_evidence":
        ok = res.get("mode") == "insufficient_evidence" and res.get("matching_papers", 0) == 0 and len(res.get("sources", [])) <= exp.get("max_sources", 0)
        return ok, "ok" if ok else f"expected_insufficient_got:{res.get('mode')}/{res.get('matching_papers')}"

    if intent == "metric_filter":
        if "oa_recent_papers" in exp:
            oa_r = res.get("oa_recent") if system == "graphrag_v8" else (res.get("openalex_trends") or {}).get("recent_papers")
            oa_m = res.get("oa_matched") if system == "graphrag_v8" else (res.get("openalex_trends") or {}).get("recent_matched")
            ok = oa_r == exp["oa_recent_papers"] and (exp.get("oa_recent_matched") is None or oa_m == exp["oa_recent_matched"])
            if ok and "community_1_papers" in exp and system == "graphrag_v9":
                c1 = next((g for g in res.get("groups", []) if str(g["community_id"]) == "1"), {})
                ok = c1.get("relevant_papers") == exp["community_1_papers"]
            return ok, "ok" if ok else f"oa_mismatch:{oa_r}/{oa_m}"
        if "compare_counts" in exp:
            comps = res.get("comparisons") or []
            got = {}
            for row in comps:
                if "category_code" in row:
                    got[row["category_code"]] = [row.get("recent_papers"), row.get("recent_denominator")]
                elif "topic_id" in row:
                    got[row["topic_id"]] = [row.get("recent_papers"), row.get("recent_matched")]
            ok = all(got.get(k) == v for k, v in exp["compare_counts"].items())
            return ok, "ok" if ok else f"compare_mismatch:{got}"
        if "cat_recent_papers" in exp:
            cr = res.get("cat_recent") if system == "graphrag_v8" else (res.get("category_trends") or {}).get("recent_papers")
            cm = res.get("cat_matched") if system == "graphrag_v8" else (res.get("category_trends") or {}).get("recent_denominator")
            yrs = set(res.get("source_years", [])) if system == "graphrag_v8" else {s["year"] for s in res.get("sources", [])}
            ok = cr == exp["cat_recent_papers"] and cm == exp["cat_recent_matched"] and yrs <= set(exp["allowed_years"])
            return ok, "ok" if ok else f"cat_mismatch:{cr}/{cm},yrs={sorted(yrs)}"
        if "matching_papers" in exp:
            mp = res.get("matching_papers")
            yrs = set(res.get("source_years", [])) if system == "graphrag_v8" else {s["year"] for s in res.get("sources", [])}
            ok = mp == exp["matching_papers"]
            if ok and "allowed_years" in exp:
                ok = yrs <= set(exp["allowed_years"])
            if ok and "exact_paper_ids" in exp:
                sids = res.get("source_ids", []) if system == "graphrag_v8" else [s["paper_node"] for s in res.get("sources", [])]
                ok = set(sids) == set(exp["exact_paper_ids"])
            return ok, "ok" if ok else f"match_mismatch:{mp},yrs={sorted(yrs)}"
        # Trend ranking
        if system == "graphrag_v8":
            ok = len(res.get("source_ids", [])) >= exp.get("min_sources", 1) and res.get("mode") != "insufficient_evidence"
        else:
            ok = len(res.get("sources", [])) >= exp.get("min_sources", 1) and res.get("mode") != "insufficient_evidence"
        return ok, "ok" if ok else "empty_trend"

    if intent == "path":
        hops = res.get("paths_hops", []) if system == "graphrag_v8" else [p.get("hops") for p in res.get("paths", [])]
        nsrc = len(res.get("source_ids", [])) if system == "graphrag_v8" else len(res.get("sources", []))
        ok = exp["expected_hops"] in hops and nsrc >= exp.get("min_sources", 1)
        return ok, "ok" if ok else f"path_mismatch:hops={hops},sources={nsrc}"

    # semantic_discovery
    sids = res.get("source_ids", []) if system == "graphrag_v8" else [s.get("paper_id") for s in res.get("sources", [])]
    if "top1_paper" in exp:
        target = exp["top1_paper"].split(":", 1)[-1]
        ok = bool(sids) and sids[0] == target
        return ok, "ok" if ok else f"top1_mismatch:{sids[:1]}"
    yrs = set(res.get("source_years", [])) if system == "graphrag_v8" else {s["year"] for s in res.get("sources", [])}
    ok = len(sids) >= exp.get("min_sources", 1)
    if ok and "allowed_years" in exp:
        ok = yrs <= set(exp["allowed_years"])
    if ok and "preserve_query_phrase" in exp and system == "graphrag_v9":
        # Verify discovery wasn't hijacked by category/openalex trend-only routing
        ok = res.get("query_plan", {}).get("intent") in {"document_discovery", "entity_intersection"}
    return ok, "ok" if ok else f"discovery_mismatch:{res.get('query_plan', {}).get('intent') if system == 'graphrag_v9' else 'v8'}"


def _percentile(vals: list[float], p: float) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    idx = min(len(s) - 1, max(0, int(round((p / 100.0) * (len(s) - 1)))))
    return round(s[idx], 2)


def main():
    out_dir = Path("results/research_asia/v9/graphrag/benchmark")
    cases_obj = json.loads((out_dir / "cases_v9.json").read_text(encoding="utf-8"))
    cases = cases_obj["cases"]

    v8_map = {}
    for line in Path("results/research_asia/v9/graphrag/m0/v8_benchmark_per_case.jsonl").read_text(encoding="utf-8").splitlines():
        if line.strip():
            row = json.loads(line)
            v8_map[row["case_id"]] = row

    t0 = time.perf_counter()
    g_v5 = load_graph("results/research_asia/v5/collab/knowledge_graph.json.gz")
    g_v7 = load_graph("results/research_asia/v7/openalex/cs_ir/knowledge_graph.json.gz")
    rag_v5 = GraphRAG(g_v5)
    rag_v7 = GraphRAG(g_v7)
    cold_init_ms = round((time.perf_counter() - t0) * 1000, 2)

    bm25_meta_v5 = BM25({
        n: f"{d.get('title','')} {d.get('year','')} {d.get('primary_category','')} " + " ".join(d.get("fields", {}).values())
        for n, d in rag_v5.papers.items()
    })

    per_case_rows = []
    v9_latencies = []
    failure_diffs = []
    agg = defaultdict(lambda: defaultdict(lambda: [0, 0]))  # system -> intent -> [pass, total]
    split_agg = defaultdict(lambda: defaultdict(lambda: [0, 0]))  # system -> split -> [pass, total]

    for c in cases:
        rag = rag_v7 if c["snapshot"] == "v7" else rag_v5
        q = c["question"]
        params = c.get("params", {})

        # 1. BM25 text
        t_scores = rag.text_search.search(q)
        top_t = [rag.papers[p]["paper_id"] for p in sorted(t_scores, key=lambda x: (-t_scores[x], x))[:8]]
        ok_bt, r_bt = _score_case(c, {"matching_papers": len(t_scores), "sources": [{"paper_id": pid} for pid in top_t]}, "bm25_text")

        # 2. BM25 + metadata
        m_scores = bm25_meta_v5.search(q) if c["snapshot"] == "v5" else rag.search.search(q)
        top_m = [rag.papers[p]["paper_id"] for p in sorted(m_scores, key=lambda x: (-m_scores[x], x))[:8]]
        ok_bm, r_bm = _score_case(c, {"matching_papers": len(m_scores), "sources": [{"paper_id": pid} for pid in top_m]}, "bm25_meta")

        # 3. GraphRAG v8 (from M0)
        ok_v8, r_v8 = _score_case(c, v8_map[c["case_id"]], "graphrag_v8")

        # 4. GraphRAG v9
        t_start = time.perf_counter()
        v9_res = rag.answer(q, **params)
        lat_ms = round((time.perf_counter() - t_start) * 1000, 2)
        v9_latencies.append(lat_ms)
        ok_v9, r_v9 = _score_case(c, v9_res, "graphrag_v9")

        for sys_name, ok in [("bm25_text", ok_bt), ("bm25_meta", ok_bm), ("graphrag_v8", ok_v8), ("graphrag_v9", ok_v9)]:
            agg[sys_name][c["intent"]][1] += 1
            agg[sys_name][c["intent"]][0] += int(ok)
            split_agg[sys_name][c["split"]][1] += 1
            split_agg[sys_name][c["split"]][0] += int(ok)

        row = {
            "case_id": c["case_id"],
            "group_id": c["group_id"],
            "intent": c["intent"],
            "split": c["split"],
            "bm25_text_pass": ok_bt,
            "bm25_meta_pass": ok_bm,
            "v8_pass": ok_v8,
            "v8_reason": r_v8,
            "v9_pass": ok_v9,
            "v9_reason": r_v9,
            "v9_latency_ms": lat_ms,
        }
        per_case_rows.append(row)
        if ok_v8 != ok_v9 or not ok_v9:
            failure_diffs.append(row)

    with (out_dir / "per_case.jsonl").open("w", encoding="utf-8") as fh:
        for r in per_case_rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    with (out_dir / "failure_diff.jsonl").open("w", encoding="utf-8") as fh:
        for r in failure_diffs:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")

    summary = {
        "total_groups": cases_obj["total_groups"],
        "total_queries": len(cases),
        "cold_init_ms": cold_init_ms,
        "v9_warm_p50_ms": _percentile(v9_latencies, 50),
        "v9_warm_p95_ms": _percentile(v9_latencies, 95),
        "by_system_intent": {
            sys_name: {
                intent: {"passed": p, "total": t, "accuracy": round(p / t, 4) if t else 0.0}
                for intent, (p, t) in sorted(intents.items())
            }
            for sys_name, intents in agg.items()
        },
        "by_system_split": {
            sys_name: {
                sp: {"passed": p, "total": t, "accuracy": round(p / t, 4) if t else 0.0}
                for sp, (p, t) in sorted(splits.items())
            }
            for sys_name, splits in split_agg.items()
        },
        "overall": {
            sys_name: {
                "passed": sum(p for p, _ in intents.values()),
                "total": sum(t for _, t in intents.values()),
                "accuracy": round(sum(p for p, _ in intents.values()) / max(1, sum(t for _, t in intents.values())), 4),
            }
            for sys_name, intents in agg.items()
        },
    }
    (out_dir / "summary_by_intent.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
