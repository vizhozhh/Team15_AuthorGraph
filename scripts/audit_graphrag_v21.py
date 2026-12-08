"""Comprehensive GraphRAG v21 stress audit (v20 base + HTML coverage + scoped/compare + v7 checks)."""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from research_graph.knowledge import load_graph
from research_graph.rag import GraphRAG, resolve_default_experiment_manifest
from scripts.audit_graphrag_v20 import run_stress_audit as run_v20_audit


def run_stress_audit_v21(out_path: Path | None = None) -> dict:
    v20_res = run_v20_audit(None)

    v5_path = Path("results/research_asia/v5/collab/knowledge_graph.json.gz")
    v7_path = Path("results/research_asia/v7/openalex/cs_ir/knowledge_graph.json.gz")
    g5 = load_graph(v5_path)
    g7 = load_graph(v7_path)
    m5 = resolve_default_experiment_manifest(g5, v5_path)
    m7 = resolve_default_experiment_manifest(g7, v7_path)
    rag5 = GraphRAG(g5, experiment_manifest=m5)
    rag7 = GraphRAG(g7, experiment_manifest=m7)

    def check(cid: str, category: str, engine: GraphRAG, question: str, predicate, desc: str) -> dict:
        t0 = time.perf_counter()
        res = engine.answer(question)
        dt_ms = round((time.perf_counter() - t0) * 1000, 1)
        ok, detail = predicate(engine, res)
        return {
            "id": cid,
            "category": category,
            "question": question,
            "passed": bool(ok),
            "expected": desc,
            "actual_detail": detail,
            "mode": res.get("mode"),
            "intent": (res.get("query_plan") or {}).get("intent"),
            "sources_count": len(res.get("sources") or []),
            "events_count": len(res.get("experiment_events") or []),
            "elapsed_ms": dt_ms,
        }

    new_cases = []

    # --- A. HTML coverage cleanup & expansion (+3 papers unlocked via per-paper dataset discovery) ---
    bad_ev = [
        e for e in rag5.all_verified_exp_events
        if str(e.get("method_id") or "").startswith("#")
        or len(str(e.get("method_id") or "").strip()) < 2
        or str(e.get("method_id") or "").strip().lower() in {"for", "with", "from"}
        or (
            str(e.get("method_id") or "").strip().lower() in {"in", "on", "at"}
            and not str(e.get("method_id") or "").strip().isupper()
        )
    ]
    tbl_pids = {e["paper_id"] for e in rag5.all_verified_exp_events if (e.get("evidence") or [{}])[0].get("dom_id")}
    new_cases.append({
        "id": "HTML_clean_and_21_table_papers",
        "category": "html_coverage_v21",
        "question": "Check verified HTML loader cleanliness and table-paper coverage",
        "passed": len(bad_ev) == 0 and len(tbl_pids) >= 21,
        "expected": "0 noisy methods (#/1-char/preposition/empty) and >=21 table-bearing papers",
        "actual_detail": f"noisy={len(bad_ev)}, table_papers={len(tbl_pids)}, total_loaded={len(rag5.all_verified_exp_events)}",
        "mode": rag5.experiment_layer_status,
        "intent": "loader_audit",
        "sources_count": len(tbl_pids),
        "events_count": len(rag5.all_verified_exp_events),
        "elapsed_ms": 0.0,
    })
    new_cases.append(check(
        "HTML_2308_06480_secogd", "html_coverage_v21", rag5,
        "Bài 2308.06480 đánh giá SeCoGD trên IR như thế nào?",
        lambda e, r: (
            any(ev.get("method_id") == "SeCoGD" and ev.get("dataset_id") == "IR" and ev["evidence"][0].get("dom_id") == "S4.T3" for ev in (r.get("experiment_events") or [])),
            f"evs={[(ev.get('method_id'), ev.get('dataset_id'), ev['evidence'][0].get('dom_id')) for ev in (r.get('experiment_events') or [])[:3]]}",
        ),
        "Extracts SeCoGD on IR from S4.T3",
    ))
    new_cases.append(check(
        "HTML_2501_11034_whatsthatbook", "html_coverage_v21", rag7,
        "Bài 2501.11034 đánh giá RepBERT trên WhatsThatBook như thế nào?",
        lambda e, r: (
            any(ev.get("method_id") == "RepBERT" and ev.get("dataset_id") == "WhatsThatBook" and ev["evidence"][0].get("dom_id") == "S4.T2" for ev in (r.get("experiment_events") or [])),
            f"evs={[(ev.get('method_id'), ev.get('dataset_id'), ev['evidence'][0].get('dom_id')) for ev in (r.get('experiment_events') or [])[:3]]}",
        ),
        "Extracts RepBERT on WhatsThatBook from S4.T2 on v7 KG",
    ))
    new_cases.append(check(
        "HTML_2503_22182_pickapic", "html_coverage_v21", rag5,
        "Bài 2503.22182 đánh giá CLIP-H trên PickaPic như thế nào?",
        lambda e, r: (
            any(ev.get("method_id") == "CLIP-H" and ev.get("dataset_id") == "PickaPic" and ev["evidence"][0].get("dom_id") == "S5.T2" for ev in (r.get("experiment_events") or [])),
            f"evs={[(ev.get('method_id'), ev.get('dataset_id'), ev['evidence'][0].get('dom_id')) for ev in (r.get('experiment_events') or [])[:3]]}",
        ),
        "Extracts CLIP-H on PickaPic from S5.T2",
    ))

    # --- B. Scoped author & community ranking on v5 ---
    new_cases.append(check(
        "SCOPE_author_kg_v5", "scoped_analytics", rag5,
        "Tác giả nào nổi bật nhất về knowledge graphs?",
        lambda e, r: (
            (r.get("query_plan") or {}).get("intent") == "scoped_author_ranking"
            and bool(r.get("analytics_rows"))
            and "knowledge graph" in r["answer"].lower()
            and int((r.get("analytics_rows") or [{}])[0].get("scoped_papers", 0)) >= 2,
            f"intent={(r.get('query_plan') or {}).get('intent')}, top={(r.get('analytics_rows') or [{}])[0]}",
        ),
        "Ranks authors strictly within knowledge graphs papers",
    ))
    new_cases.append(check(
        "SCOPE_author_llm_v5", "scoped_analytics", rag5,
        "Top tác giả nghiên cứu large language models?",
        lambda e, r: (
            (r.get("query_plan") or {}).get("intent") == "scoped_author_ranking"
            and bool(r.get("analytics_rows"))
            and "large language model" in r["answer"].lower()
            and r["analytics_rows"][0].get("name") != "Philip S. Yu",
            f"intent={(r.get('query_plan') or {}).get('intent')}, top={(r.get('analytics_rows') or [{}])[0]}",
        ),
        "Ranks LLM authors (not generic global #1 Philip S. Yu)",
    ))
    new_cases.append(check(
        "SCOPE_comm_kg_2024", "scoped_analytics", rag5,
        "Cộng đồng nào nghiên cứu knowledge graphs nhiều nhất năm 2024?",
        lambda e, r: (
            (r.get("query_plan") or {}).get("intent") == "entity_intersection"
            and len(r.get("analytics_rows") or []) >= 2
            and r["analytics_rows"][0].get("community_id") is not None
            and "2024" in str(r.get("filters")),
            f"intent={(r.get('query_plan') or {}).get('intent')}, rows={len(r.get('analytics_rows') or [])}",
        ),
        "Ranks top communities researching knowledge graphs in 2024 with analytics_rows",
    ))

    # --- C. Community & Entity Comparisons ---
    new_cases.append(check(
        "CMP_comm_0_vs_1", "entity_and_comm_compare", rag5,
        "So sánh Cộng đồng 0 và Cộng đồng 1",
        lambda e, r: (
            (r.get("query_plan") or {}).get("intent") == "community_compare"
            and len(r.get("analytics_rows") or []) == 2
            and {x.get("community_id") for x in r["analytics_rows"]} == {0, 1}
            and "311" in r["answer"] and "297" in r["answer"],
            f"intent={(r.get('query_plan') or {}).get('intent')}, cids={[x.get('community_id') for x in (r.get('analytics_rows') or [])]}",
        ),
        "Compares Community 0 (311) and Community 1 (297) side by side",
    ))
    new_cases.append(check(
        "CMP_authors_philip_vs_jie", "entity_and_comm_compare", rag5,
        "So sánh Philip S. Yu và Jie Tang",
        lambda e, r: (
            r["mode"] == "retrieval_only"
            and (r.get("query_plan") or {}).get("intent") == "entity_compare"
            and len(r.get("analytics_rows") or []) == 2
            and "Philip S. Yu" in r["answer"] and "Jie Tang" in r["answer"],
            f"mode={r['mode']}, intent={(r.get('query_plan') or {}).get('intent')}, rows={len(r.get('analytics_rows') or [])}",
        ),
        "Compares Philip S. Yu and Jie Tang (instead of empty intersection 0 sources)",
    ))
    new_cases.append(check(
        "CMP_orgs_tsinghua_vs_peking", "entity_and_comm_compare", rag5,
        "So sánh Tsinghua University và Peking University",
        lambda e, r: (
            r["mode"] == "retrieval_only"
            and (r.get("query_plan") or {}).get("intent") == "entity_compare"
            and len(r.get("analytics_rows") or []) == 2
            and "Tsinghua University" in r["answer"] and "Peking University" in r["answer"],
            f"mode={r['mode']}, intent={(r.get('query_plan') or {}).get('intent')}, rows={len(r.get('analytics_rows') or [])}",
        ),
        "Compares full research profiles of Tsinghua University and Peking University",
    ))

    # --- D. Quantitative v7 OpenAlex verification ---
    new_cases.append(check(
        "V7_author_T10203_2024", "v7_openalex_qa", rag7,
        "Tác giả nổi bật nhất trong chủ đề OpenAlex T10203 năm 2024?",
        lambda e, r: (
            (r.get("query_plan") or {}).get("intent") == "openalex_author_ranking"
            and len(r.get("analytics_rows") or []) >= 5
            and all(bool(s.get("work_id")) for s in (r.get("sources") or [])),
            f"intent={(r.get('query_plan') or {}).get('intent')}, rows={len(r.get('analytics_rows') or [])}",
        ),
        "Ranks authors inside OpenAlex T10203 in 2024 with OpenAlex Work IDs",
    ))
    new_cases.append(check(
        "V7_author_csIR_2024", "v7_openalex_qa", rag7,
        "Top tác giả trong cs.IR năm 2024?",
        lambda e, r: (
            (r.get("query_plan") or {}).get("intent") == "category_author_ranking"
            and len(r.get("analytics_rows") or []) >= 5
            and all(s["year"] == 2024 for s in (r.get("sources") or [])),
            f"intent={(r.get('query_plan') or {}).get('intent')}, rows={len(r.get('analytics_rows') or [])}",
        ),
        "Ranks authors inside primary/crosslist cs.IR papers in 2024",
    ))
    new_cases.append(check(
        "V7_compare_T10203_T10286", "v7_openalex_qa", rag7,
        "So sánh OpenAlex T10203 và T10286 năm 2024",
        lambda e, r: (
            (r.get("query_plan") or {}).get("intent") == "openalex_topic_compare"
            and len(r.get("comparisons") or []) == 2,
            f"intent={(r.get('query_plan') or {}).get('intent')}",
        ),
        "Preserves OpenAlex topic comparison T10203 vs T10286",
    ))

    all_cases = v20_res["cases"] + new_cases
    by_cat: dict[str, dict[str, int]] = {}
    for c in all_cases:
        cat = c["category"]
        by_cat.setdefault(cat, {"passed": 0, "total": 0})
        by_cat[cat]["total"] += 1
        if c["passed"]:
            by_cat[cat]["passed"] += 1

    passed = sum(1 for c in all_cases if c["passed"])
    summary = {
        "total": len(all_cases),
        "passed": passed,
        "failed": len(all_cases) - passed,
        "v20_subset": f"{v20_res['passed']}/{v20_res['total']}",
        "new_v21_subset": f"{sum(1 for c in new_cases if c['passed'])}/{len(new_cases)}",
        "by_category": by_cat,
        "cases": all_cases,
    }
    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Run 48-case GraphRAG v21 stress audit across v5 and v7.")
    parser.add_argument("--out", type=Path, help="Optional JSON output path")
    args = parser.parse_args()
    summary = run_stress_audit_v21(args.out)
    print(f"Audit v21 score: {summary['passed']}/{summary['total']} passed (v20={summary['v20_subset']}, new_v21={summary['new_v21_subset']})")
    for cat, stats in summary["by_category"].items():
        print(f"  {cat}: {stats['passed']}/{stats['total']}")
    failed = [c for c in summary["cases"] if not c["passed"]]
    if failed:
        print("Failed cases:")
        for c in failed:
            print(f"  - [{c['id']}] {c['question']} | actual: {c['actual_detail']}")


if __name__ == "__main__":
    main()
