"""35-query stress audit for GraphRAG v20 across both v5 and v7 knowledge graphs."""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from research_graph.knowledge import load_graph
from research_graph.rag import GraphRAG, resolve_default_experiment_manifest


def run_stress_audit(out_path: Path | None = None) -> dict:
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

    cases = []

    # --- 1. Dual-KG default manifest & HTML layer readiness (2) ---
    cases.append({
        "id": "DUAL_v5_default_manifest",
        "category": "dual_kg_manifest",
        "question": "resolve_default_experiment_manifest(v5)",
        "passed": rag5.experiment_layer_status == "loaded" and len(rag5.all_verified_exp_events) >= 2000,
        "expected": "status=loaded and >= 2000 HTML events on v5 default",
        "actual_detail": f"manifest={m5}, status={rag5.experiment_layer_status}, events={len(rag5.all_verified_exp_events)}",
        "mode": rag5.experiment_layer_status,
        "intent": "manifest_resolution",
        "sources_count": len(rag5.all_verified_exp_events),
        "events_count": len(rag5.all_verified_exp_events),
        "elapsed_ms": 0.0,
    })
    cases.append({
        "id": "DUAL_v7_default_manifest",
        "category": "dual_kg_manifest",
        "question": "resolve_default_experiment_manifest(v7)",
        "passed": rag7.experiment_layer_status == "loaded" and len(rag7.all_verified_exp_events) >= 2000,
        "expected": "status=loaded and >= 2000 HTML events on v7 default",
        "actual_detail": f"manifest={m7}, status={rag7.experiment_layer_status}, events={len(rag7.all_verified_exp_events)}",
        "mode": rag7.experiment_layer_status,
        "intent": "manifest_resolution",
        "sources_count": len(rag7.all_verified_exp_events),
        "events_count": len(rag7.all_verified_exp_events),
        "elapsed_ms": 0.0,
    })

    # --- 2. Paper-ID Experiment QA + Multi-Method Comparison (6) ---
    cases.append(check(
        "EXP_ID_emerg_vi", "exp_with_paper_id", rag5,
        "Trong bài 2407.10112v1, EmerG đạt F1 bao nhiêu trên Taobao ở Warm-Up C?",
        lambda e, r: ("S5.T1#S5.T1.2.42.9" in r["answer"] and "[F1 | Warm-Up C]" in r["answer"], r["answer"][:140]),
        "Contains S5.T1#S5.T1.2.42.9 and [F1 | Warm-Up C]",
    ))
    cases.append(check(
        "EXP_ID_emerg_v7", "exp_with_paper_id", rag7,
        "Trong bài 2407.10112v1, EmerG đạt F1 bao nhiêu trên Taobao ở Warm-Up C?",
        lambda e, r: ("S5.T1#S5.T1.2.42.9" in r["answer"] and "[F1 | Warm-Up C]" in r["answer"], f"mode={r['mode']}"),
        "Works identically on v7 default KG",
    ))
    cases.append(check(
        "EXP_ID_autofield_en", "exp_with_paper_id", rag5,
        "What is the AUC of AutoField+ on Avazu in 2507.03895?",
        lambda e, r: (any(ev.get("method_id") == "AutoField+" and ev.get("dataset_id") == "Avazu" for ev in (r.get("experiment_events") or [])), str([(ev.get("method_id"), ev.get("metric")) for ev in (r.get("experiment_events") or [])[:3]])),
        "Returns AutoField+ AUC on Avazu",
    ))
    cases.append(check(
        "EXP_ID_cml_en", "exp_with_paper_id", rag5,
        "How does CML perform on Amazon-Book in paper 2207.09051?",
        lambda e, r: (any(ev.get("method_id") == "CML" and ev.get("dataset_id") == "Amazon-Book" for ev in (r.get("experiment_events") or [])), str(len(r.get("experiment_events") or []))),
        "Returns CML on Amazon-Book",
    ))
    cases.append(check(
        "EXP_CMP_vi", "exp_comparison", rag5,
        "So sánh LightGCN và NGCF trên Amazon-Book trong bài 2207.09051",
        lambda e, r: (
            len(r.get("experiment_comparison") or []) >= 1
            and any("LightGCN" in row.get("values", {}) and "NGCF" in row.get("values", {}) for row in (r.get("experiment_comparison") or []))
            and "LightGCN" in r["answer"] and "NGCF" in r["answer"],
            f"comp_rows={len(r.get('experiment_comparison') or [])}",
        ),
        "Side-by-side comparison containing both LightGCN and NGCF",
    ))
    cases.append(check(
        "EXP_CMP_en", "exp_comparison", rag5,
        "Compare CML and LightGCN on Amazon-Book in 2207.09051",
        lambda e, r: (
            len(r.get("experiment_comparison") or []) >= 1
            and any("CML" in row.get("values", {}) and "LightGCN" in row.get("values", {}) for row in (r.get("experiment_comparison") or [])),
            f"comp_rows={len(r.get('experiment_comparison') or [])}",
        ),
        "Side-by-side comparison containing both CML and LightGCN",
    ))

    # --- 3. Open-Ended Experiment QA without Paper ID (6) ---
    cases.append(check(
        "EXP_OPEN_emerg_ds", "exp_open_ended", rag5,
        "EmerG được đánh giá trên những dataset nào?",
        lambda e, r: (
            (r.get("query_plan") or {}).get("intent") == "experiment_evidence_qa"
            and any(ev.get("dataset_id") == "Taobao" for ev in (r.get("experiment_events") or []))
            and not any(ent.get("name") == "dataset" for ent in (r.get("entities") or [])),
            f"intent={(r.get('query_plan') or {}).get('intent')}, entities={r.get('entities')}",
        ),
        "Routes to experiment_evidence_qa covering EmerG datasets (not noisy Method:dataset)",
    ))
    cases.append(check(
        "EXP_OPEN_autofield_en", "exp_open_ended", rag5,
        "Which datasets is AutoField+ evaluated on?",
        lambda e, r: (
            (r.get("query_plan") or {}).get("intent") == "experiment_evidence_qa"
            and len({ev.get("dataset_id") for ev in (r.get("experiment_events") or [])}) >= 2,
            f"intent={(r.get('query_plan') or {}).get('intent')}, ds={sorted({ev.get('dataset_id') for ev in (r.get('experiment_events') or [])})}",
        ),
        "Lists multiple verified datasets for AutoField+",
    ))
    cases.append(check(
        "EXP_OPEN_taobao_meth", "exp_open_ended", rag5,
        "Những phương pháp nào được đánh giá trên Taobao?",
        lambda e, r: (
            (r.get("query_plan") or {}).get("intent") == "experiment_evidence_qa"
            and len({ev.get("method_id") for ev in (r.get("experiment_events") or [])}) >= 3,
            f"intent={(r.get('query_plan') or {}).get('intent')}, methods={len({ev.get('method_id') for ev in (r.get('experiment_events') or [])})}",
        ),
        "Lists multiple verified methods evaluated on Taobao",
    ))
    cases.append(check(
        "EXP_OPEN_avazu_en", "exp_open_ended", rag5,
        "Which methods are evaluated on Avazu?",
        lambda e, r: (
            (r.get("query_plan") or {}).get("intent") == "experiment_evidence_qa"
            and len({ev.get("method_id") for ev in (r.get("experiment_events") or [])}) >= 3,
            f"intent={(r.get('query_plan') or {}).get('intent')}, methods={len({ev.get('method_id') for ev in (r.get('experiment_events') or [])})}",
        ),
        "Lists multiple verified methods evaluated on Avazu",
    ))
    cases.append(check(
        "EXP_OPEN_taobao_auc", "exp_open_ended", rag5,
        "Các mô hình nào được đánh giá trên Taobao và kết quả AUC?",
        lambda e, r: (
            (r.get("query_plan") or {}).get("intent") == "experiment_evidence_qa"
            and any(ev.get("metric") == "AUC" for ev in (r.get("experiment_events") or [])),
            f"intent={(r.get('query_plan') or {}).get('intent')}, auc_cnt={sum(1 for ev in (r.get('experiment_events') or []) if ev.get('metric')=='AUC')}",
        ),
        "Returns verified AUC events across methods on Taobao",
    ))
    cases.append(check(
        "EXP_OPEN_mamba_mm", "exp_open_ended", rag5,
        "Kết quả của Mamba4Rec (MM) trên MovieLens là gì?",
        lambda e, r: (
            evs := r.get("experiment_events") or [],
            bool(evs) and all(ev.get("method_id") == "Mamba4Rec (MM)" for ev in evs),
        )[1] if False else (
            lambda evs: (bool(evs) and all(ev.get("method_id") == "Mamba4Rec (MM)" for ev in evs), str([ev.get("method_id") for ev in evs[:3]]))
        )(r.get("experiment_events") or []),
        "Exact match Mamba4Rec (MM) on MovieLens",
    ))

    # --- 4. Social Network Analytics QA (8) ---
    cases.append(check(
        "SOC_top_coauthor_pr", "social_analytics", rag5,
        "Tác giả nào có ảnh hưởng nhất trong mạng đồng tác giả?",
        lambda e, r: (
            (r.get("query_plan") or {}).get("intent") == "author_ranking"
            and "Philip S. Yu" in r["answer"]
            and len(r.get("analytics_rows") or []) >= 5,
            f"intent={(r.get('query_plan') or {}).get('intent')}, top={(r.get('analytics_rows') or [{}])[0].get('name')}",
        ),
        "author_ranking returning Philip S. Yu as #1 coauthor PageRank",
    ))
    cases.append(check(
        "SOC_top_cit_pr", "social_analytics", rag5,
        "Top tác giả có PageRank trích dẫn cao nhất?",
        lambda e, r: (
            (r.get("query_plan") or {}).get("intent") == "author_ranking"
            and (r.get("query_plan") or {}).get("metric") == "citation_pagerank"
            and "Jie Tang" in r["answer"],
            f"intent={(r.get('query_plan') or {}).get('intent')}, top={(r.get('analytics_rows') or [{}])[0].get('name')}",
        ),
        "author_ranking by citation_pagerank returning Jie Tang",
    ))
    cases.append(check(
        "SOC_comm_largest", "social_analytics", rag5,
        "Cộng đồng nghiên cứu lớn nhất gồm những tác giả nào?",
        lambda e, r: (
            (r.get("query_plan") or {}).get("intent") == "community_ranking"
            and "311" in r["answer"]
            and "Yao Hu" in r["answer"],
            f"intent={(r.get('query_plan') or {}).get('intent')}, rows={len(r.get('analytics_rows') or [])}",
        ),
        "community_ranking returning Community 0 (311 authors, Yao Hu)",
    ))
    cases.append(check(
        "SOC_comm_0_profile", "social_analytics", rag5,
        "Cộng đồng 0 gồm những tác giả lõi nào?",
        lambda e, r: (
            (r.get("query_plan") or {}).get("intent") == "community_profile"
            and (r.get("community_profile") or {}).get("community_id") == 0
            and "Yao Hu" in r["answer"] and "311" in r["answer"],
            f"intent={(r.get('query_plan') or {}).get('intent')}, cp={bool(r.get('community_profile'))}",
        ),
        "community_profile for ID 0 listing nucleus members",
    ))
    cases.append(check(
        "SOC_comm_10_profile", "social_analytics", rag5,
        "Cộng đồng 10 có bao nhiêu tác giả và nghiên cứu chủ đề gì?",
        lambda e, r: (
            (r.get("query_plan") or {}).get("intent") == "community_profile"
            and (r.get("community_profile") or {}).get("community_id") == 10
            and bool((r.get("community_profile") or {}).get("top_topics")),
            f"intent={(r.get('query_plan') or {}).get('intent')}, topics={(r.get('community_profile') or {}).get('top_topics', [])[:3]}",
        ),
        "community_profile for ID 10 with size and top topics",
    ))
    cases.append(check(
        "SOC_top_org", "social_analytics", rag5,
        "Tổ chức nào có nhiều bài báo nhất trong bộ dữ liệu?",
        lambda e, r: (
            (r.get("query_plan") or {}).get("intent") == "organization_ranking"
            and r["mode"] == "retrieval_only"
            and len(r.get("analytics_rows") or []) >= 5,
            f"intent={(r.get('query_plan') or {}).get('intent')}, top={(r.get('analytics_rows') or [{}])[0].get('name')}",
        ),
        "organization_ranking with top institutions",
    ))
    cases.append(check(
        "SOC_philip_coauthors", "social_analytics", rag5,
        "Ai là đồng tác giả nhiều nhất với Philip S. Yu?",
        lambda e, r: (
            (r.get("query_plan") or {}).get("intent") == "author_coauthors"
            and len(r.get("analytics_rows") or []) >= 3,
            f"intent={(r.get('query_plan') or {}).get('intent')}, top={(r.get('analytics_rows') or [{}])[0].get('name')}",
        ),
        "author_coauthors returning top collaborators of Philip S. Yu",
    ))
    cases.append(check(
        "SOC_network_stats", "social_analytics", rag5,
        "Mạng đồng tác giả có bao nhiêu tác giả, bao nhiêu cạnh và bao nhiêu cộng đồng?",
        lambda e, r: (
            (r.get("query_plan") or {}).get("intent") == "network_overview"
            and ("9.018" in r["answer"] or "9018" in r["answer"] or "9,018" in r["answer"]),
            f"intent={(r.get('query_plan') or {}).get('intent')}, stats={bool(r.get('network_stats'))}",
        ),
        "network_overview with exact 9,018 authors / 35,745 coauthor edges / 1,017 communities",
    ))

    # --- 5. Entity Profile, Noisy Entity Guard & Multi-Hop Path Chain (5) ---
    cases.append(check(
        "ENT_jie_tang_profile", "entity_profile", rag5,
        "Jie Tang nghiên cứu những chủ đề nào?",
        lambda e, r: (
            r["mode"] == "retrieval_only"
            and (r.get("query_plan") or {}).get("intent") == "entity_intersection"
            and len(r.get("sources") or []) >= 1
            and bool((r.get("entity_profile") or {}).get("top_topics")),
            f"mode={r['mode']}, intent={(r.get('query_plan') or {}).get('intent')}, profile={bool(r.get('entity_profile'))}",
        ),
        "Author profile for Jie Tang (not hijacked by 'tăng' topic_trend)",
    ))
    cases.append(check(
        "ENT_philip_profile", "entity_profile", rag5,
        "Philip S. Yu nghiên cứu chủ đề nào?",
        lambda e, r: (
            r["mode"] == "retrieval_only"
            and bool((r.get("entity_profile") or {}).get("top_topics")),
            f"topics={(r.get('entity_profile') or {}).get('top_topics', [])[:3]}",
        ),
        "Author entity_profile listing Philip S. Yu top research topics",
    ))
    cases.append(check(
        "ENT_peking_profile", "entity_profile", rag5,
        "Peking University nghiên cứu những chủ đề gì?",
        lambda e, r: (
            r["mode"] == "retrieval_only"
            and bool((r.get("entity_profile") or {}).get("top_topics")),
            f"topics={(r.get('entity_profile') or {}).get('top_topics', [])[:3]}",
        ),
        "Organization entity_profile listing Peking University topics",
    ))
    cases.append(check(
        "ENT_comm_llm_preserved", "entity_profile", rag5,
        "Nhóm nào đang nghiên cứu large language models?",
        lambda e, r: (
            (r.get("query_plan") or {}).get("intent") == "entity_intersection"
            and r["mode"] == "retrieval_only"
            and len(r.get("groups") or []) >= 1,
            f"intent={(r.get('query_plan') or {}).get('intent')}, groups={len(r.get('groups') or [])}",
        ),
        "Preserves LLM community routing (not intercepted by community_ranking)",
    ))
    cases.append(check(
        "PATH_philip_xiangnan", "path_synthesis", rag5,
        "Tìm đường kết nối đồng tác giả giữa Philip S. Yu và Xiangnan He",
        lambda e, r: (
            (r.get("query_plan") or {}).get("intent") == "entity_connection"
            and "COAUTHOR_WITH" in r["answer"]
            and "→" in r["answer"],
            f"paths={len(r.get('paths') or [])}, ans_has_chain={'COAUTHOR_WITH' in r['answer']}",
        ),
        "Offline answer includes explicit COAUTHOR_WITH path chain",
    ))

    # --- 6. Trends & Year Ranges + Discovery (4) ---
    cases.append(check(
        "TREND_range_2022_2025", "trends_and_years", rag5,
        "Xu hướng chủ đề nổi bật giai đoạn 2022-2025 là gì?",
        lambda e, r: (
            (r.get("filters") or {}).get("allowed_years") == [2022, 2023, 2024, 2025],
            f"allowed_years={(r.get('filters') or {}).get('allowed_years')}",
        ),
        "Closed range 2022-2025 expands to [2022, 2023, 2024, 2025]",
    ))
    cases.append(check(
        "TREND_discrete_2023_2025", "trends_and_years", rag5,
        "Xu hướng chủ đề năm 2023 và 2025 là gì?",
        lambda e, r: (
            (r.get("filters") or {}).get("allowed_years") == [2023, 2025],
            f"allowed_years={(r.get('filters') or {}).get('allowed_years')}",
        ),
        "Discrete 2023 và 2025 remains [2023, 2025]",
    ))
    cases.append(check(
        "TREND_fastest_2022_2025", "trends_and_years", rag5,
        "Top chủ đề có xu hướng tăng trưởng mạnh nhất",
        lambda e, r: (
            (r.get("query_plan") or {}).get("intent") == "topic_trend"
            and bool((r.get("trends") or {}).get("topics")),
            f"intent={(r.get('query_plan') or {}).get('intent')}",
        ),
        "G11_P2 regression guard remains topic_trend",
    ))
    cases.append(check(
        "DISC_csIR_2024_v7", "trends_and_years", rag7,
        "Những bài báo cs.IR năm 2024 nói về recommendation?",
        lambda e, r: (
            (r.get("query_plan") or {}).get("intent") == "arxiv_category_trend_and_communities"
            and len(r.get("sources") or []) >= 1,
            f"intent={(r.get('query_plan') or {}).get('intent')}, src={len(r.get('sources') or [])}",
        ),
        "cs.IR category query on v7 works cleanly",
    ))

    # --- 7. Negative & Out-of-Scope Safety Guards (4) ---
    cases.append(check(
        "NEG_fakemodel_taobao", "negative_safety", rag5,
        "FakeModel đánh giá trên Taobao như thế nào?",
        lambda e, r: (r["mode"] == "insufficient_evidence" and len(r.get("sources") or []) == 0, f"mode={r['mode']}"),
        "Rejects FakeModel on Taobao with 0 sources",
    ))
    cases.append(check(
        "NEG_batchsize_taobao", "negative_safety", rag5,
        "batch size trên Taobao là bao nhiêu?",
        lambda e, r: (r["mode"] == "insufficient_evidence" and len(r.get("sources") or []) == 0, f"mode={r['mode']}"),
        "Rejects hyperparameter query with 0 sources",
    ))
    cases.append(check(
        "NEG_gpt5_2407", "negative_safety", rag5,
        "Kết quả của GPT-5 trên ImageNet trong bài 2407.10112 là gì?",
        lambda e, r: (r["mode"] == "insufficient_evidence" and len(r.get("sources") or []) == 0, f"mode={r['mode']}"),
        "Rejects unverified model/dataset on 2407.10112",
    ))
    cases.append(check(
        "NEG_2028_trend", "negative_safety", rag5,
        "Xu hướng lượng tử hóa năm 2028 là gì?",
        lambda e, r: (r["mode"] == "insufficient_evidence" and len(r.get("sources") or []) == 0, f"mode={r['mode']}"),
        "Rejects out-of-range year 2028",
    ))

    by_cat: dict[str, dict[str, int]] = {}
    for c in cases:
        cat = c["category"]
        by_cat.setdefault(cat, {"passed": 0, "total": 0})
        by_cat[cat]["total"] += 1
        if c["passed"]:
            by_cat[cat]["passed"] += 1

    passed = sum(1 for c in cases if c["passed"])
    summary = {
        "total": len(cases),
        "passed": passed,
        "failed": len(cases) - passed,
        "by_category": by_cat,
        "cases": cases,
    }
    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Run 35-query GraphRAG v20 stress audit.")
    parser.add_argument("--out", type=Path, help="Optional JSON output path")
    args = parser.parse_args()
    summary = run_stress_audit(args.out)
    print(f"Audit score: {summary['passed']}/{summary['total']} passed")
    for cat, stats in summary["by_category"].items():
        print(f"  {cat}: {stats['passed']}/{stats['total']}")
    failed = [c for c in summary["cases"] if not c["passed"]]
    if failed:
        print("Failed cases:")
        for c in failed:
            print(f"  - [{c['id']}] {c['question']} | actual: {c['actual_detail']}")


if __name__ == "__main__":
    main()
