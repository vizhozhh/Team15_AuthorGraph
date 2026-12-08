"""Comprehensive audit for Branch C (v24 HTML span tables, cross-paper QA/SLM, Neo4j) and B2 standalone package."""
from __future__ import annotations

import argparse
import json
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from research_graph.knowledge import load_graph
from research_graph.rag import GraphRAG, validate_claims
from research_graph.slm import OpenRouterSLM, SLMError, SLMRateLimitError
from research_graph.storage import write_json
from scripts.run_v19_html_eval import _compute_case_hash, build_v19_lxml_oracle, replay_engine, score_raw_file

KG_V5 = ROOT / "results" / "research_asia" / "v5" / "collab" / "knowledge_graph.json.gz"
KG_V7 = ROOT / "results" / "research_asia" / "v7" / "openalex" / "cs_ir" / "knowledge_graph.json.gz"
V24_MANIFEST = ROOT / "results" / "research_asia" / "v24" / "graphrag" / "experiment_evidence_v24" / "experiment_manifest.json"
CACHE_DIR = ROOT / "results" / "research_asia" / "v8" / "experiment_evidence" / "html_cache"


class _WeakBiasSLM:
    """Adversarial mock SLM that selects only generic paper facts to test priority supplementation."""

    def __init__(self):
        self.calls = 0

    def metadata(self):
        return {"provider": "MockWeak", "model": "weak-bias-slm", "parameters": 1_000_000}

    def complete_json(self, system, payload, max_tokens=1800, schema=None):
        self.calls += 1
        facts = payload.get("facts") or []
        paper_f = [f["id"] for f in facts if f.get("kind") == "paper"][:2] or ([facts[-1]["id"]] if facts else [])
        return {"fact_ids": paper_f}, {
            "model": "weak-bias-slm",
            "usage": {},
        }


def run_audit(out_path: Path | None = None, live_out: Path | None = None) -> dict:
    g5 = load_graph(KG_V5)
    g7 = load_graph(KG_V7)
    rag5 = GraphRAG(g5, experiment_manifest=V24_MANIFEST)
    rag7 = GraphRAG(g7, experiment_manifest=V24_MANIFEST)

    # 1. HTML v24 coverage & oracle parity (on temp outputs, zero mutation to v18/v19)
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        v18_cases = [json.loads(l) for l in (ROOT / "results/research_asia/v18/graphrag/benchmark/v18_oracle_cases.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
        raw_v24_on_18 = tmp / "raw_v24_v18oracle.jsonl"
        replay_engine(v18_cases, V24_MANIFEST, raw_v24_on_18)
        sc_18, _ = score_raw_file(v18_cases, raw_v24_on_18, k=3)

        v19_cases = [json.loads(l) for l in (ROOT / "results/research_asia/v19/graphrag/benchmark/v19_oracle_cases.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
        raw_v24_on_19 = tmp / "raw_v24_v19oracle.jsonl"
        replay_engine(v19_cases, V24_MANIFEST, raw_v24_on_19)
        sc_19, _ = score_raw_file(v19_cases, raw_v24_on_19, k=3)

        # Also check 377 regenerated oracle from lxml
        _, oracle_recs, _ = build_v19_lxml_oracle(CACHE_DIR)
        grouped: dict[tuple, list[dict]] = {}
        for r in oracle_recs:
            grouped.setdefault((r["paper_id"], r["method"].lower(), r["dataset"].lower()), []).append(r)
        v21_377_cases = []
        for idx, ((pid, _, _), recs) in enumerate(sorted(grouped.items()), 1):
            q_txt = f"Bài {pid} đánh giá {recs[0]['method']} trên {recs[0]['dataset']} như thế nào?"
            c_dict = {"paper_id": pid, "method": recs[0]["method"], "dataset": recs[0]["dataset"]}
            v21_377_cases.append({
                "case_id": f"O377_{idx}",
                "case_hash": _compute_case_hash(q_txt, c_dict, "eval", recs),
                "split": "eval",
                "layout": recs[0]["layout"],
                "paper_id": pid,
                "query_with_id": q_txt,
                "constraints": c_dict,
                "acceptable_evidence": recs,
                "has_metric_label": any(bool(r.get("metric")) for r in recs),
            })
        raw_v24_on_377 = tmp / "raw_v24_377.jsonl"
        replay_engine(v21_377_cases, V24_MANIFEST, raw_v24_on_377)
        sc_377, _ = score_raw_file(v21_377_cases, raw_v24_on_377, k=3)

    # Locked 9 negative probes + 7 positive probes
    neg_probes = [
        ("NEG_recall999", "XSimGCL trên Yelp đạt Recall@999 bao nhiêu?", "metric_not_found_in_evidence"),
        ("NEG_ndcg999", "XSimGCL trên Yelp đạt nDCG@999 bao nhiêu?", "metric_not_found_in_evidence"),
        ("NEG_qqqbench", "Trong 2407.10112, EmerG trên qqqbench đạt kết quả gì?", "unresolved_entity"),
        ("NEG_scithings", "Trong 2311.10501, ZESRec trên Scientific-things đạt kết quả gì?", "unresolved_entity"),
        ("NEG_warmup_d", "Trong 2407.10112v1, EmerG trên Taobao đạt F1 Warm-Up D bao nhiêu?", None),
        ("NEG_stage_d", "Trong 2407.10112v1, EmerG trên Taobao đạt F1 warm-up stage D bao nhiêu?", None),
        ("NEG_batch_size", "batch size trên Taobao đạt bao nhiêu?", "hyperparameter_not_experiment_eval"),
        ("NEG_direction", "Taobao được đánh giá trên EmerG thế nào?", "experiment_direction_mismatch"),
        ("NEG_trained_on", "Bài 2407.10112 có huấn luyện EmerG trên Taobao không?", "experiment_assertion_mismatch"),
    ]
    neg_pass = 0
    for _nid, q, exp_intent in neg_probes:
        r = rag5.answer(q)
        if r["mode"] == "insufficient_evidence" and r["sources"] == [] and (exp_intent is None or (r.get("query_plan") or {}).get("intent") == exp_intent):
            neg_pass += 1

    tbl_pids = {e["paper_id"] for e in rag7.all_verified_exp_events if (e.get("evidence") or [{}])[0].get("dom_id")}
    ev_2312 = [e for e in rag7.all_verified_exp_events if e["paper_id"] == "2312.06424"]
    bad_tokens = [
        e for e in rag7.all_verified_exp_events
        if str(e.get("method_id") or "").startswith("#")
        or len(str(e.get("method_id") or "").strip()) < 2
        or str(e.get("method_id") or "").strip().lower() in {"for", "with", "from", "w/o"}
    ]

    # 2. Cross-paper QA + Weak-Bias SLM Supplementation checks
    cross_cases = [
        ("C_V24_Taobao", "So sánh kết quả trên Taobao qua các bài báo?", lambda r: (r.get("query_plan") or {}).get("cross_paper") is True and any(x["paper_count"] >= 2 and "2312.06424" in str(x["entries"]) for x in (r.get("experiment_cross_paper") or []))),
        ("C_V24_ML1M_HR10", "Tổng hợp kết quả thực nghiệm đa bài trên ML-1M theo HR@10?", lambda r: (r.get("query_plan") or {}).get("cross_paper") is True and any(x["dataset"] == "ML-1M" and x.get("metric") == "HR@10" and x["comparable_across_papers"] for x in (r.get("experiment_cross_paper") or []))),
        ("C_V24_Yelp_N10", "So sánh kết quả trên Yelp theo N@10 qua các bài báo?", lambda r: any(x["dataset"] == "Yelp" and x.get("metric") == "N@10" and x["comparable_across_papers"] for x in (r.get("experiment_cross_paper") or []))),
        ("C_V24_SASRec_Mixed", "So sánh hiệu năng của SASRec across papers?", lambda r: r["matching_papers"] >= 5 and any(x.get("comparable_across_papers") is False for x in (r.get("experiment_cross_paper") or []))),
        ("C_V24_CSIR_Social_Guard", "Top tác giả trong cs.IR năm 2024?", lambda r: (r.get("query_plan") or {}).get("intent") == "category_author_ranking" and bool(r.get("analytics_rows"))),
    ]
    cross_results = []
    slm_mock = _WeakBiasSLM()
    for cid, q, check_fn in cross_cases:
        rg = rag7 if "CSIR" in cid else rag5
        r_off = rg.answer(q)
        ok_off = bool(check_fn(r_off))
        r_slm = rg.answer(q, slm=slm_mock)
        slm_ok = bool(r_slm.get("answer")) and (
            ("experiment_cross_paper" in {f["kind"] for f in rg.fact_bank(r_off) if f["id"] in (r_slm.get("selected_fact_ids") or [])})
            if r_off.get("experiment_cross_paper")
            else ("analytics" in {f["kind"] for f in rg.fact_bank(r_off) if f["id"] in (r_slm.get("selected_fact_ids") or [])})
        )
        cross_results.append({
            "id": cid,
            "ok_offline": ok_off,
            "ok_weak_slm_supp": slm_ok,
            "matching_papers": r_off.get("matching_papers"),
            "cross_rows": len(r_off.get("experiment_cross_paper") or []),
            "selected_fact_ids": r_slm.get("selected_fact_ids"),
            "supplemented_fact_ids": r_slm.get("supplemented_fact_ids"),
        })

    # 3. Neo4j & Standalone Kaggle B2 artifact verification
    neo_sync = json.loads((ROOT / "results/research_asia/v24/neo4j_sync_v7.json").read_text(encoding="utf-8"))
    neo_val = json.loads((ROOT / "results/research_asia/v24/checks/neo4j_validation.json").read_text(encoding="utf-8"))
    standalone_audit = json.loads((ROOT / "results/research_asia/v24/kaggle_standalone_bundle/standalone_prep_audit.json").read_text(encoding="utf-8"))

    # 4. Optional Live OpenRouter Cross-Paper Smoke
    live_summary = None
    if live_out is not None:
        slm = OpenRouterSLM(timeout=45)
        try:
            meta = slm.check_available()
            live_queries = [
                ("LIVE_CROSS_ML1M", "Tổng hợp kết quả thực nghiệm đa bài trên ML-1M theo HR@10?"),
                ("LIVE_CROSS_TAOBAO", "So sánh kết quả trên Taobao qua các bài báo?"),
            ]
            live_cases = []
            for lid, q in live_queries:
                r = rag5.answer(q, slm=slm)
                live_cases.append({
                    "id": lid,
                    "mode": r.get("mode"),
                    "cross_rows": len(r.get("experiment_cross_paper") or []),
                    "selected_fact_ids": r.get("selected_fact_ids"),
                    "supplemented_fact_ids": r.get("supplemented_fact_ids"),
                    "answer_prefix": (r.get("answer") or "")[:260],
                })
            live_summary = {"model_metadata": meta, "cases": live_cases, "passed": sum(1 for c in live_cases if c["mode"] == "openrouter_slm" and c["cross_rows"] >= 1), "total": len(live_cases)}
        except (SLMRateLimitError, SLMError) as exc:
            live_summary = {"error": str(exc), "passed": 0, "total": 2}
        write_json(live_out, live_summary)

    audit = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "html_v24": {
            "loaded_events": len(rag7.all_verified_exp_events),
            "table_papers_count": len(tbl_pids),
            "unlocked_2312_06424_events": len(ev_2312),
            "bad_tokens": len(bad_tokens),
            "oracle_v18_exact_cell_count": sc_18["exact_cell_count"],
            "oracle_v18_exact_cell_hit_at_3": sc_18["exact_cell_hit_at_3"],
            "oracle_v18_total": sc_18["total_cases"],
            "oracle_v19_exact_cell_count": sc_19["exact_cell_count"],
            "oracle_v19_exact_cell_hit_at_3": sc_19["exact_cell_hit_at_3"],
            "oracle_v19_total": sc_19["total_cases"],
            "oracle_377_exact_cell_count": sc_377["exact_cell_count"],
            "oracle_377_exact_cell_hit_at_3": sc_377["exact_cell_hit_at_3"],
            "oracle_377_total": sc_377["total_cases"],
            "negative_probes_passed": neg_pass,
            "negative_probes_total": len(neg_probes),
        },
        "cross_paper_cases": cross_results,
        "cross_paper_offline_passed": sum(1 for c in cross_results if c["ok_offline"]),
        "cross_paper_slm_supp_passed": sum(1 for c in cross_results if c["ok_weak_slm_supp"]),
        "neo4j_v7": {
            "connected": neo_val.get("connected"),
            "original_counts_match_csv": neo_val.get("original_counts_match_csv"),
            "scope": neo_sync.get("scope"),
            "nodes": neo_sync.get("nodes"),
            "edges": neo_sync.get("edges"),
        },
        "kaggle_standalone_b2": standalone_audit.get("cpu_simulation"),
        "live_cross_paper_slm": live_summary,
    }
    if out_path is not None:
        write_json(out_path, audit)
    return audit


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "results/research_asia/v24/audit_v24.json")
    parser.add_argument("--live-out", type=Path)
    args = parser.parse_args()
    res = run_audit(args.out, args.live_out)
    print(json.dumps({
        "html_v24": res["html_v24"],
        "cross_paper_offline": f"{res['cross_paper_offline_passed']}/{len(res['cross_paper_cases'])}",
        "cross_paper_slm_supp": f"{res['cross_paper_slm_supp_passed']}/{len(res['cross_paper_cases'])}",
        "neo4j_v7": res["neo4j_v7"],
        "kaggle_standalone_b2": res["kaggle_standalone_b2"],
        "live_cross_paper_slm": res["live_cross_paper_slm"],
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
