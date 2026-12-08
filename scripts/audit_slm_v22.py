"""End-to-end SLM evaluation audit (Nhánh B1 · GraphRAG v22) across v5 and v7 knowledge graphs."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from research_graph.knowledge import load_graph
from research_graph.rag import GraphRAG, resolve_default_experiment_manifest, validate_claims


class OracleSelectorSLM:
    """Simulated grounded <=9B selector preferring domain facts over generic paper titles."""

    def __init__(self, model_name: str = "liquid/lfm-3-1.7b:free"):
        self.model_name = model_name
        self.calls = 0

    def metadata(self) -> dict:
        return {"provider": "OpenRouter", "model": self.model_name, "free_only": True, "simulated": True}

    def complete_json(self, system: str, payload: dict, max_tokens: int = 1800, schema: dict | None = None):
        self.calls += 1
        facts = payload.get("facts") or []
        preferred = [f["id"] for f in facts if f.get("kind") != "paper"]
        if not preferred:
            preferred = [f["id"] for f in facts]
        return {"fact_ids": preferred[:4]}, {"model": self.model_name, "usage": {"prompt_tokens": 0, "completion_tokens": 0, "cost": 0}}


class PaperBiasedWeakSLM(OracleSelectorSLM):
    """Adversarial weak selector that always picks generic 'paper' facts when present."""

    def complete_json(self, system: str, payload: dict, max_tokens: int = 1800, schema: dict | None = None):
        self.calls += 1
        facts = payload.get("facts") or []
        papers = [f["id"] for f in facts if f.get("kind") == "paper"]
        picks = papers[:2] if papers else [f["id"] for f in facts[:2]]
        return {"fact_ids": picks}, {"model": self.model_name, "usage": {"prompt_tokens": 0, "completion_tokens": 0, "cost": 0}}


def run_slm_audit(out_path: Path | None = None) -> dict:
    v5_path = Path("results/research_asia/v5/collab/knowledge_graph.json.gz")
    v7_path = Path("results/research_asia/v7/openalex/cs_ir/knowledge_graph.json.gz")
    g5 = load_graph(v5_path)
    g7 = load_graph(v7_path)
    rag5 = GraphRAG(g5, experiment_manifest=resolve_default_experiment_manifest(g5, v5_path))
    rag7 = GraphRAG(g7, experiment_manifest=resolve_default_experiment_manifest(g7, v7_path))

    specs = [
        ("SLM_EXP_emerg_exact", "experiment_html", rag5,
         "Trong bài 2407.10112v1, EmerG đạt F1 bao nhiêu trên Taobao ở Warm-Up C?",
         lambda r: "S5.T1#S5.T1.2.42.9" in r["answer"] and "Warm-Up C" in r["answer"],
         "Retains exact HTML cell DOM ID and Warm-Up C under SLM"),
        ("SLM_EXP_open_datasets", "experiment_html", rag5,
         "EmerG được đánh giá trên những dataset nào?",
         lambda r: "Taobao" in r["answer"] and any(c for c in r.get("claims", []) if "Taobao" in c["text"]),
         "Retains dataset summary and experiment facts under SLM"),
        ("SLM_EXP_compare_models", "experiment_html", rag5,
         "So sánh LightGCN và NGCF trên Amazon-Book trong bài 2207.09051",
         lambda r: "LightGCN" in r["answer"] and "NGCF" in r["answer"] and ("So sánh trực tiếp" in r["answer"] or "Amazon-Book" in r["answer"]),
         "Retains model comparison values under SLM"),
        ("SLM_EXP_secogd_ir", "experiment_html", rag5,
         "Bài 2308.06480 đánh giá SeCoGD trên IR như thế nào?",
         lambda r: "SeCoGD" in r["answer"] and "S4.T3" in r["answer"],
         "Retains newly unlocked 2308.06480 SeCoGD on IR cell under SLM"),
        ("SLM_SOC_coauthor_pr", "social_analytics", rag5,
         "Tác giả nào có ảnh hưởng nhất trong mạng đồng tác giả?",
         lambda r: "Philip S. Yu" in r["answer"],
         "Retains #1 coauthor PageRank author Philip S. Yu under SLM"),
        ("SLM_SOC_scoped_kg", "scoped_analytics", rag5,
         "Tác giả nào nổi bật nhất về knowledge graphs?",
         lambda r: "knowledge graph" in r["answer"].lower() and any("lát cắt" in c["text"].lower() or "xếp hạng tác giả" in c["text"].lower() for c in r.get("claims", [])),
         "Retains topic-scoped author ranking claim under SLM"),
        ("SLM_SOC_comm_0_profile", "social_analytics", rag5,
         "Cộng đồng 0 gồm những tác giả lõi nào?",
         lambda r: "311" in r["answer"] and "Yao Hu" in r["answer"],
         "Retains Community 0 size 311 and nucleus Yao Hu under SLM"),
        ("SLM_SOC_org_ranking", "social_analytics", rag5,
         "Tổ chức nào có nhiều bài báo nhất trong bộ dữ liệu?",
         lambda r: "Xếp hạng tổ chức" in r["answer"],
         "Retains organization ranking claim under SLM"),
        ("SLM_SOC_coauthors", "social_analytics", rag5,
         "Ai là đồng tác giả nhiều nhất với Philip S. Yu?",
         lambda r: "Đồng tác giả" in r["answer"],
         "Retains top coauthors of Philip S. Yu under SLM"),
        ("SLM_SOC_network_stats", "social_analytics", rag5,
         "Mạng đồng tác giả có bao nhiêu tác giả, bao nhiêu cạnh và bao nhiêu cộng đồng?",
         lambda r: ("9.018" in r["answer"] or "9018" in r["answer"]) and ("35.745" in r["answer"] or "35745" in r["answer"]),
         "Retains exact KG totals 9,018 authors / 35,745 edges under SLM"),
        ("SLM_ENT_jie_tang_profile", "entity_profile", rag5,
         "Jie Tang nghiên cứu những chủ đề nào?",
         lambda r: "Hồ sơ Jie Tang" in r["answer"],
         "Retains Jie Tang entity research profile under SLM"),
        ("SLM_CMP_comm_0_vs_1", "compare", rag5,
         "So sánh Cộng đồng 0 và Cộng đồng 1",
         lambda r: "311" in r["answer"] and "297" in r["answer"] and "So sánh cộng đồng" in r["answer"],
         "Retains Community 0 vs 1 side-by-side comparison under SLM"),
        ("SLM_CMP_philip_vs_jie", "compare", rag5,
         "So sánh Philip S. Yu và Jie Tang",
         lambda r: "Philip S. Yu" in r["answer"] and "Jie Tang" in r["answer"] and "So sánh hồ sơ" in r["answer"],
         "Retains Philip S. Yu vs Jie Tang side-by-side comparison under SLM"),
        ("SLM_V7_author_T10203", "v7_openalex", rag7,
         "Tác giả nổi bật nhất trong chủ đề OpenAlex T10203 năm 2024?",
         lambda r: "T10203" in r["answer"] and "Xếp hạng tác giả" in r["answer"],
         "Retains OpenAlex T10203 author ranking claim under SLM"),
        ("SLM_V7_author_csIR", "v7_openalex", rag7,
         "Top tác giả trong cs.IR năm 2024?",
         lambda r: "cs.IR" in r["answer"] and "Xếp hạng tác giả" in r["answer"],
         "Retains cs.IR category author ranking claim under SLM"),
        ("SLM_V7_compare_topics", "v7_openalex", rag7,
         "So sánh OpenAlex T10203 và T10286 năm 2024",
         lambda r: "T10203" in r["answer"] and "T10286" in r["answer"],
         "Retains quantitative T10203 vs T10286 comparison under SLM"),
        ("SLM_PATH_intl_or_conn", "path_synthesis", rag5,
         "Tìm đường kết nối đồng tác giả giữa Philip S. Yu và Xiangnan He",
         lambda r: "COAUTHOR_WITH" in r["answer"] and any(c.get("path_ids") for c in r.get("claims", [])),
         "Retains path_ids and COAUTHOR_WITH chain under SLM"),
    ]

    oracle_rows = []
    weak_rows = []
    for cid, cat, eng, q, pred, desc in specs:
        s_ora = OracleSelectorSLM()
        r_ora = eng.answer(q, s_ora)
        ok_ora = r_ora.get("mode") == "openrouter_slm" and bool(pred(r_ora))
        oracle_rows.append({
            "id": cid, "category": cat, "question": q, "expected": desc,
            "passed": bool(ok_ora), "mode": r_ora.get("mode"),
            "facts_count": len(eng.fact_bank(r_ora)),
            "selected": r_ora.get("selected_fact_ids"),
            "answer_preview": r_ora.get("answer", "")[:180],
        })

        s_weak = PaperBiasedWeakSLM()
        r_weak = eng.answer(q, s_weak)
        ok_weak = r_weak.get("mode") == "openrouter_slm" and bool(pred(r_weak))
        weak_rows.append({
            "id": cid + "_WEAK", "category": cat, "question": q, "expected": desc,
            "passed": bool(ok_weak), "mode": r_weak.get("mode"),
            "slm_selected": r_weak.get("slm_selected_fact_ids"),
            "supplemented": r_weak.get("supplemented_fact_ids"),
            "answer_preview": r_weak.get("answer", "")[:180],
        })

    # Zero-call safety checks on negative/unverified queries under SLM
    neg_qs = [
        "FakeModel đánh giá trên Taobao như thế nào?",
        "batch size trên Taobao là bao nhiêu?",
        "Xu hướng lượng tử hóa năm 2028 là gì?",
    ]
    neg_ok = []
    for nq in neg_qs:
        s_neg = OracleSelectorSLM()
        rn = rag5.answer(nq, s_neg)
        neg_ok.append(rn["mode"] == "insufficient_evidence" and rn["sources"] == [] and s_neg.calls == 0)

    # Injection / validate_claims check on DOM anchor vs bogus citation
    dom_ctx = {"sources": [{"id": "S1", "paper_id": "2407.10112"}], "paths": []}
    dom_claims = validate_claims({
        "claims": [
            {"text": "Sự kiện thực nghiệm (2407.10112v1, S5.T1#S5.T1.2.42.9): EmerG evaluated_on Taobao.", "source_ids": ["S1"]},
            {"text": "Giả mạo nguồn S1 trong nội dung.", "source_ids": ["S1"]},
        ]
    }, dom_ctx)
    val_ok = len(dom_claims) == 1 and "S5.T1" in dom_claims[0]["text"]

    summary = {
        "oracle_slm_passed": sum(1 for r in oracle_rows if r["passed"]),
        "oracle_slm_total": len(oracle_rows),
        "weak_slm_passed": sum(1 for r in weak_rows if r["passed"]),
        "weak_slm_total": len(weak_rows),
        "negative_zero_call_passed": sum(1 for x in neg_ok if x),
        "negative_zero_call_total": len(neg_ok),
        "dom_validate_claims_passed": val_ok,
        "oracle_cases": oracle_rows,
        "weak_cases": weak_rows,
    }
    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return summary


def run_live_slm_smoke(out_path: Path | None = None) -> dict:
    """Run a 5-query live OpenRouter smoke using the configured <=9B free model."""
    import time
    from research_graph.slm import OpenRouterSLM, SLMError

    v5_path = Path("results/research_asia/v5/collab/knowledge_graph.json.gz")
    v7_path = Path("results/research_asia/v7/openalex/cs_ir/knowledge_graph.json.gz")
    g5 = load_graph(v5_path)
    g7 = load_graph(v7_path)
    rag5 = GraphRAG(g5, experiment_manifest=resolve_default_experiment_manifest(g5, v5_path))
    rag7 = GraphRAG(g7, experiment_manifest=resolve_default_experiment_manifest(g7, v7_path))

    slm = OpenRouterSLM(timeout=45)
    meta = slm.check_available()
    live_specs = [
        ("LIVE_EXP_emerg_exact", rag5, "Trong bài 2407.10112v1, EmerG đạt F1 bao nhiêu trên Taobao ở Warm-Up C?",
         lambda r: "S5.T1#S5.T1.2.42.9" in r["answer"] and "Warm-Up C" in r["answer"]),
        ("LIVE_SOC_scoped_kg", rag5, "Tác giả nào nổi bật nhất về knowledge graphs?",
         lambda r: "knowledge graph" in r["answer"].lower() and "Xếp hạng tác giả" in r["answer"]),
        ("LIVE_CMP_comm_0_1", rag5, "So sánh Cộng đồng 0 và Cộng đồng 1",
         lambda r: "311" in r["answer"] and "297" in r["answer"]),
        ("LIVE_CMP_philip_jie", rag5, "So sánh Philip S. Yu và Jie Tang",
         lambda r: "Philip S. Yu" in r["answer"] and "Jie Tang" in r["answer"]),
        ("LIVE_V7_T10203", rag7, "Tác giả nổi bật nhất trong chủ đề OpenAlex T10203 năm 2024?",
         lambda r: "T10203" in r["answer"] and "Xếp hạng tác giả" in r["answer"]),
    ]
    rows = []
    for cid, eng, q, pred in live_specs:
        t0 = time.perf_counter()
        res = eng.answer(q, slm)
        dt_ms = round((time.perf_counter() - t0) * 1000, 1)
        passed = res.get("mode") == "openrouter_slm" and bool(pred(res))
        rows.append({
            "id": cid, "question": q, "mode": res.get("mode"), "passed": passed,
            "slm_selected_fact_ids": res.get("slm_selected_fact_ids"),
            "supplemented_fact_ids": res.get("supplemented_fact_ids"),
            "selected_fact_ids": res.get("selected_fact_ids"),
            "usage": (res.get("usage") or {}).get("usage"),
            "api_error": res.get("api_error"),
            "elapsed_ms": dt_ms,
            "answer_preview": res.get("answer", "")[:220],
        })
    summary = {
        "model_meta": meta,
        "passed": sum(1 for r in rows if r["passed"]),
        "total": len(rows),
        "cases": rows,
    }
    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Run end-to-end GraphRAG + SLM evaluation audit.")
    parser.add_argument("--out", type=Path, help="Optional JSON output path")
    parser.add_argument("--live-out", type=Path, help="Optional live OpenRouter 5-query smoke output path")
    args = parser.parse_args()
    summary = run_slm_audit(args.out)
    print(
        f"SLM Audit: oracle={summary['oracle_slm_passed']}/{summary['oracle_slm_total']}, "
        f"weak_supp={summary['weak_slm_passed']}/{summary['weak_slm_total']}, "
        f"neg_zero_call={summary['negative_zero_call_passed']}/{summary['negative_zero_call_total']}, "
        f"dom_validate={summary['dom_validate_claims_passed']}"
    )
    failed = [c for c in summary["oracle_cases"] + summary["weak_cases"] if not c["passed"]]
    if failed:
        print("Failed sample:")
        for c in failed[:12]:
            print(f"  - [{c['id']}] mode={c['mode']} | ans={c['answer_preview']!r}")
    if args.live_out is not None:
        live = run_live_slm_smoke(args.live_out)
        print(f"Live OpenRouter Smoke ({live['model_meta']['model']}): {live['passed']}/{live['total']}")
        for c in live["cases"]:
            print(f"  - [{c['id']}] passed={c['passed']} mode={c['mode']} sel={c['slm_selected_fact_ids']} supp={c['supplemented_fact_ids']} err={c['api_error']}")


if __name__ == "__main__":
    main()
