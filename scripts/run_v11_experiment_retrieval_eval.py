"""M3 app-routed HTML experiment retrieval evaluator: calls GraphRAG.answer() on locked cases."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

from research_graph.knowledge import load_graph
from research_graph.rag import BM25, GraphRAG
from research_graph.storage import write_json


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    out_dir = Path("results/research_asia/v11/graphrag/experiment_evidence")
    out_dir.mkdir(parents=True, exist_ok=True)

    v10_ev_dir = Path("results/research_asia/v10/graphrag/experiment_evidence")
    ledger_path = v10_ev_dir / "experiment_events.jsonl"
    blocks_path = v10_ev_dir / "blocks.jsonl"

    g_v5 = load_graph("results/research_asia/v5/collab/knowledge_graph.json.gz")
    manifest = {
        "kg_sha256": g_v5.graph.get("snapshot_sha256"),
        "ledger_path": str(ledger_path.resolve()),
        "ledger_sha256": _sha256(ledger_path),
        "blocks_sha256": _sha256(blocks_path),
        "parser_version": "exp-evidence-v3",
        "excluded_role_errors": ["Amazon-CD5->Amazon"],
    }
    manifest_path = out_dir / "experiment_manifest.json"
    write_json(manifest_path, manifest)

    rag = GraphRAG(g_v5, experiment_ledger=ledger_path, experiment_manifest=manifest_path)
    events = rag.all_verified_exp_events
    blocks = [json.loads(l) for l in blocks_path.read_text(encoding="utf-8").splitlines() if l.strip()]

    # Build locked positive & negative cases routed through GraphRAG.answer()
    cases = [
        {"case_id": "EXP_POS_01", "kind": "positive", "split": "dev", "query": "Bài 2407.10112 đánh giá EmerG trên Taobao như thế nào?", "expected_paper_id": "2407.10112", "expected_method": "EmerG", "expected_dataset": "Taobao", "expected_year": 2024},
        {"case_id": "EXP_POS_02", "kind": "positive", "split": "holdout", "query": "EmerG trên Taobao", "expected_paper_id": "2407.10112", "expected_method": "EmerG", "expected_dataset": "Taobao", "expected_year": 2024},
        {"case_id": "EXP_POS_03", "kind": "positive", "split": "dev", "query": "Bài 2407.10112 đánh giá EmerG trên MovieLens như thế nào?", "expected_paper_id": "2407.10112", "expected_method": "EmerG", "expected_dataset": "MovieLens", "expected_year": 2024},
        {"case_id": "EXP_POS_04", "kind": "positive", "split": "holdout", "query": "EmerG trên MovieLens", "expected_paper_id": "2407.10112", "expected_method": "EmerG", "expected_dataset": "MovieLens", "expected_year": 2024},
    ]
    seen_pairs = {("2407.10112", "emerg", "taobao"), ("2407.10112", "emerg", "movielens")}
    for ev in events:
        pid = ev["paper_id"]
        mid = str(ev.get("method_id") or "")
        did = str(ev.get("dataset_id") or "")
        if not mid or not did or len(mid) < 3 or (pid, mid.lower(), did.lower()) in seen_pairs:
            continue
        if f"paper:{pid}" not in rag.papers:
            continue
        seen_pairs.add((pid, mid.lower(), did.lower()))
        sp = "dev" if len(cases) % 2 == 0 else "holdout"
        cases.append({
            "case_id": f"EXP_POS_{len(cases) + 1:02d}",
            "kind": "positive",
            "split": sp,
            "query": f"{mid} trên {did}",
            "expected_paper_id": pid,
            "expected_method": mid,
            "expected_dataset": did,
            "expected_year": int(rag.papers[f"paper:{pid}"]["year"]),
        })
        if len(cases) >= 12:
            break

    neg_cases = [
        {"case_id": "EXP_NEG_01", "kind": "negative", "split": "dev", "query": "Bài 2407.10112 có đánh giá EmerG trên ImageNet không?", "reason": "absent_dataset_on_paper"},
        {"case_id": "EXP_NEG_02", "kind": "negative", "split": "holdout", "query": "EmerG đánh giá trên ImageNet", "reason": "absent_dataset"},
        {"case_id": "EXP_NEG_03", "kind": "negative", "split": "dev", "query": "EmerG trên Taobao năm 2019", "reason": "wrong_year"},
        {"case_id": "EXP_NEG_04", "kind": "negative", "split": "holdout", "query": "Bài 2207.09051 đánh giá Amazon-CD5 trên Amazon", "reason": "dataset_as_method_role_error"},
        {"case_id": "EXP_NEG_05", "kind": "negative", "split": "dev", "query": "MovieLens đánh giá trên MovieLens", "reason": "label_self_pair"},
        {"case_id": "EXP_NEG_06", "kind": "negative", "split": "holdout", "query": "ZebralithQuasar trên FakeBench", "reason": "unknown_entity"},
    ]
    all_cases = cases + neg_cases
    cases_path = out_dir / "retrieval_cases.jsonl"
    with cases_path.open("w", encoding="utf-8") as fh:
        for c in all_cases:
            fh.write(json.dumps(c, ensure_ascii=False) + "\n")

    blk_docs = {b["block_id"]: f"{b.get('text', '')} {b.get('caption', '')} {' '.join(b.get('header_paths', []))}" for b in blocks}
    bm25_blk = BM25(blk_docs)

    per_query = []
    pos_total = pos_paper_hit3 = pos_event_anchor_hit3 = pos_pair_ok = 0
    bm25_blk_hit3 = 0
    neg_total = neg_rejected = out_of_scope_cites = 0

    for c in all_cases:
        res = rag.answer(c["query"])
        sources = res.get("sources") or []
        evs = res.get("experiment_events") or []
        b_res = bm25_blk.search(c["query"])
        b_top3_pids = [bid.split(":")[0] for bid in sorted(b_res, key=lambda x: (-b_res[x], x))[:3]]

        if c["kind"] == "positive":
            pos_total += 1
            p_hit = c["expected_paper_id"] in [s["paper_id"] for s in sources[:3]]
            ev_ok = any(
                e.get("paper_id") == c["expected_paper_id"]
                and c["expected_method"].lower() == str(e.get("method_id", "")).lower()
                and c["expected_dataset"].lower() in str(e.get("dataset_id", "")).lower()
                and (e["evidence"][0].get("block_id") or e["evidence"][0].get("table_id") or e["evidence"][0].get("dom_id"))
                for e in evs
            )
            yr_ok = all(int(s["year"]) == c["expected_year"] for s in sources)
            if not yr_ok:
                out_of_scope_cites += 1
            pos_paper_hit3 += int(p_hit)
            pos_event_anchor_hit3 += int(ev_ok)
            pos_pair_ok += int(p_hit and ev_ok and yr_ok)
            bm25_blk_hit3 += int(c["expected_paper_id"] in b_top3_pids)
            per_query.append({
                "case_id": c["case_id"], "kind": "positive", "split": c["split"],
                "intent": (res.get("query_plan") or {}).get("intent"),
                "paper_hit3": p_hit, "event_anchor_hit3": ev_ok, "year_ok": yr_ok,
                "bm25_blocks_hit3": c["expected_paper_id"] in b_top3_pids,
            })
        else:
            neg_total += 1
            rejected = res.get("mode") == "insufficient_evidence" and len(sources) == 0 and len(evs) == 0
            if not rejected:
                out_of_scope_cites += len(sources)
            neg_rejected += int(rejected)
            per_query.append({
                "case_id": c["case_id"], "kind": "negative", "split": c["split"],
                "mode": res.get("mode"), "intent": (res.get("query_plan") or {}).get("intent"),
                "rejected": rejected,
            })

    with (out_dir / "retrieval_per_query.jsonl").open("w", encoding="utf-8") as fh:
        for r in per_query:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")

    summary = {
        "experiment_layer_status": rag.experiment_layer_status,
        "manifest_sha256": _sha256(manifest_path),
        "cases_sha256": _sha256(cases_path),
        "positive_total": pos_total,
        "paper_hit_at_3": round(pos_paper_hit3 / max(1, pos_total), 4),
        "event_and_anchor_hit_at_3": round(pos_event_anchor_hit3 / max(1, pos_total), 4),
        "pair_accuracy": round(pos_pair_ok / max(1, pos_total), 4),
        "bm25_blocks_hit_at_3": round(bm25_blk_hit3 / max(1, pos_total), 4),
        "negative_total": neg_total,
        "negative_rejection_rate": round(neg_rejected / max(1, neg_total), 4),
        "out_of_scope_citations": out_of_scope_cites,
    }
    write_json(out_dir / "retrieval_eval.json", summary)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
