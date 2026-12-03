"""P1 Bước 4: Paper-grouped dev/holdout HTML experiment retrieval evaluation (>=6 holdout papers, >=12 pos, >=12 neg)."""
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
    ev_dir = Path("results/research_asia/v12/graphrag/experiment_evidence")
    ledger_path = ev_dir / "experiment_events.jsonl"
    manifest_path = ev_dir / "experiment_manifest.json"
    blocks_path = ev_dir / "blocks.jsonl"

    g_v5 = load_graph("results/research_asia/v5/collab/knowledge_graph.json.gz")
    rag = GraphRAG(g_v5, experiment_ledger=ledger_path, experiment_manifest=manifest_path)
    events = rag.all_verified_exp_events
    blocks = [json.loads(l) for l in blocks_path.read_text(encoding="utf-8").splitlines() if l.strip()]

    # Group verified events strictly by paper_id -> zero paper overlap between dev and holdout
    papers_with_valid_events = sorted({
        ev["paper_id"] for ev in events
        if f"paper:{ev['paper_id']}" in rag.papers and len(str(ev.get("method_id", ""))) >= 3 and ev.get("dataset_id")
    })
    dev_papers = set(papers_with_valid_events[::2])
    holdout_papers = set(papers_with_valid_events[1::2])
    assert dev_papers.isdisjoint(holdout_papers)

    pos_cases = []
    seen_pairs = set()
    # Prioritized EmerG pairs in dev/holdout
    for pid in papers_with_valid_events:
        split = "dev" if pid in dev_papers else "holdout"
        p_evs = [ev for ev in events if ev["paper_id"] == pid and ev.get("method_id") and len(str(ev.get("method_id", ""))) >= 3 and ev.get("dataset_id")]
        for ev in p_evs[:2]:
            mid, did = ev["method_id"], ev["dataset_id"]
            if (pid, mid.lower(), did.lower()) in seen_pairs:
                continue
            seen_pairs.add((pid, mid.lower(), did.lower()))
            pos_cases.append({
                "case_id": f"V12_POS_{len(pos_cases) + 1:02d}",
                "kind": "positive",
                "split": split,
                "query": f"Bài {pid} đánh giá {mid} trên {did} như thế nào?",
                "expected_paper_id": pid,
                "expected_method": mid,
                "expected_dataset": did,
                "expected_version": ev["arxiv_version"],
                "expected_year": int(rag.papers[f"paper:{pid}"]["year"]),
                "expected_event_id": ev["event_id"],
            })
            if len(pos_cases) >= 16:
                break
        if len(pos_cases) >= 16:
            break

    neg_cases = [
        {"case_id": "V12_NEG_01", "kind": "negative", "split": "dev", "query": "Bài 2407.10112 có đánh giá EmerG trên ImageNet không?"},
        {"case_id": "V12_NEG_02", "kind": "negative", "split": "holdout", "query": "EmerG đánh giá trên ImageNet"},
        {"case_id": "V12_NEG_03", "kind": "negative", "split": "dev", "query": "Taobao được đánh giá trên EmerG phải không?"},
        {"case_id": "V12_NEG_04", "kind": "negative", "split": "holdout", "query": "EmerG được huấn luyện trên Taobao không?"},
        {"case_id": "V12_NEG_05", "kind": "negative", "split": "dev", "query": "EmerG đánh giá trên zebralithquasar"},
        {"case_id": "V12_NEG_06", "kind": "negative", "split": "holdout", "query": "Bài 2407.10112 đánh giá ZebralithQuasar trên Taobao không?"},
        {"case_id": "V12_NEG_07", "kind": "negative", "split": "dev", "query": "EmerG trên Taobao năm 2019"},
        {"case_id": "V12_NEG_08", "kind": "negative", "split": "holdout", "query": "Bài 2407.10112v999 đánh giá EmerG trên Taobao không?"},
        {"case_id": "V12_NEG_09", "kind": "negative", "split": "dev", "query": "Bài 2207.09051 đánh giá Amazon-CD5 trên Amazon"},
        {"case_id": "V12_NEG_10", "kind": "negative", "split": "holdout", "query": "MovieLens đánh giá trên MovieLens"},
        {"case_id": "V12_NEG_11", "kind": "negative", "split": "dev", "query": "Bài 2207.05584 đánh giá The trên MovieLens"},
        {"case_id": "V12_NEG_12", "kind": "negative", "split": "holdout", "query": "Bài 2509.20904 đánh giá Furthermore trên Amazon"},
    ]
    all_cases = pos_cases + neg_cases
    cases_path = ev_dir / "v12_retrieval_cases.jsonl"
    with cases_path.open("w", encoding="utf-8") as fh:
        for c in all_cases:
            fh.write(json.dumps(c, ensure_ascii=False) + "\n")

    blk_docs = {b["block_id"]: f"{b.get('text', '')} {b.get('caption', '')} {' '.join(b.get('header_paths', []))}" for b in blocks}
    bm25_blk = BM25(blk_docs)

    pos_total = p_hit3 = ev_hit3 = pair_ok = bm25_p_hit3 = 0
    neg_total = neg_rej = out_scope = 0
    holdout_pos = holdout_ev_hit3 = 0

    per_query = []
    for c in all_cases:
        res = rag.answer(c["query"])
        srcs = res.get("sources") or []
        evs = res.get("experiment_events") or []
        b_res = bm25_blk.search(c["query"])
        b_top3_pids = [bid.split(":")[0] for bid in sorted(b_res, key=lambda x: (-b_res[x], x))[:3]]

        if c["kind"] == "positive":
            pos_total += 1
            ph = c["expected_paper_id"] in [s["paper_id"] for s in srcs[:3]]
            eh = any(
                e["paper_id"] == c["expected_paper_id"]
                and e["arxiv_version"] == c["expected_version"]
                and c["expected_method"].lower() == str(e.get("method_id", "")).lower()
                and c["expected_dataset"].lower() in str(e.get("dataset_id", "")).lower()
                and (e["evidence"][0].get("dom_id") or e["evidence"][0].get("table_id") or e["evidence"][0].get("block_id"))
                for e in evs[:3]
            )
            yr_ok = all(int(s["year"]) == c["expected_year"] for s in srcs)
            if not yr_ok:
                out_scope += 1
            p_hit3 += int(ph)
            ev_hit3 += int(eh)
            pair_ok += int(ph and eh and yr_ok)
            bm25_p_hit3 += int(c["expected_paper_id"] in b_top3_pids)
            if c["split"] == "holdout":
                holdout_pos += 1
                holdout_ev_hit3 += int(eh)
            per_query.append({"case_id": c["case_id"], "kind": "positive", "split": c["split"], "paper_hit3": ph, "event_anchor_hit3": eh, "year_ok": yr_ok})
        else:
            neg_total += 1
            rej = res.get("mode") == "insufficient_evidence" and len(srcs) == 0 and len(evs) == 0
            if not rej:
                out_scope += len(srcs)
            neg_rej += int(rej)
            per_query.append({"case_id": c["case_id"], "kind": "negative", "split": c["split"], "rejected": rej, "mode": res.get("mode")})

    with (ev_dir / "v12_retrieval_per_query.jsonl").open("w", encoding="utf-8") as fh:
        for r in per_query:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")

    summary = {
        "dev_papers_count": len(dev_papers),
        "holdout_papers_count": len(holdout_papers),
        "paper_overlap": len(dev_papers & holdout_papers),
        "positive_total": pos_total,
        "negative_total": neg_total,
        "paper_hit_at_3": round(p_hit3 / max(1, pos_total), 4),
        "event_anchor_hit_at_3": round(ev_hit3 / max(1, pos_total), 4),
        "holdout_event_anchor_hit_at_3": round(holdout_ev_hit3 / max(1, holdout_pos), 4),
        "pair_accuracy": round(pair_ok / max(1, pos_total), 4),
        "bm25_blocks_paper_hit_at_3": round(bm25_p_hit3 / max(1, pos_total), 4),
        "negative_rejection_rate": round(neg_rej / max(1, neg_total), 4),
        "out_of_scope_citations": out_scope,
        "cases_sha256": _sha256(cases_path),
    }
    write_json(ev_dir / "v12_retrieval_eval.json", summary)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
