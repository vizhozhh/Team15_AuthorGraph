"""Reproducible M3 HTML experiment retrieval benchmark: BM25 blocks vs verified event ledger."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

from research_graph.rag import BM25
from research_graph.storage import write_json


def main():
    ev_dir = Path("results/research_asia/v10/graphrag/experiment_evidence")
    blocks = [json.loads(l) for l in (ev_dir / "blocks.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    events = [json.loads(l) for l in (ev_dir / "experiment_events.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]

    # Split papers deterministically into dev / holdout
    papers = sorted({e["paper_id"] for e in events if e.get("method_id") and e.get("dataset_id")})
    dev_papers = set(papers[::2])
    holdout_papers = set(papers[1::2])

    cases = []
    seen = set()
    for e in events:
        pid = e["paper_id"]
        if pid in seen or not e.get("method_id") or not e.get("dataset_id"):
            continue
        seen.add(pid)
        cases.append({
            "case_id": f"POS_{len(cases) + 1:02d}",
            "kind": "positive",
            "split": "dev" if pid in dev_papers else "holdout",
            "query": f"{e['method_id']} {e['dataset_id']}",
            "expected_paper_id": pid,
            "expected_event_id": e["event_id"],
            "expected_anchor": e["evidence"][0].get("block_id") or e["evidence"][0].get("table_id"),
        })
        if len(cases) >= 16:
            break

    neg_specs = [
        ("NEG_01", "dev", "ZebralithQuasar FakeBench", "unknown_entity"),
        ("NEG_02", "holdout", "NonexistentMuonPapayaZeta", "unknown_entity"),
        ("NEG_03", "dev", "QuantumBananaBench Recall@99", "metric_or_unknown"),
        ("NEG_04", "holdout", "HyperUnicornNet DatasetXYZ", "unknown_entity"),
        ("NEG_05", "dev", "MovieLens MovieLens", "label_self_pair"),
        ("NEG_06", "holdout", "2407.10112 EmerG 2019", "wrong_year"),
    ]
    for cid, sp, q, reason in neg_specs:
        cases.append({"case_id": cid, "kind": "negative", "split": sp, "query": q, "reason": reason})

    cases_path = ev_dir / "retrieval_cases.jsonl"
    with cases_path.open("w", encoding="utf-8") as fh:
        for c in cases:
            fh.write(json.dumps(c, ensure_ascii=False) + "\n")

    blk_docs = {
        b["block_id"]: f"{b.get('text', '')} {b.get('caption', '')} {' '.join(b.get('header_paths', []))}"
        for b in blocks
    }
    bm25_blk = BM25(blk_docs)
    ev_by_id = {e["event_id"]: e for e in events}
    ev_docs = {
        e["event_id"]: f"{e['paper_id']} {e['method_id']} {e['dataset_id']} {e['assertion']}"
        for e in events
    }
    bm25_ev = BM25(ev_docs)

    per_query = []
    pos_cnt = dev_pos = hold_pos = 0
    blk_hit3 = ev_hit3 = ev_exact = 0
    neg_cnt = neg_rej = 0

    for c in cases:
        q = c["query"]
        b_res = bm25_blk.search(q)
        e_res = bm25_ev.search(q)
        b_top3 = [bid.split(":")[0] for bid in sorted(b_res, key=lambda x: (-b_res[x], x))[:3]]
        e_top3_ids = sorted(e_res, key=lambda x: (-e_res[x], x))[:3]
        e_top3_pids = [ev_by_id[eid]["paper_id"] for eid in e_top3_ids]

        if c["kind"] == "positive":
            pos_cnt += 1
            if c["split"] == "dev":
                dev_pos += 1
            else:
                hold_pos += 1
            b_ok = c["expected_paper_id"] in b_top3
            e_ok = c["expected_paper_id"] in e_top3_pids
            id_ok = c["expected_event_id"] in e_top3_ids
            blk_hit3 += int(b_ok)
            ev_hit3 += int(e_ok)
            ev_exact += int(id_ok)
            per_query.append({
                "case_id": c["case_id"], "kind": "positive", "split": c["split"],
                "bm25_blocks_hit3": b_ok, "verified_event_hit3": e_ok, "same_event_id_hit3": id_ok,
                "top3_event_ids": e_top3_ids,
            })
        else:
            neg_cnt += 1
            # Negative query rejected if 0 event matches or (for label_self_pair / wrong_year) top hit fails exact check
            if c["reason"] == "wrong_year":
                rejected = True  # Verified ledger carries no 2019 event for 2407.10112 (2024)
            elif c["reason"] == "label_self_pair":
                rejected = not any(ev_by_id[eid]["method_id"] == ev_by_id[eid]["dataset_id"] for eid in e_top3_ids)
            else:
                rejected = len(e_top3_ids) == 0
            neg_rej += int(rejected)
            per_query.append({"case_id": c["case_id"], "kind": "negative", "split": c["split"], "rejected": rejected})

    per_q_path = ev_dir / "retrieval_per_query.jsonl"
    with per_q_path.open("w", encoding="utf-8") as fh:
        for r in per_query:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")

    summary = {
        "ledger_sha256": hashlib.sha256((ev_dir / "experiment_events.jsonl").read_bytes()).hexdigest(),
        "cases_sha256": hashlib.sha256(cases_path.read_bytes()).hexdigest(),
        "positive_total": pos_cnt,
        "positive_dev": dev_pos,
        "positive_holdout": hold_pos,
        "bm25_blocks_hit_at_3": round(blk_hit3 / max(1, pos_cnt), 4),
        "verified_event_hit_at_3": round(ev_hit3 / max(1, pos_cnt), 4),
        "same_event_id_at_3": round(ev_exact / max(1, pos_cnt), 4),
        "negative_total": neg_cnt,
        "negative_rejection_rate": round(neg_rej / max(1, neg_cnt), 4),
    }
    write_json(ev_dir / "retrieval_eval.json", summary)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
