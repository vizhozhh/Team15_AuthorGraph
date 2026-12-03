"""Part B v7: Conservative clause-based SciER rules, dev error breakdown, and 429-safe verifier."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

from research_graph.evaluation import scores
from research_graph.slm import OpenRouterSLM, SLMError, SLMRateLimitError
from research_graph.storage import load_env, write_json
from scripts.eval_scier_v6 import (
    TARGET_PAIRS,
    build_train_lexicon,
    extract_gold_target_rels,
    load_split,
    norm_span,
    open_candidates,
)


def split_clauses_with_offsets(sentence: str) -> list[tuple[int, int, str]]:
    """Split sentence into clauses preserving character offsets for cross-clause prevention."""
    seps = [m.span() for m in re.finditer(r"(?:;\s+|,\s+(?:while|whereas|and\s+for|but)\s+|\s+while\s+|\s+whereas\s+)", sentence, re.I)]
    clauses = []
    cur = 0
    for s, e in seps:
        clauses.append((cur, s, sentence[cur:s]))
        cur = e
    clauses.append((cur, len(sentence), sentence[cur:]))
    return clauses


def _clause_for(clauses: list[tuple[int, int, str]], start: int, end: int) -> tuple[int, int, str] | None:
    for cs, ce, ctext in clauses:
        if cs <= start and end <= ce + 1:
            return (cs, ce, ctext)
    return None


def classify_clause_conservative(sentence: str, head: dict, tail: dict) -> str | None:
    """Conservative same-clause Subject-Cue-Object rule without proximity fallback."""
    clauses = split_clauses_with_offsets(sentence)
    hc = _clause_for(clauses, head["start"], head["end"])
    tc = _clause_for(clauses, tail["start"], tail["end"])
    if hc is None or tc is None or hc[:2] != tc[:2]:
        return None
    c_start, _, c_text = hc
    c_low = c_text.lower()
    h_rel_s, h_rel_e = head["start"] - c_start, head["end"] - c_start
    t_rel_s, t_rel_e = tail["start"] - c_start, tail["end"] - c_start
    lo_rel = min(h_rel_e, t_rel_e)
    hi_rel = max(h_rel_s, t_rel_s)
    between = c_low[lo_rel:hi_rel]

    # Negative / prior-work / future-work guards
    if re.search(r"\b(?:not|never|fail to|fails to|without|neither|cannot|no)\b", c_low):
        return None
    if re.search(r"\b(?:future work|plan to|will be evaluated|previous work|prior work|et al\.)\b", c_low):
        return None

    if head["type"] == "Method" and tail["type"] == "Dataset":
        # Guard: 'trained on X and evaluated on Y' -> X is NOT Evaluated-With
        trained_m = re.search(r"\btrained on\s+([^,.;]+?)\s+and\s+(?:evaluated|tested|validated)\s+on\b", c_low)
        if trained_m and tail["norm"] in trained_m.group(1):
            return None
        # Require explicit evaluation cue in clause, and head before tail (or passive 'Dataset is used to evaluate Method')
        if h_rel_s < t_rel_s and re.search(r"\b(?:evaluat\w*|test\w*|benchmark\w*|validat\w*|experiment\w*)\s+(?:on|using|across|over|with)\b", between):
            return "Evaluated-With"
        if h_rel_s < t_rel_s and re.search(r"\b(?:we|our)\s+(?:evaluat\w*|test\w*|benchmark\w*|validat\w*)\b", c_low[:h_rel_s]) and re.search(r"\b(?:on|using|across|over)\b", between):
            return "Evaluated-With"
        return None

    if head["type"] == "Method" and tail["type"] == "Task":
        if h_rel_s < t_rel_s and re.search(r"\b(?:for|to solve|to address|to tackle|applied to|used for|designed for)\b", between):
            return "Used-For"
        return None
    return None


def stable_sentence_id(split: str, doc_id: str, idx: int, sentence: str) -> str:
    h = hashlib.sha256(sentence.encode("utf-8")).hexdigest()[:8]
    return f"{split}:{doc_id}#{idx}:{h}"


def dev_error_breakdown(rows: list[dict], lexicon: dict[str, set[str]], max_k: int = 12) -> dict:
    counts = Counter()
    for row in rows:
        sent = row["sentence"]
        cands = open_candidates(sent, lexicon, max_k=max_k)
        cand_set = {(c["norm"], c["type"]) for c in cands}
        for g in extract_gold_target_rels(row):
            if g[2] != "Evaluated-With":
                continue
            has_h = (g[0], g[1]) in cand_set
            has_t = (g[3], g[4]) in cand_set
            if has_h and has_t:
                counts["both_found"] += 1
            elif has_h:
                counts["only_method"] += 1
            elif has_t:
                counts["only_dataset"] += 1
            else:
                counts["neither_found"] += 1
    return dict(counts)


def run_verifier_with_checkpoint(
    rows: list[dict],
    split_name: str,
    lexicon: dict[str, set[str]],
    slm: OpenRouterSLM | None,
    checkpoint_path: Path,
    max_api_requests: int = 2,
    offline: bool = False,
) -> dict:
    """Run checkpointed API verification; stop immediately on first SLMRateLimitError (429)."""
    ckpt = json.loads(checkpoint_path.read_text(encoding="utf-8")) if checkpoint_path.exists() else {"records": {}}
    records = ckpt["records"]
    stats = Counter()
    blocked_rate_limit = False
    rate_limit_info = None
    attempted_live = 0

    for idx, row in enumerate(rows):
        sent = row["sentence"]
        sid = stable_sentence_id(split_name, row["doc_id"], idx, sent)
        cands = open_candidates(sent, lexicon, max_k=12)
        pairs = []
        p_idx = 1
        for h in cands:
            if h["type"] != "Method":
                continue
            for t in cands:
                if t["type"] == "Dataset":
                    pairs.append({"pair_id": f"p{p_idx}", "head": h, "tail": t})
                    p_idx += 1
        if not pairs:
            stats["no_candidate_pairs"] += 1
            continue
        stats["scheduled"] += 1
        ckey = hashlib.sha256(json.dumps([sid, sent, [(p["pair_id"], p["head"]["norm"], p["tail"]["norm"]) for p in pairs], slm.model if slm else "offline"], sort_keys=True).encode()).hexdigest()

        if ckey in records and records[ckey].get("status") == "valid":
            stats["covered_by_cache"] += 1
            stats["valid"] += 1
            continue
        if offline or slm is None or blocked_rate_limit or attempted_live >= max_api_requests:
            stats["pending"] += 1
            continue

        attempted_live += 1
        stats["attempted"] += 1
        try:
            from scripts.eval_scier_v6 import verify_api_batch
            lbls, meta = verify_api_batch(sent, pairs, slm, {}, ckey)
            records[ckey] = {"sentence_id": sid, "status": "valid", "labels": lbls, "model": slm.model, "cost": meta.get("cost"), "timestamp": datetime.now(timezone.utc).isoformat()}
            stats["valid"] += 1
            write_json(checkpoint_path, {"records": records})
        except SLMRateLimitError as exc:
            blocked_rate_limit = True
            rate_limit_info = {"error": str(exc), "http_status": 429, "timestamp": datetime.now(timezone.utc).isoformat()}
            stats["blocked_rate_limit"] += 1
            stats["pending"] += 1
            write_json(checkpoint_path, {"records": records, "rate_limit_info": rate_limit_info})
        except SLMError as exc:
            records[ckey] = {"sentence_id": sid, "status": "invalid", "error": str(exc)}
            stats["invalid"] += 1
            write_json(checkpoint_path, {"records": records})

    return {
        "scheduled": stats["scheduled"],
        "attempted": stats["attempted"],
        "valid": stats["valid"],
        "covered_by_cache": stats["covered_by_cache"],
        "pending": stats["pending"],
        "blocked_rate_limit": stats["blocked_rate_limit"],
        "invalid": stats["invalid"],
        "rate_limit_info": rate_limit_info,
        "cohort_score_ready": (stats["pending"] == 0 and stats["invalid"] == 0),
    }


def eval_clause_split(rows: list[dict], split_name: str, lexicon: dict[str, set[str]]) -> dict:
    gold_rel, pred_rel = set(), set()
    examples = defaultdict(list)
    for idx, row in enumerate(rows):
        sent = row["sentence"]
        sid = stable_sentence_id(split_name, row["doc_id"], idx, sent)
        cands = open_candidates(sent, lexicon, max_k=12)
        g_rels = extract_gold_target_rels(row)
        for g in g_rels:
            gold_rel.add((sid, *g))
        for h in cands:
            if h["type"] != "Method":
                continue
            for t in cands:
                if t["type"] not in ("Task", "Dataset"):
                    continue
                lbl = classify_clause_conservative(sent, h, t)
                if lbl:
                    item = (sid, h["norm"], h["type"], lbl, t["norm"], t["type"])
                    pred_rel.add(item)
                    if lbl == "Evaluated-With" and len(examples["TP" if item in gold_rel else "FP"]) < 3:
                        examples["TP" if item in gold_rel else "FP"].append({"sid": sid, "sentence": sent, "pred": item})
        for g in g_rels:
            if g[2] == "Evaluated-With" and (sid, *g) not in pred_rel and len(examples["FN"]) < 3:
                examples["FN"].append({"sid": sid, "sentence": sent, "gold": g})

    return {
        "micro": scores(pred_rel, gold_rel),
        "by_relation": {
            rel: scores({x for x in pred_rel if x[3] == rel}, {x for x in gold_rel if x[3] == rel})
            for rel in ("Used-For", "Evaluated-With")
        },
        "examples": dict(examples),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scier-dir", type=Path, default=Path("results/research_asia/v5/scier/upstream"))
    parser.add_argument("--output", type=Path, default=Path("results/research_asia/v7/scier"))
    parser.add_argument("--skip-api", action="store_true")
    parser.add_argument("--max-api-requests", type=int, default=2)
    args = parser.parse_args()

    load_env()
    args.output.mkdir(parents=True, exist_ok=True)
    llm_dir = args.scier_dir / "SciER/LLM"
    splits = {name: load_split(llm_dir / f"{name}.jsonl") for name in ("train", "dev", "test", "test_ood")}

    # Train-only lexicon (dev reserved for tuning)
    lexicon = build_train_lexicon(splits["train"], dev_rows=None)
    dev_err = dev_error_breakdown(splits["dev"], lexicon)

    results = {
        sp: eval_clause_split(splits[sp], sp, lexicon)
        for sp in ("dev", "test", "test_ood")
    }
    slm = None if args.skip_api else (OpenRouterSLM() if os.getenv("OPENROUTER_API_KEY") else None)
    probe_status = run_verifier_with_checkpoint(
        splits["dev"][:15], "dev", lexicon, slm, args.output / "verifier_checkpoint.json",
        max_api_requests=args.max_api_requests, offline=args.skip_api,
    )

    write_json(args.output / "evaluation_v7.json", {
        "lexicon_source": "train_only",
        "dev_evaluated_with_error_breakdown": dev_err,
        "conservative_clause_rules": results,
        "api_probe": probe_status,
    })
    for sp in ("dev", "test", "test_ood"):
        ew = results[sp]["by_relation"]["Evaluated-With"]
        print(f"{sp} Evaluated-With: TP={ew['tp']} FP={ew['fp']} FN={ew['fn']} P={round(ew['precision'] or 0, 4)} F1={round(ew['f1'] or 0, 4)}")
    print("API probe:", probe_status)


if __name__ == "__main__":
    main()
