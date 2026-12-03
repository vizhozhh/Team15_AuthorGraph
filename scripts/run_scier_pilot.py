"""Run P2 SciER relation extraction pilot (Method->Used-For->Task, Method->Evaluated-With->Dataset)."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
from collections import Counter, defaultdict
from pathlib import Path

from research_graph.evaluation import scores
from research_graph.storage import load_env, write_json

TARGET_RELATIONS = {
    ("Method", "Used-For", "Task"),
    ("Method", "Evaluated-With", "Dataset"),
}


def _norm_span(text: str) -> str:
    return re.sub(r"\s+", " ", text.strip().lower())


def _load_split(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _extract_gold_target_rels(row: dict) -> set[tuple[str, str, str, str, str]]:
    """Extract (head_norm, head_type, rel, tail_norm, tail_type) for target directed relations."""
    out = set()
    for item in row.get("rel_plus", []):
        if len(item) != 3:
            continue
        h_raw, rel, t_raw = item
        if ":" not in h_raw or ":" not in t_raw:
            continue
        h_span, h_type = h_raw.rsplit(":", 1)
        t_span, t_type = t_raw.rsplit(":", 1)
        if (h_type, rel, t_type) in TARGET_RELATIONS:
            out.add((_norm_span(h_span), h_type, rel, _norm_span(t_span), t_type))
    return out


def _build_train_dev_lexicon(train_rows: list[dict], dev_rows: list[dict]) -> dict[str, set[str]]:
    counts = {"Method": Counter(), "Task": Counter(), "Dataset": Counter()}
    for row in [*train_rows, *dev_rows]:
        for span, etype in row.get("ner", []):
            if etype in counts:
                ns = _norm_span(span)
                if len(ns) >= 2:
                    counts[etype][ns] += 1
    # Keep unambiguous/frequent spans (>=1 occurrence in train+dev)
    lex = {}
    for etype, ctr in counts.items():
        lex[etype] = {s for s, c in ctr.items() if c >= 1 and len(s) >= 2}
    return lex


def _find_candidates(sentence: str, lexicon: dict[str, set[str]]) -> list[dict]:
    s_low = sentence.lower()
    found = {}
    for etype in ("Method", "Task", "Dataset"):
        for span in lexicon[etype]:
            idx = s_low.find(span)
            if idx != -1:
                # Word-boundary-ish check
                before_ok = idx == 0 or not s_low[idx - 1].isalnum()
                after_idx = idx + len(span)
                after_ok = after_idx == len(s_low) or not s_low[after_idx].isalnum()
                if before_ok and after_ok:
                    key = (span, etype)
                    if key not in found:
                        found[key] = {
                            "span": sentence[idx:after_idx],
                            "norm": span,
                            "type": etype,
                            "start": idx,
                            "end": after_idx,
                        }
    return list(found.values())


def _classify_pair(sentence: str, head: dict, tail: dict) -> str | None:
    s_low = sentence.lower()
    h_start, t_start = head["start"], tail["start"]
    lo, hi = min(h_start, t_start), max(head["end"], tail["end"])
    between = s_low[min(head["end"], tail["end"]):max(h_start, t_start)]
    window = s_low[max(0, lo - 40):min(len(s_low), hi + 40)]

    # Negation guard
    if re.search(r"\b(?:not|never|fail to|fails to|without|neither|cannot)\b", between):
        return None

    if head["type"] == "Method" and tail["type"] == "Task":
        if re.search(r"\b(?:for|on|to|solve|solving|address|addressing|tackle|tackling|perform|performing|achieve|in|task)\b", between) or abs(h_start - t_start) <= 120:
            return "Used-For"
    if head["type"] == "Method" and tail["type"] == "Dataset":
        # Guard: 'trained on X and evaluated on Y' -> X is NOT Evaluated-With
        trained_match = re.search(r"\btrained on\s+([^,.;]+?)\s+and\s+(?:evaluated|tested)\s+on\b", s_low)
        if trained_match and tail["norm"] in trained_match.group(1):
            return None
        if re.search(r"\b(?:evaluat\w*|test\w*|benchmark\w*|validat\w*|experiment\w*|on|using|across|dataset)\b", window):
            return "Evaluated-With"
    return None


def _eval_split(rows: list[dict], lexicon: dict[str, set[str]]) -> tuple[dict, dict, list[dict]]:
    gold_ent_all, pred_ent_all = set(), set()
    gold_pair_all, cand_pair_covered = set(), set()
    gold_rel_all, pred_e2e_rel_all, pred_goldpair_rel_all = set(), set(), set()
    examples = []

    for idx, row in enumerate(rows):
        sid = f"{row['doc_id']}#{idx}"
        sent = row["sentence"]
        cands = _find_candidates(sent, lexicon)
        cand_ent_set = {(c["norm"], c["type"]) for c in cands}

        for span, etype in row.get("ner", []):
            if etype in ("Method", "Task", "Dataset"):
                gold_ent_all.add((sid, _norm_span(span), etype))
        for c in cands:
            pred_ent_all.add((sid, c["norm"], c["type"]))

        gold_rels = _extract_gold_target_rels(row)
        for g in gold_rels:
            gold_rel_all.add((sid, *g))
            gold_pair_all.add((sid, g[0], g[1], g[3], g[4]))
            if (g[0], g[1]) in cand_ent_set and (g[3], g[4]) in cand_ent_set:
                cand_pair_covered.add((sid, g[0], g[1], g[3], g[4]))

        # Variant 1: Given gold entity pairs (upper-bound relation classifier)
        sent_low = sent.lower()
        for g in gold_rels:
            h_idx = sent_low.find(g[0])
            t_idx = sent_low.find(g[3])
            if h_idx != -1 and t_idx != -1:
                h_obj = {"norm": g[0], "type": g[1], "start": h_idx, "end": h_idx + len(g[0])}
                t_obj = {"norm": g[3], "type": g[4], "start": t_idx, "end": t_idx + len(g[3])}
                pred_rel = _classify_pair(sent, h_obj, t_obj)
                if pred_rel:
                    pred_goldpair_rel_all.add((sid, g[0], g[1], pred_rel, g[3], g[4]))

        # Variant 2: End-to-end candidate extraction + relation classification
        e2e_preds = []
        for h in cands:
            if h["type"] != "Method":
                continue
            for t in cands:
                if t["type"] not in ("Task", "Dataset"):
                    continue
                pred_rel = _classify_pair(sent, h, t)
                if pred_rel:
                    pred_e2e_rel_all.add((sid, h["norm"], h["type"], pred_rel, t["norm"], t["type"]))
                    e2e_preds.append({"head": h["span"], "head_type": h["type"], "head_offset": [h["start"], h["end"]],
                                      "relation": pred_rel, "tail": t["span"], "tail_type": t["type"], "tail_offset": [t["start"], t["end"]]})

        if len(examples) < 30 and (gold_rels or e2e_preds):
            examples.append({
                "sentence_id": sid,
                "sentence": sent,
                "gold_relations": [list(g) for g in sorted(gold_rels)],
                "predicted_e2e": e2e_preds,
            })

    cand_recall = {
        "entity_scores": scores(pred_ent_all, gold_ent_all),
        "gold_target_pairs": len(gold_pair_all),
        "covered_target_pairs": len(cand_pair_covered),
        "pair_recall": len(cand_pair_covered) / len(gold_pair_all) if gold_pair_all else None,
    }
    eval_report = {
        "gold_pair_classification_micro": scores(pred_goldpair_rel_all, gold_rel_all),
        "end_to_end_micro": scores(pred_e2e_rel_all, gold_rel_all),
        "end_to_end_by_relation": {
            rel: scores(
                {x for x in pred_e2e_rel_all if x[3] == rel},
                {x for x in gold_rel_all if x[3] == rel},
            )
            for rel in ("Used-For", "Evaluated-With")
        },
    }
    return cand_recall, eval_report, examples


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scier-dir", type=Path, default=Path("results/research_asia/v5/scier/upstream"))
    parser.add_argument("--output", type=Path, default=Path("results/research_asia/v5/scier"))
    args = parser.parse_args()

    load_env()
    llm_dir = args.scier_dir / "SciER/LLM"
    splits = {name: _load_split(llm_dir / f"{name}.jsonl") for name in ("train", "dev", "test", "test_ood")}

    license_text = (args.scier_dir / "LICENSE").read_text(encoding="utf-8", errors="replace").splitlines()[0].strip()
    manifest = {
        "source_url": "https://github.com/edzq/SciER",
        "commit": "db347813de379eb200e0813bbfee350d67e7c701",
        "license": license_text,
        "format": "SciER/LLM sentence-level JSONL",
        "splits": {
            name: {
                "sentences": len(rows),
                "sha256": hashlib.sha256((llm_dir / f"{name}.jsonl").read_bytes()).hexdigest(),
                "target_relations": sum(len(_extract_gold_target_rels(r)) for r in rows),
            }
            for name, rows in splits.items()
        },
    }
    write_json(args.output / "dataset_manifest.json", manifest)

    lexicon = _build_train_dev_lexicon(splits["train"], splits["dev"])
    cand_test, eval_test, ex_test = _eval_split(splits["test"], lexicon)
    cand_ood, eval_ood, ex_ood = _eval_split(splits["test_ood"], lexicon)

    write_json(args.output / "candidate_recall.json", {"test": cand_test, "test_ood": cand_ood})
    write_json(args.output / "evaluation.json", {
        "local_rules": {"test": eval_test, "test_ood": eval_ood},
        "api_verifier": {
            "status": "not_run",
            "reason": "OPENROUTER_API_KEY not configured in environment; local rules benchmarked on full test (854) and test_ood (580).",
        },
    })
    with (args.output / "examples.jsonl").open("w", encoding="utf-8") as f:
        for row in [*ex_test[:15], *ex_ood[:15]]:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    print("SciER test E2E micro F1:", round(eval_test["end_to_end_micro"]["f1"] or 0, 4),
          "gold-pair F1:", round(eval_test["gold_pair_classification_micro"]["f1"] or 0, 4),
          "pair_recall:", round(cand_test["pair_recall"] or 0, 4))
    print("SciER test_ood E2E micro F1:", round(eval_ood["end_to_end_micro"]["f1"] or 0, 4),
          "gold-pair F1:", round(eval_ood["gold_pair_classification_micro"]["f1"] or 0, 4),
          "pair_recall:", round(cand_ood["pair_recall"] or 0, 4))


if __name__ == "__main__":
    main()
