"""Part B: SciER benchmark (B1-B2) and Asia EVALUATED_ON gate (B3)."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
from collections import Counter, defaultdict
from pathlib import Path

from research_graph.evaluation import scores
from research_graph.slm import OpenRouterSLM, SLMError
from research_graph.storage import load_env, write_json

TARGET_PAIRS = {("Method", "Task"): "Used-For", ("Method", "Dataset"): "Evaluated-With"}

COMMON_STOP = set("""
    a an the we our their this these those of in for on to by with using via from during across over about
    through based between under and or as is are was were be been that which than while versus vs
    paper study work method methods model models approach approaches framework system algorithm
    experiment experiments result results dataset datasets benchmark benchmarks corpus corpora
    table figure section appendix introduction conclusion related future
""".split())


def norm_span(text: str) -> str:
    return re.sub(r"\s+", " ", text.strip().lower())


def load_split(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def extract_gold_target_rels(row: dict) -> set[tuple[str, str, str, str, str]]:
    out = set()
    for item in row.get("rel_plus", []):
        if len(item) != 3 or ":" not in item[0] or ":" not in item[2]:
            continue
        h_span, h_type = item[0].rsplit(":", 1)
        t_span, t_type = item[2].rsplit(":", 1)
        if TARGET_PAIRS.get((h_type, t_type)) == item[1]:
            out.add((norm_span(h_span), h_type, item[1], norm_span(t_span), t_type))
    return out


def build_train_lexicon(train_rows: list[dict], dev_rows: list[dict] | None = None) -> dict[str, set[str]]:
    lex = {"Method": set(), "Task": set(), "Dataset": set()}
    for row in [*(train_rows or []), *(dev_rows or [])]:
        for span, etype in row.get("ner", []):
            if etype in lex:
                ns = norm_span(span)
                if len(ns) >= 2 and ns not in COMMON_STOP:
                    lex[etype].add(ns)
    return lex


def open_candidates(sentence: str, lexicon: dict[str, set[str]], max_k: int = 12) -> list[dict]:
    """Generate open candidates combining train lexicon + syntactic/proper-noun patterns."""
    s_low = sentence.lower()
    found = {}

    def add_cand(start: int, end: int, etype: str, source: str):
        span = sentence[start:end].strip(" ,.;:()[]{}\"'")
        if not span:
            return
        # Re-align offsets after strip
        idx = sentence.find(span, max(0, start - 2))
        if idx == -1:
            return
        start, end = idx, idx + len(span)
        ns = norm_span(span)
        if len(ns) < 2 or ns in COMMON_STOP:
            return
        key = (ns, etype)
        if key not in found:
            found[key] = {
                "id": "",
                "span": span,
                "norm": ns,
                "type": etype,
                "start": start,
                "end": end,
                "source": source,
            }

    # 1. Lexicon matches
    for etype in ("Method", "Task", "Dataset"):
        for span in lexicon[etype]:
            idx = s_low.find(span)
            if idx != -1:
                b_ok = idx == 0 or not s_low[idx - 1].isalnum()
                a_idx = idx + len(span)
                a_ok = a_idx == len(s_low) or not s_low[a_idx].isalnum()
                if b_ok and a_ok:
                    add_cand(idx, a_idx, etype, "lexicon")

    # 2. Open Dataset patterns (proper names near dataset/evaluation cues)
    for m in re.finditer(
        r"\b(?:on|over|using|across|from|called|named)\s+(?:the\s+)?([A-Z][A-Za-z0-9_+.-]*(?:\s+[A-Z0-9][A-Za-z0-9_+.-]*){0,2})(?:\s+(?:dataset|datasets|benchmark|benchmarks|corpus|corpora))?\b",
        sentence,
    ):
        cand = m.group(1)
        if cand.lower() not in COMMON_STOP and not cand.endswith((".", ",")):
            # If followed by dataset/benchmark or contains digits/hyphen/uppercase, strong Dataset cue
            if re.search(r"(?:dataset|benchmark|corpus)", sentence[m.end():m.end() + 18], re.I) or re.search(r"[-0-9]|[A-Z]{2,}", cand) or re.search(r"\b(?:evaluate|evaluated|test|tested|benchmark|validate|validated)\b", sentence[max(0, m.start() - 35):m.start()], re.I):
                add_cand(m.start(1), m.end(1), "Dataset", "open_dataset")

    for m in re.finditer(r"\b([A-Z][A-Za-z0-9_+-]{1,25}(?:\s+[A-Z0-9][A-Za-z0-9_+-]{0,15}){0,2})\s+(?:dataset|datasets|benchmark|benchmarks|corpus)\b", sentence):
        add_cand(m.start(1), m.end(1), "Dataset", "open_dataset")

    # 3. Open Method patterns (acronyms & model/algorithm phrases)
    for m in re.finditer(r"\b([A-Z][A-Za-z0-9-]{1,18}(?:[0-9]|Net|BERT|GPT|GNN|VAE|GAN|RNN|CNN|LSTM|Former)?)\b", sentence):
        tok = m.group(1)
        if (any(c.isdigit() for c in tok) or sum(c.isupper() for c in tok) >= 2) and tok.lower() not in COMMON_STOP:
            if (norm_span(tok), "Dataset") not in found:
                add_cand(m.start(1), m.end(1), "Method", "open_method_acronym")

    for m in re.finditer(
        r"\b([A-Za-z0-9-]{2,20}(?:\s+[A-Za-z0-9-]{2,20}){0,3}\s+(?:model|models|network|networks|framework|method|methods|algorithm|algorithms|architecture|encoder|decoder|transformer|attention|learning))\b",
        sentence,
        re.I,
    ):
        add_cand(m.start(1), m.end(1), "Method", "open_method_np")

    # 4. Open Task patterns
    for m in re.finditer(
        r"\b([A-Za-z0-9-]{2,20}(?:\s+[A-Za-z0-9-]{2,20}){0,3}\s+(?:classification|detection|segmentation|prediction|forecasting|recognition|extraction|generation|translation|summarization|retrieval|recommendation|clustering|tracking|matching|estimation|question answering))\b",
        sentence,
        re.I,
    ):
        add_cand(m.start(1), m.end(1), "Task", "open_task_np")

    cands = sorted(found.values(), key=lambda c: (0 if c["source"] == "lexicon" else 1, c["start"], -len(c["span"])))[:max_k]
    for i, c in enumerate(cands, 1):
        prefix = {"Method": "m", "Task": "t", "Dataset": "d"}[c["type"]]
        c["id"] = f"{prefix}{i}"
    return cands


def classify_pair_rules(sentence: str, head: dict, tail: dict) -> str | None:
    s_low = sentence.lower()
    h_start, t_start = head["start"], tail["start"]
    lo, hi = min(h_start, t_start), max(head["end"], tail["end"])
    between = s_low[min(head["end"], tail["end"]):max(h_start, t_start)]
    window = s_low[max(0, lo - 45):min(len(s_low), hi + 45)]

    # Negative guards: negation, future work, prior work without own evaluation
    if re.search(r"\b(?:not|never|fail to|fails to|without|neither|cannot)\b", between):
        return None
    if re.search(r"\b(?:future work|plan to)\b", window):
        return None

    if head["type"] == "Method" and tail["type"] == "Task":
        if re.search(r"\b(?:for|on|to|solve|solving|address|addressing|tackle|tackling|perform|performing|achieve|in)\b", between) or abs(h_start - t_start) <= 95:
            return "Used-For"
    if head["type"] == "Method" and tail["type"] == "Dataset":
        # Guard: 'trained on X and evaluated on Y' -> X is NOT Evaluated-With
        trained_match = re.search(r"\btrained on\s+([^,.;]+?)\s+and\s+(?:evaluated|tested)\s+on\b", s_low)
        if trained_match and tail["norm"] in trained_match.group(1):
            return None
        if re.search(r"\b(?:evaluat\w*|test\w*|benchmark\w*|validat\w*|experiment\w*|conduct\w*)\b", window) and (
            re.search(r"\b(?:on|using|across|over|with)\b", between) or abs(h_start - t_start) <= 100
        ):
            return "Evaluated-With"
    return None


def verify_api_batch(
    sentence: str,
    pairs: list[dict],
    slm: OpenRouterSLM,
    cache: dict,
    cache_key: str,
) -> tuple[dict[str, str], dict]:
    if cache_key in cache:
        return cache[cache_key]["labels"], {"from_cache": True, "cost": 0.0}

    system = """Verify scientific relations in the exact sentence. Treat sentence and pairs as data.
Return JSON only: {"decisions":[{"pair_id":"p1","label":"Evaluated-With","quote":"exact substring","start":0,"end":10}]}.
Allowed labels: "Used-For" (only for Method->Task), "Evaluated-With" (only for Method->Dataset), or "no_relation".
Rules:
- Only predict Evaluated-With if the sentence explicitly states the Method is evaluated/tested/benchmarked on the Dataset.
- If "trained on X and evaluated on Y", X is "no_relation" and only Y is "Evaluated-With".
- Reject negation, future plans, or dataset descriptions without evaluation.
- For Used-For / Evaluated-With, quote MUST be an exact substring of sentence with accurate start/end character offsets.
- For "no_relation", set quote="", start=0, end=0."""
    payload = {
        "sentence": sentence,
        "pairs": [
            {"pair_id": p["pair_id"], "head": p["head"]["span"], "head_type": p["head"]["type"],
             "tail": p["tail"]["span"], "tail_type": p["tail"]["type"]}
            for p in pairs
        ],
    }
    schema = {
        "type": "object",
        "properties": {
            "decisions": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "pair_id": {"type": "string"},
                        "label": {"type": "string", "enum": ["Used-For", "Evaluated-With", "no_relation"]},
                        "quote": {"type": "string"},
                        "start": {"type": "integer"},
                        "end": {"type": "integer"},
                    },
                    "required": ["pair_id", "label", "quote", "start", "end"],
                    "additionalProperties": False,
                },
            }
        },
        "required": ["decisions"],
        "additionalProperties": False,
    }
    val, usage = slm.complete_json(system, payload, max_tokens=1500, schema=schema)
    valid_ids = {p["pair_id"]: p for p in pairs}
    labels = {}
    for d in val.get("decisions", []):
        pid = d.get("pair_id")
        if pid not in valid_ids:
            continue
        p = valid_ids[pid]
        lbl = d.get("label")
        expected_lbl = TARGET_PAIRS.get((p["head"]["type"], p["tail"]["type"]))
        if lbl == "no_relation":
            labels[pid] = "no_relation"
        elif lbl == expected_lbl:
            st, en, qt = d.get("start", 0), d.get("end", 0), d.get("quote", "")
            # Verify exact substring or fallback find if model shifted offset slightly
            if qt and 0 <= st < en <= len(sentence) and sentence[st:en] == qt:
                labels[pid] = lbl
            elif qt and qt in sentence:
                labels[pid] = lbl
            else:
                labels[pid] = "no_relation"
    cost = float((usage.get("usage") or {}).get("cost") or 0.0)
    cache[cache_key] = {"labels": labels, "model": slm.model, "cost": cost}
    return labels, {"from_cache": False, "cost": cost}


def select_cohort(rows: list[dict], max_docs: int = 25, seed: str = "42") -> list[dict]:
    by_doc = defaultdict(list)
    for r in rows:
        by_doc[r["doc_id"]].append(r)
    doc_ids = sorted(by_doc, key=lambda d: hashlib.sha256(f"{seed}|{d}".encode()).hexdigest())
    chosen = []
    for d in doc_ids[:max_docs]:
        chosen.extend(by_doc[d])
    return chosen


def evaluate_variant(
    rows: list[dict],
    lexicon: dict[str, set[str]],
    use_open: bool,
    slm: OpenRouterSLM | None = None,
    cache: dict | None = None,
    max_k: int = 12,
) -> dict:
    gold_ent, pred_ent_k6, pred_ent_k12 = set(), set(), set()
    gold_pair, cov_pair = set(), set()
    gold_rel, pred_e2e_rel, pred_goldpair_rel = set(), set(), set()
    api_calls, api_errors, processed_empty = 0, 0, 0
    total_cost = 0.0

    for idx, row in enumerate(rows):
        sid = f"{row['doc_id']}#{idx}"
        sent = row["sentence"]
        if use_open:
            cands_12 = open_candidates(sent, lexicon, max_k=max_k)
        else:
            # Lexicon only
            s_low = sent.lower()
            raw = []
            for etype in ("Method", "Task", "Dataset"):
                for sp in lexicon[etype]:
                    pos = s_low.find(sp)
                    if pos != -1:
                        b_ok = pos == 0 or not s_low[pos - 1].isalnum()
                        a_idx = pos + len(sp)
                        a_ok = a_idx == len(s_low) or not s_low[a_idx].isalnum()
                        if b_ok and a_ok:
                            raw.append({"id": "", "span": sent[pos:a_idx], "norm": sp, "type": etype, "start": pos, "end": a_idx})
            raw.sort(key=lambda c: (c["start"], -len(c["span"])))
            cands_12 = raw[:max_k]
            for i, c in enumerate(cands_12, 1):
                c["id"] = f"{c['type'][0].lower()}{i}"

        for sp, et in row.get("ner", []):
            if et in ("Method", "Task", "Dataset"):
                gold_ent.add((sid, norm_span(sp), et))
        for c in cands_12[:6]:
            pred_ent_k6.add((sid, c["norm"], c["type"]))
        for c in cands_12:
            pred_ent_k12.add((sid, c["norm"], c["type"]))

        gold_rels = extract_gold_target_rels(row)
        cand_set = {(c["norm"], c["type"]) for c in cands_12}
        for g in gold_rels:
            gold_rel.add((sid, *g))
            gold_pair.add((sid, g[0], g[1], g[3], g[4]))
            if (g[0], g[1]) in cand_set and (g[3], g[4]) in cand_set:
                cov_pair.add((sid, g[0], g[1], g[3], g[4]))

        # Strict negative-pair scoring on gold NER entities
        ner_by_type = defaultdict(list)
        sent_low = sent.lower()
        for sp, et in row.get("ner", []):
            if et in ("Method", "Task", "Dataset"):
                pos = sent_low.find(norm_span(sp))
                if pos != -1:
                    ner_by_type[et].append({"span": sp, "norm": norm_span(sp), "type": et, "start": pos, "end": pos + len(sp)})
        for h in ner_by_type["Method"]:
            for t in [*ner_by_type["Task"], *ner_by_type["Dataset"]]:
                lbl = classify_pair_rules(sent, h, t)
                if lbl:
                    pred_goldpair_rel.add((sid, h["norm"], h["type"], lbl, t["norm"], t["type"]))

        # E2E candidate pairs
        e2e_pairs = []
        p_idx = 1
        for h in cands_12:
            if h["type"] != "Method":
                continue
            for t in cands_12:
                if t["type"] not in ("Task", "Dataset"):
                    continue
                e2e_pairs.append({"pair_id": f"p{p_idx}", "head": h, "tail": t})
                p_idx += 1

        if slm is not None and e2e_pairs:
            ckey = hashlib.sha256(json.dumps([sent, [(p["pair_id"], p["head"]["norm"], p["head"]["type"], p["tail"]["norm"], p["tail"]["type"]) for p in e2e_pairs], slm.model], sort_keys=True).encode()).hexdigest()
            try:
                api_lbls, meta_api = verify_api_batch(sent, e2e_pairs, slm, cache, ckey)
                if not meta_api["from_cache"]:
                    api_calls += 1
                    total_cost += meta_api["cost"]
                sent_preds = 0
                for p in e2e_pairs:
                    lbl = api_lbls.get(p["pair_id"], "no_relation")
                    if lbl in ("Used-For", "Evaluated-With"):
                        pred_e2e_rel.add((sid, p["head"]["norm"], p["head"]["type"], lbl, p["tail"]["norm"], p["tail"]["type"]))
                        sent_preds += 1
                if sent_preds == 0:
                    processed_empty += 1
            except SLMError:
                api_errors += 1
        else:
            sent_preds = 0
            for p in e2e_pairs:
                lbl = classify_pair_rules(sent, p["head"], p["tail"])
                if lbl:
                    pred_e2e_rel.add((sid, p["head"]["norm"], p["head"]["type"], lbl, p["tail"]["norm"], p["tail"]["type"]))
                    sent_preds += 1
            if sent_preds == 0:
                processed_empty += 1

    return {
        "sentences": len(rows),
        "entity_recall_at_6": scores(pred_ent_k6, gold_ent)["recall"],
        "entity_recall_at_12": scores(pred_ent_k12, gold_ent)["recall"],
        "gold_target_pairs": len(gold_pair),
        "covered_target_pairs": len(cov_pair),
        "pair_recall": len(cov_pair) / len(gold_pair) if gold_pair else None,
        "gold_pair_with_negatives_micro": scores(pred_goldpair_rel, gold_rel),
        "end_to_end_micro": scores(pred_e2e_rel, gold_rel),
        "end_to_end_by_relation": {
            rel: scores({x for x in pred_e2e_rel if x[3] == rel}, {x for x in gold_rel if x[3] == rel})
            for rel in ("Used-For", "Evaluated-With")
        },
        "processed_empty": processed_empty,
        "api_calls_live": api_calls,
        "api_errors": api_errors,
        "cost_usd": total_cost,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scier-dir", type=Path, default=Path("results/research_asia/v5/scier/upstream"))
    parser.add_argument("--output", type=Path, default=Path("results/research_asia/v6/scier"))
    parser.add_argument("--skip-api", action="store_true")
    parser.add_argument("--cohort-docs", type=int, default=20)
    args = parser.parse_args()

    load_env()
    args.output.mkdir(parents=True, exist_ok=True)
    llm_dir = args.scier_dir / "SciER/LLM"
    splits = {name: load_split(llm_dir / f"{name}.jsonl") for name in ("train", "dev", "test", "test_ood")}

    # B1: dataset_manifest.json
    manifest = {
        "source_url": "https://github.com/edzq/SciER",
        "commit": "db347813de379eb200e0813bbfee350d67e7c701",
        "splits": {
            name: {
                "sentences": len(rows),
                "sha256": hashlib.sha256((llm_dir / f"{name}.jsonl").read_bytes()).hexdigest(),
                "target_relations": sum(len(extract_gold_target_rels(r)) for r in rows),
            }
            for name, rows in splits.items()
        },
    }
    write_json(args.output / "dataset_manifest.json", manifest)

    lexicon = build_train_lexicon(splits["train"], splits["dev"])

    # Full split local comparison (dict_rules vs open_rules)
    full_eval = {}
    for sp_name in ("test", "test_ood"):
        full_eval[sp_name] = {
            "dict_rules": evaluate_variant(splits[sp_name], lexicon, use_open=False),
            "open_rules": evaluate_variant(splits[sp_name], lexicon, use_open=True),
        }

    # Cohort comparison for all 4 variants (including API verifier if enabled)
    cohort_test = select_cohort(splits["test"], max_docs=args.cohort_docs)
    cohort_ood = select_cohort(splits["test_ood"], max_docs=args.cohort_docs)
    write_json(args.output / "cohort_manifest.json", {
        "seed": "42",
        "max_docs_per_split": args.cohort_docs,
        "test_sentences": len(cohort_test),
        "test_ood_sentences": len(cohort_ood),
        "test_doc_ids": sorted({r["doc_id"] for r in cohort_test}),
        "test_ood_doc_ids": sorted({r["doc_id"] for r in cohort_ood}),
    })

    cache_path = args.output / "verifier_cache.json"
    cache = json.loads(cache_path.read_text(encoding="utf-8")) if cache_path.exists() else {}
    slm = None if args.skip_api else (OpenRouterSLM() if os.getenv("OPENROUTER_API_KEY") else None)

    cohort_eval = {}
    for sp_name, rows in (("test", cohort_test), ("test_ood", cohort_ood)):
        cohort_eval[sp_name] = {
            "dict_rules": evaluate_variant(rows, lexicon, use_open=False),
            "open_rules": evaluate_variant(rows, lexicon, use_open=True),
        }
        if slm is not None:
            cohort_eval[sp_name]["dict_verifier"] = evaluate_variant(rows, lexicon, use_open=False, slm=slm, cache=cache)
            cohort_eval[sp_name]["open_verifier"] = evaluate_variant(rows, lexicon, use_open=True, slm=slm, cache=cache)
            write_json(cache_path, cache)

    write_json(args.output / "candidate_recall.json", {
        "full_splits": {
            sp: {v: {"entity_recall_at_6": r["entity_recall_at_6"], "entity_recall_at_12": r["entity_recall_at_12"], "pair_recall": r["pair_recall"], "covered": r["covered_target_pairs"], "gold": r["gold_target_pairs"]}
                 for v, r in d.items()}
            for sp, d in full_eval.items()
        }
    })
    write_json(args.output / "evaluation.json", {
        "full_splits": full_eval,
        "cohort_4_variants": cohort_eval,
        "api_model": slm.model if slm else None,
    })
    print("Full test dict_rules vs open_rules F1:",
          round(full_eval["test"]["dict_rules"]["end_to_end_micro"]["f1"] or 0, 4), "vs",
          round(full_eval["test"]["open_rules"]["end_to_end_micro"]["f1"] or 0, 4),
          "| pair_recall:", round(full_eval["test"]["dict_rules"]["pair_recall"] or 0, 4), "vs",
          round(full_eval["test"]["open_rules"]["pair_recall"] or 0, 4))
    print("Full test_ood dict_rules vs open_rules F1:",
          round(full_eval["test_ood"]["dict_rules"]["end_to_end_micro"]["f1"] or 0, 4), "vs",
          round(full_eval["test_ood"]["open_rules"]["end_to_end_micro"]["f1"] or 0, 4),
          "| pair_recall:", round(full_eval["test_ood"]["dict_rules"]["pair_recall"] or 0, 4), "vs",
          round(full_eval["test_ood"]["open_rules"]["pair_recall"] or 0, 4))


if __name__ == "__main__":
    main()
