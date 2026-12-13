"""Two-step deterministic grounding and generic-dataset filter for Kaggle Qwen3.5-9B repair (CPU-verifiable)."""
from __future__ import annotations

import re

GENERIC_DATASET_PHRASE_RE = re.compile(
    r"^(?:the\s+|our\s+|this\s+|these\s+|a\s+|an\s+|one\s+|two\s+|three\s+|four\s+|five\s+|\d+\s+|several\s+|multiple\s+|various\s+)?"
    r"(?:(?:real[- ]?world|public|benchmark|synthetic|industrial|large[- ]?scale|standard|downstream|collected|proprietary|private|open)"
    r"(?:\s+(?:and|or)\s+(?:real[- ]?world|public|benchmark|synthetic|industrial|open))?(?:\s+[a-z0-9-]+){0,2})\s+data\s*sets?(?:\s+of\s+.*)?$"
    r"|^(?:one|two|three|four|five|several|multiple|various)\s+data\s*sets?$",
    re.I,
)
GENERIC_PLATFORM_PHRASE_RE = re.compile(
    r"^(?:the\s+|our\s+|this\s+|a\s+|an\s+)?"
    r"(?:real[- ]?world|online|industrial|commercial|production|proprietary|private|large[- ]?scale|e-?commerce|live)"
    r"(?:\s+[a-z0-9-]+){0,3}\s+(?:platform|system|environment|application|service|scenario|log|traffic)s?$",
    re.I,
)
EVAL_EVIDENCE_RE = re.compile(
    r"\b(?:evaluat(?:e|ed|ing)|experiment(?:s|ed)?|test(?:ed|ing)?|benchmark(?:ed|ing)|compar(?:e|ed|ing)|outperform(?:s|ed)?|achiev(?:e|ed)|conduct(?:ed)?\s+experiments\s+on|đánh\s+giá|thử\s+nghiệm)\b",
    re.I,
)
NEGATION_EVAL_RE = re.compile(
    r"\b(?:did\s+not|do\s+not|does\s+not|didn't|don't|never|not|without)\s+(?:evaluat(?:e|ed|ing)|test(?:ed|ing)?|benchmark(?:ed|ing)?)\b",
    re.I,
)
FUTURE_EVAL_RE = re.compile(
    r"\b(?:will|plan\s+to|intend\s+to|in\s+(?:the\s+)?future\s+(?:work|experiments?))\s+(?:evaluat(?:e|ed|ing)|test|benchmark)?\b|\bfuture\s+work\b",
    re.I,
)
PRIOR_WORK_RE = re.compile(
    r"\b(?:prior\s+works?|previous\s+(?:works?|studies)|reported\s+in|existing\s+works?)\b",
    re.I,
)


def is_generic_dataset_phrase(name: str) -> bool:
    s = re.sub(r"\s+", " ", (name or "")).strip()
    if not s or len(s) < 2:
        return True
    if GENERIC_DATASET_PHRASE_RE.match(s) or GENERIC_PLATFORM_PHRASE_RE.match(s):
        return True
    if s.lower() in {"dataset", "datasets", "benchmark", "benchmarks", "data"}:
        return True
    return False


def _sentence_bounds(source_text: str, start: int, end: int) -> tuple[int, int]:
    """Return exact sentence bounds without trimming non-whitespace characters."""
    left = max(0, source_text.rfind(".", 0, start) + 1)
    while left < len(source_text) and source_text[left].isspace():
        left += 1
    right_dot = source_text.find(".", end)
    right = len(source_text) if right_dot == -1 else right_dot + 1
    return left, right


def ground_scier_pair_two_step(
    source_text: str,
    entities: dict[str, dict],
    head_id: str,
    tail_id: str,
    relation: str,
    expected_batch_ids: set[str] | None = None,
    record_id: str | None = None,
) -> dict:
    """Step 2 deterministic grounding for a SciER relation candidate."""
    if expected_batch_ids is not None and record_id not in expected_batch_ids:
        return {"status": "invalid", "reason": "record_id_outside_batch"}
    if relation not in {"Evaluated-With", "Used-For", "Feature-Of", "Part-Of", "Compare"}:
        return {"status": "invalid", "reason": "invalid_relation_label"}
    if head_id not in entities or tail_id not in entities or head_id == tail_id:
        return {"status": "invalid", "reason": "missing_or_identical_entity_ids"}
    h_ent = entities[head_id]
    t_ent = entities[tail_id]
    if relation == "Evaluated-With":
        if h_ent.get("type") not in {"Method", "Model"} or t_ent.get("type") not in {"Dataset", "Benchmark"}:
            return {"status": "invalid", "reason": "invalid_entity_types_for_evaluated_with"}
    elif relation == "Used-For":
        if h_ent.get("type") not in {"Method", "Model", "Tool", "Material"} or t_ent.get("type") not in {"Task", "Method", "Dataset", "Metric"}:
            return {"status": "invalid", "reason": "invalid_entity_types_for_used_for"}

    h_span = h_ent.get("span")
    t_span = t_ent.get("span")
    if not (isinstance(h_span, (list, tuple)) and len(h_span) == 2 and isinstance(t_span, (list, tuple)) and len(t_span) == 2):
        return {"status": "invalid", "reason": "missing_entity_offsets"}
    hs, he = int(h_span[0]), int(h_span[1])
    ts, te = int(t_span[0]), int(t_span[1])
    n = len(source_text)
    if hs < 0 or ts < 0 or he > n or te > n or hs >= he or ts >= te:
        return {"status": "invalid", "reason": "out_of_bounds_or_negative_offset"}
    if source_text[hs:he] != h_ent.get("text") or source_text[ts:te] != t_ent.get("text"):
        return {"status": "invalid", "reason": "span_text_mismatch"}

    start = min(hs, ts)
    end = max(he, te)
    # Check sentence boundary only at real sentence terminators ('. ' or trailing '.') so dots in names (v1.0) don't break
    if re.search(r"\.\s+[A-Z]", source_text[start:end]):
        return {"status": "invalid", "reason": "mentions_span_multiple_sentences"}

    left, right = _sentence_bounds(source_text, start, end)
    # Adjust left if a dot inside a name (e.g. 'v1.0') was hit
    while left > 0 and source_text[left - 1] == "." and left < start and not source_text[left].isspace() and source_text[left - 2:left].isalnum():
        left = max(0, source_text.rfind(".", 0, left - 1) + 1)
        while left < len(source_text) and source_text[left].isspace():
            left += 1

    quote = source_text[left:right]
    if source_text[left:right] != quote or hs < left or he > right or ts < left or te > right:
        return {"status": "invalid", "reason": "quote_offset_mismatch"}
    if NEGATION_EVAL_RE.search(quote):
        return {"status": "invalid", "reason": "negated_evaluation_statement"}
    if FUTURE_EVAL_RE.search(quote):
        return {"status": "invalid", "reason": "future_work_not_executed"}
    if PRIOR_WORK_RE.search(quote):
        return {"status": "invalid", "reason": "prior_work_attribution"}
    if relation == "Evaluated-With" and not EVAL_EVIDENCE_RE.search(quote):
        return {"status": "invalid", "reason": "missing_evaluation_evidence"}
    return {
        "status": "valid",
        "head_id": head_id,
        "tail_id": tail_id,
        "relation": relation,
        "quote": quote,
        "quote_start": left,
        "quote_end": right,
        "head_span": [hs, he],
        "tail_span": [ts, te],
    }


def ground_asia_dataset_two_step(source_text: str, dataset_name: str) -> dict:
    """Step 2 deterministic grounding for an Asia84 EVALUATED_ON dataset candidate."""
    ds = re.sub(r"\s+", " ", (dataset_name or "")).strip()
    if is_generic_dataset_phrase(ds):
        return {"status": "candidate_generic", "dataset": ds, "reason": "generic_dataset_phrase_not_named_entity"}
    m = re.search(rf"(?<!\w){re.escape(ds)}(?!\w)", source_text)
    if not m or source_text[m.start():m.end()] != ds:
        return {"status": "invalid", "dataset": ds, "reason": "dataset_not_verbatim_in_source"}
    left, right = _sentence_bounds(source_text, m.start(), m.end())
    quote = source_text[left:right]
    if NEGATION_EVAL_RE.search(quote):
        return {"status": "invalid", "dataset": ds, "reason": "negated_evaluation_statement"}
    if FUTURE_EVAL_RE.search(quote):
        return {"status": "invalid", "dataset": ds, "reason": "future_work_not_executed"}
    if PRIOR_WORK_RE.search(quote):
        return {"status": "invalid", "dataset": ds, "reason": "prior_work_attribution"}
    if re.search(rf"\b(?:unlike|compared\s+to|instead\s+of|trained\s+on|pre-?trained\s+on)\s+{re.escape(ds)}\b", quote, re.I) and not re.search(rf"\b(?:evaluat(?:e|ed|ing)|test(?:ed|ing)?)\s+(?:[^.]*\s+)?on\s+{re.escape(ds)}\b", quote, re.I):
        return {"status": "invalid", "dataset": ds, "reason": "contrastive_or_trained_only_dataset_not_evaluated"}
    if not EVAL_EVIDENCE_RE.search(quote):
        return {"status": "invalid", "dataset": ds, "reason": "missing_evaluation_evidence_in_sentence"}
    return {"status": "valid", "dataset": ds, "quote": quote, "quote_start": left, "quote_end": right, "span": [m.start(), m.end()]}
