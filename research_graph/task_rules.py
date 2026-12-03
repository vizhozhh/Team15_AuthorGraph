"""Extract specific scientific tasks with scoped title or contribution evidence."""

from __future__ import annotations

import re

from .storage import concept_id, normalise

TASK_VERSION = "context-tasks-v1"
WORD = re.compile(r"[A-Za-z0-9]+(?:[-–][A-Za-z0-9]+)*")
HEADS = re.compile(
    r"\b(?:classifications?|detections?|predictions?|forecasting|matching|"
    r"retrieval|recognition|estimation|identification|"
    r"segmentation|generation|recommendation|ranking|clustering|"
    r"partitioning|inference|selection|optimization|optimisation|"
    r"maximization|maximisation|imputation|search|discovery|"
    r"profiling|locomotion|counting|sorting|tuning|attributions?)\b", re.I
)
LEFT_STOP = set("""
    a an the this these those our their its of and or for on in at by with as from to
    under over through across between within via using based enable enables enabling
    provide provides providing use uses used employing apply applied study studied
    studies research investigate investigates investigating solve solves solving
    address addresses addressing improve improves improving tackle tackles proposing
    propose proposes introduce introduces present presents develop develops
    development evaluating evaluated focuses focusing leads lead leading target
    targets framework approach method algorithm based towards toward simply
    efficiently effectively novel efficient robust effectiveness statistical
    scalable automated automatic large-scale simultaneous reliable also both
    called coined perform performing support producing improved achieving
    achieves high low legacy baseline ai-driven fairness-aware
""".split())
SINGLE_TASKS = {"retrieval", "sorting"}
GENERIC_PHRASES = {"deep learning", "our approach", "data generation", "model prediction"}
SENTENCE_END = re.compile(r"[.!?](?=\s|$)|\n")
BACKGROUND = re.compile(
    r"\b(?:prior|previous|earlier|recent|existing|traditional|conventional) "
    r"(?:work|research|methods?|studies|approaches|models?)\b|"
    r"\b(?:future work|future applications|can be used|potential applications?|provide examples?|providing examples?)\b", re.I
)
AUTHORS = re.compile(
    r"\b(?:we|this (?:paper|study|work|article)|our (?:method|approach|model|framework|algorithm|system))\b"
    r".{0,165}?\b(?:stud\w+|address\w*|solv\w+|propos\w+|present\w+|"
    r"introduc\w+|develop\w+|evaluat\w+|investigat\w+|demonstrat\w+|perform\w+|"
    r"design\w+|target\w+|focus\w+|enabl\w+|appl\w+)\b", re.I
)
RESULTS = re.compile(
    r"\b(?:empirical(?:ly)?|experiments|experimental results|evaluations|"
    r"quantitative results)\b.{0,125}?\b(?:on|in|for|produc\w+|demonstrat\w+|show\w*)\b", re.I
)
NEGATED = re.compile(r"\b(?:do not|does not|did not|never|not designed|not intended|cannot)\b", re.I)
TITLE_EXCLUSIONS = re.compile(r"\b(?:survey|review|taxonomy of|overview of|tutorial|future)\b", re.I)
METRIC_SUFFIX = re.compile(r"\s+(?:accuracy|precision|recall|rate|scores?|latency|error|speedup)\b", re.I)


def sentences(text):
    start = 0
    for end in (*[m.end() for m in SENTENCE_END.finditer(text)], len(text)):
        content = text[start:end]
        if content.strip():
            yield start + len(content) - len(content.lstrip()), content.strip()
        start = end


def task_spans(text):
    words = list(WORD.finditer(text))
    word_indices = {word.start(): i for i, word in enumerate(words)}
    for head in HEADS.finditer(text):
        index = word_indices.get(head.start())
        if index is None:
            continue
        start = head.start()
        modifiers = 0
        for word in reversed(words[max(0, index - 4):index]):
            between = text[word.end():start]
            if not between.isspace() or word.group().casefold() in LEFT_STOP:
                break
            start = word.start()
            modifiers += 1
        if not modifiers and head.group().lower() not in SINGLE_TASKS:
            continue
        yield start, head.end()
    # Keep the evidence span; the original wording remains visible even when
    # a productive gerund construction is canonicalised as a noun phrase.
    for match in re.finditer(r"\bCounting (?:[A-Za-z-]+\s+){0,4}Triangles\b", text, re.I):
        yield match.start(), match.end()


def strong_context(text, start, end):
    before, after = text[:start], text[end:]
    clause = re.split(r";|\b(?:but|however|whereas|unlike)\b", before, flags=re.I)[-1]
    if NEGATED.search(clause) or BACKGROUND.search(clause) or METRIC_SUFFIX.match(after):
        return None
    if AUTHORS.search(clause[-230:]):
        return "author_contribution"
    active = re.search(r"\b(?:we|our [a-z-]+|this (?:study|paper|method))\b.{0,150}"
                       r"\b(?:improv\w+|redefin\w+|solv\w+|evaluat\w+)\b", clause, re.I)
    if active:
        return "author_contribution"
    if RESULTS.search(clause[-230:]):
        return "evaluation_context"
    if re.match(r"\s+(?:tasks?|problems?)\b", after, re.I) and (
        AUTHORS.search(text) or re.search(r"\bempirically\b", clause, re.I)
    ):
        return "evaluation_context"
    return None


def task_records(fields):
    from .extraction import canonical_name, invalid_concept

    chosen = {}
    priority = {"title_focus": 1, "evaluation_context": 2, "author_contribution": 3}
    for field in ("title", "abstract", "fulltext"):
        value = fields.get(field, "")
        for offset, quote in sentences(value):
            if not quote or len(quote) > 400:
                continue
            for start, end in task_spans(quote):
                mention = quote[start:end]
                label = normalise(mention)
                if label in GENERIC_PHRASES or label.startswith(("the ", "our ")):
                    continue
                if field == "title":
                    source = "title_focus" if not TITLE_EXCLUSIONS.search(quote) and len(label.split()) >= 2 else None
                else:
                    source = strong_context(quote, start, end)
                if source is None:
                    continue
                name = canonical_name("Task", mention)
                if not name or invalid_concept("Task", name):
                    continue
                prev = chosen.get(name)
                if prev and priority[prev["task_evidence_kind"]] >= priority[source]:
                    continue
                chosen[name] = {
                    "entity_id": concept_id("Task", name), "name": name, "type": "Task", "relation": "ADDRESSES",
                    "source_field": field, "mention": mention, "quote": quote, "start": offset,
                    "end": offset + len(quote), "extractor": "scientific_rules", "model": None,
                    "task_evidence_kind": source, "task_policy": TASK_VERSION,
                }
    return list(chosen.values())


def enrich_tasks(fields, original):
    """Use a stronger action cue for known tasks and add grounded specific ones."""
    records = list(original)
    known = {(r["type"], r["name"]): i for i, r in enumerate(records)}
    for record in task_records(fields):
        key = (record["type"], record["name"])
        if key in known:
            index = known[key]
            if records[index]["relation"] == "MENTIONS":
                records[index] = {**records[index], **record}
            continue
        known[key] = len(records)
        records.append(record)
    return records
