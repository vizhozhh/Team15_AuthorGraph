"""Clause-grounded extraction for paper-to-concept relations."""

from __future__ import annotations

import re
from collections import defaultdict

from .extraction import LEXICON, canonical_name, invalid_concept
from .storage import concept_id, normalise
from .task_rules import sentences

VERSION = "relation-evidence-v1"
STRONG = {"Topic": "ABOUT", "Method": "USES_METHOD", "Task": "ADDRESSES"}
TOPIC_TERMS = (
    "adversarial learning", "adversarial robustness", "computer security", "conversational search",
    "data stream mining", "graph learning", "human computer interaction", "information divergence",
    "information visualization", "mobile big data", "multimodal learning", "online marketing",
    "recruitment market analysis", "social computing", "text based cascades", "transfer learning",
)
METHOD_TERMS = (
    "attention mechanism", "bayesian inference", "gibbs sampling", "graph propagation", "hierarchical clustering",
    "markov chain", "multi task learning", "personalized pagerank", "pseudo labeling", "random projection",
    "set transformer", "stochastic gradient descent", "stream sampling", "topic modeling", "weighted random sampling",
)
WORD = re.compile(r"[A-Za-z0-9]+(?:[-–][A-Za-z0-9]+)*")
PHRASE_STOP = set("""
    a an the we our their this these those of in for on to by with using via from during across over about
    through based between under and or as is are was were be been that which than while versus vs
    propose proposes present presents introduce introduces propose proposing developed develop develops
    leveraging leverages exploiting exploits use uses used employ employs employing called named denoted
    new novel efficient effective unified comprehensive scalable simple enabling various multiple different
    benchmark dataset datasets model models method methods approach approaches framework system techniques
    identify identifies identifying understand understands understanding quantify quantifies quantifying
    measure measures measuring discover discovers discovering learn learns learning predict predicts predicting
    explore explores exploring investigate investigates investigating examine examines study studies analyze analyzes
    review reviews survey surveys evaluate evaluates address addresses solve solves tackles tackle
""".split())
TOPIC_HEAD = re.compile(r"\b(?:statistics|visualization|cascades?|divergence|psychology|robustness|education|computing|mobility|marketing|theory|science)\b", re.I)
METHOD_HEAD = re.compile(
    r"\b(?:coordinate descent|factorization machines?|latent variable models?|graph propagation|"
    r"(?:bayesian |monte carlo |importance |kernel |random |weighted |stream |gibbs )sampling|"
    r"attention networks?|convolutional networks?|neural networks?|transformers?|bi[ -]?lstms?|"
    r"hawkes processes|hawkes process|estimators?|kernel estimates?|dirichlet process(?:es)?|"
    r"knowledge distillation|kernel regression|vector quanti[sz]ation|adversarial watermark attacks?|"
    r"stochastic gradient descent|pagerank|label propagation|topic model(?:ing|ling))\b", re.I,
)
FOCUS = re.compile(
    r"\b(?:we|this (?:paper|study|work|article|survey))\s+(?:[a-z-]+ly\s+)?"
    r"(?:study|studies|investigate|investigates|examine|examines|analyze|analy[sz]es|explore|explores|"
    r"survey|surveys|review|reviews|focus(?:es)? on|address(?:es)?|aim(?:s)? to understand)\b"
    r"|\b(?:survey|review|overview|analysis|study) (?:of|on)\b", re.I,
)
METHOD_ACTION = re.compile(
    r"\b(?:we|our (?:model|method|approach|system|framework|architecture)|this (?:paper|work|study|method)|"
    r"the proposed (?:method|framework|approach|model))\b.{0,95}?"
    r"\b(?:use[sd]?|using|employ\w*|adopt\w*|apply|applies|applied|leverag\w*|implement\w*|"
    r"propos\w*|introduc\w*|develop\w*|present\w*|train\w*|integrat\w*|combin\w*|evaluat\w*|"
    r"run|ran|build\w*|construct\w*|is based on|takes)\b", re.I,
)
TITLE_METHOD = re.compile(r"\b(?:us(?:e|es|ing)|via|based on|with|by)\b", re.I)
TASK_ACTION = re.compile(r"\b(?:we|this (?:work|paper|study))\s+(?:directly\s+)?"
                         r"(?:address(?:es)?|solve[sd]?|evaluate[sd]?|tackle[sd]?)\s+"
                         r"(?:(?:the|a) (?:problem|task) of\s+)?$", re.I)
BACKGROUND = re.compile(r"\b(?:prior|previous|existing|traditional|earlier|earliest|recent)\s+(?:work|research|studies|methods?|approaches?|models?)\b", re.I)
COMPARISON = re.compile(r"\b(?:compared (?:to|with)|relative to|unlike|rather than|outperform\w*|better than)\b", re.I)
NEGATED = re.compile(r"\b(?:do not|does not|did not|never|without using|cannot|future work)\b", re.I)
SURVEY = re.compile(r"\b(?:survey|literature review|taxonomy)\b", re.I)
BENCHMARK = re.compile(r"\b(?:bowl|challenge|benchmark|dataset|competition)\b", re.I)
TASK_PREFIX = re.compile(
    r"^(?:(?:including|among|accelerating|evaluating|improving|comparing|fast|real-world|real world|"
    r"proposed|best|four|three|two|several|state-of-the-art|new|\d+|[A-Za-z0-9-]+-based|few-shot)\s+)+", re.I,
)


def _lexical_patterns():
    extra = {"Topic": TOPIC_TERMS, "Method": METHOD_TERMS}
    for kind, canonical, patterns in LEXICON:
        if kind in extra:
            yield kind, canonical, re.compile(r"\b(?:" + "|".join(patterns) + r")\b", re.I)
    for kind, terms in extra.items():
        for term in terms:
            pattern = r"[ -]+".join(map(re.escape, term.split()))
            yield kind, term, re.compile(r"\b" + pattern + r"(?:s)?\b", re.I)


LEXICAL_PATTERNS = tuple(_lexical_patterns())


def _noun_span(words, quote, match):
    start = match.start()
    for token in [t for t in words if t.end() <= start][-4:][::-1]:
        term = token.group().lower()
        if term in PHRASE_STOP or term.isnumeric() or not quote[token.end():start].isspace():
            break
        start = token.start()
    return start, match.end()


def _topic_grade(field, sentence, start, end):
    before = sentence[max(0, start - 150):start]
    after = sentence[end:end + 26]
    if BENCHMARK.match(after.lstrip()) or NEGATED.search(before) or COMPARISON.search(before):
        return 0
    if field == "title":
        return 4
    acts = list(FOCUS.finditer(before))
    if acts and not BACKGROUND.search(before[acts[-1].end():]):
        return 3
    if re.match(r"\s*(?:is|remains|has been)\s+(?:the focus|our focus|a central topic|the main subject)\b", after, re.I):
        return 3
    return 0


def _method_grade(field, sentence, start, end, survey):
    before = re.split(r";|\b(?:whereas|however|but)\b", sentence[:start], flags=re.I)[-1][-155:]
    after = sentence[end:end + 95]
    if NEGATED.search(before) or COMPARISON.search(before) or survey:
        return 0
    if field == "title":
        return 3
    if METHOD_ACTION.search(before):
        return 4
    if BACKGROUND.search(before):
        return 0
    if re.search(r"\b(?:based on|by using|we use|we employ|we adopt|is implemented with)\s*[^.;]{0,65}$", before, re.I):
        return 3
    if re.match(r"\s+(?:is|was|are|were)\s+(?:used|employed|adopted|implemented|proposed)\b", after, re.I):
        return 3
    return 0


def _record(kind, name, field, sentence, offset, start, end, grade):
    return {"entity_id": concept_id(kind, name), "name": name, "type": kind,
            "source_field": field, "mention": sentence[start:end], "quote": sentence,
            "start": offset, "end": offset + len(sentence), "mention_start": offset + start,
            "mention_end": offset + end, "relation": STRONG[kind] if grade else "MENTIONS",
            "extractor": "scientific_rules", "relation_policy": VERSION, "model": None}


def _sentence_candidates(field, sentence, offset, survey, kinds, named_patterns):
    words = list(WORD.finditer(sentence))
    candidates = []
    for kind, name, pattern in (*LEXICAL_PATTERNS, *named_patterns):
        if kind in kinds:
            candidates.extend((kind, name, m.start(), m.end()) for m in pattern.finditer(sentence))
    for kind, pattern in (("Topic", TOPIC_HEAD), ("Method", METHOD_HEAD)):
        if kind not in kinds:
            continue
        for match in pattern.finditer(sentence):
            start, end = _noun_span(words, sentence, match)
            mention = sentence[start:end]
            # Productive open phrases need a modifier and a supported local action.
            if len(mention.split()) < 2 or len(mention) > 90:
                continue
            if kind == "Topic" and field != "title" and not FOCUS.search(sentence[:start]):
                continue
            if kind == "Method" and field == "title" and not (
                start == 0 or TITLE_METHOD.search(sentence[:start]) or sentence[:start].rstrip().endswith(":")
            ):
                continue
            candidates.append((kind, canonical_name(kind, mention), start, end))
    strong = []
    for kind, name, start, end in candidates:
        grade = (_topic_grade(field, sentence, start, end) if kind == "Topic"
                 else _method_grade(field, sentence, start, end, survey))
        if grade and not invalid_concept(kind, name):
            strong.append((kind, name, start, end, grade))
    # A nested string is the same evidence span. Keep the longer supported concept.
    chosen = []
    for item in sorted(set(strong), key=lambda r: (-(r[3] - r[2]), r[2], r[1])):
        kind, name, start, end, grade = item
        if any(k == kind and a <= start and end <= b for k, _, a, b, _ in chosen):
            continue
        chosen.append(item)
        yield grade, _record(kind, name, field, sentence, offset, start, end, grade)


def _refine_task(record):
    quote, mention = record["quote"], record["mention"]
    match = TASK_PREFIX.match(mention)
    start = quote.find(mention)
    if start < 0:
        return record
    before = re.split(r";|\b(?:whereas|however|but)\b", quote[:start], flags=re.I)[-1]
    if record["relation"] == "MENTIONS":
        if TASK_ACTION.search(before) and not (NEGATED.search(before) or BACKGROUND.search(before)):
            return _record("Task", record["name"], record["source_field"], quote, record["start"], start,
                           start + len(mention), 1)
        return record
    if COMPARISON.search(before):
        return None
    if not match or not record.get("task_evidence_kind"):
        return record
    start += match.end()
    end = start + len(mention) - match.end()
    name = canonical_name("Task", quote[start:end])
    if not name or invalid_concept("Task", name):
        return None
    return _record("Task", name, record["source_field"], quote, record["start"], start, end, 1)


def refine_relations(fields, original, kinds=("Topic", "Method", "Task")):
    """Choose one strongest, auditable mention per typed concept."""
    by_kind = defaultdict(dict)
    title = fields.get("title", "")
    survey = bool(SURVEY.search(title))
    named_patterns = []
    for row in original:
        kind = row["type"]
        if kind == "Task" and kind in kinds:
            row = _refine_task(row)
            if row is None:
                continue
        # Reassess a proposed semantic edge against every grounded occurrence below.
        if kind in {"Topic", "Method"} and kind in kinds:
            quote, mention = row["quote"], row["mention"]
            i = quote.find(mention) if mention else -1
            if i < 0:
                # Some legacy proposed names have a sentence but no entity mention.
                # Re-find the name before promoting it, even if an old edge was strong.
                name_parts = normalise(row["name"]).split()
                if name_parts:
                    pattern = re.compile(r"\b" + r"[\W_]+".join(map(re.escape, name_parts)) + r"\b", re.I)
                    named_patterns.append((kind, row["name"], pattern))
                continue
            grade = (_topic_grade(row["source_field"], quote, i, i + len(mention)) if kind == "Topic"
                     else _method_grade(row["source_field"], quote, i, i + len(mention), survey))
            row = _record(kind, row["name"], row["source_field"], quote, row["start"], i, i + len(mention), grade)
        key = row["entity_id"]
        grade = int(row["relation"] != "MENTIONS")
        if key not in by_kind[kind] or grade > by_kind[kind][key][0]:
            by_kind[kind][key] = grade, row
    new_kinds = set(kinds).intersection({"Topic", "Method"})
    if new_kinds:
        for field in ("title", "abstract", "fulltext"):
            for offset, quote in sentences(fields.get(field, "")):
                if len(quote) > 450:
                    continue
                for grade, row in _sentence_candidates(field, quote, offset, survey, new_kinds, named_patterns):
                    key, kind = row["entity_id"], row["type"]
                    old = by_kind[kind].get(key)
                    if old is None or grade > old[0]:
                        by_kind[kind][key] = grade, row
    return [row for rows in by_kind.values() for _, row in rows.values()]
