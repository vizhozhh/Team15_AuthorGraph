"""Auditable sentence rules, reported separately from neural extraction."""
from __future__ import annotations

import re

from .storage import concept_id

RULE_VERSION = "scientific-rules-v2"


def sentence(text, position, length):
    boundaries = list(re.finditer(r"[.!?](?:\s|$)|\n", text))
    start = max((m.end() for m in boundaries if m.end() <= position), default=0)
    end = min((m.end() for m in boundaries if m.start() >= position + length), default=len(text))
    return text[start:end].strip()


def action_relation(kind, quote, mention):
    lower = quote.casefold()
    pos = lower.find(mention.casefold())
    before = lower[max(0, pos - 140):pos] if pos >= 0 else lower
    if re.search(r"\b(?:do not|does not|not use|without using|never use)\b", before):
        return "MENTIONS"
    if re.search(r"\b(?:previous|prior|existing|other) (?:work|studies|methods|approaches)\b", before) and not re.search(r"\bwe\b", before):
        return "MENTIONS"
    if kind == "Method" and (re.search(r"\b(?:we|our|this (?:paper|work|study|approach|method))\b.{0,140}\b(?:us\w*|appl\w*|employ\w*|adopt\w*|propos\w*|introduc\w*|present\w*|develop\w*|combin\w*|investigat\w*|train\w*|evaluat\w*)\b", lower)
                             or re.search(r"\b(?:based on|using|uses|employs|built on)\b", before)):
        return "USES_METHOD"
    if kind == "Task" and re.search(r"\b(?:we|our|this (?:paper|work|study|method|approach))\b.{0,150}\b(?:address\w*|solv\w*|propos\w*|present\w*|develop\w*|achiev\w*|perform\w*|us\w*)\b", lower):
        return "ADDRESSES"
    if kind == "Dataset" and re.search(r"\b(?:evaluat\w*|experiment\w*|test\w*|benchmark\w*|outperform\w*|results|train\w*)\b.{0,160}\b(?:on|with|using|over)\b", before):
        return "EVALUATED_ON"
    return "MENTIONS"


def rule_extract(fields):
    from .extraction import LEXICON, baseline_extract, canonical_name, invalid_concept
    result = baseline_extract(fields)
    records = result["records"]
    for record in records:
        text = fields[record["source_field"]]
        quote = sentence(text, record["start"], len(record["mention"]))
        if len(quote) <= 400:
            record.update(quote=quote, start=text.find(quote), end=text.find(quote) + len(quote))
        relation = action_relation(record["type"], quote, record["mention"])
        # A title mention is not proof of use. Search abstract occurrences for a stronger,
        # explicit action sentence and retain that exact evidence instead.
        if record["type"] != "Topic" and relation == "MENTIONS":
            patterns = next((p for k, n, p in LEXICON if k == record["type"] and n == record["name"]), [])
            for field, source in fields.items():
                for match in list(re.finditer(r"\b(?:" + "|".join(patterns) + r")\b", source, re.I))[:12]:
                    candidate = sentence(source, match.start(), len(match.group()))
                    action = action_relation(record["type"], candidate, match.group())
                    if action != "MENTIONS" and len(candidate) <= 400:
                        relation = action
                        start = source.find(candidate)
                        record.update(source_field=field, mention=match.group(), quote=candidate, start=start, end=start + len(candidate))
                        break
                if relation != "MENTIONS":
                    break
        if record["type"] == "Topic":
            relation = "ABOUT" if (record["source_field"] == "title" or text.find(quote) < 300
                                     or re.search(r"\b(?:we|our|this paper)\b", quote, re.I)) else "MENTIONS"
        record.update(relation=relation, extractor="scientific_rules", rule_version=RULE_VERSION)
    # Open-vocabulary candidates are only method names explicitly introduced by the authors.
    # No title casing heuristic alone: a candidate needs a proposal sentence in the abstract.
    abstract = fields.get("abstract", "")
    proposals = [m.group() for m in re.finditer(r"[^.!?\n]*(?:\bwe\s+(?:propose|present|introduce|develop)\b)[^.!?\n]*[.!?]?", abstract, re.I)]
    patterns = [r"\b(?:called|named)\s+([A-Za-zÀ-ÖØ-öø-ÿ][\w-]{2,35})\b",
                r"\b(?:propose|present|introduce|develop)\s+([A-ZÀ-ÖØ-Þ][\w-]{2,35})\b",
                r"\b(?:framework|method|approach|model|algorithm)\s*,\s*([A-ZÀ-ÖØ-Þ][\w-]{2,35})\b",
                r"\(([A-Z][A-Z0-9_-]{2,15})\)"]
    for quote in proposals:
        for pattern in patterns:
            for match in re.finditer(pattern, quote):
                mention = match[1]
                # Unanchored title-case adjectives ("We present Distributed ...")
                # are not algorithm names. Require an acronym/brand shape unless explicitly named.
                if not re.search(r"[A-Z].*[A-Z]|[0-9_-]", mention) and not re.search(r"\b(?:called|named)\s+" + re.escape(mention), quote):
                    continue
                suffix = quote[match.end():match.end() + 90]
                kind = "Dataset" if re.match(r"\s*,\s*(?:an?|the)\s+(?:(?:new|novel|open|large|scale|source|benchmarking)[ -]+)*(?:benchmark|dataset|corpus)\b", suffix, re.I) else "Method"
                name = canonical_name(kind, mention)
                if invalid_concept(kind, name) or len(quote) > 400:
                    continue
                if any(r["type"] == kind and r["name"] == name for r in records):
                    continue
                start = abstract.find(quote)
                records.append({"entity_id": concept_id(kind, name), "type": kind, "name": name,
                                "mention": mention, "relation": "USES_METHOD" if kind == "Method" else action_relation(kind, quote, mention), "source_field": "abstract",
                                "quote": quote, "start": start, "end": start + len(quote),
                                "extractor": "scientific_rules", "model": None, "rule_version": RULE_VERSION})
    return {"records": records, "rejected": [], "extractor": "scientific_rules", "rule_version": RULE_VERSION}
