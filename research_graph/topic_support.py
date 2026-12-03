"""Recover topics from independently grounded title and abstract occurrences."""

from __future__ import annotations

import re
from collections import defaultdict

from .extraction import canonical_name, invalid_concept
from .relation_rules import BACKGROUND, BENCHMARK, COMPARISON, FOCUS, NEGATED, PHRASE_STOP
from .storage import concept_id, normalise
from .task_rules import sentences

VERSION = "corroborated-topics-v1"
PROFILES = ("title_goal", "title_repeat", "title_match", "goal_repeat", "typed_goal_repeat")
TOKEN = re.compile(r"[A-Za-z]+[A-Za-z0-9]*|\d+")
GAP = re.compile(r"[\s\-‐‑–]+")
HEADS = set("""
    adaptation analysis analytics attribution censorship cognition computing conservation cooperation
    coordination cascades data detection discovery divergence education ethics fairness forecasting
    hashing health inference information interpretability learning literacy marketing mining mobility
    modelling modeling networks optimization perception policy privacy processing psychology
    ranking recognition recommendation reliability representation retrieval robustness safety science
    search security statistics systems theory verification visualization
""".split())
STOP = PHRASE_STOP | set("""
    additional all application applications article best both central comparison context current diverse
    especially experiment experiments experimental first following general highly important information
    instead late latest like main many more most particular existing previous problems challenges
    paper performance practical present primarily recent relatively results said scientific second these
    significant simply specific several such tasks task under widely years
""".split())
GOAL = re.compile(
    r"\b(?:we|our (?:work|study|research|paper|design|approach)|this (?:work|study|paper|article))\b[^;.!?]{0,95}?"
    r"\b(?:propos\w*|develop\w*|introduc\w*|design\w*|present\w*|provid\w*|employ\w*|investigat\w*|explor\w*|evaluat\w*)\b"
    r"[^;.!?]{0,100}?\b(?:for|towards?|to (?:understand|study|characteri[sz]e|analy[sz]e|enable|improve|discover))\b"
    r"|\b(?:our (?:work|study|research) (?:contributes? to|focuses? on)|"
    r"the (?:focus|objective|goal) of this (?:paper|work|study) (?:is|was))\b", re.I,
)
ILLUSTRATION = re.compile(r"\b(?:such as|for example|e\.g\.|including but not limited to|potential applications?|future work)\b", re.I)
PHRASE = re.compile(r"\blearning to (?:hash|search|rank|retrieve|reason|sample|recommend)\b", re.I)
GENERIC_QUALIFIER = re.compile(r"^(?:(?:general|generic|novel|new)\s+)+")


def _spans(text):
    tokens = list(TOKEN.finditer(text))
    spans = {(m.start(), m.end()) for m in PHRASE.finditer(text)}
    for i, token in enumerate(tokens):
        if token.group().lower().rstrip("s") not in HEADS and token.group().lower() not in HEADS:
            continue
        words = 1
        end = token.end()
        next_start = token.start()
        for left in reversed(tokens[max(0, i - 4):i]):
            prefix = left.group().lower()
            if prefix in STOP or prefix.isnumeric() or not GAP.fullmatch(text[left.end():next_start]):
                break
            next_start = left.start()
            words += 1
            if words >= 2 and end - next_start <= 80:
                spans.add((next_start, end))
    return spans


def _goal_context(text, start):
    before = re.split(r";|\b(?:however|whereas|but)\b", text[:start], flags=re.I)[-1][-220:]
    if NEGATED.search(before) or COMPARISON.search(before) or ILLUSTRATION.search(before):
        return False
    actions = [*FOCUS.finditer(before), *GOAL.finditer(before)]
    return any(len(before) - a.end() <= 100 and not BACKGROUND.search(before[a.end():]) for a in actions)


def _occurrences(fields):
    occurrences = defaultdict(list)
    for field in ("title", "abstract"):
        for offset, quote in sentences(fields.get(field, "")):
            if len(quote) > 500:
                continue
            for start, end in sorted(_spans(quote)):
                before, after = quote[:start], quote[end:end + 30]
                if BENCHMARK.match(after.lstrip()) or ILLUSTRATION.search(before) or COMPARISON.search(before):
                    continue
                mention = quote[start:end]
                key = normalise(mention)
                if not key:
                    continue
                occurrences[key].append({"source_field": field, "quote": quote,
                                         "start": offset, "end": offset + len(quote),
                                         "mention_start": offset + start, "mention_end": offset + end,
                                         "mention": mention, "goal": field == "abstract" and _goal_context(quote, start)})
    return occurrences


def support_topics(fields, original, profile="title_repeat"):
    """Append topical relations with a corroborating span from the same paper."""
    if profile not in PROFILES:
        raise ValueError(f"Cấu hình chủ đề chưa được hỗ trợ: {profile}")
    typed = profile == "typed_goal_repeat"
    existing = {r["entity_id"]: r for r in original}
    strong_topics = {normalise(r["name"]): r["entity_id"] for r in original if r["relation"] == "ABOUT"}
    other_roles = {normalise(r["name"]) for r in original if r["relation"] in {"USES_METHOD", "ADDRESSES"}}
    task_names = {normalise(r["name"]) for r in original if r["relation"] == "ADDRESSES"}
    candidates = []
    for key, items in _occurrences(fields).items():
        title = next((r for r in items if r["source_field"] == "title"), None)
        abstract = {r["start"]: r for r in items if r["source_field"] == "abstract"}
        first_goal = next((r for r in abstract.values() if r["goal"]), None)
        containing_topics = {topic for topic in strong_topics if f" {key} " in f" {topic} "}
        redundant = {strong_topics[topic] for topic in containing_topics
                     if typed and topic != key and GENERIC_QUALIFIER.sub("", topic) == key}
        if not abstract or key in other_roles or any(strong_topics[t] not in redundant for t in containing_topics):
            continue
        if typed and ((not title and key.endswith(" data")) or any(key.endswith(" " + task) for task in task_names)):
            continue
        if title and first_goal:
            priority, evidence, support = 3, first_goal, title
        elif title and (profile == "title_match" or len(abstract) >= 2 and profile != "title_goal"):
            priority, evidence, support = 2, title, next(iter(abstract.values()))
        elif (first_goal and len(abstract) >= 2 and profile in {"goal_repeat", "typed_goal_repeat"}
              and not any(f" {task} " in f" {key} " for task in task_names)):
            priority, evidence = 1, first_goal
            support = next(r for r in abstract.values() if r["start"] != first_goal["start"])
        else:
            continue
        name = canonical_name("Topic", evidence["mention"])
        if invalid_concept("Topic", name):
            continue
        identity = concept_id("Topic", name)
        if existing.get(identity, {}).get("relation") == "ABOUT":
            continue
        candidates.append((priority, len(abstract), key, identity, name, evidence, support, redundant))

    accepted = []
    for _, _, key, identity, name, evidence, support, redundant in sorted(candidates,
            key=lambda r: (-r[0], -len(r[2].split()), -r[1], r[2])):
        if identity in accepted or any(f" {key} " in f" {normalise(existing[n]['mention'])} " for n in accepted):
            continue
        accepted.append(identity)
        row = {k: v for k, v in evidence.items() if k != "goal"}
        row.update(entity_id=identity, name=name, type="Topic", relation="ABOUT", extractor="scientific_rules",
                   relation_policy=VERSION, topic_support_profile=profile,
                   corroboration={k: v for k, v in support.items() if k != "goal"}, model=None)
        if redundant:
            row["supersedes_topic_ids"] = sorted(redundant)
        for old in redundant:
            existing.pop(old, None)
        existing[identity] = row
        if len(accepted) == 2:
            break
    return list(existing.values())
