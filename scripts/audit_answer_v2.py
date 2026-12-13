"""End-to-end check of live Qwen fact selection and evidence shown in V2 answers."""
import argparse
from collections import Counter
import json
from pathlib import Path
import re
from statistics import median
import sys
from time import perf_counter

import networkx as nx

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src")]

from audit_graph_fixtures import CONTENT, GRAPH_CASES, independent_projection, raw_ledger
from research_atlas.chat import FocusChat, evidence_link
from research_atlas.corpus import VIEW
from research_atlas.common import sha256, write_json
from research_atlas.lexical import tokens
from research_atlas.slm import LocalOllamaSLM, SLMError
from research_atlas.common import normalise

EXTRA = ROOT / "evaluation/focus3155_answer_checks.json"
OUTPUT = ROOT / "reports/graphrag_answer_end_to_end.json"


class CountedModel:
    def __init__(self, inner):
        self.inner = inner
        self.calls = 0

    def complete_json(self, *args, **kwargs):
        self.calls += 1
        return self.inner.complete_json(*args, **kwargs)


def snapshot(result):
    return {k: result[k] for k in (
        "answer", "answer_summary", "status", "intent", "mode", "retrieval", "sources", "path",
        "evidence_steps", "anchor", "citation_evidence", "model_selection", "model_usage"
    ) if k in result}


def check_render(result, papers):
    """The exact answer that consumers see must cite the source registered for each step."""
    sources = {s["source_ref"]: s for s in result["sources"]}
    if len(sources) != len(result["sources"]):
        return False
    mentioned = re.findall(r"\[(S\d+|Gốc)\]", result["answer"])
    if "Gốc" in mentioned and not result.get("anchor"):
        return False
    if any(ref != "Gốc" and ref not in sources for ref in mentioned):
        return False
    for source in sources.values():
        p = papers.get(source["paper_id"])
        if not p or source["url"] != evidence_link(p) or not source["url"]:
            return False
        span = source.get("excerpt_span")
        if span:
            value = p.get(span["field"]) or ""
            a, b = span["start"], span["end"]
            if not 0 <= a < b <= len(value) or value[a:b] != source["excerpt"]:
                return False
    for step in result.get("evidence_steps", []):
        source = sources.get(step["source_ref"])
        if (source is None or source["paper_id"] != step["paper_id"] or source["title"] != step["title"]
                or f'Bước {step["step"]}.' not in result["answer"]
                or f'[{step["source_ref"]}]' not in result["answer"]):
            return False
    return True


def quote_contains(source, phrases):
    text = normalise(source.get("excerpt") or "")
    return all(normalise(p) in text for p in phrases)


def legacy_quote(paper, terms):
    """Match the pre-upgrade lexical single-abstract-sentence baseline."""
    abstract = paper.get("abstract") or ""
    return max(re.split(r"(?<=[.?!])\s+", abstract), key=lambda s: len(set(tokens(s)) & terms), default="")[:520]


def content_eval(engine, case, terms_for_case, model):
    question = case["question"]
    reference = case["reference_paper_id"]
    offline = engine.answer(question)
    started = perf_counter()
    calls = model.calls if model else 0
    result = engine.answer(question, slm=model) if model else offline
    response_ms = 1000 * (perf_counter() - started)
    picked = {s["paper_id"]: s for s in result["sources"]}
    no_qwen = {s["paper_id"]: s for s in offline["sources"]}
    markers = terms_for_case.get(case["id"])
    row = {"case": case["id"], "question": question, "reference": reference, "kind": "content",
           "hit_at_1": bool(result["sources"] and result["sources"][0]["paper_id"] == reference),
           "hit_in_answer": reference in picked,
           "keeps_ranked_candidates": list(picked) == list(no_qwen),
           "grounded_render": check_render(result, engine.data.papers) and result["status"] == "answered",
           "model_called": bool(model and model.calls > calls), "elapsed_ms": response_ms, "response": snapshot(result)}
    if markers:
        _, lexical_terms = engine.bm25_candidates(normalise(question), engine.data.papers)
        old = {"excerpt": legacy_quote(engine.data.papers[reference], lexical_terms)}
        row["quote_markers"] = {
            "required_in_same_excerpt": markers,
            "previous_lexical_excerpt": quote_contains(old, markers),
            "new_without_qwen": quote_contains(no_qwen.get(reference, {}), markers),
            "new_response": quote_contains(picked.get(reference, {}), markers),
        }
    return row


def graph_eval(engine, case, graph, byline, events, model):
    started = perf_counter()
    calls = model.calls if model else 0
    result = engine.answer(case["question"], slm=model)
    render_ok = check_render(result, engine.data.papers)
    called = bool(model and model.calls > calls)
    source_ids = {r["paper_id"] for r in result["sources"]}
    if case["kind"] == "path":
        edges = result["path"]
        steps = result.get("evidence_steps", [])
        a, b = case["endpoints"]
        expected = nx.shortest_path_length(graph, a, b)
        eligible = engine._eligible(result.get("filters", {}).get("from_year"),
                                    result.get("filters", {}).get("to_year"),
                                    result.get("filters", {}).get("venue"))
        step_ok = (case["hops"] == expected == len(edges) == len(steps) and
                   {edges[0]["source_id"], edges[-1]["target_id"]} == {a, b}
                   and all(x["target_id"] == y["source_id"] for x, y in zip(edges, edges[1:]))
                   and all(e["paper_id"] == s["paper_id"] and s["step"] == i and e["relationship"] == "COAUTHOR_WITH"
                           and e["paper_id"] in source_ids & eligible
                           and {e["source_id"], e["target_id"]} <= set(byline[e["paper_id"]])
                           and engine.data.names[e["source_id"]] in s["text"]
                           and engine.data.names[e["target_id"]] in s["text"]
                           for i, (e, s) in enumerate(zip(edges, steps), 1)))
        if case.get("bridge"):
            step_ok = step_ok and len(edges) == 2 and edges[0]["target_id"] == case["bridge"]
    elif case["kind"] == "citation":
        expected = set(case["expected_members"])
        anchor = case["anchor"]
        incoming = case["direction"] == "citers"
        steps = result.get("evidence_steps", [])
        step_ok = (bool(source_ids) and source_ids <= expected and result["intent"] == case["direction"]
                   and result.get("anchor", {}).get("paper_id") == anchor
                   and {s["paper_id"] for s in steps} == source_ids and len(steps) == len(source_ids)
                   and result["anchor"]["url"] == evidence_link(engine.data.papers[anchor]))
        for step in steps:
            pair = step["citing_paper"], step["cited_paper"]
            event = events.get(pair)
            step_ok &= bool(event and event["proofs"] and event["citation_id"] == step["citation_id"]
                            and pair[1 if incoming else 0] == anchor
                            and pair[0 if incoming else 1] == step["paper_id"]
                            and ("trích dẫn [Gốc]" in step["text"] if incoming else step["text"].startswith("[Gốc] trích dẫn")))
    else:
        step_ok = (result["status"] == case["expected_status"] and not called
                   and not source_ids and not result.get("evidence_steps"))
    return {"case": case["id"], "kind": case["kind"], "question": case["question"],
            "passed": bool(step_ok and render_ok), "model_called": called,
            "elapsed_ms": 1000 * (perf_counter() - started), "response": snapshot(result)}


def local_guards(engine, question):
    class BadModel:
        def complete_json(self, *args, **kwargs):
            return {"H1": "H2_1", "text": "invented"}, {}

    from research_atlas.answering import pick_facts
    groups = {"H1": [{"id": "H1_1"}, {"id": "H1_2"}], "H2": [{"id": "H2_1"}, {"id": "H2_2"}]}

    class PartialModel:
        def complete_json(self, *args, **kwargs):
            return {"H1": "H1_2"}, {}

    class Down:
        def complete_json(self, *args, **kwargs):
            raise SLMError("test model unavailable")

    result = {}
    choices = pick_facts(groups, "test", PartialModel(), result, "test")
    preserved = choices == {"H1": "H1_2", "H2": "H2_1"} and result["model_selection"]["filled_by_backend"] == ["H2"]
    malicious = {}
    repaired = pick_facts(groups, "test", BadModel(), malicious, "test")
    down = engine.answer(question, slm=Down())
    original = engine.answer(question)
    return {
        "supplements_missing_required_group": preserved,
        "rejects_cross_hop_and_invented_output": malicious["mode"] == "fallback" and repaired == {"H1": "H1_1", "H2": "H2_1"},
        "offline_path_witnesses_preserved": down["path"] == original["path"] and down["sources"] == original["sources"],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--live", action="store_true", help="Use Qwen3.5-4B on Ollama.")
    parser.add_argument("--output", type=Path, help="Write this run separately from the published baseline.")
    args = parser.parse_args()
    engine = FocusChat(dense_search=args.live)
    if args.live and engine.dense is None:
        raise SystemExit("Build the embedding index first.")
    fixtures = json.loads(EXTRA.read_text())
    assert fixtures["view_sha256"] == sha256(VIEW / "manifest.json")
    questions = json.loads(CONTENT.read_text())["cases"]
    graph_cases = json.loads(GRAPH_CASES.read_text())["cases"] + fixtures["path_cases"]
    byline, events = raw_ledger()
    graph = independent_projection(engine, byline)
    terms = {r["id"]: r["required_in_same_excerpt"] for r in fixtures["quote_reference"]}
    model = CountedModel(LocalOllamaSLM(model="qwen3.5:4b", timeout=45)) if args.live else None
    if model:
        model.inner.check_available()
    rows = []
    for case in questions:
        row = content_eval(engine, case, terms, model)
        rows.append(row)
        print(f'{row["case"]} source={row["hit_in_answer"]} grounded={row["grounded_render"]} mode={row["response"]["mode"]}', flush=True)
    graphs = []
    for case in graph_cases:
        row = graph_eval(engine, case, graph, byline, events, model)
        graphs.append(row)
        print(f'{row["case"]} {row["kind"]} ok={row["passed"]} mode={row["response"]["mode"]}', flush=True)
    quote_rows = [r["quote_markers"] for r in rows if "quote_markers" in r]
    totals = Counter(r["kind"] for r in graphs)
    graph_counts = {k: {"passed": sum(r["passed"] for r in graphs if r["kind"] == k), "total": n} for k, n in totals.items()}
    guards = local_guards(engine, fixtures["path_cases"][0]["question"])
    by_mode = Counter(r["response"]["mode"] for r in rows + graphs)
    media = [r["elapsed_ms"] for r in rows + graphs if r["model_called"]]
    passed = (len(rows) == 24 and len(graphs) == 32 and all(r["passed"] for r in graphs)
              and all(r["grounded_render"] and r["keeps_ranked_candidates"] for r in rows)
              and all(guards.values()))
    if args.live:
        passed = (passed and all(r["hit_in_answer"] for r in rows)
                  and all(r["new_response"] for r in quote_rows)
                  and all(r["response"]["retrieval"] == "embedding" for r in rows)
                  and any(r["response"]["mode"] == "local_qwen" for r in rows)
                  and any(r["response"]["mode"] == "local_qwen" for r in graphs))
    summary = {"status": "passed" if passed else "failed", "live": args.live,
               "view_sha256": fixtures["view_sha256"], "content_sha256": sha256(CONTENT),
               "graph_sha256": sha256(GRAPH_CASES), "quote_and_extra_path_sha256": sha256(EXTRA),
               "content": {"cases": len(rows), "hit_at_1": sum(r["hit_at_1"] for r in rows),
                           "hit_in_answer": sum(r["hit_in_answer"] for r in rows),
                           "valid_sources_and_quote_offsets": sum(r["grounded_render"] for r in rows)},
               "quotes": {"cases": len(quote_rows), **{k: sum(r[k] for r in quote_rows)
                          for k in ("previous_lexical_excerpt", "new_without_qwen", "new_response")}},
               "graph": graph_counts, "model_routes": dict(by_mode),
               "model_calls": model.calls if model else 0,
               "graph_model_calls": sum(r["model_called"] for r in graphs),
               "median_ms_with_qwen": median(media) if media else None, "guards": guards}
    out = args.output or (OUTPUT if args.live else OUTPUT.with_name("answer_offline.json"))
    write_json(out, {**summary, "content_cases": rows, "graph_cases": graphs})
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    if not passed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
