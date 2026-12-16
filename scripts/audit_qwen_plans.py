"""Paired trials on Focus3155. Model only sees the masked utterance, never the reference path."""

import argparse

import json
from pathlib import Path
from statistics import median
import sys
from time import monotonic

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from research_atlas.chat import FocusChat
from research_atlas.common import ROOT, sha256, write_json
from research_atlas.evidence_graph import evidence_graphs
from research_atlas.slm import LocalOllamaSLM, SLMError

FIXTURE = ROOT / "evaluation/vi_planner.json"
EXPECTED = {
    "authors": ("AUTHORED", True),
    "affiliations": ("AFFILIATED_WITH", False),
    "method": ("MENTIONS_METHOD", False),
    "topics": ("HAS_TOPIC", False),
    "cited_by": ("CITES", True),
    "references": ("CITES", False),
}


class Recorder:
    def __init__(self, model, records=None):
        self.client = model
        self.model = model.model
        self.replay = records
        self.calls = []

    def complete_json(self, system, payload, **kwargs):
        if "câu hỏi" not in payload:
            raise AssertionError("out of scope agent call")
        if self.replay is not None:
            call = self.replay[len(self.calls)]
            self.calls.append(call)
            if "error" in call:
                raise SLMError("unavailable")
            return call["reply"], {"model": self.model}
        try:
            value, meta = self.client.complete_json(system, payload, **kwargs)
        except SLMError:
            self.calls.append({"error": "SLMError"})
            raise
        self.calls.append({"reply": value})
        return value, meta


def score(chat, row, r):
    split, q, anchor, ops, origin, linked, key = row
    expected = [("MENTIONS_" + anchor.upper(), True)] + [EXPECTED[op] for op in ops.split()]
    papers = {s["paper_id"].split(":")[-1] for s in r["sources"]}
    sources = {s["source_ref"]: s["paper_id"] for s in r["sources"]}
    graphs = evidence_graphs(r, chat.data)
    ok = True
    if not origin:
        ok = r["status"] == "insufficient_evidence" and not papers and not graphs
    else:
        ok = bool(
            r["status"] == "answered"
            and graphs
            and key.casefold() in r["answer"].casefold()
            and papers == {origin, *linked.split()}
            and all(f"[{ref}]" in r["answer"] for ref in sources)
        )
    if r.get("plan"):
        ok = ok and r["plan"]["steps"] == ["papers", *ops.split()] and r["plan"]["anchor"] == anchor
    paths = []
    for g in graphs:
        steps = [(e["relation"], e.get("reverse", False)) for e in g.edges]
        ok = ok and steps == expected
        if steps != expected:
            continue
        prior = None
        for e in g.edges:
            left, right = e["from"], e["to"]
            pid = e["paper_id"]
            if prior and prior != left:
                ok = False
            prior = right
            if e.get("reverse"):
                left, right = right, left
            if sources.get(e["source_ref"]) != pid or not any(
                o == right and pid in refs
                for _, o, _, _, refs in chat.graph_tools.graph.neighbors(left, {e["relation"]}, "out")
            ):
                ok = False
            for proof in e["proofs"]:
                if proof["paper_id"] != pid:
                    ok = False
                if proof["kind"] in ("topic", "semantic"):
                    s = chat.data.papers[pid][proof["field"]]
                    if (
                        s[proof["start"] : proof["end"]] != proof["text"]
                        or s[proof["match_start"] : proof["match_end"]] != proof["match"]
                    ):
                        ok = False
        if g.edges[0]["to"].split(":")[-1] != origin:
            ok = False
        if linked and g.edges[1]["to"].split(":")[-1] not in linked.split():
            ok = False
        paths.append([e["paper_id"] for e in g.edges])
    return dict(
        ok=ok,
        mode=r["mode"],
        status=r["status"],
        papers=sorted(papers),
        paths=len(paths),
        hops=sum(map(len, paths)),
        plan=r.get("plan"),
        example=paths[:1],
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="qwen3.5:4b")
    p.add_argument("--replay", type=Path)
    p.add_argument("--output", type=Path, default=ROOT / "evaluation/vi_planner_results.json")
    p.add_argument("--split", choices=["dev", "test", "extra", "all"], default="all")
    args = p.parse_args()
    chat = FocusChat(dense_search=False)
    model = LocalOllamaSLM(model=args.model, timeout=35)
    if not args.replay:
        model.check_available()
    old = json.loads(args.replay.read_text()) if args.replay else {}
    if old and (old["fixture"] != sha256(FIXTURE) or old["model"] != model.model):
        raise ValueError("Replay mismatch")
    from copy import copy

    results = []
    _ = chat.graph_tools.graph, chat.task_dictionary, chat.method_names
    baseline = copy(chat)
    baseline.use_agent = False
    extra = FIXTURE.with_name("vi_planner_extra.json")
    if old and old.get("extra") != sha256(extra):
        raise ValueError("Extra fixture mismatch")
    for n, row in enumerate(json.loads(FIXTURE.read_text()) + json.loads(extra.read_text()), 1):
        split, q, *_ = row
        if args.split not in ("all", split):
            continue
        entry = dict(n=n, split=split, question=q)
        rec = Recorder(model, next(x["calls"] for x in old["results"] if x["n"] == n) if old else None)
        for name, slm in (("rules", None), ("offline", None), ("qwen", rec)):
            start = monotonic()
            r = (baseline if name == "rules" else chat).answer(q, slm=slm)
            elapsed = round(monotonic() - start, 3)
            entry[name] = score(chat, row, r)
            if not old:
                entry[name]["seconds"] = elapsed
        entry["calls"] = rec.calls
        results.append(entry)
        print(n, entry["rules"]["ok"], entry["qwen"]["ok"], r["mode"], rec.calls, flush=True)
    totals = {}
    for split in ("all", "dev", "test", "extra"):
        subset = [r for r in results if split in ("all", r["split"])]
        if not subset:
            continue
        plans = [r for r in subset if r["qwen"]["mode"] == "qwen_plan"]
        totals[split] = dict(
            total=len(subset),
            rules=sum(r["rules"]["ok"] for r in subset),
            offline=sum(r["offline"]["ok"] for r in subset),
            corrected=sum(r["qwen"]["mode"] == "planner_corrected" for r in subset),
            combined=sum(r["qwen"]["ok"] for r in subset),
            valid_plans=len(plans),
            correct_plans=sum(r["qwen"]["ok"] for r in plans),
            first_try=sum(r["qwen"]["ok"] and len(r["calls"]) == 1 for r in plans),
            calls=sum(len(r["calls"]) for r in subset),
            paths=sum(r["qwen"]["paths"] for r in subset),
            hops=sum(r["qwen"]["hops"] for r in subset),
        )
        if not old:
            totals[split]["median_s"] = {
                k: median(r[k]["seconds"] for r in subset) for k in ("rules", "offline", "qwen")
            }
    print(totals)
    if not old:
        write_json(
            args.output,
            dict(
                model=model.model,
                fixture=sha256(FIXTURE),
                extra=sha256(extra),
                focus=sha256(ROOT / "data/focus3155/manifest.json"),
                totals=totals,
                results=results,
            ),
        )
    elif any(
        entry[k]["ok"] != next(r for r in old["results"] if r["n"] == entry["n"])[k]["ok"]
        for entry in results
        for k in ("rules", "offline", "qwen")
    ):
        raise SystemExit("Replay differs from recorded result")


if __name__ == "__main__":
    main()
