"""Check new Vietnamese questions against the source ledger and the rendered evidence."""
import argparse
from collections import Counter
import json
from pathlib import Path
import re

import networkx as nx

from audit_answer_v2 import CountedModel, check_render, quote_contains, snapshot
from audit_graph_fixtures import ROOT, VIEW, independent_projection, raw_ledger
from research_atlas.chat import FocusChat, evidence_link
from research_atlas.evidence_graph import collaboration_profile_graph, evidence_graphs, graph_html
from research_atlas.common import read_jsonl, sha256, write_json
from research_atlas.slm import LocalOllamaSLM

FIXTURE = ROOT / "evaluation/focus3155_passage_multihop_20261211.json"
REPORT = ROOT / "reports/graphrag_passage_multihop.json"


class Ledger:
    def __init__(self):
        self.papers = {r["paperId"]: r for r in read_jsonl(VIEW / "papers.jsonl")}
        self.organizations = {r["id"]: r["name"] for r in read_jsonl(VIEW / "organizations.jsonl")}
        self.author_names = {r["id"]: r["name"] for r in read_jsonl(VIEW / "authors.jsonl")}
        self.authorships = {(r["paper_id"], r["author_id"]): r for r in read_jsonl(VIEW / "authorships.jsonl")}
        self.topics = {(r["paper_id"], r["topic_id"]): r for r in read_jsonl(VIEW / "paper_topics.jsonl")}
        self.byline, self.events = raw_ledger()

    def check_graph(self, graph, sources):
        html = graph_html(graph, sources)
        payload = json.loads(re.search(r'<script type="application/json" id="graph-data">(.*?)</script>', html, re.S)[1])
        assert payload["edges"] == graph.edges
        links = {s["source_ref"]: s for s in sources}
        checked = []
        for edge in payload["edges"]:
            relation, pid = edge["relation"], edge["paper_id"]
            left, right, ref = edge["from"], edge["to"], edge["source_ref"]
            source_url = evidence_link(self.papers[pid])
            assert links[ref]["paper_id"] == pid and payload["papers"][ref]["url"] == source_url and source_url
            proofs = edge["proofs"]
            assert proofs and all(p["paper_id"] == pid for p in proofs)
            if relation in {"COAUTHOR_WITH", "AUTHORED", "AFFILIATED_WITH"}:
                people = {left, right} if relation == "COAUTHOR_WITH" else {left}
                assert {p["author_id"] for p in proofs} == people
                assert len(proofs) == len(people)
                for proof in proofs:
                    identity = proof["author_id"]
                    row = self.authorships[pid, identity]
                    assert proof["field"] == row["source_field"] and proof["record_id"] == row["authorship_id"]
                    name = row["raw_name"] or self.author_names[identity]
                    if relation == "AFFILIATED_WITH":
                        assert proof["kind"] == "affiliation" and proof["organization_id"] == right
                        assert right in row["organization_ids"]
                        assert proof["text"] == f"{name} · {self.organizations[right]}"
                    else:
                        assert proof["kind"] == "byline" and proof["text"] == name
                        assert proof["organization_id"] is None
                assert relation != "AUTHORED" or right == pid
            elif relation == "HAS_TOPIC":
                assert left == pid and len(proofs) == 1
                proof = proofs[0]
                row = self.topics[pid, right]
                field = self.papers[pid][row["field"]]
                assert proof["kind"] == "topic" and proof["field"] == row["field"]
                assert proof["record_id"] == row["topic_id"] and proof["match"] == row["quote"]
                assert (proof["match_start"], proof["match_end"]) == (row["start"], row["end"])
                assert 0 <= proof["start"] <= row["start"] < row["end"] <= proof["end"] <= len(field)
                assert field[proof["start"]:proof["end"]] == proof["text"]
                assert field[row["start"]:row["end"]] == row["quote"]
            elif relation == "CITES_PAPER":
                event = self.events[left, right]
                assert pid == left and [p["record"] for p in proofs] == event["proofs"]
                for proof in proofs:
                    assert proof["kind"] == "citation" and proof["record_id"] == event["citation_id"]
                    assert proof["text"] and proof["field"]
            else:
                raise AssertionError(f"Unexpected relationship {relation}")
            checked.append({"edge_id": edge["id"], "relationship": relation, "step": edge["step"],
                            "from": left, "to": right, "paper_id": pid, "source_ref": ref, "url": source_url,
                            "proofs": proofs})
        return checked


def check_case(kind, case, result, corpus, ledger, projection):
    assert result["status"] == case.get("status", "answered"), result["answer"]
    if result["status"] != "answered":
        assert not result["sources"] and not result["path"] and not result.get("joint_profiles")
        return []
    assert check_render(result, ledger.papers), "Answer source reference or excerpt offsets are wrong"
    if kind == "passages":
        source, = result["sources"]
        assert source["paper_id"] == case["paper_id"] and source.get("excerpt_span")
        assert quote_contains(source, case["markers"]), f'Wrong passage: {source["excerpt"]}'
        return []
    if kind == "profiles":
        profiles = result["joint_profiles"]
        expected = set(case.get("paper_ids") or [case["paper_id"]])
        assert {p["paper"]["paper_id"] for p in profiles} == expected
        checked = []
        for i, profile in enumerate(profiles, 1):
            paper = profile["paper"]
            pid = paper["paper_id"]
            source = {**paper, "source_ref": paper.get("source_ref", f"B{i}")}
            assert evidence_link(ledger.papers[pid]) == source["url"]
            assert len(profile["authors"]) == 2
            for author in profile["authors"]:
                row = ledger.authorships[pid, author["id"]]
                assert {o["id"] for o in author["organizations"]} == set(row["organization_ids"])
            if case.get("topic"):
                assert [t["name"] for t in profile["topics"]] == [case["topic"]]
            else:
                topics = {t["name"] for t in profile["topics"]}
                assert topics == {r["name"] for (p, _), r in ledger.topics.items() if p == pid}
                assert not case.get("required_topic") or case["required_topic"] in topics
            for topic in profile["topics"] or [None]:
                graph = collaboration_profile_graph({**profile, "paper": source}, topic, corpus)
                checked.extend(ledger.check_graph(graph, [source]))
        return checked

    sources = list(result["sources"])
    if result.get("anchor"):
        sources.append(result["anchor"])
    if kind == "paths":
        path = result["path"]
        count = case["hops"]
        assert nx.shortest_path_length(projection, case["left"], case["right"]) == count
        assert len(path) == count and path[0]["source_id"] == case["left"] and path[-1]["target_id"] == case["right"]
        assert all(a["target_id"] == b["source_id"] for a, b in zip(path, path[1:]))
        assert len({path[0]["source_id"], *(step["target_id"] for step in path)}) == count + 1
    else:
        assert result["intent"] == case["direction"]
        assert (case["citing"], case["cited"]) in {(row["citing_paper"], row["cited_paper"])
                                                  for row in result["citation_evidence"]}
    checked = [edge for graph in evidence_graphs(result, corpus) for edge in ledger.check_graph(graph, sources)]
    if kind == "paths":
        primary = [edge for edge in checked if edge["relationship"] == "COAUTHOR_WITH"]
        assert [(e["step"], e["from"], e["to"], e["paper_id"]) for e in primary] == [
            (i, e["source_id"], e["target_id"], e["paper_id"]) for i, e in enumerate(path, 1)]
    return checked


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--live", action="store_true", help="Use embedding and Qwen3.5-4B on Ollama.")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    fixture = json.loads(FIXTURE.read_text())
    assert fixture["view_sha256"] == sha256(VIEW / "manifest.json")
    engine = FocusChat(dense_search=args.live)
    ledger = Ledger()
    projection = independent_projection(engine, ledger.byline)
    model = CountedModel(LocalOllamaSLM(model="qwen3.5:4b", timeout=45)) if args.live else None
    if model:
        assert engine.dense is not None
        model.inner.check_available()
    rows = []
    for kind in ("passages", "profiles", "paths", "citations"):
        for case in fixture[kind]:
            calls = model.calls if model else 0
            result = engine.answer(case["question"], slm=model)
            row = {"case": case["id"], "kind": kind, "question": case["question"],
                   "expected": {k: v for k, v in case.items() if k not in ("id", "question")},
                   "model_called": bool(model and model.calls > calls), "response": snapshot(result)}
            try:
                row["checked_edges"] = check_case(kind, case, result, engine.data, ledger, projection)
            except (AssertionError, KeyError, ValueError) as exc:
                row["error"] = str(exc) or "Source or relationship differs from the ledger"
            row["passed"] = "error" not in row
            print(f'{row["case"]} {kind} passed={row["passed"]} {row.get("error", "")}', flush=True)
            rows.append(row)
    summary = {kind: {"total": sum(r["kind"] == kind for r in rows),
                      "passed": sum(r["kind"] == kind and r["passed"] for r in rows)}
               for kind in ("passages", "profiles", "paths", "citations")}
    edges = Counter(e["relationship"] for r in rows for e in r.get("checked_edges", []))
    passed = all(r["passed"] for r in rows)
    report = {"status": "passed" if passed else "failed", "live": args.live,
              "view_sha256": fixture["view_sha256"], "fixture_sha256": sha256(FIXTURE), "cases": summary,
              "edges_checked": dict(edges), "model_calls": model.calls if model else 0, "details": rows}
    out = args.output or (REPORT if args.live else REPORT.with_stem(REPORT.stem + "_offline"))
    write_json(out, report)
    print(json.dumps({k: v for k, v in report.items() if k != "details"}, ensure_ascii=False, indent=2))
    if not passed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
