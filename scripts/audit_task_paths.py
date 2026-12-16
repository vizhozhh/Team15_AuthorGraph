"""Offline regression checks for new utterances, individual hops and graph ablations."""

from collections import Counter, defaultdict
from copy import copy
from pathlib import Path
import json, sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from research_atlas.common import ROOT, normalise, sha256, write_json
from research_atlas.aliases import canonical_id, canonical_name
from research_atlas.chat import FocusChat
from research_atlas.evidence_graph import evidence_graphs


class Offline:
    def complete_json(self, *args, **kwargs):
        raise AssertionError("Unexpected model request")


def cases(chat, filename):
    output = []
    path = ROOT / "evaluation" / filename
    for n, (kind, q, required, term) in enumerate(json.loads(path.read_text()), 1):
        r = chat.answer(q, slm=Offline())
        graphs = evidence_graphs(r, chat.data)
        sources = {s["source_ref"]: s for s in r["sources"]}
        papers = {s["paper_id"].split(":")[-1] for s in sources.values()}
        edges = 0
        if not required:
            assert r["status"] == "insufficient_evidence" and not graphs and not sources, (n, q)
        else:
            assert (
                r["status"] == "answered"
                and set(required) == papers
                and term.casefold() in r["answer"].casefold()
            ), (n, q)
            assert graphs and all(s["url"] and f"[{ref}]" in r["answer"] for ref, s in sources.items())
            assert r["basis"] == ("crf_sentence" if kind == "discovery" else "relation_graph")
            assert r["walk_kind"] == ("task" if kind == "discovery" else kind)
            graph = chat.graph_tools.graph
            if kind == "discovery":
                assert all(s["paper_id"] not in chat.task_records for s in sources.values())
                assert "cùng xuất hiện" in r["answer"]
            for g in graphs:
                assert len(g.edges) == (3 if kind in {"org", "citing_author"} else 2)
                previous = None
                for step, e in enumerate(g.edges, 1):
                    pid = e["paper_id"]
                    assert e["step"] == step and (previous is None or previous == e["from"])
                    previous = e["to"]
                    assert sources[e["source_ref"]]["paper_id"] == pid
                    left, right = (e["to"], e["from"]) if e.get("reverse") else (e["from"], e["to"])
                    if kind != "discovery":
                        assert any(
                            other == right and pid in refs
                            for _, other, _, _, refs in graph.neighbors(left, {e["relation"]}, "out")
                        )
                    for proof in e["proofs"]:
                        assert proof["paper_id"] == pid
                        if proof["kind"] in ("semantic", "topic"):
                            text = chat.data.papers[pid][proof["field"]]
                            assert text[proof["start"] : proof["end"]] == proof["text"]
                            assert text[proof["match_start"] : proof["match_end"]] == proof["match"]
                        if proof["kind"] == "citation":
                            assert chat.data.citation_events[left, right]["citation_id"] == proof["record_id"]
                        if proof["kind"] == "affiliation":
                            assert left in chat.data.affiliations[pid, right]
                        if proof["kind"] == "byline":
                            assert (
                                chat.data.authorship_evidence[pid, left]["authorship_id"] == proof["record_id"]
                            )
                    edges += 1
        output.append(
            dict(
                question=q,
                type=kind,
                basis=r.get("basis") if graphs else "abstained",
                ids=sorted(papers),
                paths=len(graphs),
                witnesses=[
                    dict(
                        label=g.label,
                        steps=[
                            dict(
                                relation=e["relation"],
                                reverse=e.get("reverse", False),
                                source=e["source_ref"],
                                paper=e["paper_id"],
                                record=e["proofs"][0].get("record_id"),
                            )
                            for e in g.edges
                        ],
                    )
                    for g in graphs
                ],
                edges=edges,
            )
        )
    return dict(
        fixture=sha256(path),
        cases=output,
        totals=dict(
            questions=len(output),
            paths=sum(x["paths"] for x in output),
            edges=sum(x["edges"] for x in output),
            by_basis=Counter(r["basis"] for r in output),
        ),
    )


def sweep(chat):
    """Coverage check of the inventory, not an independent semantic evaluation."""
    gold = defaultdict(set)
    for row in chat.semantic_rows:
        target = row["spans"][1]
        if target["kind"] != "Task":
            continue
        label = normalise(canonical_name("Task", target["name"]))
        expected = gold[label]
        if chat.review_evidence[row["paper_id"]]["ai_status"] == "both_support":
            expected.add(row["paper_id"])
    templates = [
        "Với bài toán {}, các công trình này dùng phương pháp nào?",
        "Các tác giả dùng kỹ thuật gì cho bài toán {}?",
        "Nghiên cứu về {} nhắc đến phương pháp nào?",
    ]
    for k, ids in gold.items():
        for pattern in templates:
            answer = chat.answer(pattern.format(k))
            assert {s["paper_id"] for s in answer["sources"]} == ids and len(answer["walks"]) == len(ids), k
    return dict(
        labels=len(gold), queries=len(gold) * len(templates), supported=sum(bool(ids) for ids in gold.values())
    )


def perturb(chat):
    """Copy adjacency lists before editing. The caller's chat and all stored data are untouched."""
    base = chat.graph_tools.graph
    probe = copy(chat)
    tools = copy(chat.graph_tools)
    tools.chat = probe
    probe.graph_tools = tools
    graph = copy(base)
    graph.chat = probe
    tools.graph = graph
    checks = []
    for q in (
        "Khi cần nén mô hình, các tác giả chọn cách tiếp cận nào?",
        "Nhóm nghiên cứu về điền khuyết chuỗi thời gian đa biến thuộc trường nào?",
        "Ai là tác giả của bài trích dẫn nghiên cứu về phát hiện bot mạng xã hội?",
        "Bài về phát hiện bot mạng xã hội còn được gắn những chủ đề nào?",
        "Công trình nghiên cứu về Simplicial Anomaly Detection tham khảo những bài nào?",
    ):
        before = chat.answer(q)
        paths = before["walks"]
        for i, edge in enumerate(paths[0]["edges"]):
            graph.adjacency = base.adjacency.copy()
            a, b, rel = edge["left"], edge["right"], edge["relation"]
            for source, target in ((a, b), (b, a)):
                graph.adjacency[source] = [r for r in base.adjacency[source] if r[:2] != (rel, target)]
            after = probe.answer(q, slm=Offline())
            expected = [w for w in paths if edge not in w["edges"]]
            signature = lambda w: [(e["left"], e["right"], e["relation"], e["paper_id"]) for e in w["edges"]]
            assert [signature(w) for w in after["walks"]] == [signature(w) for w in expected], (q, i)
            assert after["status"] == ("answered" if expected else "insufficient_evidence")
            if not expected:
                assert not after["sources"]
            checks.append(dict(question=q, removed=rel, before=len(paths), after=len(expected)))
    # Keep both endpoint IDs but move their affiliation proof to a different paper.
    q = "Nhóm nghiên cứu về điền khuyết chuỗi thời gian đa biến thuộc trường nào?"
    before = chat.answer(q)
    e = before["walks"][0]["edges"][-1]
    graph.adjacency = base.adjacency.copy()
    for a, b in [(e["left"], e["right"]), (e["right"], e["left"])]:
        graph.adjacency[a] = [
            (r, v, d, w, ("paper:unrelated",) if v == b and r == "AFFILIATED_WITH" else refs)
            for r, v, d, w, refs in base.adjacency[a]
        ]
    after = probe.answer(q)
    assert len(after["walks"]) == len(before["walks"]) - 1 and all(e not in w["edges"] for w in after["walks"])
    checks.append(
        dict(question=q, removed="affiliation_witness", before=len(before["walks"]), after=len(after["walks"]))
    )
    # A real method from a different paper must not become the answer after a splice.
    q = "Khi cần nén mô hình, các tác giả chọn cách tiếp cận nào?"
    pid = chat.answer(q)["sources"][0]["paper_id"]
    mid = canonical_id(next(row["spans"][0] for row in chat.semantic_rows if row["paper_id"] != pid))
    graph.adjacency = base.adjacency.copy()
    graph.adjacency[pid] = [r for r in base.adjacency[pid] if r[0] != "MENTIONS_METHOD"] + [
        ("MENTIONS_METHOD", mid, True, 1, (pid,))
    ]
    graph.adjacency[mid] = [*base.adjacency[mid], ("MENTIONS_METHOD", pid, False, 1, (pid,))]
    assert probe.answer(q)["status"] == "insufficient_evidence"
    checks.append(dict(question=q, removed="replaced_method", before=1, after=0))
    assert chat.answer(q)["status"] == "answered"
    return checks


def main():
    if not __debug__:
        raise RuntimeError("Enable assertions")
    chat = FocusChat(dense_search=False)
    result = dict(
        focus=sha256(ROOT / "data/focus3155/manifest.json"),
        mode="offline",
        development=cases(chat, "vi_task_paths.json"),
        transfer=cases(chat, "vi_task_transfer.json"),
        variants=cases(chat, "vi_task_variants.json"),
        unseen=cases(chat, "vi_task_unseen.json"),
        perturbations=perturb(chat),
        sweep=sweep(chat),
    )
    write_json(ROOT / "evaluation/vi_task_results.json", result)
    print(
        result["development"]["totals"],
        result["transfer"]["totals"],
        result["variants"]["totals"],
        result["unseen"]["totals"],
        len(result["perturbations"]),
        result["sweep"],
    )


if __name__ == "__main__":
    main()
