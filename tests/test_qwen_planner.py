"""Real responses can be replayed on a clean installation with no model server."""

from copy import copy
import json
from pathlib import Path
import socket
import sys
from unittest.mock import patch

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]
from audit_qwen_plans import score, Recorder
from research_atlas.chat import FocusChat
from research_atlas.evidence_graph import evidence_graphs
from research_atlas.slm import SLMError
from research_atlas import planner

ROWS = json.loads((ROOT / "evaluation/vi_planner.json").read_text()) + json.loads(
    (ROOT / "evaluation/vi_planner_extra.json").read_text()
)


class Stub:
    model = "qwen3.5:4b"

    def __init__(self, reply=None):
        self.reply = reply
        self.calls = 0

    def complete_json(self, system, payload, **kwargs):
        self.calls += 1
        assert "X" in payload["câu hỏi"] and "paper:" not in str(payload)
        assert kwargs["schema"]["additionalProperties"] is False
        if self.reply is None:
            raise SLMError("offline")
        return self.reply, {"model": self.model}


@pytest.fixture(scope="module")
def chat():
    return FocusChat(dense_search=False)


def test_replay_frozen_outputs(chat):
    report = json.loads((ROOT / "evaluation/vi_planner_results.json").read_text())
    assert len(ROWS) == len(report["results"])
    with patch.object(socket.socket, "connect", side_effect=AssertionError("unexpected connection")):
        for row, ref in zip(ROWS, report["results"], strict=True):
            assert row[1] == ref["question"]
            model = Recorder(Stub(), ref["calls"])
            r = chat.answer(row[1], slm=model)
            verdict = score(chat, row, r)
            assert verdict["ok"] and verdict["mode"] == ref["qwen"]["mode"], row
            assert verdict["paths"] == ref["qwen"]["paths"]
            assert verdict["hops"] == ref["qwen"]["hops"]
            assert len(model.calls) == len(ref["calls"])


def test_drop_model_no_second_call(chat):
    with patch.object(socket.socket, "connect", side_effect=AssertionError("network")):
        for index in (0, 6, 8, 13, 15, 18):
            client = Stub()
            row = ROWS[index]
            r = chat.answer(row[1], slm=client)
            assert r["mode"] == "planner_fallback" and client.calls == 1
            assert score(chat, row, r)["ok"], row
            assert score(chat, row, chat.answer(row[1]))["ok"]


def test_filter_attached_to_linked_work(chat):
    row = ROWS[8]
    model = Stub({"dich": "tác giả", "qua": "bài dẫn X", "loc": "liên quan"})
    r = chat.answer(row[1], slm=model)
    assert r["mode"] == "qwen_plan" and r["plan"]["steps"] == ["papers", "cited_by", "authors"]
    assert {s["year"] for s in r["sources"]} == {2019, 2022}
    assert all(g.edges[-1]["paper_id"].endswith("2211.15421") for g in evidence_graphs(r, chat.data))


@pytest.mark.parametrize(
    "invalid",
    [
        {"dich": "tác giả", "qua": "nguồn"},
        {"dich": "cơ quan", "qua": "bài dẫn X", "cypher": "RETURN 1"},
        {"dich": ["cơ quan"], "qua": "bài dẫn X"},
        {"dich": "cơ quan", "qua": "nguồn"},
        {"dich": "cơ quan", "qua": "bài dẫn X", "paper": "made_up"},
    ],
)
def test_reject_bad_plan(chat, invalid):
    row = ROWS[6]
    model = Stub(invalid)
    r = chat.answer(row[1], slm=model)
    assert r["mode"] == "planner_corrected" and model.calls == 1
    assert r["plan"]["choice"] == {"dich": "cơ quan", "qua": "bài dẫn X"}
    assert score(chat, row, r)["ok"]
    assert "made_up" not in str(r)


def test_four_step_edge_ablation(chat):
    q = ROWS[15][1]
    model = Stub({"dich": "cơ quan", "qua": "nguồn"})
    before = chat.answer(q, slm=model)
    path = before["walks"][0]["edges"]
    assert len(path) == 4
    for edge in path:
        probe = copy(chat)
        tools = copy(chat.graph_tools)
        graph = copy(tools.graph)
        probe.graph_tools = tools
        tools.chat = graph.chat = probe
        tools.graph = graph
        graph.adjacency = graph.adjacency.copy()
        u, v = edge["left"], edge["right"]
        for left, right in [(u, v), (v, u)]:
            graph.adjacency[left] = [x for x in graph.adjacency[left] if x[:2] != (edge["relation"], right)]
        after = probe.answer(q, slm=model)
        # Removing a cited article renumbers local S references.
        assert [w["edges"] for w in after["walks"]] == [
            w["edges"] for w in before["walks"] if edge not in w["edges"]
        ]
        assert len(evidence_graphs(after, probe.data)) == len(after["walks"])
        if not after["walks"]:
            assert not after["sources"] and after["status"] == "insufficient_evidence"


def test_guard_unrepresented_constraint(chat):
    fake = Stub({"dich": "phương pháp", "qua": "trực tiếp"})
    r = chat.answer("Bài toán phát hiện bất thường trên sao Hỏa dùng phương pháp nào?", slm=fake)
    assert r["status"] == "insufficient_evidence" and not r["sources"] and not fake.calls
    assert planner.link(chat, "So sánh GraphPRM và QSketch qua bài báo nào?") is None
