"""Check first-turn routes against independent counts from the released bylines."""

from collections import Counter
from pathlib import Path
from unittest.mock import patch
import sys, socket, copy
import pytest
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from research_atlas.chat import FocusChat
from research_atlas.common import read_jsonl, sha256
from research_atlas.verification import authors, documents, verified, manifest, VIEW
from research_atlas.evidence_graph import evidence_graphs, overview_graph


@pytest.fixture(scope="module")
def chat():
    return FocusChat(dense_search=False)


class NoModel:
    def complete_json(self, *args, **kwargs):
        raise AssertionError("Direct answers must not call a model")


@pytest.mark.parametrize(
    "query,oid,n",
    [
        ("ổng Filip s yu có bao nhiêu bài", "0000-0002-3491-5968", 38),
        ("Tác giả Phillip Yu công bố mấy bài báo?", "0000-0002-3491-5968", 38),
        ("Trong kho có bao nhiêu bài của Filipp S Yu", "0000-0002-3491-5968", 38),
        ("Ji-Rong Wen đã công bố những bài báo nào?", "0000-0002-9777-9676", 11),
        ("ji rong wen co bao nhieu bai", "0000-0002-9777-9676", 11),
        ("Jirong Wen có mấy bài?", "0000-0002-9777-9676", 11),
        ("ORCID 0000-0002-9777-9676 có bao nhiêu bài?", "0000-0002-9777-9676", 11),
        ("A5025631695 công bố mấy bài?", "0000-0002-9777-9676", 11),
    ],
)
def test_first_turn_author(chat, query, oid, n):
    r = chat.answer(query, slm=NoModel())
    expected = {
        pid
        for (pid, _), e in chat.data.authorship_evidence.items()
        if authors()["byline"][e["authorship_id"]]["orcid"] == oid
    }
    assert len(expected) == n and set(r["paper_sets"][0]["paper_ids"]) == expected
    assert not r["choices"] and f"{n} bài" in r["answer"]
    if "bài báo nào" in query:
        assert {s["paper_id"] for s in r["sources"]} == expected
    if r["intent"] == "author":
        graph = overview_graph(r, chat.data)
        for edge in graph.edges:
            proof = edge["proofs"][0]
            assert authors()["byline"][proof["record_id"]]["orcid"] == oid


def test_collision_and_filters(chat):
    assert chat.answer("Wei Wang có bao nhiêu bài?")["status"] == "clarify"
    assert chat.answer("Tác giả Filip x yu có bao nhiêu bài")["status"] != "answered"
    assert not chat.answer("Giải thích Filip s yu").get("fuzzy_author")
    r = chat.answer("Ji Rong Wen đã công bố những bài nào năm 2024?")
    assert len(r["sources"]) == 2 and all(s["year"] == 2024 for s in r["sources"])
    assert (
        "10 bài"
        in chat.answer("Số bài của Ji-Rong Wen", selection={"authors": ["author:legacy:7cbab86bd73bb509"]})[
            "answer"
        ]
    )


def test_distinct_nodes_and_years(chat):
    rows = read_jsonl(VIEW / "authorships.jsonl")
    papers = read_jsonl(VIEW / "papers.jsonl")
    for year in (None, 2023):
        ids = {p["paperId"] for p in papers if year is None or p["year"] == year}
        data = [r for r in rows if r["paper_id"] in ids]
        q = "Tổng cộng có bao nhiêu tác giả và cơ quan" + (f" năm {year}" if year else "") + "?"
        r = chat.answer(q, slm=NoModel())
        assert list(r["metrics"].values()) == [
            len({x["author_id"] for x in data}),
            len({o for x in data for o in x["organization_ids"]}),
        ]
    for venue in ("", "KDD", "IEEE BigData"):
        r = chat.answer(f"{venue} năm nào công bố nhiều bài báo nhất?", slm=NoModel())
        years = Counter(p["year"] for p in papers if not venue or p["venue"] == venue)
        assert len(r["paper_sets"][0]["paper_ids"]) == max(years.values())
        assert all(years[s["year"]] == max(years.values()) for s in r["sources"])


def test_global_topics(chat):
    r = chat.answer("Năm 2023, kho bài báo tập trung vào những chủ đề nào?", slm=NoModel())
    assert [(x["label"], x["n_papers"]) for x in r["rows"]] == [
        ("Deep Learning", 79),
        ("Representation Learning", 52),
        ("Recommender Systems", 48),
    ]
    for group in r["paper_sets"]:
        assert set(group["paper_ids"]) == {
            p
            for p, d in chat.data.papers.items()
            if d["year"] == 2023 and group["label"] in chat.data.paper_topics[p]
        }
    assert len(overview_graph(r, chat.data).edges) == 3
    assert chat.answer("Kho bài báo tập trung vào những chủ đề nào?")["intent"] == "topic_ranking"
    assert (
        chat.answer("Năm 2099 kho bài báo tập trung vào những chủ đề nào?")["status"] == "insufficient_evidence"
    )


@pytest.mark.parametrize(
    "q,n",
    [
        ("Với bài toán sequential decision making, các bài báo áp dụng kỹ thuật gì?", 7),
        ("Ra quyết định tuần tự dùng phương pháp nào năm 2024?", 4),
        ("Các phương pháp nào cho sequential decision-making?", 7),
        ("Với bài toán anomaly detection, các bài báo áp dụng kỹ thuật gì?", 5),
        ("Với bài toán node classification, các bài báo áp dụng kỹ thuật gì?", 3),
    ],
)
def test_method_paths(chat, q, n):
    r = chat.answer(q, slm=NoModel())
    graphs = evidence_graphs(r, chat.data)
    assert len(graphs) == len(r["sources"]) == n
    for g, source in zip(graphs, r["sources"], strict=True):
        assert [e["step"] for e in g.edges] == [1, 2]
        assert g.edges[0]["to"] == g.edges[1]["from"]
        for edge in g.edges:
            proof = edge["proofs"][0]
            pid = proof["paper_id"]
            assert source["url"] and edge["paper_id"] == source["paper_id"] == pid
            assert edge["source_ref"] == source["source_ref"]
            raw = chat.data.papers[pid][proof["field"]]
            assert raw[proof["match_start"] : proof["match_end"]] == proof["match"]
            assert raw[proof["start"] : proof["end"]] == proof["text"]
    if n == 7:
        assert r["mention_count"] == 8 and "paper:arxiv:2012.00073" not in {s["paper_id"] for s in r["sources"]}
        forged = copy.deepcopy(r)
        forged["task_paths"][0]["task"]["start"] += 1
        with pytest.raises(ValueError):
            evidence_graphs(forged, chat.data)


def test_verification_files():
    for name, digest in manifest()["files"].items():
        assert sha256(ROOT / name) == digest
    assert len(documents()) == 596 and set(documents()).isdisjoint(
        verified("data/verification/fulltext.json")["historical_only"]
    )
    records = verified("data/verification/history.json")
    assert (
        len(records) == 700
        and Counter(x["check"] for x in records.values()) == verified("reports/history_audit.json")["counts"]
    )
    assert sum(r.get("previously_missing", False) for r in records.values()) == 56
    assert all(
        r.get("events") for r in records.values() if r.get("previously_missing") and r["check"] == "reproduced"
    )
    assert len(authors()["byline"]) == 16988


def test_app_no_network(tmp_path, monkeypatch):
    monkeypatch.setenv("RA_OFFLINE", "1")
    monkeypatch.setenv("RA_CHAT_SESSIONS", str(tmp_path / "check.json"))
    with patch.object(socket.socket, "connect", side_effect=AssertionError("network")) as connect:
        app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=65).run()
        app.radio(key="v2_page").set_value("Hỏi đáp GraphRAG").run()
        for q, expected in [
            ("ổng Filip s yu có bao nhiêu bài", "Philip S. Yu có 38 bài"),
            ("Ji-Rong Wen đã công bố những bài báo nào?", "Ji-Rong Wen có 11 bài"),
            ("Năm 2023, kho bài báo tập trung vào những chủ đề nào?", "Deep Learning — 79 bài"),
            ("Có bao nhiêu cơ quan?", "1.665 cơ quan"),
            ("Năm nào nhiều bài nhất?", "521 bài"),
            ("Với bài toán sequential decision making, các bài báo áp dụng kỹ thuật gì?", "E2 · RELIEF"),
        ]:
            app.chat_input(key="v2_question").set_value(q).run()
            assert not app.exception and any(expected in element.value for element in app.html)
        connect.assert_not_called()
