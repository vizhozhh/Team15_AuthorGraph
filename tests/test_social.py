import json
from pathlib import Path
import sys
from types import SimpleNamespace

from streamlit.testing.v1 import AppTest
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from research_atlas.aliases import canonical_name, identity_report
from research_atlas.common import sha256
from research_atlas.insights import trend_significance, TopicTrend
from research_atlas.social import artifacts, citation_pairs, projections, TYPES, OUT, VIEW


def test_typed_aliases_and_identity_safety():
    assert {canonical_name("Method", n) for n in ["gnn", "GNNs", "graph neural network"]} == {
        "Graph Neural Networks"
    }
    assert canonical_name("Task", "QA") == "Question Answering"
    assert canonical_name("Dataset", "QA") == "QA"
    people = [dict(id=x, name="A", orcids=["a"]) for x in "xy"]
    assert identity_report(people)[0]["author_ids"] == ["x", "y"]


def test_co_citation_requires_two_distinct_targets_and_two_citers():
    teams = {"s": {"S"}, "t": {"T"}, "u": {"A", "B"}, "v": {"B"}}

    def events(pairs):
        return [dict(citing_paper=a, cited_paper=b, citation_id=a + b, target_resolved=True) for a, b in pairs]

    assert not list(citation_pairs(events(["su", "tu", "tv"]), teams))
    assert list(citation_pairs(events(["su", "tu", "tv", "sv"]), teams))[0][:3] == ("CO_CITED", "A", "B")
    with pytest.raises(ValueError):
        list(citation_pairs(events(["sy"]), teams))


def test_observation_years_and_disjoint_affiliations():
    def row(pid, person, pos, org):
        return dict(
            paper_id=pid,
            author_id=person,
            position=pos,
            organization_ids=[org],
            top_organization_ids=[org],
            countries=["US"],
        )

    obs = [row("p", "B", 0, "x"), row("p", "A", 1, "y"), row("q", "C", 0, "x"), row("r", "D", 0, "x")]
    result = {r[:3] for r in projections({"p": 2023, "q": 2023, "r": 2024}, obs, [], {"parents": {}})}
    assert ("FIRST_WITH_LAST", "B", "A") in result and ("COLLABORATES_WITH", "x", "y") in result
    assert ("COLLEAGUE_OF", "B", "C") in result and ("FORMER_SAME_ORG", "B", "D") in result
    assert not {"FREQUENT_COAUTHOR", "INTERNATIONAL_COAUTHOR"} & {r[0] for r in result}


def test_fisher_adjusts_for_absent_topics():
    view = SimpleNamespace(
        baseline_papers=set(range(6)), recent_papers=set(range(6, 12)), trends=[TopicTrend("X", 0, 6, 0, 1)]
    )
    p, q = trend_significance(view)["X"]
    assert p == pytest.approx(2 / 924)
    assert q == pytest.approx(21 * p)


def test_published_projection_and_index():
    info, extra = artifacts()
    assert set(info["edge_counts"]) == TYPES and len(extra) == 54
    assert info["total"] == 421966
    data = json.loads((OUT / "topic_map.json").read_text())
    index = json.loads((OUT / "html_index.json").read_text())
    assert data["focus_sha256"] == index["focus_sha256"] == sha256(VIEW / "manifest.json")
    assert len(data["topics"]) == 21
    for name, t in data["topics"].items():
        assert {a["name"] for a in t["neighbors"]} == data["topics"].keys() - {name}
    pilot = json.loads((ROOT / "data/reviewed/html_pilot.json").read_text())
    assert {r["paper_id"] for r in pilot["entries"]} <= {r["paper_id"] for r in index["entries"]}
    assert index["papers"] == 189 and index["keywords"] == 655


def test_topic_jump_and_paper_drilldown():
    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=45).run()
    assert not at.exception
    button = next(b for b in at.button if b.key and b.key.startswith("near_") and not b.disabled)
    target = button.label
    button.click().run()
    assert not at.exception and at.selectbox(key="v2_trend_topic").value == target
    at.radio(key="v2_page").set_value("Mạng xã hội").run()
    pair = at.selectbox(key="ra_org_pair")
    pair.select(pair.options[1]).run()
    assert not at.exception and len(at.dataframe[-1].value) == 11


def test_organization_aliases_and_semantic_search():
    from research_atlas.chat import FocusChat

    chat = FocusChat(dense_search=False)

    def count(org):
        return chat.answer(f"{org} có bao nhiêu bài báo?")

    results = [
        count(name) for name in ("MIT", "Viện Công nghệ Massachusetts", "Massachusetts Institute of Technology")
    ]
    assert all(r["intent"] == "organization" and "36 bài" in r["answer"] for r in results)
    assert results[0]["sources"] == results[1]["sources"] == results[2]["sources"]
    assert "138 bài" in count("Đại học Thanh Hoa")["answer"]
    assert not chat.organizations.matches("mit", original="mít")
    assert (
        chat.answer("GNN dùng cho bài toán gì?")["candidate_count"]
        == chat.answer("Graph Neural Networks dùng cho bài toán gì?")["candidate_count"]
        == 5
    )


def test_organization_weight_is_distinct_papers():
    team = [
        dict(
            paper_id="p",
            author_id=str(i),
            position=i,
            organization_ids=[org],
            top_organization_ids=[org],
            countries=[],
        )
        for i, org in enumerate("xxyy")
    ]
    edges = list(projections({"p": 2024}, team, [], {"parents": {}}))
    (props,) = [p for kind, _, _, p in edges if kind == "COLLABORATES_WITH"]
    assert props == dict(weight=1, author_events=4, paper_ids=["p"])
