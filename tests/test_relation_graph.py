import gzip
import json
import sys
from collections import Counter
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from eval_chatbot import Gold  # noqa: E402
from research_atlas.chat import FocusChat  # noqa: E402
from research_atlas.graph_tools import GraphTools, ToolError  # noqa: E402
from research_atlas.relation_graph import EXCLUDED, RELATIONS, kind_of  # noqa: E402


@pytest.fixture(scope="module")
def tools():
    return GraphTools(FocusChat(dense_search=False))


@pytest.fixture(scope="module")
def gold():
    return Gold()


def test_every_relation_in_the_data_is_either_used_or_explicitly_excluded(tools):
    raw = Counter()
    with gzip.open(ROOT / "data/social/edges.jsonl.gz", "rt", encoding="utf-8") as stream:
        for line in stream:
            raw[json.loads(line)["kind"]] += 1
    assert set(raw) <= set(RELATIONS) | set(EXCLUDED)            # nothing in the data is silently ignored
    assert not set(RELATIONS) & set(EXCLUDED)
    for name, count in raw.items():
        assert tools.graph.counts[name] == (count if name in RELATIONS else 0), name
    assert all(tools.graph.counts[name] > 0 for name in RELATIONS)
    assert "FORMER_SAME_ORG" in EXCLUDED and "FORMER_SAME_ORG" not in tools.graph.counts
    assert all(" " in reason for reason in EXCLUDED.values())    # every exclusion carries its reason


def test_kinds_come_from_ids():
    assert [kind_of(i) for i in ("author:legacy:x", "paper:arxiv:1", "org:ror:1", "semantic:Method:ab", "Deep Learning", "country:CN", "venue:KDD")] == \
        ["author", "paper", "org", "method", "topic", "country", "venue"]


def test_expand_follows_chosen_relations_and_keeps_their_type(tools, gold):
    tang = gold.name_id("Jiliang Tang")
    for relation in ("COAUTHOR_WITH", "AFFILIATED_WITH", "AUTHORED"):
        found = tools.expand(tang, [relation])
        assert found.total and {e["relation"] for e in found.edges} == {relation}, relation
        assert all(RELATIONS[relation][0] in (e["from"]["kind"], e["to"]["kind"]) for e in found.edges)
    mixed = tools.expand(tang, ["COAUTHOR_WITH", "AFFILIATED_WITH"])
    assert mixed.kind == "mixed" and {r["kind"] for r in mixed.items} == {"author", "org"}
    assert tools.expand(tang).total > tools.expand(tang, ["COAUTHOR_WITH"]).total        # no filter = every relation
    with pytest.raises(ToolError):
        tools.expand(tang, ["LIKES"])


def test_organisation_relations_are_reachable(tools, gold):
    tsinghua = next(o for o, n in gold.orgs.items() if n == "Tsinghua University")
    partners = tools.expand(tsinghua, ["COLLABORATES_WITH"])
    assert partners.total >= 10 and all(r["kind"] == "org" for r in partners.items)
    parents = tools.expand(next(o for o in gold.orgs if tools.expand(o, ["PART_OF"], "out").total), ["PART_OF"], "out")
    assert parents.total >= 1


def test_connect_returns_routes_of_different_kinds_over_the_kept_relations(tools, gold):
    jian, wang = gold.name_id("Jian-Yun Nie"), gold.name_id("Chenyang Wang")
    routes = tools.connect(jian, wang, k=4)
    assert routes.total >= 2 and "KHÔNG" not in routes.note
    kinds = {e["relation"] for e in routes.edges}
    assert "COAUTHOR_WITH" in kinds and kinds <= set(RELATIONS)
    for edge in routes.edges:                                   # every step is an edge that exists in the data
        a, b = edge["from"]["id"], edge["to"]["id"]
        assert any(r == edge["relation"] and o == b for r, o, *_ in tools.graph.neighbors(a, {edge["relation"]}))


def test_excluded_relations_cannot_be_asked_for(tools, gold):
    tang, wang = gold.name_id("Jiliang Tang"), gold.name_id("Suhang Wang")
    for name in EXCLUDED:
        with pytest.raises(ToolError):
            tools.expand(tang, [name])
        with pytest.raises(ToolError):
            tools.shared([tang, wang], name)


def test_colleagues_are_answered_from_affiliation_edges_without_a_colleague_relation(tools, gold):
    assert "COLLEAGUE_OF" in EXCLUDED and "COLLEAGUE_OF" not in tools.graph.counts
    tang, faloutsos = gold.name_id("Jiliang Tang"), gold.name_id("Christos Faloutsos")
    common = tools.shared([tang, faloutsos], "AFFILIATED_WITH")
    assert [i["label"] for i in common.items] == ["Amazon (United States)"]
    assert {e["from"]["id"] for e in common.edges} == {tang, faloutsos}      # one real edge from EACH author to the organisation
    years = {a: {gold.papers[p]["year"] for p in gold.author_org_papers[a][common.items[0]["id"]]} for a in (tang, faloutsos)}
    assert all(str(y) in common.note for ys in years.values() for y in ys)  # the years each author was seen there are reported


def test_country_and_venue_are_nodes_with_their_own_relations(tools, gold):
    tsinghua = next(o for o, n in gold.orgs.items() if n == "Tsinghua University")
    home = tools.expand(tsinghua, ["BASED_IN"])
    assert [i["label"] for i in home.items] == ["CN"] and home.items[0]["kind"] == "country"
    cn_orgs = tools.expand("country:CN", ["BASED_IN"], "in")
    assert cn_orgs.total == sum(1 for c in gold.org_country.values() if c == "CN") and tsinghua in cn_orgs.all_ids()
    kdd = tools.expand("venue:KDD", ["PUBLISHED_IN"], "in")
    assert kdd.total == sum(1 for p in gold.papers.values() if p.get("venue") == "KDD")
    by_country = tools.rank(tools.papers(topic="Recommender Systems"), "country", top=2)
    assert by_country.items[0]["label"] == "CN" and by_country.items[0]["count"] > by_country.items[1]["count"]


def test_shared_works_for_any_relation_and_for_organisations(tools, gold):
    tang, wang = gold.name_id("Jiliang Tang"), gold.name_id("Suhang Wang")
    for via in ("COAUTHOR_WITH", "AFFILIATED_WITH", "TOPIC"):
        found = tools.shared([tang, wang], via)
        assert found.total >= 1, via
        for item in found.items[:3]:
            assert {e["from"]["id"] for e in found.edges if item["id"] in (e["to"]["id"], e["from"]["id"])} >= {tang, wang} or via == "TOPIC"
    tsinghua, hkust = (next(o for o, n in gold.orgs.items() if n == name) for name in ("Tsinghua University", "Hong Kong University of Science and Technology"))
    common = tools.shared([tsinghua, hkust], "COLLABORATES_WITH")
    assert common.kind == "org" and common.total >= 1
    with pytest.raises(ToolError):
        tools.shared([tang, tsinghua], "COAUTHOR_WITH")          # mixed kinds are refused


def test_routes_never_pass_through_a_venue_or_country_hub_unless_asked(tools, gold):
    from research_atlas.relation_graph import HUB_RELATIONS
    for a, b in (("Philip S. Yu", "Hui Xiong"), ("Jiliang Tang", "Christos Faloutsos"), ("Zhenyu Lei", "Ying-Chih Chen")):
        found = tools.connect(gold.name_id(a), gold.name_id(b), k=6)
        assert not {e["relation"] for e in found.edges} & HUB_RELATIONS, (a, b)
    asked = tools.connect(gold.name_id("Philip S. Yu"), gold.name_id("Hui Xiong"), relations=["AUTHORED", "PUBLISHED_IN"], max_hops=4)
    assert asked.total >= 1 and "PUBLISHED_IN" in {e["relation"] for e in asked.edges}
