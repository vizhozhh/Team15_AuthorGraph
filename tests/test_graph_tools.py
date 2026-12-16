import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from eval_chatbot import Gold  # noqa: E402  (answers are re-derived from the raw jsonl/csv files)
from research_atlas.chat import FocusChat  # noqa: E402
from research_atlas.graph_tools import GraphTools, ToolError  # noqa: E402

GNN, ANOMALY, RECSYS = "Graph Neural Networks", "Anomaly Detection", "Recommender Systems"


@pytest.fixture(scope="module")
def gold():
    return Gold()


@pytest.fixture(scope="module")
def tools():
    return GraphTools(FocusChat(dense_search=False))


def test_papers_filters_match_raw_data(tools, gold):
    assert tools.papers(topic=GNN).total == len(gold.topic_papers[GNN])
    yu = gold.name_id("Philip S. Yu")
    both = tools.papers(author=yu, topic=GNN)
    assert set(both.ids()) == gold.by_author[yu] & gold.topic_papers[GNN]
    kdd = tools.papers(venue="KDD", year_from=2024, year_to=2024)
    assert kdd.total == gold.venue_year_counts("KDD")[2024]


def test_neighbors_follow_each_relation_in_both_directions(tools, gold):
    yu = gold.name_id("Philip S. Yu")
    orgs = tools.neighbors("author", yu, "AFFILIATED_WITH")
    best_raw = max(gold.author_org_papers[yu], key=lambda o: (len(gold.author_org_papers[yu][o]), gold.orgs[o]))
    assert orgs.items[0]["label"] == gold.orgs[best_raw] and orgs.items[0]["count"] == len(gold.author_org_papers[yu][best_raw])
    weizhi = gold.name_id("Weizhi Ma")
    assert tools.neighbors("author", weizhi, "COAUTHOR_WITH").total == len(gold.graph[weizhi])
    pid = next(iter(gold.by_author[weizhi]))
    authors = tools.neighbors("paper", pid, "AUTHORED", "in")
    assert weizhi in authors.ids() and set(authors.ids()) <= gold.byline[pid]
    topics = tools.neighbors("paper", pid, "HAS_TOPIC")
    assert set(topics.ids()) == gold.topics_of[pid]
    cited = next(c for c, _ in ((c, 1) for c in gold.cited))
    citers = tools.neighbors("paper", cited, "CITES", "in")
    assert set(citers.ids()) == {c for c, d in gold.cites if d == cited}


def test_every_edge_names_the_paper_that_proves_it(tools, gold):
    obs = tools.neighbors("author", gold.name_id("Philip S. Yu"), "AFFILIATED_WITH")
    assert obs.edges and all(e["paper_id"] in gold.papers and e["relation"] == "AFFILIATED_WITH" for e in obs.edges)
    for e in obs.edges[:30]:
        assert e["from"]["id"] in gold.byline[e["paper_id"]] and e["to"]["id"] in gold.paper_org[e["paper_id"]]


def test_set_operations_answer_compound_questions(tools, gold):
    tang, wang = gold.name_id("Jiliang Tang"), gold.name_id("Suhang Wang")
    both = tools.set_op("intersect", tools.neighbors("author", tang, "COAUTHOR_WITH"),
                        tools.neighbors("author", wang, "COAUTHOR_WITH"))
    assert sorted(i["label"] for i in both.items) == gold.common_coauthors(tang, wang)
    yu = gold.name_id("Philip S. Yu")
    on_topic = tools.set_op("intersect", tools.neighbors("author", yu, "COAUTHOR_WITH"),
                            tools.neighbors("paper", tools.papers(topic=GNN).ids(), "AUTHORED", "in"))
    assert on_topic.items[0]["label"] == "Suhang Wang" or on_topic.items[0]["label"] in {n for n, _ in gold.coauthors_on_topic(yu, GNN)}
    assert {i["label"] for i in on_topic.items} == {n for n, _ in gold.coauthors_on_topic(yu, GNN)}
    with pytest.raises(ToolError):
        tools.set_op("intersect", tools.papers(topic=GNN), on_topic)


def test_rank_groups_a_paper_set(tools, gold):
    papers = tools.papers(topic=RECSYS)
    china = tools.rank(papers, "org", top=3, country="CN")
    assert china.items[0]["label"] == gold.org_ranking("CN", RECSYS)[0][0]
    assert china.items[0]["count"] == gold.org_ranking("CN", RECSYS)[0][1]
    authors = tools.rank(papers, "author", top=3)
    assert [(i["label"], i["count"]) for i in authors.items] == [(n, c) for n, c in
                                                               [(gold.authors[a], c) for a, c in gold.author_rank_in_topic(RECSYS)[:3]]]
    years = tools.rank(tools.papers(venue="KDD"), "year", top=1)
    raw = gold.venue_year_counts("KDD")
    assert years.items[0]["id"] == max(raw, key=lambda y: (raw[y], -y)) and years.items[0]["count"] == max(raw.values())
    shown_only_five = tools.papers(topic=RECSYS, top=5)
    assert len(shown_only_five.items) == 5 and shown_only_five.total == len(gold.topic_papers[RECSYS])
    # what the model sees is truncated, what operations work on is not
    assert [(i["label"], i["count"]) for i in tools.rank(shown_only_five, "author", top=3).items] == \
        [(i["label"], i["count"]) for i in authors.items]


def test_count_path_and_community(tools, gold):
    assert tools.count(tools.papers(topic=ANOMALY)).value == len(gold.topic_papers[ANOMALY])
    a, b = gold.pairs_at_distance(2, 1, seed=7)[0]
    found = tools.path(a, b)
    assert found.value["hops"] == 2 and all(gold.graph.has_edge(x["from"]["id"], x["to"]["id"])
                                            for x in found.edges if x["relation"] == "COAUTHOR_WITH")
    members = tools.community(gold.name_id("Jiliang Tang"))
    assert members.total >= 3 and members.value["size"] == members.total and members.value["top_topics"]


def test_trend_and_network_metrics_use_the_data(tools, gold):
    rows = tools.trend(topic=GNN, venue="KDD").value
    year = rows[-1]["year"]
    kdd_year = {p for p, r in gold.papers.items() if r.get("venue") == "KDD" and r["year"] == year}
    assert rows[-1]["total"] == len(kdd_year) and rows[-1]["papers"] == len(kdd_year & gold.topic_papers[GNN])
    rising = tools.trend(venue="KDD").value
    assert rising and rising[0]["delta_pp"] >= rising[-1]["delta_pp"]
    assert tools.network_metric("small_world").value["sigma"] > 1


def test_search_text_reports_when_the_vector_half_is_unavailable(tools):
    found = tools.search_text("graph neural networks anomaly detection", k=5)
    assert found.total == 5 and "vector store không dùng được" in found.note


def test_malformed_calls_raise_tool_errors_not_crashes(tools, gold):
    yu = gold.name_id("Philip S. Yu")
    for call in (lambda: tools.neighbors("author", yu, "LIKES"),
                 lambda: tools.neighbors("paper", yu, "AUTHORED"),
                 lambda: tools.neighbors("author", "author:does-not-exist", "COAUTHOR_WITH"),
                 lambda: tools.papers(topic="Not A Topic"),
                 lambda: tools.network_metric("magic")):
        with pytest.raises(ToolError):
            call()


def test_brief_is_compact_and_keeps_the_exact_total(tools):
    brief = tools.papers(topic=GNN).brief()
    assert "papers → " in brief and "nữa" in brief and len(brief) < 700


def test_shared_finds_what_authors_have_in_common_with_an_edge_from_each(tools, gold):
    tang, faloutsos, wang = (gold.name_id(n) for n in ("Jiliang Tang", "Christos Faloutsos", "Suhang Wang"))
    orgs = tools.shared([tang, faloutsos], "org")
    raw = set(gold.author_org_papers[tang]) & set(gold.author_org_papers[faloutsos])
    assert {i["id"] for i in orgs.items} == raw and orgs.total == len(raw) >= 1
    for item in orgs.items:                                              # one real edge from EACH author to the shared org
        assert {e["from"]["id"] for e in orgs.edges if e["to"]["id"] == item["id"]} == {tang, faloutsos}
        assert all(e["paper_id"] in gold.by_author[e["from"]["id"]] and item["id"] in gold.paper_org[e["paper_id"]] for e in orgs.edges)
    assert sorted(i["label"] for i in tools.shared([tang, wang], "coauthor").items if i["label"] != "Xianfeng Tang") == \
        [n for n in gold.common_coauthors(tang, wang) if n != "Xianfeng Tang"]
    topics = tools.shared([tang, faloutsos], "topic")
    assert {i["label"] for i in topics.items} == ({t for p in gold.by_author[tang] for t in gold.topics_of[p]}
                                                   & {t for p in gold.by_author[faloutsos] for t in gold.topics_of[p]})
    with pytest.raises(ToolError):
        tools.shared([tang], "org")


def test_shared_says_plainly_when_nothing_is_shared(tools, gold):
    yu, xiong = gold.name_id("Philip S. Yu"), gold.name_id("Hui Xiong")
    none = tools.shared([yu, xiong], "org")
    assert none.total == 0 and "KHÔNG CÓ" in none.brief() and "KHÔNG có" in none.note
