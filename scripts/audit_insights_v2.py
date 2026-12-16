"""Check Research Atlas counters and UI against the locked publication export."""
from collections import Counter, defaultdict
import csv
import json
import os
import tempfile
from math import isclose
from pathlib import Path
import sys

import networkx as nx
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src")]

from research_atlas.chat import FocusChat, discovery_terms, evidence_link
from research_atlas.community_map import representative_map, scoped_collaboration
from research_atlas.corpus import VIEW
from research_atlas.evidence_graph import collaboration_profile_graph
from research_atlas.insights import PERIOD_ENDS, VENUES, build_view, collaboration_groups
from research_atlas.search_data import FocusCorpus
from research_atlas.trends_ui import filter_movers, ranking_frame, topic_series
from research_atlas.common import read_jsonl, sha256, write_json
from research_atlas.common import normalise


def audit_community_map(corpus, group, support, papers, limit):
    projected = scoped_collaboration(corpus, group, papers)
    expected = {pair: ids & papers for pair, ids in support.items() if ids & papers}
    assert {tuple(sorted((a, b))): data["papers"] for a, b, data in projected.edges(data=True)} == expected
    assert all(projected.edges[pair]["weight"] == len(ids) for pair, ids in expected.items())
    diagram = representative_map(projected, limit)
    assert diagram.cores == nx.core_number(nx.Graph(expected.keys()))
    assert len(diagram.authors) <= limit and len(diagram.edges) <= min(2 * len(diagram.authors), 70)
    assert set(diagram.edges) <= expected.keys()
    assert set(diagram.authors) == {author for pair in diagram.edges for author in pair}
    assert any(diagram.cores[author] == diagram.max_core for author in diagram.authors)


def audit_data(corpus):
    publications = {paper["paperId"]: paper for paper in read_jsonl(VIEW / "papers.jsonl")}
    topic_ledger = {(row["paper_id"], row["name"]): row for row in read_jsonl(VIEW / "paper_topics.jsonl")}
    byline = defaultdict(dict)
    for row in read_jsonl(VIEW / "authorships.jsonl"):
        byline[row["paper_id"]].setdefault(row["author_id"], set()).update(row["organization_ids"])
    paper_edges = defaultdict(set)
    with (VIEW / "coauthor.csv").open(encoding="utf-8-sig") as stream:
        for row in csv.DictReader(stream):
            pair = tuple(sorted((row["source"], row["target"])))
            for paper_id in json.loads(row["paper_ids"]):
                assert set(pair) <= byline[paper_id].keys()
                paper_edges[paper_id].add(pair)

    checks = Counter()
    results = []
    for venue in VENUES:
        for end_year in PERIOD_ENDS:
            view = build_view(corpus, venue, end_year)
            earlier, later = set(), set()
            for paper_id, paper in publications.items():
                if paper["venue"] != venue or paper["doi_conflict"]:
                    continue
                year = paper["publication_year"]
                if year in (end_year - 3, end_year - 2):
                    earlier.add(paper_id)
                if year in (end_year - 1, end_year):
                    later.add(paper_id)
            assert earlier == view.baseline_papers and later == view.recent_papers
            assert all(evidence_link(publications[paper_id]) for paper_id in earlier | later)
            checks["venue_period_cohorts"] += 1
            yearly = {year: {pid for pid, paper in publications.items() if paper["venue"] == venue
                             and paper["publication_year"] == year and not paper["doi_conflict"]}
                      for year in range(2020, 2026)}
            assert yearly == view.papers_by_year

            expected_topics = defaultdict(set)
            for (paper_id, topic), row in topic_ledger.items():
                if paper_id in earlier | later:
                    expected_topics[topic].add(paper_id)
                    text = publications[paper_id][row["field"]]
                    assert text[row["start"]:row["end"]] == row["quote"]
                    checks["topic_quotes"] += 1
            assert {row.name for row in view.trends} == expected_topics.keys()
            for row in view.trends:
                want = expected_topics[row.name]
                assert (view.topic_papers[row.name] & (earlier | later)) == want
                assert row.baseline_count == len(earlier & want)
                assert row.recent_count == len(later & want)
                assert row.baseline_share == row.baseline_count / len(earlier)
                assert row.recent_share == row.recent_count / len(later)
                checks["topic_period_pairs"] += 1
                relevance = [group.topic_counts[row.name] for group in view.rank_groups(row.name)]
                assert relevance == sorted(relevance, reverse=True)

            listed, rising, falling, shown = filter_movers(view.trends, 5, "Tăng và giảm")
            assert {row.name for row in listed} == {row.name for row in view.trends if max(row.baseline_count, row.recent_count) >= 5}
            assert len(shown) == min(5, len(rising)) + min(5, len(falling))
            for row in ranking_frame(shown, view).to_dict("records"):
                expected = expected_topics[row["topic"]]
                earlier_share, recent_share = len(expected & earlier) / len(earlier), len(expected & later) / len(later)
                assert isclose(row["change"], 100 * (recent_share - earlier_share))
                assert row["before_total"] == len(earlier) and row["after_total"] == len(later)
                checks["chart_rows_verified"] += 1
            time_series = topic_series(corpus, "Large Language Models", {venue: view.papers_by_year}, end_year)
            assert [row["year"] for row in time_series] == list(range(2020, end_year + 1))
            for row in time_series:
                year_papers = yearly[row["year"]]
                wanted = sum((pid, "Large Language Models") in topic_ledger for pid in year_papers)
                assert row["count"] == wanted and row["total"] == len(year_papers)
                assert isclose(row["share"], wanted / len(year_papers))
                checks["annual_points_verified"] += 1

            seen = set()
            for group in view.groups:
                members = set(group.members)
                assert len(members) >= 3 and not (seen & members)
                seen.update(members)
                neighbors = Counter()
                witnesses = defaultdict(set)
                paper_support = set()
                member_counts = Counter(dict.fromkeys(members, 0))
                for paper_id in later:
                    internal = {pair for pair in paper_edges[paper_id] if set(pair) <= members}
                    if internal:
                        paper_support.add(paper_id)
                        neighbors.update(internal)
                        for edge in internal:
                            witnesses[edge].add(paper_id)
                        for author in {a for pair in internal for a in pair}:
                            member_counts[author] += 1
                assert len(paper_support) >= 2 and paper_support == group.recent_papers
                assert neighbors == {(a, b): n for a, b, n in group.recent_edges}
                assert member_counts == group.author_papers
                assert group.organizations == Counter(org for paper_id in paper_support for org in
                    set().union(*(orgs for author, orgs in byline[paper_id].items() if author in members)))
                assert group.topic_counts == {t: len(paper_support & ids) for t, ids in expected_topics.items() if paper_support & ids}
                checks["communities_with_verified_counts"] += 1
                audit_community_map(corpus, group, witnesses, paper_support, 12)
                checks["community_maps_verified"] += 1
                if group.topic_counts:
                    topic = max(group.topic_counts, key=group.topic_counts.get)
                    audit_community_map(corpus, group, witnesses, paper_support & expected_topics[topic], 35)
                    checks["topic_community_maps_verified"] += 1

            lead = view.groups[0]
            results.append({
                "venue": venue, "baseline_years": view.baseline_years, "recent_years": view.recent_years,
                "baseline_papers": len(earlier), "recent_papers": len(later),
                "groups": len(view.groups), "annual_papers": {year: len(ids) for year, ids in yearly.items()},
                "rising_topics_min_5": [vars(row) | {"change_pp": row.change_pp} for row in view.trends
                                        if row.recent_count >= 5 and row.change_pp > 0],
                "leading_group": {"leaders": [corpus.names[a] for a in lead.members[:2]],
                                  "members": len(lead.members), "recent_papers": sorted(lead.recent_papers),
                                  "topic_counts": lead.topic_counts},
            })
    return results, checks


def displayed_graph(message, app=None):
    iframes = message.get("iframe")
    if not iframes and app is not None:
        iframes = app.get("iframe")
    frame = iframes[-1].proto.srcdoc
    encoded = frame.split('<script type="application/json" id="graph-data">', 1)[1].split("</script>", 1)[0]
    return json.loads(encoded)


def latest_result(app, sessions_path):
    sid = app.session_state["v2_active_session"]
    data = json.loads(Path(sessions_path).read_text(encoding="utf-8"))
    return data["sessions"][sid]["turns"][-1]["result"]


def audit_count_queries(corpus):
    """Use raw ledgers as the oracle for exact sets, including years and empty intersections."""
    engine = FocusChat(corpus, dense_search=False)
    raw_authors = defaultdict(set)
    raw_orgs = defaultdict(set)
    for row in read_jsonl(VIEW / "authorships.jsonl"):
        raw_authors[row["author_id"]].add(row["paper_id"])
        for org in row["organization_ids"]:
            raw_orgs[org].add(row["paper_id"])
    topic_papers = {r["paper_id"] for r in read_jsonl(VIEW / "paper_topics.jsonl") if r["name"] == "Deep Learning"}
    wei, tang = (next(i for i, n in corpus.names.items() if n == name) for name in ("Wei Jin", "Jiliang Tang"))
    joint = raw_authors[wei] & raw_authors[tang]

    def check(response, intent, expected):
        assert response["intent"] == intent and response["status"] == "answered"
        assert [set(item["paper_ids"]) for item in response["paper_sets"]] == expected
        assert {s["paper_id"] for s in response["sources"]} <= set().union(*expected)
        assert len(response["count_steps"]) >= 2

    ranked = engine.answer("Nhóm tác giả nào nghiên cứu nhiều nhất về Deep Learning?")
    assert ranked["rows"][0]["n_papers"] > len(joint)
    group_count = engine.answer("Nhóm đó có bao nhiêu bài về Deep Learning?", previous=ranked)
    assert {s["paper_id"] for s in group_count["paper_basis"]} == set(ranked["rows"][0]["paper_ids"])
    shared = engine.answer("2 người đó viết chung bao nhiêu bài?", previous=ranked)
    check(shared, "pair_papers", [joint])
    check(engine.answer("Bài nào làm căn cứ?", previous=shared), "pair_papers", [joint])
    filtered = engine.answer("Còn trong năm 2022?", previous=shared)
    check(filtered, "pair_papers", [{pid for pid in joint if corpus.papers[pid]["year"] == 2022}])
    check(engine.answer("Còn về Deep Learning?", previous=filtered), "pair_papers",
          [set(filtered["paper_sets"][0]["paper_ids"]) & topic_papers])
    check(engine.answer("Wei Jin và Jiliang Tang cùng ký tên trên bao nhiêu bài về Deep Learning?"),
          "pair_papers", [joint & topic_papers])
    n = engine.answer("Jian-Yun Nie và Chenyang Wang có bao nhiêu bài chung?")
    check(n, "pair_papers", [set()])
    assert not n["sources"] and not n["path"]
    check(engine.answer("Wei Jin và Jiliang Tang mỗi người có bao nhiêu bài?"), "author_paper_counts",
          [raw_authors[wei], raw_authors[tang]])
    author_topic = engine.answer("Có bao nhiêu bài của Wei Jin về Deep Learning?")
    check(author_topic, "author", [raw_authors[wei] & topic_papers])
    check(engine.answer("Còn năm 2022?", previous=author_topic), "author",
          [{p for p in raw_authors[wei] & topic_papers if corpus.papers[p]["year"] == 2022}])
    check(engine.answer("Có bao nhiêu bài nghiên cứu Deep Learning?"), "topic", [topic_papers])
    check(engine.answer("Có bao nhiêu bài trong toàn bộ đồ thị?"), "corpus_count", [set(corpus.papers)])
    ranked_orgs = engine.answer("Cơ quan nào sở hữu nhiều bài báo nhất?")
    assert ranked_orgs["intent"] == "organization_ranking"
    assert [r["n_papers"] for r in ranked_orgs["rows"]] == sorted(map(len, raw_orgs.values()), reverse=True)[:4]
    for row, basis in zip(ranked_orgs["rows"], ranked_orgs["paper_sets"], strict=True):
        assert set(basis["paper_ids"]) == raw_orgs[row["label"].rsplit(" · ", 1)[1]]
    anchor = "paper:arxiv:2506.11037"
    references = engine.answer("Bài arXiv 2506.11037 trích dẫn bài nào?")
    expected_refs = {r["cited_paper"] for r in read_jsonl(VIEW / "citation_events.jsonl") if r["citing_paper"] == anchor}
    check(references, "references", [expected_refs])
    unknown = engine.answer("Có bao nhiêu bài của tác giả Người Không Có về Deep Learning?")
    assert unknown["status"] == "clarify" and not unknown["sources"]
    return {"joint_papers": sorted(joint), "joint_topic_papers": len(joint & topic_papers),
            "first_author_papers": len(raw_authors[wei]), "second_author_papers": len(raw_authors[tang]),
            "organization_leader": ranked_orgs["rows"][0]["label"], "organization_papers": ranked_orgs["rows"][0]["n_papers"],
            "topic_papers": len(topic_papers), "zero_joint_papers": "passed", "outgoing_citations": len(expected_refs)}


def audit_collaboration_profiles(corpus):
    engine = FocusChat(corpus, dense_search=False)
    byline = defaultdict(lambda: defaultdict(set))
    byline_rows = {}
    for row in read_jsonl(VIEW / "authorships.jsonl"):
        byline[row["paper_id"]][row["author_id"]].update(row["organization_ids"])
        byline_rows[row["paper_id"], row["author_id"]] = row
    ledger = defaultdict(dict)
    for row in read_jsonl(VIEW / "paper_topics.jsonl"):
        ledger[row["paper_id"]][row["name"]] = row
    cases = [
        ("Wei Jin và Jiliang Tang", "qua bài nào", 5, None, None),
        ("Jian-Yun Nie và Weizhi Ma", "qua bài nào", 1, "paper:arxiv:2406.13996", None),
        ("Minhua Lin và Suhang Wang", "trên bài arXiv:2410.13974", 1, "paper:arxiv:2410.13974", None),
        ("Kun Wang và Guibin Zhang", "qua bài nào", 3, None, None),
        ("Yongfeng Zhang và Qingsong Wen", "qua bài nào", 1, "paper:openalex:W4412877234", None),
        ("Bo An và Chuqiao Zong", "qua bài nào", 1, "paper:arxiv:2406.14537", None),
        ("Wei Jin và Jiliang Tang", "qua bài nào trong năm 2022", 3, None, 2022),
        ("Jian-Yun Nie và Chenyang Wang", "qua bài nào", 0, None, None),
        ("Wei Jin và Jiliang Tang", "trên bài arXiv:2410.13974", 0, "paper:arxiv:2410.13974", None),
    ]
    results = []
    for names, scope, count, anchor, year in cases:
        question = f"{names} thuộc cơ quan nào và cùng nghiên cứu chủ đề gì {scope}?"
        response = engine.answer(question)
        assert response["intent"] == "collaboration_profile" and not response["path"]
        profiles = response.get("joint_profiles", [])
        authors = {next(i for i, n in corpus.names.items() if n == name) for name in names.split(" và ")}
        expected = {pid for pid, people in byline.items() if authors <= people.keys()
                    and (not anchor or pid == anchor) and (year is None or corpus.papers[pid]["year"] == year)}
        assert len(expected) == count and {p["paper"]["paper_id"] for p in profiles} == expected, question
        assert response["status"] == "answered" if expected else (not profiles and not response["sources"])
        assert {s["paper_id"] for s in response["sources"]} <= expected
        checked_edges = 0
        for n, profile in enumerate(profiles, 1):
            paper = profile["paper"]
            pid = paper["paper_id"]
            assert paper["url"] == evidence_link(corpus.papers[pid])
            assert {p["id"] for p in profile["authors"]} == authors
            for author in profile["authors"]:
                assert {org["id"] for org in author["organizations"]} == byline[pid][author["id"]]
                original = byline_rows[pid, author["id"]]
                assert author["authorship"] == {k: original[k] for k in ("authorship_id", "source_field", "raw_name")}
            assert {t["name"] for t in profile["topics"]} == ledger[pid].keys()
            graph_profile = {**profile, "paper": {**paper, "source_ref": paper.get("source_ref", f"B{n}")}}
            for topic in profile["topics"] or [None]:
                if topic:
                    text = corpus.papers[pid][topic["field"]]
                    assert text[topic["start"]:topic["end"]] == topic["quote"]
                graph = collaboration_profile_graph(graph_profile, topic, corpus)
                for edge in graph.edges:
                    assert edge["paper_id"] == pid and edge["source_ref"] == graph_profile["paper"]["source_ref"]
                    if edge["relation"] == "AFFILIATED_WITH":
                        assert edge["to"] in byline[pid][edge["from"]]
                    elif edge["relation"] == "AUTHORED":
                        assert edge["to"] == pid and edge["from"] in byline[pid]
                    else:
                        assert edge["from"] == pid and edge["to"] == topic["topic_id"]
                        assert topic["quote"] in edge["detail"]
                checked_edges += len(graph.edges)
        results.append({"question": question, "papers": sorted(expected), "checked_edges": checked_edges})
    missing = engine.answer("Hai tác giả thuộc cơ quan nào và cùng nghiên cứu chủ đề gì qua bài nào?")
    assert missing["status"] == "clarify" and not missing["sources"]
    initial = engine.answer(cases[0][0] + " thuộc cơ quan nào và cùng nghiên cứu chủ đề gì qua bài nào?")
    filtered = engine.answer("Còn năm 2022?", previous=initial)
    expected_2022 = set(results[6]["papers"])
    assert {p["paper"]["paper_id"] for p in filtered["joint_profiles"]} == expected_2022
    topic_followup = engine.answer("Còn chủ đề Graph Neural Networks?", previous=filtered)
    assert {p["paper"]["paper_id"] for p in topic_followup["joint_profiles"]} == {
        p for p in expected_2022 if "Graph Neural Networks" in ledger[p]}
    retrieval = "Tìm bài phân tích một cuộc thi tìm công thức toán dễ giải thích để khớp dữ liệu."
    assert engine.answer(retrieval)["sources"][0]["paper_id"] == "paper:arxiv:2304.01117"
    rephrased = engine.answer("Bài nào phân tích cuộc thi hồi quy ký hiệu năm 2022?")
    assert rephrased["filters"]["from_year"] is None
    assert rephrased["sources"][0]["paper_id"] == "paper:arxiv:2304.01117"
    assert not discovery_terms(normalise("Tìm bài nào tính tỷ lệ đỗ môn toán từ dữ liệu sinh viên?"))
    return {"cases": results, "unresolved_pair": "passed", "year_and_topic_followups": "passed",
            "lexical_regression": "passed"}


def audit_group_conversation(app, corpus, group, sessions_path):
    def ask(question, intent):
        app.chat_input[0].set_value(question).run()
        answer = latest_result(app, sessions_path)
        assert not app.exception and answer["intent"] == intent
        visible = app.chat_message[-1].get("html")[0].proto.body
        assert answer["answer"].split("\n")[0].split("[S1]")[0] in visible
        return answer

    members = ask("nhóm đó gồm những ai?", "group_members")
    roster = {r["ID tác giả"]: r for r in members["member_roster"]}
    assert roster.keys() == set(group.members)
    matching = {p for p in group.recent_papers if "Deep Learning" in corpus.paper_topics[p]}
    deep_by_author = defaultdict(set)
    for a, b, _ in group.recent_edges:
        for p in set(corpus.graph[a][b]["paper_ids"]) & matching:
            assert {a, b} <= corpus.byline[p]
            deep_by_author[a].add(p)
            deep_by_author[b].add(p)
    for a in group.members:
        assert roster[a]["Bài về Deep Learning"] == len(deep_by_author[a])
        assert roster[a]["Bài chung trong kỳ"] == group.author_papers[a]
    for r in members["rows"]:
        assert r["sample_paper_id"] in deep_by_author[r["author_ids"][0]]
        assert r["label"] in members["answer"]

    topics = ask("họ còn nghiên cứu chủ đề nào?", "group_topics")
    counts = Counter(t for p in group.recent_papers for t in corpus.paper_topics[p] if t != "Deep Learning")
    expected = sorted(counts, key=lambda t: (-counts[t], t))[:5]
    assert [r["label"] for r in topics["rows"]] == expected
    evidence = ask("bài nào làm căn cứ?", "group_evidence")
    visible = app.chat_message[-1].get("html")[0].proto.body
    for claim, example, path in zip(topics["rows"], evidence["rows"], evidence["support_paths"], strict=True):
        pid, topic = claim["sample_paper_id"], claim["label"]
        assert example["label"] == topic and example["sample_paper_id"] == pid
        assert pid in group.recent_papers and claim["n_papers"] == counts[topic]
        proof = corpus.topic_evidence[pid, topic]
        paper = corpus.papers[pid]
        assert paper[proof["field"]][proof["start"]:proof["end"]] == proof["quote"]
        assert paper["title"] in evidence["answer"] and proof["quote"] in example["detail"]
        assert path["paper_id"] == pid and path["hops"] == 2
        assert [edge["relation"] for edge in path["edges"]] == ["AUTHORED", "AUTHORED", "HAS_TOPIC"]
        first, second, last = path["edges"]
        assert first["to_id"] == second["to_id"] == last["from_id"] == pid
        assert {first["from_id"], second["from_id"]} <= corpus.byline[pid] & set(group.members)
        assert pid in corpus.graph[first["from_id"]][second["from_id"]]["paper_ids"]
        assert last["to_id"] == proof["topic_id"] and proof["quote"] in last["evidence"]
        assert evidence["sources"][int(path["source_ref"][1:]) - 1]["paper_id"] == pid
        assert evidence_link(paper) in visible
    selected_proof = app.chat_message[-1].selectbox[0]
    selected_proof.select(1).run()
    message = app.chat_message[-1]
    diagram = displayed_graph(message, app)
    assert [tab.label for tab in message.tabs][-2:] == ["Đường suy luận", "Bài báo"]
    assert any(n["id"] == evidence["support_paths"][1]["edges"][-1]["to_id"] for n in diagram["nodes"])
    assert [edge["step"] for edge in diagram["edges"] if not edge["related"]] == [1, 1, 2]
    for edge in diagram["edges"]:
        pid = edge["paper_id"]
        assert diagram["papers"][edge["source_ref"]]["url"] == evidence_link(corpus.papers[pid])
        if edge["relation"] == "AFFILIATED_WITH":
            assert edge["from"] in corpus.affiliations[pid, edge["to"]] and edge["related"]
        if edge["relation"] == "COAUTHOR_WITH":
            assert pid in corpus.graph[edge["from"]][edge["to"]]["paper_ids"]
            assert edge["related"] and not edge["directed"]
    linked = ask("Nhóm đó nghiên cứu Graph Neural Networks qua bài nào?", "group_evidence")
    assert len(linked["paper_basis"]) == counts["Graph Neural Networks"]
    assert all(p["edges"][-1]["to_label"] == "Graph Neural Networks" for p in linked["support_paths"])
    all_deep = ask(f"Bài nào làm căn cứ cho {len(matching)} bài Deep Learning?", "group_evidence")
    assert {s["paper_id"] for s in all_deep["paper_basis"]} == matching
    assert len(app.chat_message[-1].dataframe[0].value) == len(matching)
    return {"members": len(roster), "active": sum(n > 0 for n in group.author_papers.values()),
            "deep_learning_authors": sum(bool(papers) for papers in deep_by_author.values()),
            "other_topics": {t: counts[t] for t in expected},
            "cited_examples": len(evidence["sources"]), "deep_learning_papers": len(matching),
            "validated_two_hop_paths": len(evidence["support_paths"])}


def audit_ui():
    tmp_dir = tempfile.mkdtemp(prefix="ra_audit_")
    sessions_path = os.path.join(tmp_dir, "sessions.json")
    os.environ["RA_CHAT_SESSIONS"] = sessions_path
    app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=45).run()
    assert not app.exception and app.radio(key="v2_page").value == "Xu hướng"
    assert len(app.get("vega_lite_chart")) >= 2
    assert any("349 bài (2022–2023) → 496 bài (2024–2025)" in element.value for element in app.markdown)
    assert app.selectbox(key="v2_trend_topic").value == "Large Language Models"
    assert len(app.tabs[0].dataframe[0].value) == 95 and len(app.tabs[1].dataframe[0].value) == 5
    assert app.tabs[0].dataframe[0].value["Nguồn"].str.startswith("https://").all()
    assert (app.dataframe[0].value["Thay đổi (đpt)"] < 0).any()
    app.radio(key="v2_trend_chart_mode").set_value("So sánh hai kỳ").run()
    assert not app.exception and len(app.get("vega_lite_chart")) >= 2
    spec = json.loads(app.get("vega_lite_chart")[0].proto.spec)
    assert any("fold" in transform for layer in spec["layer"] for transform in layer.get("transform", ()))
    app.checkbox(key="v2_trend_compare").check().run()
    app.radio(key="v2_trend_metric").set_value("Số bài").run()
    assert not app.exception and '"field":"count"' in app.get("vega_lite_chart")[1].proto.spec.replace(" ", "")

    app.selectbox(key="v2_venue").select("IEEE BigData").run()
    assert any("156 bài (2022–2023) → 220 bài (2024–2025)" in element.value for element in app.markdown)
    app.radio(key="v2_trend_direction").set_value("Giảm").run()
    falling = app.dataframe[0].value.set_index("Chủ đề")
    assert all(falling["Thay đổi (đpt)"] < 0)
    assert falling.loc["Text Mining", "Bài 2022–2023"] == 5 and falling.loc["Text Mining", "Bài 2024–2025"] == 3
    app.selectbox(key="v2_period").select(2024).run()
    assert not app.exception and any("151 bài (2021–2022) → 181 bài (2023–2024)" in element.value for element in app.markdown)
    app.button(key="v2_open_trend_groups").click().run()
    assert not app.exception and app.radio(key="v2_page").value == "Nhóm nghiên cứu"
    assert app.selectbox(key="v2_group_topic").value == "Large Language Models"
    scope = next(w for w in app.button_group if w.key and w.key.startswith("v2_map_scope_"))
    assert scope.value == "Bài về chủ đề"
    assert len(app.get("vega_lite_chart")) == 1 and "Paper ID" in app.dataframe[0].value
    assert "Từ khóa khớp" in app.dataframe[0].value
    topic_count = len(app.dataframe[0].value)
    edge = next(w for w in app.selectbox if w.key and w.key.startswith("v2_map_edge_"))
    edge.select(edge.options[1]).run()
    assert not app.exception
    assert 0 < len(app.dataframe[0].value) <= topic_count
    assert all(app.dataframe[0].value["Nguồn"].str.startswith("https://"))
    scope = next(w for w in app.button_group if w.key and w.key.startswith("v2_map_scope_"))
    scope.set_value("Toàn cụm").run()
    assert not app.exception and "Từ khóa khớp" not in app.dataframe[0].value
    assert app.selectbox(key="v2_venue").value == "IEEE BigData" and app.selectbox(key="v2_period").value == 2024
    app.radio(key="v2_page").set_value("Xu hướng").run()
    assert app.selectbox(key="v2_trend_topic").value == "Large Language Models"
    app.number_input(key="v2_trend_support").set_value(100).run()
    assert not app.exception and any(element.value.startswith("Chưa có chủ đề phù hợp") for element in app.info)

    app.radio(key="v2_page").set_value("Hỏi đáp GraphRAG").run()
    app.radio(key="v2_answer_mode").set_value("Không dùng API").run()
    assert all(button.label != "Đường cộng tác" for button in app.button)
    question = "nhóm tác giả nào đang nghiên cứu nhiều nhất về chủ đề deep learning"
    app.chat_input[0].set_value(question).run()
    result = latest_result(app, sessions_path)
    assert not app.exception and result["intent"] == "group_ranking"
    corpus = FocusCorpus()
    eligible = set(corpus.papers)
    groups = collaboration_groups(corpus, eligible, eligible, min_members=2, min_papers=1)
    # Replay paper counts from graph edges and the topic ledger for every community.
    group_papers = {}
    for g in groups:
        group_papers[g.members] = {p for x, y, _ in g.recent_edges
                                   for p in corpus.graph[x][y]["paper_ids"] if "Deep Learning" in corpus.paper_topics[p]}
    counts = sorted((len(ids) for ids in group_papers.values()), reverse=True)
    assert len(eligible) == result["rank_comparison"]["eligible_papers"] == 3155
    assert result["filters"]["from_year"] is None and result["filters"]["venue"] is None
    assert [row["n_papers"] for row in result["rows"]] == [counts[0]]
    standings = result["rank_comparison"]["standings"]
    assert [r["n_papers"] for r in standings] == counts[:3]
    message = app.chat_message[-1]
    rank_diagram = displayed_graph(message)
    assert [t.label for t in message.tabs] == ["Đồ thị con", "Đường suy luận", "Bài báo"]
    assert [e["label"] for e in rank_diagram["edges"]] == [f"{count} bài" for count in counts[:3]]
    assert sum(n["kind"] == "cluster" for n in rank_diagram["nodes"]) == 3
    assert any(n["label"] == "Deep Learning" and n["kind"] == "topic" for n in rank_diagram["nodes"])
    for row, edge in zip(standings, rank_diagram["edges"], strict=True):
        a, b = row["author_ids"]
        members, = [g.members for g in groups if a in g.members and b in g.members]
        assert set(edge["paper_ids"]) == set(row["paper_ids"]) == group_papers[members]
        assert row["n_papers"] == len(set(edge["paper_ids"]))
        assert all(rank_diagram["basis"][pid]["url"] == evidence_link(corpus.papers[pid]) for pid in edge["paper_ids"])
    chief = result["rows"][0]
    assert any(not corpus.papers[p]["venue"] for p in chief["paper_ids"])
    assert any(corpus.papers[p]["year"] < 2024 or corpus.papers[p]["year"] > 2025 for p in chief["paper_ids"])
    assert len(message.tabs[2].dataframe[0].value) == counts[0]
    message.tabs[2].selectbox[0].select(1).run()
    assert len(app.chat_message[-1].tabs[2].dataframe[0].value) == counts[1]
    visible = message.get("html")[0].proto.body
    assert chief["label"] in visible and f'{counts[0]} bài' in visible
    assert "Phạm vi xếp hạng" not in visible
    assert len(message.expander) == 1
    group, = [g for g in groups if set(chief["author_ids"]) <= set(g.members)]
    conversation = audit_group_conversation(app, corpus, group, sessions_path)
    app.chat_input[0].set_value("Còn ở IEEE BigData?").run()
    follow = latest_result(app, sessions_path)
    assert follow["context"]["topic"] == "Deep Learning" and follow["context"]["venue"] == "IEEE BigData"
    assert follow["context"]["years"] == [None, None]
    assert all(corpus.papers[pid]["venue"] == "IEEE BigData" for row in follow["rows"] for pid in row["paper_ids"])
    app.chat_input[0].set_value("Còn trên toàn bộ đồ thị?").run()
    global_again = latest_result(app, sessions_path)
    assert global_again["rank_comparison"] == result["rank_comparison"]
    app.chat_input[0].set_value("Hai người đó viết chung bao nhiêu bài?").run()
    pair_answer = latest_result(app, sessions_path)
    pair_message = app.chat_message[-1]
    assert not app.exception and pair_answer["intent"] == "pair_papers"
    assert "cùng đứng tên trên 5 bài" in pair_message.get("html")[0].proto.body
    assert all(s["title"] in pair_answer["answer"] for s in pair_answer["sources"])
    assert [tab.label for tab in pair_message.tabs] == ["Đồ thị con", "Đường suy luận", "Bài báo"]
    joint_ids = set(pair_answer["paper_sets"][0]["paper_ids"])
    assert set(pair_message.tabs[2].dataframe[0].value["Paper ID"]) == joint_ids
    assert set(displayed_graph(pair_message)["edges"][0]["paper_ids"]) == joint_ids
    app.chat_input[0].set_value("Top 3 nhóm tác giả về Deep Learning?").run()
    assert [r["n_papers"] for r in latest_result(app, sessions_path)["rows"]] == counts[:3]
    ranked = latest_result(app, sessions_path)["rows"]
    app.chat_input[0].set_value("Nhóm đó gồm những ai?").run()
    ambiguous = latest_result(app, sessions_path)
    assert ambiguous["status"] == "clarify" and not ambiguous["sources"]
    app.chat_input[0].set_value("Nhóm thứ hai").run()
    second = latest_result(app, sessions_path)
    assert second["intent"] == "group_members" and second["context"]["group_options"] == [ranked[1]]
    app.chat_input[0].set_value("Còn năm 2030?").run()
    assert "Chưa tìm thấy cụm" in app.chat_message[-1].get("html")[0].proto.body and not app.chat_message[-1].expander
    app.chat_input[0].set_value("Jian-Yun Nie và Chenyang Wang nối qua đúng hai cạnh đồng tác giả như thế nào?").run()
    assert not app.exception
    coauthor_message = app.chat_message[-1]
    coauthor_steps = next(t for t in coauthor_message.tabs if t.label == "Đường suy luận")
    assert [element.value for element in coauthor_steps.markdown if "Bước" in element.value] == ["**Bước 1**", "**Bước 2**"]
    graph = displayed_graph(coauthor_message, app)
    connection = [edge for edge in graph["edges"] if edge["step"]]
    assert connection[0]["to"] == connection[1]["from"]
    assert all(edge["relation"] == "COAUTHOR_WITH" and not edge["directed"]
               and {edge["from"], edge["to"]} <= corpus.byline[edge["paper_id"]] for edge in connection)
    links = {element.proto.label: element.proto.url for element in coauthor_steps.get("link_button")}
    assert links == {"Mở bài S1": "https://arxiv.org/abs/2406.13996", "Mở bài S2": "https://arxiv.org/abs/2206.12811"}
    app.chat_input[0].set_value("Jian-Yun Nie và Chenyang Wang liên hệ với nhau như thế nào?").run()
    assert not app.exception and "nối với nhau qua Weizhi Ma" in app.chat_message[-1].get("html")[0].proto.body
    app.chat_input[0].set_value("Bài nào trong V2 trích dẫn arXiv:2406.10517v1?").run()
    citation = displayed_graph(app.chat_message[-1], app)["edges"][0]
    assert citation["directed"] and citation["relation"] == "CITES_PAPER"
    assert (citation["from"], citation["to"]) == ("paper:arxiv:2506.11037", "paper:arxiv:2406.10517")
    assert citation["paper_id"] == citation["from"]
    app.chat_input[0].set_value("Bài arXiv 1603.02754 nói về điều gì?").run()
    assert "Trong tóm tắt" in app.chat_message[-1].get("html")[0].proto.body
    app.chat_input[0].set_value("Ai viết bài này?").run()
    author_answer = app.chat_message[-1].get("html")[0].proto.body
    assert "Carlos Guestrin" in author_answer and "Tianqi Chen" in author_answer and "[S1]" in author_answer
    app.button(key="v2_new_session").click().run()
    assert not app.exception and not app.chat_message and app.session_state["v2_active_session"] is None
    app.chat_input[0].set_value("Nhóm đó gồm những ai?").run()
    assert latest_result(app, sessions_path)["status"] == "clarify" and not app.chat_message[-1].expander
    app.chat_input[0].set_value("Chủ đề gì đang được nghiên cứu nhiều nhất hiện nay?").run()
    topic_rank = latest_result(app, sessions_path)
    assert not app.exception and topic_rank["intent"] == "topic_ranking"
    latest_papers = set(corpus.papers)
    latest_topics = Counter(t for p in latest_papers for t in corpus.paper_topics[p])
    expected_topics = sorted(latest_topics, key=lambda t: (-latest_topics[t], t))[:3]
    assert [r["label"] for r in topic_rank["rows"]] == expected_topics
    assert all(r["n_papers"] == latest_topics[r["label"]] and r["sample_paper_id"] in latest_papers
               for r in topic_rank["rows"])
    assert "3.155 bài" in app.chat_message[-1].get("html")[0].proto.body
    app.chat_input[0].set_value("Bài nào làm căn cứ?").run()
    rank_evidence = latest_result(app, sessions_path)
    assert rank_evidence["intent"] == "evidence" and rank_evidence["sources"] == topic_rank["sources"]
    app.chat_input[0].set_value("Jian-Yun Nie và Weizhi Ma thuộc cơ quan nào và cùng nghiên cứu chủ đề gì qua bài nào?").run()
    joint = app.chat_message[-1]
    assert not app.exception and [tab.label for tab in joint.tabs] == ["Đồ thị con", "Đường suy luận", "Bài báo"]
    assert {e["step"] for e in displayed_graph(joint)["edges"]} == {1, 2, 3}
    assert joint.tabs[1].get("link_button")[0].proto.url == "https://arxiv.org/abs/2406.13996"
    assert any("Université de Montréal" in item.value for item in joint.tabs[1].caption)
    assert any("Tsinghua University" in item.value for item in joint.tabs[1].caption)
    assert any("authorships[" in item.value for item in joint.tabs[1].caption)
    assert any("Collaborative Filtering" in item.proto.body for item in joint.tabs[1].get("html"))
    assert "Representation Learning" in joint.tabs[2].dataframe[0].value["Chủ đề"][0]

    full_app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=25).run()
    full_app.radio(key="v2_page").set_value("Nhóm nghiên cứu").run()
    assert not full_app.exception and any("12/" in item.value and "tác giả" in item.value for item in full_app.caption)
    limit_ctrl = next(w for w in full_app.button_group if w.key and w.key.startswith("v2_map_limit_"))
    limit_ctrl.set_value(35).run()
    assert not full_app.exception and any("35/" in item.value and "70/" in item.value for item in full_app.caption)
    spec = full_app.get("vega_lite_chart")[0].proto.spec
    assert "#d97706" in spec and "#0f766e" in spec
    assert any(tab.label == "Thành viên (174)" for tab in full_app.tabs)
    return {"default_trends_and_sources": "passed", "dual_period_and_venue_chart": "passed",
            "jump_to_topic_group_preserves_filters": "passed", "declining_topic_through_support_filter": "Text Mining (5 → 3)",
            "venue_period_and_support_filters": "passed", "community_map_and_edge_evidence": "passed",
            "chat_group_leader_and_follow_up": {"group": chief["label"], "papers": counts[0],
                                                "corpus_total": len(eligible), "comparison_counts": counts[:3],
                                                "ieee_leader_papers": follow["rows"][0]["n_papers"]},
            "group_conversation": conversation,
            "topic_ranking_full_graph": {"papers": len(latest_papers), "topics": {t: latest_topics[t] for t in expected_topics}},
            "interactive_subgraph": {"group_steps_and_affiliations": "passed",
                                     "coauthor_path_edges": len(connection),
                                     "citation_direction": [citation["from"], citation["to"]]},
            "graphrag_two_hop_links": links}


def main():
    corpus = FocusCorpus()
    results, checks = audit_data(corpus)
    queries = audit_count_queries(corpus)
    profiles = audit_collaboration_profiles(corpus)
    ui = audit_ui()
    report = {"status": "passed", "manifest_sha256": sha256(VIEW / "manifest.json"),
              "checks": checks, "count_queries": queries, "collaboration_profiles": profiles, "ui": ui, "results": results}
    output = ROOT / "reports/audit_validation.json"
    write_json(output, report)
    print(json.dumps({"checks": checks, "ui": ui, "report": str(output)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
