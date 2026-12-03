"""Regression coverage for independent labels, semantic boundaries and long-hop evidence."""
import json

import networkx as nx
import pytest

from research_graph.benchmark import retrieval_scores
from research_graph.evaluation import annotation_agreement, evaluate_gold
from research_graph.extraction import ground_mentions, validate_extraction
from research_graph.knowledge import add_relation
from research_graph.rag import GraphRAG, validate_claims
from research_graph.relation_rules import refine_relations
from research_graph.review import adjudicate, load_sample, prepare_review, save_annotation, text_hash
from research_graph.robustness import adjusted_rand
from research_graph.scientific_rules import rule_extract
from research_graph.storage import concept_id
from research_graph.topic_support import support_topics
from research_graph.trends import topic_trends


def test_relation_evidence_distinguishes_research_focus_and_current_method():
    fields = {
        "title": "Experiments on stream quality",
        "abstract": "Big data is widely discussed. Prior studies use support vector machines. "
                    "We investigate frequency cap statistics. We do not use BERT. "
                    "We use stream sampling, unlike earlier approaches based on random forests.",
    }
    rows = refine_relations(fields, rule_extract(fields)["records"])
    pairs = {(r["name"], r["relation"]) for r in rows}
    assert ("frequency cap statistics", "ABOUT") in pairs
    assert ("stream sampling", "USES_METHOD") in pairs
    assert ("big data", "ABOUT") not in pairs
    assert all((name, "USES_METHOD") not in pairs for name in ("support vector machine", "BERT", "random forest"))
    for r in rows:
        text = fields[r["source_field"]]
        assert text[r["start"]:r["end"]] == r["quote"]
        assert text[r["mention_start"]:r["mention_end"]] == r["mention"]


def test_relation_evidence_removes_comparative_task_span():
    from research_graph.task_rules import enrich_tasks

    fields = {"title": "A network study", "abstract": "We evaluate node classification. "
              "We propose a model, compared to the best among four state-of-the-art community detection methods."}
    rows = refine_relations(fields, enrich_tasks(fields, rule_extract(fields)["records"]))
    tasks = {r["name"] for r in rows if r["relation"] == "ADDRESSES"}
    assert "node classification" in tasks
    assert not any("among" in name or name == "community detection" for name in tasks)


def test_relation_evidence_regrounds_legacy_method_with_empty_mention():
    fields = {"title": "ExactQ: A query approach", "abstract": "We propose ExactQ, a technique for querying large graphs."}
    original = [{"name": "exactq", "type": "Method", "relation": "USES_METHOD", "mention": "",
                 "source_field": "abstract", "quote": fields["abstract"], "start": 0}]
    row, = refine_relations(fields, original)
    assert row["relation"] == "USES_METHOD" and row["mention"] == "ExactQ"
    assert fields["abstract"][row["mention_start"]:row["mention_end"]] == row["mention"]


def test_topic_support_recovers_open_phrase_and_retains_two_source_offsets():
    fields = {"title": "Data streams for Labor Market Analysis",
              "abstract": "We develop a sampling protocol for labor market analysis. Prior work uses online advertising."}
    rows = support_topics(fields, [], "title_goal")
    row, = [r for r in rows if r["name"] == "labor market analysis"]
    assert row["relation"] == "ABOUT"
    assert row["source_field"] == "abstract" and row["corroboration"]["source_field"] == "title"
    for citation in (row, row["corroboration"]):
        field = fields[citation["source_field"]]
        assert field[citation["start"]:citation["end"]] == citation["quote"]
        assert field[citation["mention_start"]:citation["mention_end"]] == citation["mention"]


def test_topic_support_needs_corroboration_and_does_not_use_background_examples():
    fields = {"title": "Labor Market Analysis", "abstract": "We examine tax data, such as labor market analysis."}
    assert support_topics(fields, [], "title_goal") == []
    fields["abstract"] = "We propose a labor market analysis framework based on novel surveys."
    assert support_topics(fields, [], "goal_repeat") == []


def test_topic_verifier_checks_every_returned_id():
    from research_graph.slm import SLMError
    from scripts.verify_topic_candidates import validated_decisions

    ids = {"a", "b"}
    assert validated_decisions({"decisions": [{"id": "a", "keep": True}, {"id": "b", "keep": False}]}, ids) == {
        "a": True, "b": False,
    }
    with pytest.raises(SLMError, match="ID trùng"):
        validated_decisions({"decisions": [{"id": "a", "keep": True}, {"id": "a", "keep": False}]}, ids)
    with pytest.raises(SLMError, match="không hợp lệ"):
        validated_decisions({"decisions": [{"id": ["a"], "keep": True}, {"id": "b", "keep": False}]}, ids)


def test_typed_topic_support_removes_nonsubstantive_prefix_and_respects_task_role():
    old = {"entity_id": "topic:generic", "name": "general cap statistics", "relation": "ABOUT"}
    fields = {"title": "A study on Cap Statistics", "abstract": "We propose a sampler for general cap statistics."}
    candidate, = support_topics(fields, [old], "typed_goal_repeat")
    assert candidate["name"] == "cap statistics"
    assert candidate["supersedes_topic_ids"] == [old["entity_id"]]

    task = {"entity_id": "task:adaptation", "name": "domain adaptation", "relation": "ADDRESSES"}
    fields = {"title": "Unsupervised Domain Adaptation", "abstract": "We present a model for unsupervised domain adaptation."}
    assert support_topics(fields, [task], "typed_goal_repeat") == [task]


@pytest.fixture
def papers():
    graph = nx.MultiDiGraph()
    for i in range(12):
        pid = f"p{i}"
        text = {"title": f"Scientific paper {i}", "abstract": "We use random forests for classification."}
        graph.add_node("paper:" + pid, type="Paper", name=text["title"], title=text["title"], fields=text,
                       year=2020 + i % 3, paper_id=pid, url="https://example.test/" + pid)
    return graph


def test_relation_policy_uses_about_edges_for_trend_sources_and_topic_groups(papers):
    papers.graph["relation_policy"] = "relation-evidence-v1"
    topic = "topic:reliability"
    papers.add_node(topic, type="Topic", name="network reliability")
    for pid in ("p1", "p2", "p4"):
        add_relation(papers, "paper:" + pid, topic, "ABOUT", [pid])
    add_relation(papers, "paper:p10", topic, "MENTIONS", ["p10"])
    engine = GraphRAG(papers)
    trend = engine.retrieve("Chủ đề nào tăng?", end_year=2022)
    assert trend["query_plan"]["intent"] == "topic_trend"
    assert {s["paper_id"] for s in trend["sources"]} == {"p1", "p2", "p4"}
    assert any(edge["relation"] == "ABOUT" for path in trend["paths"] for edge in path["edges"])
    groups = engine.retrieve("Nhóm nào đang nghiên cứu network reliability?", end_year=2022)
    assert {s["paper_id"] for s in groups["sources"]} == {"p1", "p2", "p4"}


def test_paper_sample_is_prediction_blind_and_includes_zero_predictions(papers, tmp_path):
    prepare_review(papers, tmp_path, size=6)
    first = load_sample(tmp_path)
    paper = next(iter(papers))
    papers.add_node("topic:noise", type="Topic", name="noise")
    add_relation(papers, paper, "topic:noise", "ABOUT", [papers.nodes[paper]["paper_id"]])
    prepare_review(papers, tmp_path, size=6)
    assert load_sample(tmp_path) == first
    assert len({r["year"] for r in first}) == 3
    assert all(r["entities"] is None and r["status"] == "pending" for r in first)


def test_frozen_sample_refuses_changed_text(papers, tmp_path):
    prepare_review(papers, tmp_path, size=6)
    papers.nodes["paper:p0"]["fields"]["abstract"] += " Modified."
    with pytest.raises(ValueError, match="đóng băng"):
        prepare_review(papers, tmp_path, size=6)


def sample_row():
    fields = {"abstract": "We use random forests for classification."}
    return {"paper_id": "p1", "year": 2024, "split": "test", "fields": fields, "text_sha256": text_hash(fields)}


LABEL = [{"name": "random forest", "type": "Method", "mention": "random forests", "source_field": "abstract", "relation": "USES_METHOD"}]


def test_two_distinct_humans_required_and_ai_cannot_become_human_gold(tmp_path):
    row = sample_row()
    save_annotation(tmp_path, row, LABEL, "Reviewer A", "a")
    save_annotation(tmp_path, row, LABEL, "Reviewer B", "b", "ai_assisted")
    with pytest.raises(ValueError, match="human"):
        adjudicate(tmp_path, row, LABEL, "Judge")
    save_annotation(tmp_path, row, LABEL, "reviewer a", "b")
    with pytest.raises(ValueError, match="khác nhau"):
        adjudicate(tmp_path, row, LABEL, "Judge")
    save_annotation(tmp_path, row, LABEL, "Reviewer B", "b")
    result = adjudicate(tmp_path, row, LABEL, "Judge")
    assert result["status"] == "adjudicated" and result["reference_type"] == "independent_human"
    assert annotation_agreement(tmp_path)["relations_set_agreement"]["f1"] == 1


def test_annotation_must_match_source_and_stale_gold_cannot_be_scored(tmp_path, papers):
    row = sample_row()
    with pytest.raises(ValueError, match="nguyên văn"):
        save_annotation(tmp_path, row, [{**LABEL[0], "mention": "hallucinated"}], "A", "a")
    path = tmp_path / "gold.jsonl"
    path.write_text(json.dumps({**row, "status": "adjudicated", "entities": [], "relations": [], "text_sha256": "stale"}))
    with pytest.raises(ValueError, match="thay đổi"):
        evaluate_gold(papers, path)


def test_ai_development_reference_is_not_scored_as_human(tmp_path, papers):
    path = tmp_path / "ai.jsonl"
    path.write_text(json.dumps({"paper_id": "p1", "status": "ai_reviewed", "split": "tune", "entities": [], "relations": []}))
    with pytest.raises(ValueError, match="adjudicated"):
        evaluate_gold(papers, path)
    assert "not human gold" in evaluate_gold(papers, path, "ai_reviewed")["independence"]


@pytest.mark.parametrize("kind,mention", [("Method", "an algorithm"), ("Task", "address this problem"),
        ("Dataset", "time series data"), ("Method", "HYPA provides an efficient analytical method"), ("Task", "from scratch")])
def test_observed_bad_slm_concepts_are_rejected(kind, mention):
    fields = {"abstract": f"We discuss {mention}."}
    value = ground_mentions({"entities": [{"type": kind, "mention": mention, "source_field": "abstract", "relation": "MENTIONS"}]}, fields)
    assert not validate_extraction(value, fields, "test")["records"]


def test_method_mention_in_title_needs_actual_use_evidence_in_abstract():
    fields = {"title": "Random Forests for Classification", "abstract": "We use random forests to classify transactions."}
    result = rule_extract(fields)
    method = next(r for r in result["records"] if r["type"] == "Method")
    assert method["relation"] == "USES_METHOD" and method["source_field"] == "abstract"
    assert fields["abstract"][method["start"]:method["end"]] == method["quote"]


def test_negation_background_and_dataset_evaluation_are_distinguished():
    negated = rule_extract({"abstract": "We do not use BERT in our approach."})
    assert next(r for r in negated["records"] if r["name"] == "BERT")["relation"] == "MENTIONS"
    background = rule_extract({"abstract": "Previous methods use random forests."})
    assert background["records"][0]["relation"] == "MENTIONS"
    evaluated = rule_extract({"abstract": "We evaluate our policy on D4RL datasets."})
    assert evaluated["records"][0]["relation"] == "EVALUATED_ON"


def test_open_vocabulary_name_requires_proposal_and_not_adjective():
    assert not rule_extract({"abstract": "We present Distributed processing for modern workloads."})["records"]
    found = rule_extract({"abstract": "We introduce NeoGraph, a novel graph representation framework."})["records"]
    assert found[0]["name"] == "neograph" and found[0]["relation"] == "USES_METHOD"
    assert not rule_extract({"abstract": "Previous work mentions NeoGraph as a framework."})["records"]


def test_new_named_dataset_is_not_misclassified_as_algorithm():
    rows = rule_extract({"abstract": "We present FakeBench, a benchmark for evaluating graph algorithms."})["records"]
    assert rows[0]["type"] == "Dataset" and rows[0]["relation"] == "MENTIONS"


def test_same_name_ids_are_alternatives_and_longer_institution_wins(papers):
    for aid in ("a", "b"):
        papers.add_node(aid, type="Author", name="Jane Doe")
    add_relation(papers, "a", "paper:p1", "AUTHORED", ["p1"])
    add_relation(papers, "b", "paper:p2", "AUTHORED", ["p2"])
    papers.add_node("org:short", type="Organization", name="Test University")
    papers.add_node("org:long", type="Organization", name="Test University of Science")
    add_relation(papers, "paper:p1", "org:long", "HAS_AFFILIATION", ["p1"])
    engine = GraphRAG(papers)
    assert engine.retrieve("Jane Doe")["matching_papers"] == 2
    seeds, _ = engine.resolve_entities("Test University of Science")
    assert "org:long" in seeds and "org:short" not in seeds


def test_six_hop_qa_path_carries_every_edge_witness(papers):
    for i in range(7):
        papers.add_node(f"a{i}", type="Author", name=f"Person {i}")
        if i:
            add_relation(papers, f"a{i-1}", f"a{i}", "COAUTHOR_WITH", [f"p{i}"])
    engine = GraphRAG(papers)
    result = engine.retrieve("Tìm đường kết nối đồng tác giả giữa Person 0 và Person 6", max_hops=6)
    assert result["query_plan"]["intent"] == "entity_connection"
    assert result["paths"][0]["hops"] == 6
    assert set(result["paths"][0]["paper_ids"]) <= {s["paper_id"] for s in result["sources"]}
    assert not engine.retrieve("Tìm đường kết nối đồng tác giả giữa Person 0 và Person 6", max_hops=5)["sources"]
    assert not engine.retrieve("Tìm đường kết nối đồng tác giả giữa Person 0 và Person 6", max_hops=6, start_year=2030)["paths"]


def test_international_collaboration_needs_distinct_coauthors_and_same_paper_affiliations(papers):
    papers.graph["geographic_scope"] = {"country_codes": ["CN"]}
    papers.add_node("org:cn", type="Organization", name="Example University", country="CN")
    papers.add_node("org:ca", type="Organization", name="Example Institute", country="CA")
    papers.add_node("author:a", type="Author", name="Ada Example")
    papers.add_node("author:b", type="Author", name="Ben Example")
    for pid in ("p0", "p1"):
        add_relation(papers, "author:a", "paper:" + pid, "AUTHORED", [pid])
        add_relation(papers, "paper:" + pid, "org:cn", "HAS_AFFILIATION", [pid])
    add_relation(papers, "author:a", "org:cn", "AFFILIATED_WITH", ["p0", "p1"])
    add_relation(papers, "author:a", "org:ca", "AFFILIATED_WITH", ["p0"])
    add_relation(papers, "author:b", "paper:p1", "AUTHORED", ["p1"])
    add_relation(papers, "author:b", "org:ca", "AFFILIATED_WITH", ["p0"])
    question = "Có hợp tác quốc tế với Example University không?"
    assert GraphRAG(papers).answer(question)["mode"] == "insufficient_evidence"

    add_relation(papers, "author:b", "org:ca", "AFFILIATED_WITH", ["p1"])
    engine = GraphRAG(papers)
    found = engine.answer(question)
    assert [s["paper_id"] for s in found["sources"]] == ["p1"]
    path, = found["paths"]
    assert path["hops"] == 4
    assert path["collaboration"]["countries"] == ["CN", "CA"]
    assert all(e["paper_ids"] == ["p1"] for e in path["edges"])
    assert "Ada Example" in found["answer"] and "Ben Example" in found["answer"]
    assert not engine.answer(question, end_year=2020)["sources"]
    assert not engine.answer(question, max_hops=3)["sources"]


def test_multi_paper_path_claim_requires_all_sources():
    context = {"sources": [{"id": "S1", "paper_id": "p1"}, {"id": "S2", "paper_id": "p2"}],
               "paths": [{"id": "P1", "paper_ids": ["p1", "p2"]}]}
    assert not validate_claims({"claims": [{"text": "A supported connection", "source_ids": ["S1"], "path_ids": ["P1"]}]}, context)


def test_trend_does_not_treat_background_mention_or_method_as_topic(papers):
    for kind, name, relation in [("Topic", "Background", "MENTIONS"), ("Method", "Tool", "USES_METHOD"), ("Topic", "Focus", "ABOUT")]:
        node = concept_id(kind, name)
        papers.add_node(node, type=kind, name=name)
        add_relation(papers, "paper:p1", node, relation, ["p1"])
    assert [r["topic"] for r in topic_trends(papers)["topics"]] == ["Focus"]


def test_ari_ignores_label_ids_and_detects_crossed_partitions():
    first = dict(enumerate([0, 0, 1, 1]))
    assert adjusted_rand(first, dict(enumerate([3, 3, 7, 7]))) == 1
    assert adjusted_rand(first, dict(enumerate([0, 1, 0, 1]))) == pytest.approx(-.5)


def test_retrieval_metrics_penalize_misses_without_inventing_relevance():
    score = retrieval_scores(["wrong", "right"], {"right", "missing"}, 3)
    assert score["mrr_at_k"] == .5 and score["recall_at_k"] == .5
    assert score["precision_at_k"] == pytest.approx(1 / 3)


def test_cached_raw_inference_is_revalidated_without_spending_another_api_call(tmp_path, monkeypatch):
    import research_graph.extraction as extraction
    class Client:
        model = "test-model"
        calls = 0
        def complete_json(self, *args, **kwargs):
            self.calls += 1
            return {"entities": [{"mention": "ProtoX", "type": "Method", "source_field": "title", "relation": "MENTIONS"}]}, {}
    client = Client()
    fields = {"title": "ProtoX for mining"}
    first = extraction.extract_paper("p1", fields, client, tmp_path)
    assert first["records"][0]["name"] == "protox"
    monkeypatch.setattr(extraction, "LEXICON", extraction.LEXICON + [("Method", "canonical protox", [r"ProtoX"])])
    second = extraction.extract_paper("p1", fields, client, tmp_path)
    assert second["records"][0]["name"] == "canonical protox" and client.calls == 1


def test_rate_limit_stops_without_repeated_requests():
    from research_graph.slm import OpenRouterSLM, SLMRateLimitError
    class Session:
        calls = 0
        def post(self, *args, **kwargs):
            self.calls += 1
            return type("Response", (), {"status_code": 429})()
    session = Session()
    client = OpenRouterSLM(api_key="test", session=session)
    client.supported_parameters = []
    with pytest.raises(SLMRateLimitError, match="429"):
        client.complete_json("test", {})
    assert session.calls == 1


def test_descriptive_paper_search_uses_soft_concepts_but_explicit_conjunction_is_strict(papers):
    papers.nodes["paper:p0"]["fields"]["abstract"] = "We estimate triangle counts in dynamic graph streams."
    for name, pid in (("data mining", "p1"), ("graph streams", "p2")):
        concept = concept_id("Topic", name)
        papers.add_node(concept, type="Topic", name=name)
        add_relation(papers, "paper:" + pid, concept, "ABOUT", [pid])
    engine = GraphRAG(papers)
    result = engine.retrieve("Which paper estimates triangle counts using data mining?")
    assert result["query_plan"]["intent"] == "document_discovery"
    assert "p0" in {s["paper_id"] for s in result["sources"]}
    assert not engine.retrieve("Which papers are about both data mining and graph streams?")["sources"]


def test_neo4j_sync_keeps_history_without_delete_statements(papers):
    import re
    from research_graph.neo4j_sync import sync_graph
    class Result:
        def consume(self):
            pass
        def single(self):
            return {"retired": 3}
    class Session:
        queries = []
        def __enter__(self):
            return self
        def __exit__(self, *args):
            pass
        def run(self, query, **kwargs):
            self.queries.append(query)
            return Result()
    class Driver:
        def session(self):
            return Session()
    result = sync_graph(papers, driver=Driver())
    assert result["deleted_nodes_or_edges"] == 0
    assert not any(re.search(r"\bDELETE\b", q) for q in Session.queries)
    retired_edges = next(q for q in Session.queries if "r.kgActive = false" in q)
    assert "r.kgPipeline = 'academic-research-v1'" in retired_edges


@pytest.mark.parametrize("mode", ["success", "rate_limited", "previous_length"])
def test_batch_resumes_cache_and_stops_queue_on_rate_limit(tmp_path, monkeypatch, mode):
    import research_graph.api_batch as batch
    from research_graph.slm import SLMError, SLMRateLimitError
    from research_graph.storage import write_csv, write_json
    root, output = tmp_path / "project", tmp_path / "output"
    write_csv(root / "data/dataset/papers_5000.csv", [{"arxiv_id": f"p{i}", "year": str(2020 + i), "title": f"Paper {i}"} for i in range(3)])
    if mode == "previous_length":
        write_json(output / "api_batch_report.json", {"results": [{"paper_id": "p0", "status": "failed", "error": "finish_reason=length"}]})
    class Client:
        model = "test-model"
        api_key = "test"
        supported_parameters = []
        reasoning = {}
        calls = 0
        order = []
        def __init__(self, **kwargs):
            pass
        def metadata(self):
            return {"free_only": True}
        def check_available(self):
            return self.metadata()
        def complete_json(self, *args, **kwargs):
            Client.calls += 1
            pid = args[1]["paper_id"]
            Client.order.append(pid)
            if mode == "rate_limited":
                raise SLMRateLimitError("HTTP 429")
            if mode == "previous_length" and pid == "p0":
                raise SLMError("finish_reason=length")
            return {"entities": []}, {"usage": {"cost": 0}}
    monkeypatch.setattr(batch, "OpenRouterSLM", Client)
    first = batch.run_api_batch(root, output, limit=3, workers=1, max_seconds=10)
    if mode == "rate_limited":
        assert first["stop_reason"] == "rate_limited" and first["unprocessed_papers"] == 2
        assert Client.calls == 1
    elif mode == "previous_length":
        assert Client.order == ["p1", "p2", "p0"]
        assert first["status_counts"] == {"success": 2, "failed": 1}
    else:
        assert first["status_counts"] == {"success": 3}
        second = batch.run_api_batch(root, output, limit=3, workers=1, max_seconds=10)
        assert second["status_counts"] == {"cached": 3} and Client.calls == 3


def test_api_batch_checks_frozen_text_before_contacting_provider(tmp_path):
    from research_graph.api_batch import run_api_batch
    from research_graph.storage import write_csv

    write_csv(tmp_path / "data/dataset/papers_5000.csv", [{"arxiv_id": "p0", "title": "Current title", "year": 2020}])
    sample = tmp_path / "sample.jsonl"
    sample.write_text(json.dumps({"paper_id": "p0", "split": "tune", "text_sha256": text_hash({"title": "Old title"})}) + "\n")
    with pytest.raises(ValueError, match="Văn bản mẫu API không còn khớp"):
        run_api_batch(tmp_path, tmp_path / "output", client=object(), sample_path=sample)


def test_automatic_labels_keep_only_grounded_spans_and_reject_missing_ids():
    from research_graph.auto_label import parse_batch

    paper = {"paper_id": "p1", "fields": {"abstract": "We evaluate on D4RL."}}
    valid = {"mention": "d4rl", "type": "Dataset", "relation": "EVALUATED_ON", "source_field": "abstract"}
    value = {"papers": [{"id": "p1", "labels": [valid, {**valid, "mention": "invented dataset"}]}]}
    row = parse_batch(value, [paper])["p1"]
    assert row["spans"][0]["mention"] == "D4RL"
    assert row["rejected_labels"] == 1
    assert parse_batch({"papers": [{"id": "p1", "labels": [{**valid, "mention": "invented"}]}]}, [paper]) == {}
    with pytest.raises(ValueError, match="ID"):
        parse_batch({"papers": [{"id": "p2", "labels": []}]}, [paper])


def test_compact_topic_map_keeps_real_edges_and_deduplicates_papers(papers):
    from research_graph.overview import topic_community_view

    graph = papers
    graph.add_node("topic:x", type="Topic", name="Example")
    graph.nodes["paper:p1"]["year"] = 2022
    for pid in ("p0", "p1"):
        add_relation(graph, "paper:" + pid, "topic:x", "ABOUT", [pid], source_field="title")
    add_relation(graph, "paper:p2", "topic:x", "MENTIONS", ["p2"], source_field="abstract")
    for i in (1, 2):
        author, community = f"author:{i}", f"community:{i}"
        graph.add_node(author, type="Author", name=author, community_id=i)
        graph.add_node(community, type="Community", name=community)
        add_relation(graph, author, "paper:p0", "AUTHORED", ["p0"])
        add_relation(graph, author, "paper:p1", "AUTHORED", ["p1"])
        add_relation(graph, author, community, "MEMBER_OF")
    view = topic_community_view(graph, "topic:x", 2020, 2020, minimum=1)
    assert view["covered_distinct_papers"] == view["topic_papers"] == 1
    assert len(view["paths"]) == 2 and len(view["edges"]) == 5
    assert all(p["paper_id"] == "p0" for p in view["paths"])
    for edge in view["edges"]:
        assert edge["relation"] in {d["relation"] for d in graph[edge["source"]][edge["target"]].values()}


def test_contextual_task_retains_specific_boundary_and_exact_evidence():
    from research_graph.task_rules import task_records

    fields = {
        "title": "A framework for industrial fault detection",
        "abstract": "Prior studies discuss defect recognition. We propose a framework for industrial fault detection.",
    }
    result = task_records(fields)
    records = {row["name"]: row for row in result}
    assert "defect recognition" not in records
    row = records["industrial fault detection"]
    assert row["relation"] == "ADDRESSES"
    assert row["task_evidence_kind"] == "author_contribution"
    assert row["mention"] in row["quote"]
    assert fields["abstract"][row["start"]:row["end"]] == row["quote"]


def test_contextual_tasks_exclude_negation_surveys_and_metrics():
    from research_graph.task_rules import task_records

    assert task_records({
        "title": "A survey of fault detection",
        "abstract": "We do not study image segmentation. We demonstrate image classification accuracy.",
    }) == []


def test_contextual_tasks_can_upgrade_one_edge_without_duplicate():
    from research_graph.scientific_rules import rule_extract
    from research_graph.task_rules import enrich_tasks

    fields = {"title": "Towards Anomaly Detection", "abstract": "We study anomaly detection from sensor logs."}
    existing = rule_extract(fields)["records"]
    result = enrich_tasks(fields, existing)
    matches = [row for row in result if row["name"] == "anomaly detection"]
    assert len(matches) == 1
    assert matches[0]["relation"] == "ADDRESSES"
    assert matches[0]["source_field"] == "abstract"
