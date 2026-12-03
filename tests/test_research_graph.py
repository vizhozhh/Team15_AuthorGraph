"""Algorithm and evidence contracts independent of live API keys, raw crawl and Neo4j."""
import json
import sys
from pathlib import Path

import networkx as nx
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from research_graph.analytics import mean_distances, small_world
from research_graph.evaluation import audit_graph, evaluate_gold
from research_graph.extraction import baseline_extract, extract_paper, ground_mentions, validate_extraction
from research_graph.knowledge import add_relation, build_knowledge_graph, load_graph, save_graph
from research_graph.rag import GraphRAG, validate_claims
from research_graph.slm import DEFAULT_MODEL, OpenRouterSLM, SLMError
from research_graph.storage import concept_id, read_json, write_csv
from research_graph.trends import topic_trends
from research_graph.visual import graph_dot, neighborhood


@pytest.fixture
def evidence_graph():
    g = nx.MultiDiGraph()
    for aid, name, cid in [("a", "Jane Doe", 0), ("b", "John Smith", 1)]:
        g.add_node("author:" + aid, type="Author", name=name, community_id=cid, citation_pagerank=.1)
        g.add_node(f"community:{cid}", type="Community", name=f"Cộng đồng {cid}")
        add_relation(g, "author:" + aid, f"community:{cid}", "MEMBER_OF", extractor="weighted_louvain")
    g.add_node("org:old", type="Organization", name="Old University")
    g.add_node("org:new", type="Organization", name="New University")
    topic = concept_id("Topic", "large language models")
    g.add_node(topic, type="Topic", name="large language models")
    for pid, year, title in [("p1", 2023, "Large Language Models for graph mining"),
                              ("p2", 2024, "Large Language Models for Science"),
                              ("p3", 2025, "Large Language Models in Education")]:
        p = "paper:" + pid
        g.add_node(p, type="Paper", name=title, title=title, paper_id=pid, year=year,
                   fields={"title": title}, url="https://arxiv.org/abs/" + pid)
        author = "author:a" if pid != "p2" else "author:b"
        add_relation(g, author, p, "AUTHORED", [pid])
        add_relation(g, p, topic, "ABOUT", [pid], source_field="title", quote="Large Language Models",
                     start=0, end=21, extractor="dictionary_baseline")
        org = "org:old" if pid == "p1" else "org:new"
        add_relation(g, author, org, "AFFILIATED_WITH", [pid])
        add_relation(g, p, org, "HAS_AFFILIATION", [pid])
    return g


def test_exact_paths_on_known_path_graph():
    assert mean_distances(nx.path_graph(4))["mean"] == pytest.approx(5 / 3)


def test_disconnected_whole_network_never_masquerades_as_lcc():
    graph = nx.disjoint_union(nx.path_graph(3), nx.empty_graph(1))
    result = small_world(graph, sample_sources=None, random_graphs=0)
    assert result["whole_graph_aspl"] is None
    assert result["lcc_distances"]["mean"] == pytest.approx(4 / 3)
    assert result["reachable_pair_fraction"] == .5
    assert result["reachable_pair_distances"]["mean"] == pytest.approx(4 / 3)


def test_sampling_is_reproducible_and_labelled():
    a = mean_distances(nx.cycle_graph(40), sample_sources=8, seed=12)
    assert a == mean_distances(nx.cycle_graph(40), sample_sources=8, seed=12)
    assert a["method"] == "uniform_source_sampling"
    assert a["source_mean_ci95"] is not None


def test_edge_weight_is_not_used_as_geodesic_distance():
    g = nx.path_graph(3)
    nx.set_edge_attributes(g, 100, "weight")
    assert mean_distances(g)["mean"] == pytest.approx(4 / 3)


def test_empty_and_singleton_distance_have_no_fake_mean():
    assert mean_distances(nx.Graph())["mean"] is None
    assert mean_distances(nx.empty_graph(1))["mean"] is None


def test_random_references_preserve_every_degree_and_size():
    graph = nx.watts_strogatz_graph(50, 6, .1, seed=2)
    result = small_world(graph, sample_sources=15, random_graphs=2)
    assert all(r["degree_preserved"] and r["nodes"] == 50 and r["edges"] == graph.number_of_edges()
               for r in result["random_baselines"])


def test_random_references_do_not_depend_on_node_insertion_order():
    graph = nx.relabel_nodes(nx.watts_strogatz_graph(40, 6, .2, seed=3), lambda n: f"author:{n}")
    shuffled = nx.Graph()
    shuffled.add_nodes_from(reversed(list(graph)))
    shuffled.add_edges_from(reversed(list(graph.edges())))
    first = small_world(graph, sample_sources=8, random_graphs=1, seed=7)
    second = small_world(shuffled, sample_sources=8, random_graphs=1, seed=7)
    assert first["random_baselines"] == second["random_baselines"]


def test_no_fallback_topic_is_invented():
    assert baseline_extract({"title": "A previously unknown phenomenon"})["records"] == []


def test_dictionary_spans_and_mentions_do_not_claim_use():
    title = "Do Transformers Evaluate ImageNet?"
    result = baseline_extract({"title": title})
    assert {r["name"] for r in result["records"]} == {"transformer", "ImageNet"}
    assert all(title[r["start"]:r["end"]] == r["quote"] and r["relation"] == "MENTIONS" for r in result["records"])


def test_grounded_api_entity_accepted_and_hallucinated_quote_rejected():
    fields = {"abstract": "We use random forests to classify documents."}
    good = {"name": "random forest", "type": "Method", "mention": "random forests", "source_field": "abstract",
            "quote": fields["abstract"], "relation": "USES_METHOD"}
    bad = {**good, "quote": "We evaluate on ImageNet."}
    result = validate_extraction({"entities": [good, bad]}, fields, "fake-test-model")
    assert len(result["records"]) == 1
    assert result["rejected"][0]["reason"] == "ungrounded_quote_or_mention"


def test_api_mentions_get_quotes_from_source_without_model_generation():
    fields = {"abstract": "Introduction. We use random forests for classification. Results follow."}
    raw = {"entities": [{"mention": "random forests", "type": "Method", "source_field": "abstract", "relation": "USES_METHOD"}]}
    grounded = ground_mentions(raw, fields)
    assert grounded["entities"][0]["quote"] == "We use random forests for classification."
    assert validate_extraction(grounded, fields, "test")["records"][0]["name"] == "random forest"


@pytest.mark.parametrize("update", [{"type": []}, {"relation": {}}, {"source_field": []},
                                    {"type": "Method", "relation": "EVALUATED_ON"}, {"mention": 12}])
def test_malformed_model_entities_are_rejected(update):
    entity = {"name": "x", "type": "Topic", "mention": "x", "source_field": "title", "quote": "x", "relation": "ABOUT"}
    assert not validate_extraction({"entities": [{**entity, **update}]}, {"title": "x"}, "test")["records"]


def test_kg_relation_ids_are_stable_and_evidence_is_merged():
    g = nx.MultiDiGraph()
    g.add_nodes_from(["a", "b"])
    add_relation(g, "a", "b", "R", ["p1"])
    add_relation(g, "a", "b", "R", ["p2"])
    assert g.number_of_edges() == 1
    assert next(iter(g.edges(data=True)))[2]["paper_ids"] == ["p1", "p2"]


def test_round_trip_and_structural_audit(evidence_graph, tmp_path):
    path = tmp_path / "kg.json.gz"
    save_graph(evidence_graph, path)
    loaded = load_graph(path)
    assert nx.utils.graphs_equal(evidence_graph, loaded)
    assert audit_graph(loaded)["structural_checks_passed"]


def test_audit_detects_corrupt_quote_offsets(evidence_graph):
    for _, _, d in evidence_graph.edges(data=True):
        if "quote" in d:
            d["start"] = 1
            break
    assert audit_graph(evidence_graph)["errors"]["ungrounded_text_edge"] == 1


def test_rag_multi_hop_uses_same_paper_affiliation(evidence_graph):
    result = GraphRAG(evidence_graph).retrieve("large language models 2023", max_hops=4)
    assert len(result["sources"]) == 1
    assert any(p["hops"] >= 3 for p in result["paths"])
    affiliation_paths = [p for p in result["paths"] if p["nodes"][-1].startswith("org:")]
    assert affiliation_paths and all(p["nodes"][-1] == "org:old" for p in affiliation_paths)


def test_rag_hop_and_year_constraints(evidence_graph):
    result = GraphRAG(evidence_graph).retrieve("large language models", max_hops=1, start_year=2024, end_year=2024)
    assert [s["paper_id"] for s in result["sources"]] == ["p2"]
    assert all(p["hops"] <= 1 for p in result["paths"])


def test_vietnamese_alias_and_empty_query_evidence(evidence_graph):
    engine = GraphRAG(evidence_graph)
    assert engine.retrieve("mô hình ngôn ngữ lớn")["matching_papers"] == 3
    assert engine.answer("quantum zebra mechanics")["mode"] == "insufficient_evidence"


def test_global_trending_query_retrieves_evidence(evidence_graph):
    result = GraphRAG(evidence_graph).retrieve("Chủ đề nào đang trending?")
    assert result["trends"] and result["sources"]


def test_current_research_question_uses_recent_corpus_window(evidence_graph):
    result = GraphRAG(evidence_graph).retrieve("Nhóm nào đang nghiên cứu large language models?")
    assert result["filters"]["start_year"] == 2024
    assert {s["year"] for s in result["sources"]} == {2024, 2025}


def test_slm_selects_only_existing_graph_facts(evidence_graph):
    class Selector:
        def complete_json(self, system, payload, **kwargs):
            ids = [f["id"] for f in payload["facts"] if f["kind"] in {"group", "multi_hop_path"}][:3]
            return {"fact_ids": ids}, {"usage": {"cost": 0}}
        def metadata(self):
            return {"model": "test"}
    result = GraphRAG(evidence_graph).answer("large language models", Selector())
    assert result["mode"] == "openrouter_slm"
    assert result["generation"] == "extractive_graph_facts"
    assert any(c["path_ids"] for c in result["claims"])
    assert all(c["source_ids"] for c in result["claims"])


def test_unknown_model_fact_id_cannot_appear_in_answer(evidence_graph):
    class BadSelector:
        def complete_json(self, *args, **kwargs):
            return {"fact_ids": ["F999"]}, {}
    result = GraphRAG(evidence_graph).answer("large language models", BadSelector())
    assert result["mode"] == "retrieval_only"
    assert "F999" not in result["answer"]


def test_entity_intersection_never_falls_back_silently(evidence_graph):
    result = GraphRAG(evidence_graph).retrieve("Jane Doe and John Smith large language models")
    assert not result["sources"]


def test_citation_validator_rejects_unknown_or_embedded_sources():
    context = {"sources": [{"id": "S1", "paper_id": "p1"}], "paths": [{"id": "P1", "paper_ids": ["p2"]}]}
    claims = [{"text": "x", "source_ids": ["S99"]}, {"text": "x", "source_ids": ["S1"], "path_ids": ["P1"]},
              {"text": "look at [S99]", "source_ids": ["S1"]}, {"text": "supported", "source_ids": ["S1"]}]
    assert validate_claims({"claims": claims}, context) == [{"text": "supported", "source_ids": ["S1"], "path_ids": []}]


def test_shortest_path_bounded_traversal(evidence_graph):
    engine = GraphRAG(evidence_graph)
    topic = concept_id("Topic", "large language models")
    assert engine.shortest_evidence_path(topic, "community:0", max_hops=3)["hops"] == 3
    assert engine.shortest_evidence_path(topic, "community:0", max_hops=1) is None


def test_trend_counts_distinct_papers_and_normalises_corpus(evidence_graph):
    result = topic_trends(evidence_graph, end_year=2025, window=1, min_recent=1)
    topic = result["topics"][0]
    assert topic["recent_papers"] == topic["baseline_papers"] == 1
    assert topic["recent_share"] == topic["baseline_share"] == 1
    assert topic["relative_growth"] == 0
    assert topic["status"] == "stable"


def test_emerging_topic_never_divides_by_zero(evidence_graph):
    topic = "topic:new"
    evidence_graph.add_node(topic, type="Topic", name="new topic")
    add_relation(evidence_graph, "paper:p3", topic, "ABOUT", ["p3"])
    row = next(r for r in topic_trends(evidence_graph, end_year=2025, window=1, min_recent=1)["topics"] if r["topic_id"] == topic)
    assert row["status"] == "emerging" and row["relative_growth"] is None


def test_quality_never_fabricates_semantic_accuracy_and_preserves_labels(evidence_graph, tmp_path):
    report = audit_graph(evidence_graph, tmp_path)
    assert report["semantic_precision"] is None
    path = tmp_path / "annotation_sample.csv"
    path.write_text("manually-labelled", encoding="utf-8")
    audit_graph(evidence_graph, tmp_path)
    assert path.read_text() == "manually-labelled"


def test_gold_recall_includes_missed_entities(evidence_graph, tmp_path):
    gold = {"paper_id": "p1", "status": "adjudicated", "entities": [
        {"type": "Topic", "name": "large language models"}, {"type": "Topic", "name": "graph mining"}],
        "relations": [{"relation": "ABOUT", "type": "Topic", "name": "large language models"}]}
    path = tmp_path / "gold.jsonl"
    path.write_text(json.dumps(gold))
    result = evaluate_gold(evidence_graph, path)
    assert result["entities_micro"]["recall"] == .5
    assert result["relations_micro"]["f1"] == 1


def test_no_gold_cannot_be_scored(tmp_path, evidence_graph):
    path = tmp_path / "gold.jsonl"
    path.write_text('{"status":"pending"}')
    with pytest.raises(ValueError, match="adjudicated"):
        evaluate_gold(evidence_graph, path)


class Response:
    status_code = 200
    headers = {}
    def __init__(self, value):
        self.value = value
    def json(self):
        return self.value
    def raise_for_status(self):
        pass


class FakeAPI:
    def __init__(self):
        self.posts = []
        self.price = "0"
    def get(self, *args, **kwargs):
        return Response({"data": [{"id": DEFAULT_MODEL, "pricing": {"prompt": self.price, "completion": self.price},
                                   "supported_parameters": ["response_format"]}]})
    def post(self, url, **kwargs):
        self.posts.append(kwargs)
        return Response({"model": DEFAULT_MODEL, "choices": [{"finish_reason": "stop", "message": {"content": '{"status":"ok"}'}}]})


def test_hosted_model_never_routes_to_paid_or_unknown_model():
    with pytest.raises(SLMError):
        OpenRouterSLM(model="qwen/qwen3-235b-a22b")
    with pytest.raises(SLMError):
        OpenRouterSLM(model="google/gemma-3-4b-it")


def test_api_request_json_model_and_free_price_cap():
    api = FakeAPI()
    client = OpenRouterSLM(api_key="test-secret", model=DEFAULT_MODEL, session=api)
    result, _ = client.complete_json("system", {"title": "Example"})
    assert result["status"] == "ok"
    body = api.posts[0]["json"]
    assert body["model"].endswith(":free")
    assert body["provider"]["max_price"] == {"prompt": 0, "completion": 0}
    assert api.posts[0]["allow_redirects"] is False


def test_model_with_changed_pricing_is_blocked_before_generation():
    api = FakeAPI()
    api.price = ".001"
    with pytest.raises(SLMError, match="miễn phí"):
        OpenRouterSLM(api_key="secret", model=DEFAULT_MODEL, session=api).complete_json("system", {})
    assert not api.posts


def test_key_is_not_sent_to_custom_endpoint():
    with pytest.raises(SLMError, match="Endpoint"):
        OpenRouterSLM(api_key="secret", base_url="https://example.com/api/v1")


def test_api_extraction_cache_invalidates_on_text_change(tmp_path):
    class Client:
        model = "test-model"
        calls = 0
        def complete_json(self, *args, **kwargs):
            self.calls += 1
            return {"entities": []}, {}
    client = Client()
    extract_paper("p1", {"title": "text"}, client, tmp_path)
    extract_paper("p1", {"title": "text"}, client, tmp_path)
    assert client.calls == 1
    extract_paper("p1", {"title": "new text"}, client, tmp_path)
    assert client.calls == 2


def test_visual_neighborhood_is_bounded_and_labels_escaped(evidence_graph):
    assert len(neighborhood(evidence_graph, "author:a", 3, max_nodes=4)) <= 4
    evidence_graph.nodes["author:a"]["name"] = 'Jane "unsafe" <test>'
    assert '\\"unsafe\\"' in graph_dot(evidence_graph, {"author:a"})


def test_complete_csv_to_analysis_kg_and_rag_pipeline(tmp_path):
    from research_graph.analytics import analyse
    root, output = tmp_path / "project", tmp_path / "results"
    authors = [{"authorId": "a", "name": "Jane Doe", "nPapers": "1"},
               {"authorId": "b", "name": "John Smith", "nPapers": "1"}]
    write_csv(root / "edges/authors.csv", authors)
    write_csv(root / "edges/organizations.csv", [{"rorId": "o", "name": "Test University", "country": "VN"}])
    write_csv(root / "edges/COAUTHOR_WITH.csv", [{"source": "a", "target": "b", "weight": "1", "evidence": "p1"}])
    write_csv(root / "edges/CITES.csv", [], ["source", "target", "weight"])
    write_csv(root / "data/dataset/papers_5000.csv", [{"arxiv_id": "p1", "title": "Graph Neural Networks for Link Prediction",
                "year": "2025", "tier": "B_title", "doi": "", "first_author": "Jane Doe"}])
    write_csv(root / "data/dataset/authorships.csv", [
        {"arxiv_id": "p1", "author_id": "a", "position": "0", "role": "first_author", "ror_ids": "o"},
        {"arxiv_id": "p1", "author_id": "b", "position": "1", "role": "last_author", "ror_ids": ""}])
    output.mkdir()
    analysis = analyse(root, output, sample_sources=None, random_graphs=0)
    assert analysis["community_count"] == 1
    graph = build_knowledge_graph(root, output)
    assert audit_graph(graph)["structural_checks_passed"]
    assert not graph.has_edge("author:b", "org:o")  # No historical-affiliation guessing.
    response = GraphRAG(graph).answer("graph neural networks")
    assert response["sources"][0]["paper_id"] == "p1"
    assert any(path["hops"] >= 3 for path in response["paths"])


def test_legacy_enrichment_no_longer_fabricates_topics_or_fields():
    import importlib
    legacy = importlib.import_module("17_enrich_neo4j_fields_topics")
    assert legacy.extract_nlp_topics_from_text("A completely unrelated title") == []
    assert legacy.map_categories_to_fields([], "Unspecified") == []
