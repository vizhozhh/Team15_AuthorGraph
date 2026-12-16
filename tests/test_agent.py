import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from eval_chatbot import Gold  # noqa: E402
from research_atlas.agent import ANSWER_SCHEMA, STEP_SCHEMA, Agent, AgentError  # noqa: E402
from research_atlas.chat import FocusChat  # noqa: E402


@pytest.fixture(scope="module")
def chat():
    return FocusChat(dense_search=False)


@pytest.fixture(scope="module")
def gold():
    return Gold()


class Scripted:
    """A model that plays back fixed steps, then a fixed answer; it records everything it was shown."""

    def __init__(self, steps, answer):
        self.steps, self.answer, self.seen = list(steps), answer, []

    def complete_json(self, system, payload, max_tokens=0, schema=None):
        self.seen.append((system, payload, schema))
        if schema is STEP_SCHEMA:
            return {"step": self.steps.pop(0)}, {"model": "scripted"}
        assert schema is ANSWER_SCHEMA
        return self.answer(payload) if callable(self.answer) else self.answer, {"model": "scripted"}


def step(op, thought="Làm bước này.", **args):
    return {"thought": thought, "op": op, "args": args}


GOOD_ANSWER = lambda payload: {  # noqa: E731
    "vietnamese": "Đã có kết quả truy vấn: " + payload["observations"][0]["kết quả"].split(":", 1)[-1][:60]}


def test_every_question_retrieves_passages_and_entities_before_the_model_acts(chat, gold):
    yu = gold.name_id("Philip S. Yu")
    model = Scripted([step("authors", coauthor_of=[yu], topics=["Graph Neural Networks"]), step("finish")], GOOD_ANSWER)
    result = chat.answer("Ai đồng tác giả với Philip S. Yu và cũng viết về Graph Neural Networks?", slm=model)
    first = model.seen[0][1]
    assert first["passages"] and first["passages"][0]["ref"] == "S1"                      # phase 2 always runs
    assert any(e["id"] == yu for e in first["entities"])                                   # entities linked with ids
    assert result["intent"] == "agent" and result["mode"] == "local_qwen" and result["status"] == "answered"
    assert [s["op"] for s in result["agent_trace"]] == ["authors", "finish"]
    assert result["sources"] and "reasoning" not in result


def test_tool_results_are_computed_by_code_and_shown_to_the_model_with_their_meaning(chat, gold):
    yu = gold.name_id("Philip S. Yu")
    model = Scripted([step("authors", coauthor_of=[yu], topics=["Graph Neural Networks"]), step("finish")], GOOD_ANSWER)
    chat.answer("Ai đồng tác giả với Philip S. Yu và cũng viết về Graph Neural Networks?", slm=model)
    observed = [s for s in model.seen if s[2] is STEP_SCHEMA][1][1]["history"][0]["observation"]
    assert "authors(coauthor_of=Philip S. Yu; topics=Graph Neural Networks)" in observed       # described in words
    best = gold.coauthors_on_topic(yu, "Graph Neural Networks")[0]
    assert f"{best[0]} ×{best[1]}" in observed


def test_invented_ids_and_bad_calls_come_back_as_errors_the_model_can_fix(chat, gold):
    model = Scripted([step("expand", ids=["author:invented"], relations=["COAUTHOR_WITH"], direction="both"),
                      step("finish")], GOOD_ANSWER)
    agent = Agent(chat, model)
    trace = agent.run("Ai là đồng tác giả?")
    assert "không có trong entities" in trace["steps"][0]["error"] and trace["outcome"][0] == "finish"
    assert "lỗi" in model.seen[1][1]["history"][0]


def test_repeating_the_same_call_is_stopped(chat, gold):
    yu = gold.name_id("Philip S. Yu")
    repeat = step("papers", author_ids=[yu])
    trace = Agent(chat, Scripted([repeat, repeat, step("finish")], GOOD_ANSWER)).run("Bài của Philip S. Yu?")
    assert "đã chạy rồi" in trace["steps"][1]["error"]


def test_running_out_of_steps_still_answers_from_the_evidence_gathered(chat, gold):
    yu = gold.name_id("Philip S. Yu")
    steps = [step("papers", author_ids=[yu]), step("rank", source_ref="s1", group_by="topic", top=3)]   # two steps with different results
    trace = Agent(chat, Scripted(steps, GOOD_ANSWER), max_steps=2).run("Bài của Philip S. Yu?")
    assert trace["outcome"][0] == "finish" and "hết số bước" in trace["outcome"][1]


def test_clarify_returns_the_homonyms_to_choose_from(chat):
    model = Scripted([step("clarify", message="Bạn muốn nói Wei Wang nào?")], GOOD_ANSWER)
    result = chat.answer("Wei Wang làm việc ở đâu?", slm=model)
    assert result["status"] == "clarify" and result["answer"].startswith("Bạn muốn nói")
    assert len([c for c in result["choices"] if c["label"] == "Wei Wang"]) >= 3


def test_refusal_is_not_a_guess(chat):
    result = chat.answer("Ai là tổng thống Mỹ?", slm=Scripted([step("refuse", message="Ngoài phạm vi dữ liệu.")], GOOD_ANSWER))
    assert result["intent"] == "out_of_domain" and result["status"] != "answered"


@pytest.mark.parametrize("bad", [
    {"vietnamese": "Có 99999 tác giả."},                                  # invented figure
    {"vietnamese": "Theo Albert Einstein thì có nhiều tác giả."},          # invented name
    {"vietnamese": "   "},                                                  # empty
])
def test_an_ungrounded_answer_is_rejected_after_one_repair_round(chat, gold, bad):
    model = Scripted([step("corpus_stats"), step("finish")], bad)
    with pytest.raises(AgentError):
        agent = Agent(chat, model)
        trace = agent.run("Có bao nhiêu tác giả?")
        agent.answer(trace)
    assert sum(1 for s in model.seen if s[2] is ANSWER_SCHEMA) == 2                      # tried, told why, tried again


def test_the_agent_falls_back_to_the_router_when_the_model_breaks(chat):
    class Broken:
        def complete_json(self, *a, **k):
            from research_atlas.slm import SLMError
            raise SLMError("offline")
    result = chat.answer("Có bao nhiêu bài trong tập dữ liệu?", slm=Broken())
    assert result["intent"] == "corpus_count" and "3.155" in result["answer"] and chat.agent_error


def test_step_schema_gives_each_tool_only_its_own_arguments():
    variants = {v["properties"]["op"]["enum"][0]: v["properties"]["args"]["properties"].keys()
                for v in STEP_SCHEMA["properties"]["step"]["anyOf"]}
    assert set(variants["count"]) == {"source_ref"} and not variants["finish"] and "coauthor_of" in variants["authors"]
    assert {"expand", "connect", "shared"} <= set(variants) and "neighbors" not in variants and "path" not in variants
    assert {"expand", "connect", "shared"} <= set(variants) and "neighbors" not in variants and "path" not in variants
    assert len(json.dumps(STEP_SCHEMA)) < 9000


def test_reasoning_graph_tags_every_element_with_its_step_and_keeps_its_evidence(chat, gold):
    from research_atlas.evidence_graph import evidence_graphs, graph_html
    yu = gold.name_id("Philip S. Yu")
    model = Scripted([step("papers", author_ids=[yu], topics=["Graph Neural Networks"]), step("rank", source_ref="s1", group_by="author", top=3),
                      step("finish")], GOOD_ANSWER)
    result = chat.answer("Philip S. Yu viết về GNN cùng ai?", slm=model)
    json.dumps(result)                                                  # saved inside chat sessions
    graph = evidence_graphs(result, chat.data)[0]
    assert [s["n"] for s in graph.steps] == [1, 2, 3] and graph.layout == "force"
    assert {n["step"] for n in graph.nodes.values()} == {1, 2}          # finish draws nothing
    sets = [n for n in graph.nodes.values() if n["id"].startswith("set:")]
    assert sets[0]["label"] == f'{len(gold.by_author[yu] & gold.topic_papers["Graph Neural Networks"])} bài'
    feeding = [e for e in graph.edges if e["to"] == "set:1" and e["relation"] == "QUERY"]
    assert feeding and all(e["paper_ids"] for e in feeding) and graph.basis
    ranked = [e for e in graph.edges if e["to"] == "set:2"]
    assert any(e["label"].startswith("×") for e in ranked)              # top rows carry their counts
    html = graph_html(graph, result["sources"], basis=[])
    assert '"layout": "force"' in html and '"steps"' in html and "stepbar" in html


def test_value_only_steps_still_appear_on_the_graph(chat):
    from research_atlas.evidence_graph import evidence_graphs
    result = chat.answer("Có bao nhiêu tác giả?", slm=Scripted([step("corpus_stats"), step("finish")], GOOD_ANSWER))
    graph = evidence_graphs(result, chat.data)[0]
    assert any(n["kind"] == "metric" and "tác giả" in n["label"] for n in graph.nodes.values())


def test_shared_organization_question_draws_both_authors_joined_to_the_organization(chat, gold):
    from research_atlas.evidence_graph import evidence_graphs
    tang, faloutsos = gold.name_id("Jiliang Tang"), gold.name_id("Christos Faloutsos")
    model = Scripted([step("shared", ids=[tang, faloutsos], via="AFFILIATED_WITH"), step("finish")], GOOD_ANSWER)
    result = chat.answer("Jiliang Tang và Christos Faloutsos có cùng cơ quan không?", slm=model)
    graph = evidence_graphs(result, chat.data)[0]
    orgs = [n for n in graph.nodes.values() if n["kind"] == "org"]
    assert len(orgs) == 1 and orgs[0]["label"] == "Amazon (United States)"
    ends = {e["from"] for e in graph.edges if e["to"] == orgs[0]["id"] and e["relation"] == "AFFILIATED_WITH"}
    assert ends == {f"author:{tang}", f"author:{faloutsos}"}
    assert all(e["proofs"] and e["source_ref"] for e in graph.edges if not e.get("inferred"))   # real edges carry their evidence
    assert all(e["relation"] == "SAME_ORG" for e in graph.edges if e.get("inferred"))


def test_no_shared_organization_is_drawn_as_an_explicit_empty_result(chat, gold):
    from research_atlas.evidence_graph import evidence_graphs
    yu, xiong = gold.name_id("Philip S. Yu"), gold.name_id("Hui Xiong")
    result = chat.answer("Philip S. Yu và Hui Xiong có cùng cơ quan không?",
                         slm=Scripted([step("shared", ids=[yu, xiong], via="AFFILIATED_WITH"), step("finish")], GOOD_ANSWER))
    graph = evidence_graphs(result, chat.data)[0]
    assert any("Không có cơ quan chung" in n["label"] for n in graph.nodes.values())



def test_connect_draws_routes_whose_edges_carry_their_relation_types(chat, gold):
    from research_atlas.evidence_graph import evidence_graphs
    yu, xiong = gold.name_id("Philip S. Yu"), gold.name_id("Hui Xiong")
    result = chat.answer("Philip S. Yu và Hui Xiong có quan hệ gì?",
                         slm=Scripted([step("connect", a=yu, b=xiong), step("finish")], GOOD_ANSWER))
    graph = evidence_graphs(result, chat.data)[0]
    relations = {e["relation"] for e in graph.edges}
    assert len(relations) >= 2 and {"CO_CITED", "COAUTHOR_WITH"} & relations
    assert all(e["label"] and e["relation"] in e["label"] or e["label"] for e in graph.edges)
    assert {n["id"] for n in graph.nodes.values()} >= {f"author:{yu}"[len("author:"):] and f"author:{yu}", f"author:{xiong}"}
    assert any(e["relation"] == "COLLABORATES_WITH" or e["relation"] == "AFFILIATED_WITH" for e in graph.edges) or "CO_CITED" in relations


def test_the_prompt_lists_only_the_relations_the_agent_may_use_and_the_schema_accepts_them_all():
    from research_atlas.agent import SYSTEM
    from research_atlas.relation_graph import EXCLUDED, RELATIONS
    assert len(RELATIONS) == 12 and all(name in SYSTEM for name in RELATIONS)
    assert not any(name in SYSTEM for name in EXCLUDED)          # excluded relations never reach the model
    variants = {x["properties"]["op"]["enum"][0]: x["properties"]["args"]["properties"]
                for x in STEP_SCHEMA["properties"]["step"]["anyOf"]}
    assert set(variants["expand"]["relations"]["items"]["enum"]) == set(RELATIONS)
    assert set(variants["shared"]["via"]["enum"]) == set(RELATIONS) | {"TOPIC"}
    assert {"BASED_IN", "PUBLISHED_IN", "AFFILIATED_WITH"} <= set(RELATIONS)


def test_connect_draws_routes_whose_edges_carry_their_relation_types(chat, gold):
    from research_atlas.evidence_graph import evidence_graphs
    from research_atlas.relation_graph import RELATIONS
    a, b = gold.name_id("Jian-Yun Nie"), gold.name_id("Chenyang Wang")
    result = chat.answer("Jian-Yun Nie và Chenyang Wang có quan hệ gì?", slm=Scripted([step("connect", a=a, b=b), step("finish")], GOOD_ANSWER))
    graph = evidence_graphs(result, chat.data)[0]
    real = [e for e in graph.edges if not e.get("inferred")]
    relations = {e["relation"] for e in real}
    assert len(relations) >= 2 and "COAUTHOR_WITH" in relations and relations <= set(RELATIONS) | {"CITES_PAPER"}
    assert all(e["label"] == e["relation"].replace("CITES_PAPER", "CITES") for e in real)   # real edges show the relation's own name
    inferred = [e for e in graph.edges if e.get("inferred")]
    names = [e["relation"] for e in inferred]
    assert inferred and len(names) == len(set(names))                  # one dashed edge per kind of inference
    assert not any(e["relation"] in RELATIONS for e in inferred)      # never a stored relation
    for e in inferred:
        assert {e["from"], e["to"]} == {f"author:{a}", f"author:{b}"} and "Không có nghĩa là" in e["detail"]
    shared = [e for e in inferred if e["relation"] == "SHARES_COAUTHOR"]
    assert all(e["label"].startswith("chung đồng tác giả:") for e in shared)


def test_no_inferred_edge_when_the_two_authors_are_direct_coauthors(chat, gold):
    from research_atlas.evidence_graph import evidence_graphs
    a, b = gold.name_id("Jian-Yun Nie"), gold.name_id("Weizhi Ma")
    result = chat.answer("Jian-Yun Nie và Weizhi Ma có quan hệ gì?", slm=Scripted([step("connect", a=a, b=b), step("finish")], GOOD_ANSWER))
    graph = evidence_graphs(result, chat.data)[0]
    assert not any(e.get("inferred") for e in graph.edges)


def test_the_answer_prompt_forbids_calling_a_shared_coauthor_a_collaboration():
    from research_atlas.agent import ANSWER_SYSTEM
    assert "chưa có bài viết chung" in ANSWER_SYSTEM and "KHÔNG nói họ quen biết" in ANSWER_SYSTEM


def test_relations_without_a_paper_do_not_break_source_selection(chat, gold):
    from research_atlas.evidence_graph import evidence_graphs
    tsinghua = next(o for o, n in gold.orgs.items() if n == "Tsinghua University")
    result = chat.answer("Tsinghua University ở nước nào?", slm=Scripted([step("expand", ids=[tsinghua], relations=["BASED_IN"]), step("finish")], GOOD_ANSWER))
    assert result["intent"] == "agent" and result["status"] == "answered"
    graph = evidence_graphs(result, chat.data)[0]
    assert {n["kind"] for n in graph.nodes.values()} == {"org", "country"}
    assert [e["label"] for e in graph.edges] == ["BASED_IN"]


def test_an_edge_reused_by_a_later_step_is_drawn_once(chat, gold):
    from research_atlas.evidence_graph import evidence_graphs
    tsinghua = next(o for o, n in gold.orgs.items() if n == "Tsinghua University")
    model = Scripted([step("expand", ids=[tsinghua], relations=["COLLABORATES_WITH"]),
                      step("expand", source_ref="s1", relations=["BASED_IN"], direction="out"),
                      step("expand", source_ref="s1", relations=["BASED_IN"], direction="both"), step("finish")], GOOD_ANSWER)
    graph = evidence_graphs(chat.answer("Cơ quan hợp tác với Tsinghua ở nước nào?", slm=model), chat.data)[0]
    triples = [(e["from"], e["to"], e["relation"]) for e in graph.edges]
    assert len(triples) == len(set(triples))


def test_a_reference_to_an_earlier_step_is_not_drawn_as_an_entity(chat, gold):
    from research_atlas.evidence_graph import evidence_graphs
    tsinghua = next(o for o, n in gold.orgs.items() if n == "Tsinghua University")
    model = Scripted([step("expand", ids=[tsinghua], relations=["COLLABORATES_WITH"]),
                      step("expand", ids=["s1"], relations=["BASED_IN"], direction="out"), step("finish")], GOOD_ANSWER)
    graph = evidence_graphs(chat.answer("Đối tác của Tsinghua ở nước nào?", slm=model), chat.data)[0]
    assert not any(n["label"] in ("s1", "S1") for n in graph.nodes.values())


def test_the_verification_tab_renders_agent_graphs_with_paper_less_edges_and_extra_sources(chat, gold, tmp_path, monkeypatch):
    """The Streamlit page must not crash on edges without a source_ref or with an R# source (regression for KeyError 'R1')."""
    from research_atlas.evidence_graph import evidence_graphs
    tsinghua = next(o for o, n in gold.orgs.items() if n == "Tsinghua University")
    yu, xiong = gold.name_id("Philip S. Yu"), gold.name_id("Hui Xiong")
    for steps, question in (([step("expand", ids=[tsinghua], relations=["BASED_IN"]), step("finish")], "Tsinghua ở nước nào?"),
                            ([step("connect", a=yu, b=xiong), step("finish")], "Yu và Xiong liên hệ gì?")):
        result = chat.answer(question, slm=Scripted(steps, GOOD_ANSWER))
        graph = evidence_graphs(result, chat.data)[0]
        lookup = {s["source_ref"] for s in [*result["sources"], *graph.sources]}
        for edge in graph.edges:
            assert edge.get("source_ref") is None or edge["source_ref"] in lookup, edge["source_ref"]


def test_a_repeated_or_empty_step_stops_the_loop_instead_of_filling_the_run(chat, gold):
    tsinghua = next(o for o, n in gold.orgs.items() if n == "Tsinghua University")
    same = step("expand", ids=[tsinghua], relations=["COLLABORATES_WITH"])
    again = step("expand", ids=[tsinghua], relations=["COLLABORATES_WITH"], top=10)       # different arguments, identical result
    trace = Agent(chat, Scripted([same, again, same, same, same, same], GOOD_ANSWER)).run("Đối tác của Tsinghua?")
    assert "giống hệt" in trace["steps"][1]["error"]
    assert len(trace["steps"]) <= 4 and trace["outcome"][0] == "finish"


def test_a_step_that_reuses_an_edge_is_marked_on_it_so_playback_shows_the_reuse(chat, gold):
    from research_atlas.evidence_graph import evidence_graphs
    tsinghua = next(o for o, n in gold.orgs.items() if n == "Tsinghua University")
    model = Scripted([step("expand", ids=[tsinghua], relations=["COLLABORATES_WITH"]),
                      step("expand", ids=[tsinghua], relations=["COLLABORATES_WITH", "BASED_IN"]), step("finish")], GOOD_ANSWER)
    graph = evidence_graphs(chat.answer("Đối tác của Tsinghua?", slm=model), chat.data)[0]
    reused = [e for e in graph.edges if e["relation"] == "COLLABORATES_WITH"]
    assert reused and all(set(e.get("steps", [e["step"]])) >= {1} for e in reused)
    assert any(2 in e.get("steps", []) for e in reused)


def test_a_narrow_connect_that_finds_nothing_is_widened_instead_of_reporting_no_relation(chat, gold):
    from research_atlas.evidence_graph import evidence_graphs
    a, b = gold.name_id("Jian-Yun Nie"), gold.name_id("Chenyang Wang")
    narrow = step("connect", a=a, b=b, relations=["COAUTHOR_WITH"], max_hops=1)      # what the 9B model really asked for
    result = chat.answer("Mối liên hệ giữa Jian-Yun Nie và Chenyang Wang?", slm=Scripted([narrow, step("finish")], GOOD_ANSWER))
    record = result["agent_trace"][0]
    assert record["total"] >= 1 and "tìm rộng hơn" in record["observation"]
    graph = evidence_graphs(result, chat.data)[0]
    assert any(e.get("inferred") for e in graph.edges) and any(e["relation"] == "COAUTHOR_WITH" for e in graph.edges)


def test_through_papers_answers_two_hop_questions_with_the_papers_as_the_unnamed_middle(chat, gold):
    from research_atlas.evidence_graph import evidence_graphs
    result = chat.answer("Với bài toán node classification, các bài áp dụng phương pháp gì?",
                         slm=Scripted([step("search_text", query="node classification"),
                                       step("through_papers", source_ref="s1", target="method"), step("finish")], GOOD_ANSWER))
    assert [s["op"] for s in result["agent_trace"]] == ["search_text", "through_papers", "finish"]
    assert not result["agent_trace"][1].get("error") and result["agent_trace"][1]["total"] > 0
    graph = evidence_graphs(result, chat.data)[0]
    assert "MENTIONS_METHOD" in {e["relation"] for e in graph.edges}


def test_a_step_may_refer_to_an_earlier_result_through_ids(chat, gold):
    yu = gold.name_id("Philip S. Yu")
    trace = Agent(chat, Scripted([step("papers", author_ids=[yu]), step("rank", source_ref="s1", group_by="topic", top=2),
                                  step("through_papers", ids=["s1"], target="topic"), step("finish")], GOOD_ANSWER)).run("Bài của Philip S. Yu?")
    assert trace["steps"][2].get("error") is None and trace["steps"][2]["total"] > 0


def test_a_list_question_keeps_every_paper_for_the_papers_tab(chat, gold):
    yu = gold.name_id("Philip S. Yu")
    result = chat.answer("Philip S. Yu công bố những bài nào?", slm=Scripted([step("papers", author_ids=[yu]), step("finish")], GOOD_ANSWER))
    assert len(result["paper_basis"]) == len(gold.by_author[yu]) and len(result["sources"]) <= 20


def test_a_papers_step_draws_each_paper_with_its_own_authored_edge(chat, gold):
    from research_atlas.evidence_graph import evidence_graphs
    yu = gold.name_id("Philip S. Yu")
    result = chat.answer("Philip S. Yu công bố những bài nào?", slm=Scripted([step("papers", author_ids=[yu]), step("finish")], GOOD_ANSWER))
    graph = evidence_graphs(result, chat.data)[0]
    assert {e["relation"] for e in graph.edges} == {"AUTHORED"} and len(graph.edges) > 10
    assert not any(n["id"].startswith("set:") for n in graph.nodes.values()) and "QUERY" not in {e["relation"] for e in graph.edges}


def test_a_list_answer_always_carries_every_paper(chat, gold):
    yu = gold.name_id("Philip S. Yu")
    result = chat.answer("Philip S. Yu công bố những bài nào?", slm=Scripted([step("papers", author_ids=[yu]), step("finish")], lambda p: {"vietnamese": "Có các bài sau."}))
    n = len(gold.by_author[yu])
    assert f"danh sách đầy đủ {n} bài" in result["answer"] and result["answer"].count("\n- ") == n


def test_within_must_be_a_paper_result_and_clarify_graphs_have_source_refs(chat, gold):
    from research_atlas.evidence_graph import overview_graph
    trace = Agent(chat, Scripted([step("authors", topics=["Graph Neural Networks"], top=3), step("papers", within="s1"), step("finish")], GOOD_ANSWER)).run("x")
    assert "bài báo" in trace["steps"][1]["error"]
    pid = next(iter(gold.by_author[gold.name_id("Philip S. Yu")]))
    assert overview_graph({"sources": [{"paper_id": pid, "title": "t"}]}, chat.data).edges


def test_every_graph_labels_edges_with_the_relation_identifier(chat, gold):
    from research_atlas.evidence_graph import overview_graph, graph_from_dict, graph_to_dict
    pid = next(iter(gold.by_author[gold.name_id("Philip S. Yu")]))
    graph = overview_graph({"sources": [{"paper_id": pid, "title": "t", "source_ref": "S1"}]}, chat.data)
    assert {e["label"] for e in graph.edges} <= {"AUTHORED", "HAS_TOPIC"} and "E1" not in {e["label"] for e in graph.edges}
    old = graph_to_dict(graph); old["edges"][0]["label"] = "Viết bài"            # a session saved before the rename
    assert graph_from_dict(old).edges[0]["label"] == old["edges"][0]["relation"]
