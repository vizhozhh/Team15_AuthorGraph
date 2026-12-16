"""Reproducible Vietnamese development benchmark with metadata-derived references."""
from collections import Counter
from itertools import combinations
import json
import math
import random
import statistics
from time import perf_counter

import networkx as nx

from .common import sha256, write_json
from .lexical import BM25
from .slm import LocalOllamaSLM, SLMError
from .common import normalise
from .corpus import REPORTS, VIEW
from .search_data import FocusCorpus

K = 8
SEED = 3155
ARMS = ("bm25", "bm25_graph")
CONTENT_CASES = [
    ("1603.02754", "Bài nào giới thiệu XGBoost với thuật toán tree boosting xử lý dữ liệu thưa?"),
    ("2010.03250", "Tìm bài về cách tự động chọn cấu trúc truyền thông tin giữa các loại nút của một đồ thị không đồng nhất."),
    ("2307.00077", "Công trình nào điều chỉnh thiên lệch theo bậc trong social graph để phát hiện tin giả? Dùng từ khóa degree-corrected fake news."),
    ("2411.11641", "Tìm công trình dùng biểu diễn ẩn liên tục để tìm bất thường trong chuỗi thời gian. Từ khóa implicit neural representations."),
    ("2206.12327", "Có bài nào dựa trên biến phân tự mã hóa để lần ngược nguồn khởi đầu của quá trình lan truyền trên mạng?"),
    ("2406.09021", "Tìm bài dùng knowledge distillation để tăng sự đa dạng của hệ gợi ý, tức diversified recommendation."),
]


class Corpus(FocusCorpus):
    def cases(self):
        rng = random.Random(SEED)
        records = []
        for kind, index, names, template in [
            ("author", self.authors_by_year, self.names, "Trong năm {year}, hãy nêu một bài do {name} đồng tác giả."),
            ("organization", self.orgs_by_year, self.organizations, "Trong năm {year}, hãy nêu một bài có cơ quan {name} trong affiliation."),
        ]:
            multiplicity = Counter(normalise(n) for n in names.values() if n)
            pool = [(identity, year) for (identity, year), ids in sorted(index.items())
                    if 2 <= len(ids) <= K and names.get(identity) and multiplicity[normalise(names[identity])] == 1]
            for identity, year in rng.sample(pool, 6):
                records.append({"kind": kind, "key": [identity, year], "year": year,
                                "question": template.format(name=names[identity], year=year),
                                "gold_groups": [sorted(index[identity, year])]})
        pool = sorted((topic, venue, year) for (topic, venue, year), ids in self.topics_by_venue_year.items()
                      if venue and 2 <= len(ids) <= K)
        for topic, venue, year in rng.sample(pool, 6):
            records.append({"kind": "topic", "key": [topic, venue, year], "venue": venue, "year": year,
                            "question": f"Tìm một bài thuộc {venue} trong năm dữ liệu {year} có chủ đề {topic}.",
                            "gold_groups": [sorted(self.topics_by_venue_year[topic, venue, year])]})
        pool = sorted(p for p, ids in self.cited_by.items() if 2 <= len(ids) <= K)
        negative = sorted(p for p in self.papers if not self.cited_by[p])
        for kind, sample in [("citation", rng.sample(pool, 8)), ("no_citation", rng.sample(negative, 4))]:
            for target in sample:
                title = self.papers[target]["title"]
                records.append({"kind": kind, "key": [target],
                                "question": f'Trong tập 3.155 bài, hãy nêu một bài đã trích dẫn công trình "{title}".',
                                "gold_groups": [sorted(self.cited_by[target])] if kind == "citation" else []})

        name_counts = Counter(normalise(n) for n in self.names.values() if n)
        candidates = {}
        bridges = sorted(self.graph)
        rng.shuffle(bridges)
        for bridge in bridges:
            neighbors = sorted(self.graph[bridge])
            if not 2 <= len(neighbors) <= 15 or not self.names.get(bridge):
                continue
            for a, b in combinations(neighbors, 2):
                if not self.names.get(a) or not self.names.get(b) or self.graph.has_edge(a, b):
                    continue
                if any(name_counts[normalise(self.names[v])] != 1 for v in (a, b, bridge)):
                    continue
                if set(self.graph[a]) & set(self.graph[b]) == {bridge}:
                    candidates[a, b] = bridge
            if len(candidates) >= 300:
                break
        for a, b in rng.sample(sorted(candidates), 8):
            bridge = candidates[a, b]
            records.append({"kind": "two_hop", "key": [a, b],
                            "question": f"Ai là đồng tác giả trung gian nối {self.names[a]} và {self.names[b]} "
                                        "qua đúng hai cạnh đồng tác giả? Hãy đưa một bài cho mỗi cạnh.",
                            "gold_groups": [self.graph[a][bridge]["paper_ids"], self.graph[bridge][b]["paper_ids"]],
                            "expected_bridge": self.names[bridge]})
        for arxiv, question in CONTENT_CASES:
            identity = "paper:arxiv:" + arxiv
            if identity not in self.papers:
                raise ValueError(f"Missing reference paper for a content question: {identity}")
            records.append({"kind": "content", "question": question, "gold_groups": [[identity]],
                            "reference_non_exhaustive": True})
        return [{"id": f"Q{i:02d}", **row} for i, row in enumerate(records, 1)]

    def graph_groups(self, case):
        kind = case["kind"]
        key = tuple(case["key"])
        if kind == "author":
            return [self.authors_by_year[key]]
        if kind == "organization":
            return [self.orgs_by_year[key]]
        if kind == "topic":
            return [self.topics_by_venue_year[key]]
        if kind in {"citation", "no_citation"}:
            return [self.cited_by[key[0]]]
        a, b = key
        paths = sorted(set(self.graph[a]) & set(self.graph[b]))
        if not paths:
            return []
        bridge = paths[0]
        return [self.graph[a][bridge]["paper_ids"], self.graph[bridge][b]["paper_ids"]]

    def evidence_card(self, identity, case):
        paper = self.papers[identity]
        names = sorted({self.names[a] for a in self.byline[identity] if self.names.get(a)})
        if case["kind"] == "organization":
            org = case["key"][0]
            orgs = [self.organizations[org]] if org in self.paper_orgs[identity] else []
        else:
            orgs = sorted({self.organizations[o] for o in self.paper_orgs[identity] if self.organizations.get(o)})[:5]
        cited_target = case["key"][0] if case["kind"] in {"citation", "no_citation"} else None
        return {"paper_id": identity, "title": paper["title"], "year": paper["year"], "venue": paper["venue"],
                "authors": names, "organizations": orgs, "topics": sorted(self.paper_topics[identity]),
                "cites_queried_work": cited_target in self.references[identity] if cited_target else None,
                "abstract_excerpt": (paper["abstract"] or "")[:260]}


def summary(rows):
    output = {}
    for arm in ARMS:
        metrics = [r["metrics"][arm] for r in rows]
        positive = [m for m in metrics if m["answerable"]]
        exhaustive = [m for m in positive if m["recall"] is not None]
        times = sorted(m["milliseconds"] for m in metrics)
        output[arm] = {
            "positive_count": len(positive),
            "negative_count": len(metrics) - len(positive),
            "hit_at_8": statistics.mean(m["hit"] for m in positive) if positive else None,
            "mrr_at_8": statistics.mean(m["rr"] for m in positive) if positive else None,
            "recall_at_8": statistics.mean(m["recall"] for m in exhaustive) if exhaustive else None,
            "all_support_groups_at_8": sum(m["all_support_groups"] for m in positive),
            "correct_abstentions": sum(m["empty"] for m in metrics if not m["answerable"]),
            "median_ms": statistics.median(times),
            "p95_ms": times[math.ceil(.95 * len(times)) - 1],
        }
    return output


def retrieval():
    corpus = Corpus()
    index = BM25(corpus.documents)
    rows = []
    for case in corpus.cases():
        started = perf_counter()
        scores = index.search(case["question"])
        allowed = [paper for paper in scores if (not case.get("year") or corpus.papers[paper]["year"] == case["year"])
                   and (not case.get("venue") or corpus.papers[paper]["venue"] == case["venue"])]
        rank = lambda p: (-scores.get(p, 0), p)
        baseline = sorted(allowed, key=rank)[:K]
        lexical_time = perf_counter() - started
        started = perf_counter()
        if case["kind"] == "content":
            neighbors = Counter()
            for i, paper in enumerate(baseline[:4]):
                links = corpus.references[paper] | corpus.cited_by[paper]
                for neighbor in links:
                    if neighbor not in baseline[:4] and neighbor in scores:
                        neighbors[neighbor] += 1 / (i + 1)
            graph_ranked = sorted(neighbors, key=lambda p: (-neighbors[p], *rank(p)))
            hybrid = list(dict.fromkeys(baseline[:4] + graph_ranked[:4] + baseline[4:]))[:K]
        else:
            groups = [sorted(group, key=rank) for group in corpus.graph_groups(case)]
            hybrid = []
            for bundle in zip_longest_groups(groups):
                for identity in bundle:
                    if identity not in hybrid and len(hybrid) < K:
                        hybrid.append(identity)
        graph_time = lexical_time + perf_counter() - started
        gold = set().union(*map(set, case["gold_groups"]))
        metrics = {}
        for arm, ids, elapsed in [("bm25", baseline, lexical_time), ("bm25_graph", hybrid, graph_time)]:
            overlap = gold.intersection(ids)
            rank_of_first = next((i for i, p in enumerate(ids, 1) if p in gold), None)
            metrics[arm] = {"paper_ids": ids, "hit": bool(overlap), "rr": 1 / rank_of_first if rank_of_first else 0,
                            "answerable": bool(gold),
                            "recall": len(overlap) / len(gold) if gold and not case.get("reference_non_exhaustive") else None,
                            "all_support_groups": bool(gold) and all(set(g) & set(ids) for g in case["gold_groups"]),
                            "empty": not ids, "milliseconds": 1000 * elapsed}
        rows.append({**case, "metrics": metrics})
    report = {"status": "completed", "view_sha256": sha256(VIEW / "manifest.json"), "questions": len(rows), "k": K,
              "reference_policy": "Structural tasks use closed-corpus metadata with given intent and anchor IDs. Content questions use fixed descriptions based on abstracts of known papers, with no ID given to either arm and non-exhaustive reference relevance.",
              "structured": summary([r for r in rows if r["kind"] != "content"]),
              "content": summary([r for r in rows if r["kind"] == "content"]),
              "by_kind": {kind: summary([r for r in rows if r["kind"] == kind]) for kind in sorted({r["kind"] for r in rows})},
              "cases": rows}
    write_json(REPORTS / "retrieval.json", report)
    return {k: v for k, v in report.items() if k != "cases"}


def zip_longest_groups(groups):
    for index in range(min(K, max(map(len, groups), default=0))):
        yield [group[index] for group in groups if index < len(group)]


SYSTEM = """Trả lời bằng tiếng Việt, chỉ theo bằng chứng trong dữ liệu cung cấp.
Với yêu cầu nêu một bài, chọn đúng một ID bài từ dữ liệu. Với yêu cầu đường hai hop,
mỗi cạnh cần một ID bài và hai bài phải có tác giả trung gian chung.
Nếu thiếu bằng chứng trực tiếp, đặt abstain=true và paper_ids=[].
Với câu hỏi về trích dẫn, chỉ dùng bài có cites_queried_work=true.
Trả JSON gồm answer (tóm tắt tối đa hai câu), paper_ids, abstain."""
SCHEMA = {"type": "object", "properties": {
    "answer": {"type": "string"},
    "paper_ids": {"type": "array", "items": {"type": "string"}, "maxItems": 2},
    "abstain": {"type": "boolean"},
}, "required": ["answer", "paper_ids", "abstain"], "additionalProperties": False}


def local_qwen(model):
    corpus = Corpus()
    lexical = json.loads((REPORTS / "retrieval.json").read_text(encoding="utf-8"))
    if lexical["view_sha256"] != sha256(VIEW / "manifest.json"):
        raise ValueError("Retrieval results are stale")
    # Freeze a balanced subset before any model execution.
    limits = {"author": 2, "organization": 2, "topic": 2, "citation": 3, "two_hop": 3, "no_citation": 4, "content": 2}
    counts = Counter()
    cases = []
    for case in lexical["cases"]:
        counts[case["kind"]] += 1
        if counts[case["kind"]] <= limits[case["kind"]]:
            cases.append(case)
    client = LocalOllamaSLM(model=model)
    metadata = client.check_available()
    client.complete_json(SYSTEM, {"question": "Không có nguồn. Có thể trả lời không?", "evidence": []},
                         max_tokens=200, schema=SCHEMA)
    print(f"Warm model: {model}, {len(cases)} paired queries", flush=True)
    results = []
    out = REPORTS / f"qwen_{model.replace(':', '_')}.json"
    for i, case in enumerate(cases):
        gold = [set(group) for group in case["gold_groups"]]
        valid = set().union(*gold)
        arms = ARMS if i % 2 == 0 else tuple(reversed(ARMS))
        for arm in arms:
            available = case["metrics"][arm]["paper_ids"]
            cards = [corpus.evidence_card(p, case) for p in available]
            started = perf_counter()
            try:
                answer, usage = client.complete_json(SYSTEM, {"question": case["question"], "evidence": cards},
                                                     max_tokens=350, schema=SCHEMA)
                ids = answer["paper_ids"]
                abstained = answer["abstain"]
                valid_sources = len(set(ids)) == len(ids) and set(ids).issubset(available)
                count_ok = len(ids) == (2 if case["kind"] == "two_hop" else 1)
                success = (not abstained and valid_sources and count_ok and set(ids) <= valid
                           and all(group.intersection(ids) for group in gold)) if gold else (abstained and not ids)
                row = {"response": answer, "usage": usage, "valid_source_ids": valid_sources, "correct_evidence": bool(success)}
            except (SLMError, KeyError, TypeError) as exc:
                row = {"error": str(exc), "valid_source_ids": False, "correct_evidence": False}
            results.append({"case": case["id"], "kind": case["kind"], "arm": arm, "papers_sent": available,
                            "model_ms": (perf_counter() - started) * 1000, **row})
            write_json(out, {"status": "running", "model": metadata, "results": results})
            print(case["id"], arm, row["correct_evidence"], flush=True)
    summary = {}
    for arm in ARMS:
        rows = [r for r in results if r["arm"] == arm]
        successful_calls = [r for r in rows if "response" in r]
        summary[arm] = {"correct_evidence": sum(r["correct_evidence"] for r in rows), "cases": len(rows),
                        "valid_source_ids": sum(r["valid_source_ids"] for r in rows),
                        "median_warm_model_ms": statistics.median(r["model_ms"] for r in successful_calls) if successful_calls else None,
                        "errors": len(rows) - len(successful_calls),
                        "by_kind": {kind: {"correct": sum(r["correct_evidence"] for r in rows if r["kind"] == kind),
                                           "count": sum(r["kind"] == kind for r in rows)} for kind in limits}}
    report = {"status": "completed", "view_sha256": lexical["view_sha256"], "retrieval_report_sha256": sha256(REPORTS / "retrieval.json"),
              "model": metadata, "scoring": "Exact paper IDs, abstention and coverage of required support groups. Free text requires human review.",
              "summary": summary, "results": results}
    write_json(out, report)
    return {k: v for k, v in report.items() if k != "results"}


def score_support():
    """Distinguish valid supporting evidence from adherence to the requested count."""
    retrieval_path = REPORTS / "retrieval.json"
    retrieval_report = json.loads(retrieval_path.read_text(encoding="utf-8"))
    cases = {case["id"]: case for case in retrieval_report["cases"]}
    output = {}
    for path in sorted(REPORTS.glob("qwen_qwen*.json")):
        report = json.loads(path.read_text(encoding="utf-8"))
        if report["status"] != "completed":
            continue
        if report["retrieval_report_sha256"] != sha256(retrieval_path):
            raise ValueError(f"Stale model run: {path.name}")
        counts = {arm: Counter() for arm in ARMS}
        for row in report["results"]:
            case = cases[row["case"]]
            counter = counts[row["arm"]]
            counter["cases"] += 1
            counter["strict_evidence_and_count"] += int(row["correct_evidence"])
            response = row.get("response")
            if response is None:
                counter["errors"] += 1
                continue
            ids = set(response["paper_ids"])
            groups = list(map(set, case["gold_groups"]))
            gold = set().union(*groups)
            if groups:
                supported = (not response["abstain"] and ids and row["valid_source_ids"]
                             and ids <= gold and all(ids & g for g in groups))
            else:
                supported = response["abstain"] and not ids
            counter["supported_evidence_or_correct_abstention"] += int(bool(supported))
            if case["kind"] == "two_hop":
                counter["two_hop_all_legs_supported"] += int(bool(supported))
                expected = normalise(case["expected_bridge"])
                answer = normalise(response["answer"])
                counter["two_hop_supported_and_mentions_expected_bridge"] += int(
                    bool(supported) and f" {expected} " in f" {answer} "
                )
            if not groups:
                counter["correct_abstentions"] += int(bool(supported))
        output[report["model"]["model"]] = {
            arm: {**counts[arm], "median_warm_model_ms": report["summary"][arm]["median_warm_model_ms"]}
            for arm in ARMS
        }
    result = {"models": output, "retrieval_report_sha256": sha256(retrieval_path),
              "policy": "References and abstention only. Additional same-question valid IDs count as evidence supported, but fail exact requested count. Free-text content needs manual evaluation."}
    write_json(REPORTS / "qwen_score_comparison.json", result)
    return result


def qwen_path_check(model):
    """On the same three cases, give the generator the verified typed path as well."""
    corpus = Corpus()
    retrieval_path = REPORTS / "retrieval.json"
    retrieval_report = json.loads(retrieval_path.read_text(encoding="utf-8"))
    baseline_path = REPORTS / f"qwen_{model.replace(':', '_')}.json"
    baseline = json.loads(baseline_path.read_text(encoding="utf-8"))
    if baseline["status"] != "completed" or baseline["retrieval_report_sha256"] != sha256(retrieval_path):
        raise ValueError("A complete model baseline on the same retrieval run is required")
    cases = {q["id"]: q for q in retrieval_report["cases"]}
    client = LocalOllamaSLM(model=model)
    results = []
    for row in baseline["results"]:
        if row["kind"] != "two_hop" or row["arm"] != "bm25_graph":
            continue
        case = cases[row["case"]]
        endpoints = case["key"]
        bridge, = set(corpus.graph[endpoints[0]]) & set(corpus.graph[endpoints[1]])
        evidence = row["papers_sent"]
        path = []
        for source, target in zip((endpoints[0], bridge), (bridge, endpoints[1])):
            support = [p for p in evidence if p in corpus.graph[source][target]["paper_ids"]]
            path.append({"source_author": corpus.names[source], "relation": "COAUTHOR_WITH",
                         "target_author": corpus.names[target], "paper_ids": support})
        assert all(leg["paper_ids"] for leg in path)
        payload = {"question": case["question"], "verified_path": path,
                   "evidence": [corpus.evidence_card(p, case) for p in evidence]}
        response, usage = client.complete_json(SYSTEM + " Dùng verified_path để xác định tác giả trung gian.",
                                               payload, max_tokens=350, schema=SCHEMA)
        ids = set(response["paper_ids"])
        valid = (not response["abstain"] and len(ids) == len(response["paper_ids"]) == 2
                 and ids <= set(evidence) and all(ids.intersection(leg["paper_ids"]) for leg in path))
        mentions = f" {normalise(corpus.names[bridge])} " in f" {normalise(response['answer'])} "
        results.append({"case": case["id"], "verified_path": path, "response": response, "usage": usage,
                        "valid_sources_for_both_legs": valid, "mentions_verified_bridge": mentions,
                        "correct_bridge_and_sources": valid and mentions})
        print(case["id"], valid and mentions, flush=True)
    assert len(results) == 3
    report = {"model": model, "baseline_report_sha256": sha256(baseline_path), "cases": len(results),
              "correct_bridge_and_sources": sum(r["correct_bridge_and_sources"] for r in results),
              "scope": "Post-hoc repair check on the same three cases. Path is computed from the graph before generation.",
              "results": results}
    write_json(REPORTS / "qwen_verified_path.json", report)
    return {k: v for k, v in report.items() if k != "results"}
