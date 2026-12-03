"""Frozen metadata-grounded diagnostic QA benchmark, not human semantic-answer gold."""
from __future__ import annotations

import hashlib
from collections import Counter, defaultdict

import networkx as nx

from .analytics import load_projection
from .knowledge import graph_fingerprint
from .rag import BM25, GraphRAG
from .storage import csv_rows, fingerprint, normalise, read_json, split_list, write_json


def prepare_benchmark(root, output):
    paths = [root / name for name in ("data/dataset/papers_5000.csv", "data/dataset/authorships.csv",
             "edges/authors.csv", "edges/organizations.csv", "edges/COAUTHOR_WITH.csv")]
    signature = fingerprint(paths)
    destination = output / "evaluation/qa_benchmark.json"
    old = read_json(destination)
    if old:
        if old["input_sha256"] != signature:
            raise ValueError("Metadata benchmark đã đổi; lưu bộ mới ở output khác")
        return old
    papers = {r["arxiv_id"]: r for r in csv_rows(paths[0])}
    authors = {r["authorId"]: r["name"] for r in csv_rows(paths[2])}
    organizations = {r["rorId"]: r["name"] for r in csv_rows(paths[3])}
    by_author, by_org, paper_authors = defaultdict(set), defaultdict(set), defaultdict(set)
    for row in csv_rows(paths[1]):
        pid = row["arxiv_id"]
        by_author[normalise(authors[row["author_id"]])].add(pid)
        paper_authors[pid].add(row["author_id"])
        for org in split_list(row["ror_ids"]):
            oid = org.rsplit("/", 1)[-1]
            by_org[normalise(organizations[oid])].add(pid)
    cases = []
    order = lambda key: hashlib.sha256(str(key).encode()).hexdigest()
    def append(category, question, ids, **extra):
        cases.append({"id": f"Q{len(cases) + 1:02}", "category": category, "question": question,
                      "relevant_paper_ids": sorted(ids), "exhaustive_relevance": True,
                      "answerable": bool(ids), "reference_type": "original CSV metadata", **extra})
    for category, names, mapping in (("author_year", authors, by_author), ("organization_year", organizations, by_org)):
        for year in sorted({int(p["year"]) for p in papers.values()}):
            candidates = sorted({name for name in names.values() if len(normalise(name).split()) >= 2 and any(int(papers[p]["year"]) == year for p in mapping[normalise(name)])}, key=order)
            if not candidates:
                continue
            name = candidates[0]
            ids = {p for p in mapping[normalise(name)] if int(papers[p]["year"]) == year}
            question = f"Những bài nào của {name} năm {year}?" if category == "author_year" else f"Những bài nào thuộc tổ chức {name} năm {year}?"
            append(category, question, ids, year=year)
    for pid in sorted(papers, key=order):
        ids = sorted(paper_authors[pid], key=order)
        named = [a for a in ids if len(normalise(authors[a]).split()) >= 2]
        if len(named) < 2:
            continue
        a, b = named[:2]
        if normalise(authors[a]) == normalise(authors[b]):
            continue
        year = int(papers[pid]["year"])
        relevant = {p for p in by_author[normalise(authors[a])] & by_author[normalise(authors[b])] if int(papers[p]["year"]) == year}
        append("coauthor_intersection", f"Những bài nào của {authors[a]} và {authors[b]} năm {year}?", relevant, year=year)
        if sum(c["category"] == "coauthor_intersection" for c in cases) == 6:
            break
    name = sorted({n for n in authors.values() if len(normalise(n).split()) > 1}, key=order)[0]
    org = sorted({n for n in organizations.values() if len(normalise(n).split()) > 1}, key=order)[0]
    append("unanswerable", f"Những bài nào của {name} năm 2010?", set(), year=2010)
    append("unanswerable", f"Những bài nào thuộc tổ chức {org} năm 2010?", set(), year=2010)
    append("unanswerable", "ZebralithQuasarUnobtainiumX", set())
    append("unanswerable", "NonexistentMuonPapayaZeta", set())
    graph = load_projection(root, "COAUTHOR_WITH")
    unique = Counter(normalise(n) for n in authors.values())
    starts = sorted((a for a in graph if unique[normalise(authors[a])] == 1 and graph.degree(a) > 1 and len(normalise(authors[a]).split()) > 1), key=order)
    for hops in (4, 5, 6):
        count = 0
        for a in starts:
            distances = nx.single_source_shortest_path_length(graph, a, cutoff=hops)
            targets = sorted((b for b, distance in distances.items() if distance == hops and unique[normalise(authors[b])] == 1 and len(normalise(authors[b]).split()) > 1), key=order)
            if targets:
                b = targets[0]
                append("connection_path", f"Tìm đường kết nối đồng tác giả giữa {authors[a]} và {authors[b]}", set(),
                       answerable=True, exhaustive_relevance=False, expected_hops=hops,
                       endpoint_ids=["author:" + a, "author:" + b], reference_type="shortest distance independently computed from original COAUTHOR_WITH.csv")
                count += 1
            if count == 2:
                break
    result = {"version": "metadata-diagnostic-v1", "input_sha256": signature, "cases": cases,
              "scope": "40 deterministic development diagnostics from original metadata. Not independently human-labelled semantic QA, not a measure of generated-answer correctness.",
              "provenance": "Relevance from original authorship/org CSV before retrieval; path distances from separate raw coauthor projection; no prediction-based relevance labels."}
    write_json(destination, result)
    return result


def retrieval_scores(ranked, relevant, k):
    ranked = list(dict.fromkeys(ranked))[:k]
    hits = [i + 1 for i, pid in enumerate(ranked) if pid in relevant]
    return {"hit_at_k": float(bool(hits)), "mrr_at_k": 1 / hits[0] if hits else 0.,
            "recall_at_k": len(hits) / len(relevant) if relevant else None,
            "precision_at_k": len(hits) / k,
            "precision_returned": len(hits) / len(ranked) if ranked else 0.}


def run_benchmark(graph, root, output, k=8):
    if not 1 <= k <= 30:
        raise ValueError("k phải thuộc 1..30")
    benchmark = prepare_benchmark(root, output)
    semantic = read_json(root / "data/evaluation/semantic_questions.json", {"questions": []})
    cases = benchmark["cases"] + [{**q, "category": "semantic_development", "answerable": True,
             "exhaustive_relevance": False, "reference_type": semantic.get("reference_type")} for q in semantic["questions"]]
    engine = GraphRAG(graph)
    text_documents = {n: " ".join(p["fields"].values()) for n, p in engine.papers.items()}
    metadata_documents = dict(text_documents)
    # Stronger comparator: identical source metadata flattened into documents, no traversal.
    for row in csv_rows(root / "data/dataset/authorships.csv"):
        pid = "paper:" + row["arxiv_id"]
        author = graph.nodes["author:" + row["author_id"]]["name"]
        organizations = [graph.nodes["org:" + o.rsplit("/", 1)[-1]]["name"] for o in split_list(row["ror_ids"])]
        metadata_documents[pid] += " " + author + " " + " ".join(organizations)
    indexes = {"text_bm25": BM25(text_documents), "metadata_bm25": BM25(metadata_documents)}
    rows = []
    for case in cases:
        result = engine.retrieve(case["question"], top_k=k, max_hops=6)
        relevant = set(case["relevant_paper_ids"])
        ranked = {"graph_rag": [s["paper_id"] for s in result["sources"]]}
        _, expanded = engine.resolve_entities(case["question"])
        for name, index in indexes.items():
            scores = index.search(expanded)
            candidates = [p for p in scores if (case.get("year") is None or engine.papers[p]["year"] == case["year"])]
            ranked[name] = [engine.papers[p]["paper_id"] for p in sorted(candidates, key=lambda p: (-scores[p], -engine.papers[p]["year"], p))[:k]]
        record = {**case, "ranked": ranked, "metrics": {}}
        if case["category"] == "connection_path":
            endpoints = set(case["endpoint_ids"])
            valid = [p for p in result["paths"] if {p["nodes"][0], p["nodes"][-1]} == endpoints
                     and p["hops"] == case["expected_hops"] and all(e["relation"] == "COAUTHOR_WITH" and e["paper_ids"] for e in p["edges"])]
            record.update(path_success=bool(valid), actual_hops=[p["hops"] for p in result["paths"]])
        elif relevant:
            record["metrics"] = {name: retrieval_scores(ids, relevant, k) for name, ids in ranked.items()}
            if not case["exhaustive_relevance"]:
                for metrics in record["metrics"].values():
                    for key in ("recall_at_k", "precision_at_k", "precision_returned"):
                        metrics[key] = None
        else:
            record["correct_abstention"] = {name: not ids for name, ids in ranked.items()}
        rows.append(record)
    summary = {}
    for name in ("text_bm25", "metadata_bm25", "graph_rag"):
        positive = [r["metrics"][name] for r in rows if r["metrics"] and r["exhaustive_relevance"]]
        negative = [r["correct_abstention"][name] for r in rows if "correct_abstention" in r]
        summary[name] = {metric: sum(p[metric] for p in positive) / len(positive) if positive else None for metric in ("hit_at_k", "mrr_at_k", "recall_at_k", "precision_at_k", "precision_returned")}
        summary[name].update(positive_questions=len(positive), negative_questions=len(negative),
                             correct_abstention=sum(negative) / len(negative) if negative else None)
    result = {"graph_snapshot": graph_fingerprint(graph), "k": k, "questions": len(rows), "summary": summary, "details": rows,
              "path_questions": sum(r["category"] == "connection_path" for r in rows),
              "path_successes": sum(r.get("path_success", False) for r in rows),
              "scope": benchmark["scope"] + " Plus 12 AI-assisted, non-exhaustive semantic development questions.", "comparison_controls": "Same corpus, aliases, year filtering and k. Metadata BM25 includes author/org names. Path task is feature coverage, not text-retrieval superiority.",
              "answer_quality": "not evaluated; no fabricated faithfulness or human-answer score"}
    result["semantic_development"] = {"scope": semantic.get("scope"), "questions": len(semantic["questions"]),
        "summary": {name: {metric: sum(r["metrics"][name][metric] for r in rows if r["category"] == "semantic_development") / len(semantic["questions"]) if semantic["questions"] else None
                           for metric in ("hit_at_k", "mrr_at_k")} for name in summary}}
    write_json(output / "rag_benchmark.json", result)
    return result
