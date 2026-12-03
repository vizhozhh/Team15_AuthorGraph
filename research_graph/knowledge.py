"""Build a paper-centric evidence graph without deleting the existing social graph."""
from __future__ import annotations

import hashlib
import json
import re
from collections import Counter, defaultdict

import networkx as nx

from .extraction import extract_paper
from .slm import SLMError
from .storage import csv_rows, fingerprint, normalise, paper_id, read_json, split_list, write_json


def add_relation(graph, source, target, relation, paper_ids=(), **attrs):
    if source not in graph or target not in graph:
        raise ValueError(f"Unknown KG endpoint: {source} -> {target}")
    key = hashlib.sha256(f"{source}|{relation}|{target}".encode()).hexdigest()[:24]
    old = graph.get_edge_data(source, target, default={}).get(key, {})
    evidence = sorted(set(old.get("paper_ids", [])) | set(paper_ids))
    graph.add_edge(source, target, key=key, relation=relation, paper_ids=evidence, **attrs)


def save_graph(graph, path):
    write_json(path, {"schema_version": 1, "metadata": graph.graph,
                      "nodes": [{"id": n, **attrs} for n, attrs in sorted(graph.nodes(data=True))],
                      "edges": [{"source": a, "target": b, "id": k, **attrs}
                                for a, b, k, attrs in graph.edges(keys=True, data=True)]})


def graph_fingerprint(graph):
    digest = hashlib.sha256()
    for node, attrs in sorted(graph.nodes(data=True)):
        digest.update(json.dumps([node, attrs], sort_keys=True, ensure_ascii=False, allow_nan=False).encode())
    for a, b, key, attrs in sorted(graph.edges(keys=True, data=True), key=lambda e: e[:3]):
        digest.update(json.dumps([a, b, key, attrs], sort_keys=True, ensure_ascii=False, allow_nan=False).encode())
    return digest.hexdigest()


def load_graph(path):
    data = read_json(path)
    if data is None:
        raise FileNotFoundError(f"Chưa có {path}; chạy python -m research_graph build")
    graph = nx.MultiDiGraph(**data["metadata"])
    for node in data["nodes"]:
        node = dict(node)
        identity = node.pop("id")
        graph.add_node(identity, **node)
    for edge in data["edges"]:
        edge = dict(edge)
        a, b, key = (edge.pop(k) for k in ("source", "target", "id"))
        graph.add_edge(a, b, key=key, **edge)
    return graph


def text_fields(paper, overlay=None):
    fields = {"title": paper["title"]}
    for field in ("abstract", "fulltext"):
        value = (overlay or {}).get(field) or paper.get(field)
        if value and value.strip():
            fields[field] = value.strip()[:16000]
    return fields


def load_text_overlay(path):
    if not path or not path.exists():
        return {}
    with path.open(encoding="utf-8") as stream:
        records = [json.loads(line) for line in stream if line.strip()]
    by_id = {}
    for row in records:
        pid = paper_id(row["arxiv_id"])
        if pid in by_id:
            raise ValueError(f"Trùng arxiv_id trong text overlay: {pid}")
        by_id[pid] = row
    return by_id


def build_knowledge_graph(root, output, slm=None, slm_limit=None, overlay_path=None, on_api_error="stop", baseline_mode="rules", cache_only=False, task_context=False, relation_evidence=False, topic_support_profile=None):
    if relation_evidence and (slm or baseline_mode != "rules"):
        raise ValueError("--relation-evidence yêu cầu chế độ rules")
    if relation_evidence:
        from . import relation_rules
    if topic_support_profile:
        from . import topic_support

        if not relation_evidence or topic_support_profile not in topic_support.PROFILES:
            raise ValueError("Cấu hình topic-support cần hợp lệ và dùng cùng relation-evidence")

    if task_context:
        if baseline_mode == "baseline":
            raise ValueError("--task-context không áp dụng cho baseline từ điển")
        from . import task_rules
    output.mkdir(parents=True, exist_ok=True)
    papers = list(csv_rows(root / "data/dataset/papers_5000.csv"))
    overlay_path = overlay_path or root / "data/enrichment/paper_texts.jsonl"
    overlay = load_text_overlay(overlay_path)
    metrics_path = output / "author_metrics.csv"
    metrics = {r["author_id"]: r for r in csv_rows(metrics_path)} if metrics_path.exists() else {}
    analysis = read_json(output / "network_analysis.json", {})
    if metrics and analysis.get("input_sha256"):
        expected = fingerprint([root / "edges" / name for name in ("authors.csv", "COAUTHOR_WITH.csv", "CITES.csv")])
        if expected != analysis["input_sha256"]:
            raise ValueError("CSV mạng đã thay đổi; chạy analyse trước khi dùng --skip-analysis.")
    graph = nx.MultiDiGraph(schema="academic-evidence-v1")
    input_paths = [root / "data/dataset/papers_5000.csv", root / "data/dataset/authorships.csv",
                   root / "edges/authors.csv", root / "edges/organizations.csv", root / "edges/COAUTHOR_WITH.csv"]
    if metrics_path.exists():
        input_paths.append(metrics_path)
    if overlay_path.exists():
        input_paths.append(overlay_path)
    refs_path = root / "data/dataset/references.csv"
    if refs_path.exists():
        input_paths.append(refs_path)
    scope_path = root / "data/dataset/geographic_scope.json"
    if scope_path.exists():
        input_paths.append(scope_path)
        graph.graph["geographic_scope"] = read_json(scope_path)
    graph.graph.update({"input_sha256": fingerprint(input_paths), "paper_count": len(papers),
                        "text_source": "local CSV title + optional JSONL abstract/fulltext",
                        "social_projection": "COAUTHOR_WITH; original 14 CSV relations retained separately",
                        "slm": slm.metadata() if slm else None})
    for row in csv_rows(root / "edges/authors.csv"):
        metric = metrics.get(row["authorId"], {})
        graph.add_node("author:" + row["authorId"], type="Author", name=row["name"],
                       author_id=row["authorId"], n_papers=int(row["nPapers"]),
                       citation_pagerank=float(metric.get("citation_pagerank", 0)),
                       coauthor_pagerank=float(metric.get("coauthor_pagerank", 0)),
                       core_number=int(metric.get("core_number", 0)),
                       community_id=int(metric["community_id"]) if metric else None)
    for row in csv_rows(root / "edges/organizations.csv"):
        graph.add_node("org:" + row["rorId"], type="Organization", name=row["name"],
                       ror_id=row["rorId"], country=row["country"])
    by_pid, coverage, rejected = {}, Counter(), []
    # Selection is stable across runs and independent of the topic labels used for evaluation.
    buckets = {}
    for paper in papers:
        buckets.setdefault(int(paper["year"]), []).append(paper)
    for year in buckets:
        buckets[year].sort(key=lambda p: hashlib.sha256(p["arxiv_id"].encode()).hexdigest())
    selected = []
    while buckets:
        for year in sorted(list(buckets)):
            selected.append(buckets[year].pop(0))
            if not buckets[year]:
                del buckets[year]
    selected_ids = {p["arxiv_id"] for p in selected[:slm_limit]} if slm_limit is not None else {p["arxiv_id"] for p in papers}
    if slm and not cache_only:
        slm.check_available()
    if slm:
        write_json(output / "api_selection.json", {"selection": "year-stratified stable hash, independent of predictions",
                   "requested": len(selected_ids), "paper_ids": sorted(selected_ids)})
    extractions, api_failures, consecutive_failures = [], [], 0
    ordered_papers = [p for p in selected if p["arxiv_id"] in selected_ids] + [p for p in papers if p["arxiv_id"] not in selected_ids] if slm else papers
    for index, paper in enumerate(ordered_papers, 1):
        pid = paper_id(paper["arxiv_id"])
        if pid in by_pid:
            raise ValueError(f"Duplicate paper: {pid}")
        by_pid[pid] = paper
        fields = text_fields(paper, overlay.get(pid))
        graph.add_node("paper:" + pid, type="Paper", name=paper["title"], paper_id=pid,
                       title=paper["title"], year=int(paper["year"]), published=paper.get("published", ""),
                       url="https://arxiv.org/abs/" + pid, tier=paper["tier"], fields=fields,
                       text_provenance={field: {"source": overlay.get(pid, {}).get("source", "provided_text_overlay")
                                                       if field in overlay.get(pid, {}) else "dataset_csv",
                                                "url": overlay.get(pid, {}).get("source_url", "https://arxiv.org/abs/" + pid)}
                                        for field in fields})
        use_slm = slm if slm and (paper["arxiv_id"] in selected_ids or cache_only) else None
        cached_result = None
        if use_slm and cache_only:
            from .extraction import cached_extraction
            cached_result = cached_extraction(pid, fields, slm.model, output / "extraction_cache")
            if cached_result is None:
                use_slm = None
                coverage["api_cache_miss"] += 1
        if use_slm and consecutive_failures >= 3 and on_api_error == "baseline":
            use_slm = None
            coverage["api_circuit_breaker_fallback"] += 1
        try:
            result = cached_result if cached_result is not None else extract_paper(pid, fields, use_slm, output / "extraction_cache", baseline_mode)
            if use_slm:
                consecutive_failures = 0
                # Keep full deterministic coverage; SLM decisions replace rules for the
                # same concept. Edge provenance remains per-record and is never relabelled SLM.
                rules = extract_paper(pid, fields, baseline_mode=baseline_mode)
                model_ids = {r["entity_id"] for r in result["records"]}
                result = {**result, "records": result["records"] + [r for r in rules["records"] if r["entity_id"] not in model_ids],
                          "pipeline": baseline_mode + "+openrouter_slm"}
        except (SLMError, ValueError) as exc:
            if on_api_error != "baseline":
                raise
            api_failures.append({"paper_id": pid, "error": str(exc)})
            consecutive_failures += 1
            coverage["api_failed_papers"] += 1
            result = extract_paper(pid, fields, baseline_mode=baseline_mode)
        if task_context:
            result = {**result, "records": task_rules.enrich_tasks(fields, result["records"]),
                      "task_policy": task_rules.TASK_VERSION}
        if relation_evidence:
            result = {**result, "records": relation_rules.refine_relations(fields, result["records"]),
                      "relation_policy": relation_rules.VERSION}
        if topic_support_profile:
            result = {**result, "records": topic_support.support_topics(fields, result["records"], topic_support_profile),
                      "topic_support_policy": topic_support.VERSION}
        coverage[result["extractor"]] += 1
        coverage["with_abstract"] += "abstract" in fields
        coverage["with_fulltext"] += "fulltext" in fields
        coverage["with_entities"] += bool(result["records"])
        for record in result["records"]:
            graph.add_node(record["entity_id"], type=record["type"], name=record["name"])
            attrs = {k: v for k, v in record.items() if k not in ("entity_id", "name", "type", "relation")}
            add_relation(graph, "paper:" + pid, record["entity_id"], record["relation"], [pid], **attrs)
        rejected += [{"paper_id": pid, **r} for r in result["rejected"]]
        extractions.append({"paper_id": pid, **result})
        if index % 500 == 0:
            print(f"KG text enrichment {index}/{len(papers)}", flush=True)
    authorships = list(csv_rows(root / "data/dataset/authorships.csv"))
    for row in authorships:
        pid, aid = paper_id(row["arxiv_id"]), "author:" + row["author_id"]
        paper_node = "paper:" + pid
        if pid not in by_pid or aid not in graph:
            raise ValueError("Authorship references unknown paper/author")
        add_relation(graph, aid, paper_node, "AUTHORED", [pid], position=int(row["position"]),
                     role=row["role"], extractor="dataset_authorship")
        for ror in split_list(row["ror_ids"]):
            org = "org:" + ror.rsplit("/", 1)[-1]
            if org not in graph:
                raise ValueError(f"Unknown organization in authorships: {ror}")
            add_relation(graph, aid, org, "AFFILIATED_WITH", [pid], extractor="dataset_authorship")
            add_relation(graph, paper_node, org, "HAS_AFFILIATION", [pid], extractor="dataset_authorship")
    for row in csv_rows(root / "edges/COAUTHOR_WITH.csv"):
        add_relation(graph, "author:" + row["source"], "author:" + row["target"], "COAUTHOR_WITH",
                     split_list(row["evidence"]), weight=int(row["weight"]), undirected=True,
                     extractor="existing_social_graph")
    # Materialise evidence-backed author interests; no invented fallback topic.
    for a, paper_node, attrs in list(graph.edges(data=True)):
        if attrs["relation"] != "AUTHORED":
            continue
        pid = graph.nodes[paper_node]["paper_id"]
        for _, concept, edge in list(graph.out_edges(paper_node, data=True)):
            if graph.nodes[concept]["type"] in {"Topic", "Method", "Task", "Dataset"} and edge["relation"] != "MENTIONS":
                add_relation(graph, a, concept, "RESEARCHES", [pid], extractor="authorship_and_text")
    summaries = read_json(output / "communities.json", [])
    for summary in summaries:
        cid = summary["community_id"]
        graph.add_node(f"community:{cid}", type="Community", name=f"Cộng đồng {cid}", **summary)
    for a, attrs in list(graph.nodes(data=True)):
        cid = attrs.get("community_id")
        if attrs["type"] == "Author" and cid is not None and f"community:{cid}" in graph:
            add_relation(graph, a, f"community:{cid}", "MEMBER_OF", extractor="weighted_louvain")
    # A paper citation is built from a reference record, never by expanding author CITES.
    coverage["internal_paper_citations"] = add_paper_citations(graph, by_pid, refs_path)
    graph.graph["coverage"] = dict(coverage)
    graph.graph["node_counts"] = dict(Counter(d["type"] for _, d in graph.nodes(data=True)))
    graph.graph["relation_counts"] = dict(Counter(d["relation"] for *_, d in graph.edges(data=True)))
    from . import extraction, scientific_rules
    from pathlib import Path
    policy_paths = [Path(extraction.__file__), Path(scientific_rules.__file__)]
    if task_context:
        graph.graph["task_policy"] = task_rules.TASK_VERSION
        policy_paths.append(Path(task_rules.__file__))
    if relation_evidence:
        graph.graph["relation_policy"] = relation_rules.VERSION
        policy_paths.append(Path(relation_rules.__file__))
    if topic_support_profile:
        graph.graph["topic_support_policy"] = topic_support.VERSION
        graph.graph["topic_support_profile"] = topic_support_profile
        policy_paths.append(Path(topic_support.__file__))
    graph.graph.update(pipeline_version="academic-evidence-v2", prompt_version=extraction.PROMPT_VERSION,
                       rule_version=scientific_rules.RULE_VERSION,
                       extraction_policy_sha256=fingerprint(policy_paths),
                       api_usage="cached_only" if cache_only else "live" if slm else "none")
    graph.graph["snapshot_sha256"] = graph_fingerprint(graph)
    write_json(output / "extractions.json.gz", extractions)
    write_json(output / "rejected_extractions.json", rejected)
    write_json(output / "api_extraction_failures.json", api_failures)
    save_graph(graph, output / "knowledge_graph.json.gz")
    write_json(output / "kg_summary.json", {**graph.graph, "nodes": len(graph), "edges": graph.number_of_edges(),
                                           "rejected_extractions": len(rejected)})
    return graph


def add_paper_citations(graph, papers, path):
    if not path.exists():
        return 0
    by_title, by_doi = defaultdict(list), defaultdict(list)
    for pid, paper in papers.items():
        by_title[normalise(paper["title"])].append(pid)
        if paper.get("doi"):
            by_doi[paper["doi"].lower().removeprefix("https://doi.org/")].append(pid)
    count = 0
    for row in csv_rows(path):
        source = paper_id(row["arxiv_id"])
        if source not in papers:
            continue
        doi = row["doi"].lower().removeprefix("https://doi.org/")
        candidates = by_doi.get(doi, []) if doi else []
        method = "exact_doi"
        if not candidates:
            candidates = by_title.get(normalise(row["title"]), []) if len(normalise(row["title"])) >= 20 else []
            method = "exact_title_year_author"
        if len(candidates) != 1 or source == candidates[0]:
            continue
        target = candidates[0]
        if row["year"].isdigit() and abs(int(row["year"]) - int(papers[target]["year"])) > 2:
            continue
        if method != "exact_doi":
            # Both an exact sufficiently long title and a compatible first-author surname.
            raw_name = papers[target].get("first_author") or papers[target].get("sole_author", "")
            first_author = normalise(re.sub(r"\([^)]*\)", "", raw_name)).split()
            first_author = [w for w in first_author if not w.isdigit()]
            if not first_author or first_author[-1] not in normalise(row["authors"]).split():
                continue
        a, b = "paper:" + source, "paper:" + target
        if any(d["relation"] == "CITES_PAPER" for d in graph.get_edge_data(a, b, default={}).values()):
            continue
        add_relation(graph, a, b, "CITES_PAPER", [source], reference_index=row["ref_index"],
                     match_method=method, extractor="dataset_references")
        count += 1
    return count
