"""python -m research_graph --help"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from .storage import DEFAULT_OUTPUT, ROOT, write_json


def main():
    from .topic_support import PROFILES

    parser = argparse.ArgumentParser(description="Academic knowledge graph, network analysis and hosted GraphRAG")
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("build", "analyse"):
        cmd = sub.add_parser(name)
        cmd.add_argument("--exact-distances", action="store_true", help="All sources, batched sparse shortest paths")
        cmd.add_argument("--distance-sources", type=int, default=256)
        cmd.add_argument("--random-graphs", type=int, default=3)
        cmd.add_argument("--seed", type=int, default=42)
        if name == "build":
            cmd.add_argument("--mode", choices=["baseline", "rules", "api", "cached-api"], default="rules")
            cmd.add_argument("--slm-limit", type=int, help="API paper limit; omitted means the entire corpus; cached on rerun")
            cmd.add_argument("--api-timeout", type=int, default=45)
            cmd.add_argument("--skip-analysis", action="store_true")
            cmd.add_argument("--on-api-error", choices=["stop", "baseline"], default="stop")
            cmd.add_argument("--text-overlay", type=Path)
            cmd.add_argument("--task-context", action="store_true", help="Enable experimental task extraction from contextual evidence")
            cmd.add_argument("--relation-evidence", action="store_true", help="Refine topic, method and task edges using local evidence clauses")
            cmd.add_argument("--topic-support", choices=PROFILES, help="Recover topical phrases through title and abstract evidence")
            cmd.add_argument("--end-year", type=int, help="Trend endpoint, e.g. 2025 to exclude incomplete 2026")
    ask = sub.add_parser("ask")
    ask.add_argument("question")
    ask.add_argument("--api", action="store_true")
    ask.add_argument("--max-hops", type=int, default=4)
    ask.add_argument("--top-k", type=int, default=8)
    ask.add_argument("--start-year", type=int)
    ask.add_argument("--end-year", type=int)
    ask.add_argument("--role", choices=["primary", "crosslist_only", "any_role"])
    ask.add_argument("--tier")
    ask.add_argument("--include-partial-2026", action="store_true")
    ask.add_argument("--experiment-ledger", type=Path)
    ask.add_argument("--experiment-manifest", type=Path)
    evaluate = sub.add_parser("evaluate")
    evaluate.add_argument("--gold", type=Path)
    evaluate.add_argument("--ai-development", action="store_true", help="Score AI-assisted tune reference; never human-gold accuracy")
    evaluate.add_argument("--split", choices=["tune", "test"])
    robust = sub.add_parser("robustness")
    robust.add_argument("--distance-sources", type=int, default=512)
    robust.add_argument("--random-graphs", type=int, default=5)
    prepare = sub.add_parser("prepare-evaluation")
    prepare.add_argument("--size", type=int, default=120)
    benchmark = sub.add_parser("benchmark")
    benchmark.add_argument("--top-k", type=int, default=8)
    batch = sub.add_parser("extract-batch")
    batch.add_argument("--limit", type=int, default=100)
    batch.add_argument("--workers", type=int, default=3)
    batch.add_argument("--max-seconds", type=int, default=600)
    batch_input = batch.add_mutually_exclusive_group()
    batch_input.add_argument("--development", action="store_true", help="Process only frozen AI-reviewed tune papers for development comparison")
    batch_input.add_argument("--sample", type=Path, help="Frozen paper_sample.jsonl; verifies exact text hashes")
    batch.add_argument("--split", choices=["tune", "test"], default="tune")
    sub.add_parser("experiments")
    sub.add_parser("report")
    annotate = sub.add_parser("annotate-auto", help="Gán nhãn nguồn bằng OpenRouter miễn phí")
    annotate.add_argument("--batch-size", type=int, default=1)
    annotate.add_argument("--workers", type=int, default=1)
    annotate.add_argument("--max-requests", type=int, default=30)
    sub.add_parser("evaluate-auto", help="Đối chiếu đồ thị với nhãn tự động")
    overview_parser = sub.add_parser("overview", help="Xuất số liệu trực quan từ đồ thị cuối")
    overview_parser.add_argument("--figure", action="store_true", help="Xuất thêm PNG cho báo cáo")
    fetch = sub.add_parser("fetch-text")
    fetch.add_argument("--limit", type=int)
    sync = sub.add_parser("sync-neo4j")
    sync.add_argument("--scope", help="Import an immutable graph under separate Neo4j labels and relationship types")
    sub.add_parser("check-api")
    sub.add_parser("list-models")
    sub.add_parser("probe-api")
    sub.add_parser("check-neo4j")
    args = parser.parse_args()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    try:
        if args.command == "annotate-auto":
            from .auto_label import run_auto_labels
            print(json.dumps(run_auto_labels(output, args.batch_size, args.workers, args.max_requests), ensure_ascii=False))
        elif args.command == "report":
            from .report import write_report
            write_report(output)
            print(output / "REPORT.md")
        elif args.command == "extract-batch":
            from .api_batch import run_api_batch
            print(json.dumps(run_api_batch(args.root, output, args.limit, args.workers, args.max_seconds,
                                           development=args.development, sample_path=args.sample, split=args.split), ensure_ascii=False))
        elif args.command == "robustness":
            if args.distance_sources < 1 or args.random_graphs < 1:
                raise ValueError("Số nguồn và số mạng tham chiếu phải dương")
            from .robustness import run_robustness
            print(json.dumps(run_robustness(args.root, output, args.distance_sources, args.random_graphs)))
        elif args.command in ("build", "analyse"):
            if args.distance_sources < 1 or args.random_graphs < 0:
                raise ValueError("Số nguồn phải dương; số baseline không âm")
            if args.command == "build" and args.task_context and args.mode == "baseline":
                raise ValueError("--task-context không áp dụng cho baseline từ điển")
            if args.command == "build" and args.relation_evidence and args.mode != "rules":
                raise ValueError("--relation-evidence yêu cầu --mode rules")
            if args.command == "build" and args.topic_support and not args.relation_evidence:
                raise ValueError("--topic-support yêu cầu --relation-evidence")
            slm = None
            if args.command == "build" and args.mode in {"api", "cached-api"}:
                from .slm import OpenRouterSLM
                slm = OpenRouterSLM(timeout=args.api_timeout)
                if not slm.configured and args.mode == "api":
                    raise ValueError("Thiếu OPENROUTER_API_KEY. Nhập key trong .env; không có model nào được tải về máy.")
                if args.slm_limit is not None and args.slm_limit < 1:
                    raise ValueError("--slm-limit phải dương")
            if args.command == "analyse" or not args.skip_analysis:
                from .analytics import analyse
                analyse(args.root, output, None if args.exact_distances else args.distance_sources, args.random_graphs, args.seed)
            if args.command == "build":
                from .knowledge import build_knowledge_graph
                from .trends import export_trends
                from .evaluation import audit_graph
                from .report import write_report
                graph = build_knowledge_graph(args.root, output, slm, args.slm_limit, args.text_overlay, args.on_api_error,
                                              baseline_mode="baseline" if args.mode == "baseline" else "rules",
                                              cache_only=args.mode == "cached-api", task_context=args.task_context,
                                              relation_evidence=args.relation_evidence, topic_support_profile=args.topic_support)
                export_trends(graph, output, end_year=args.end_year)
                audit = audit_graph(graph, output)
                write_report(output)
                if not audit["structural_checks_passed"]:
                    raise ValueError("KG audit thất bại; xem quality_report.json")
            print(f"Completed: {output}")
        elif args.command == "fetch-text":
            from .collect import fetch_abstracts
            if args.limit is not None and args.limit < 1:
                raise ValueError("--limit phải dương")
            report = fetch_abstracts(args.root, args.root / "data/enrichment/paper_texts.jsonl", args.limit)
            write_json(output / "text_collection.json", report)
            print(json.dumps(report, ensure_ascii=False, indent=2))
        elif args.command == "check-neo4j":
            import os
            from neo4j import GraphDatabase
            from .storage import load_env
            load_env()
            driver = GraphDatabase.driver(os.getenv("NEO4J_URI", "bolt://localhost:7687"),
                         auth=(os.getenv("NEO4J_USER", "neo4j"), os.getenv("NEO4J_PASSWORD", "")), connection_timeout=5)
            try:
                driver.verify_connectivity()
                with driver.session() as session:
                    counts = session.run("MATCH (n) RETURN labels(n) AS labels, count(*) AS count").data()
                    relations = session.run("MATCH ()-[r]->() RETURN type(r) AS relation, count(*) AS count").data()
                    active_nodes = session.run("MATCH (n) WHERE coalesce(n.kgActive, true) RETURN labels(n) AS labels, count(*) AS count").data()
                    active_relations = session.run("MATCH (a)-[r]->(b) WHERE coalesce(a.kgActive, true) AND coalesce(b.kgActive, true) "
                                                   "AND coalesce(r.kgActive, true) RETURN type(r) AS relation, count(*) AS count").data()
                from .storage import csv_rows
                original = {p.stem: sum(1 for _ in csv_rows(p)) for p in (args.root / "edges").glob("*.csv")
                            if p.stem not in {"authors", "organizations"}}
                actual = {r["relation"]: r["count"] for r in relations}
                differences = {name: {"csv": count, "neo4j": actual.get(name, 0)}
                               for name, count in original.items() if actual.get(name, 0) != count}
                report = {"connected": True, "node_counts": counts, "relation_counts": relations,
                          "active_node_counts": active_nodes, "active_relation_counts": active_relations,
                          "original_social_relation_types": len(original), "original_counts_match_csv": not differences,
                          "differences": differences}
                write_json(output / "neo4j_validation.json", report)
                print(json.dumps(report, indent=2))
            except Exception as exc:
                raise RuntimeError("Neo4j chưa kết nối được (" + type(exc).__name__ + "). Kiểm tra dịch vụ và .env.") from None
            finally:
                driver.close()
        elif args.command == "list-models":
            from .slm import free_catalog
            print(json.dumps(free_catalog(), ensure_ascii=False, indent=2))
        elif args.command == "probe-api":
            from .slm import OpenRouterSLM
            client = OpenRouterSLM()
            value, usage = client.complete_json('Return only this JSON object: {"status":"ok"}.', {"test": "connection"}, max_tokens=4000)
            print(json.dumps({"response": value, "slm": client.metadata(), "usage": usage}, indent=2))
        elif args.command == "check-api":
            from .slm import OpenRouterSLM
            client = OpenRouterSLM()
            print(json.dumps({**client.check_available(), "key_configured": client.configured}, indent=2))
        else:
            from .knowledge import load_graph
            graph = load_graph(output / "knowledge_graph.json.gz")
            if args.command == "ask":
                from .rag import GraphRAG, resolve_default_experiment_manifest
                from .slm import OpenRouterSLM
                client = OpenRouterSLM() if args.api else None
                exp_manifest = args.experiment_manifest
                exp_ledger = args.experiment_ledger
                if exp_manifest is None and exp_ledger is None:
                    exp_manifest = resolve_default_experiment_manifest(graph, output / "knowledge_graph.json.gz")
                result = GraphRAG(
                    graph,
                    experiment_ledger=exp_ledger,
                    experiment_manifest=exp_manifest,
                ).answer(
                    args.question, client, max_hops=args.max_hops,
                    top_k=args.top_k, start_year=args.start_year, end_year=args.end_year,
                    role=args.role, tier=args.tier, allow_partial_2026=True if args.include_partial_2026 else None,
                )
                write_json(output / "last_answer.json", result)
                print(result["answer"])
                print("\nMode:", result["mode"])
                if result.get("api_error"):
                    print("API:", result["api_error"])
            elif args.command == "evaluate":
                from .evaluation import audit_graph, evaluate_gold
                reference = args.root / "data/evaluation/ai_development.jsonl" if args.ai_development else args.gold
                result = evaluate_gold(graph, reference, "ai_reviewed" if args.ai_development else "adjudicated", args.split) if reference else audit_graph(graph, output)
                filename = "development_evaluation.json" if args.ai_development else "gold_evaluation.json" if args.gold else "quality_report.json"
                write_json(output / filename, result)
                print(json.dumps(result, ensure_ascii=False, indent=2))
            elif args.command == "prepare-evaluation":
                from .review import prepare_review
                print(json.dumps(prepare_review(graph, output, args.size), ensure_ascii=False))
            elif args.command == "evaluate-auto":
                from .automatic_evaluation import automatic_evaluation
                result = automatic_evaluation(graph, args.root, output)
                print(json.dumps({"distinct_labeled_papers": result["distinct_labeled_papers"],
                                  "sources": {k: v["by_split"] for k, v in result["references"].items()}}, ensure_ascii=False))
            elif args.command == "overview":
                from .overview import overview_summary
                result = overview_summary(graph)
                write_json(output / "overview.json", result)
                if args.figure:
                    from .overview_figure import write_overview_figure
                    write_overview_figure(result, output)
                print(json.dumps({k: result[k] for k in ("eligible_topics", "visible_distinct_papers", "paper_coverage")}))
            elif args.command == "benchmark":
                from .benchmark import run_benchmark
                result = run_benchmark(graph, args.root, output, args.top_k)
                print(json.dumps({k: result[k] for k in ("questions", "summary", "path_questions", "path_successes", "scope")}, ensure_ascii=False, indent=2))
            elif args.command == "experiments":
                from .experiments import development_experiments
                from .report import write_report
                result = development_experiments(graph, args.root, output)
                write_report(output)
                print(json.dumps({name: {"entity_f1": r["entities_micro"]["f1"], "relation_f1": r["relations_micro"]["f1"]} for name, r in result["variants"].items()}))
            elif args.command == "sync-neo4j":
                from .neo4j_sync import sync_graph, sync_scoped_graph
                result = sync_scoped_graph(graph, args.scope) if args.scope else sync_graph(graph)
                if args.scope:
                    write_json(output / "neo4j_sync_result.json", result)
                print(json.dumps(result, indent=2))
    except (ValueError, FileNotFoundError, RuntimeError) as exc:
        parser.exit(1, f"Error: {exc}\n")


if __name__ == "__main__":
    main()
