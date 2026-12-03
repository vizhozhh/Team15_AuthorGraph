"""Bounded, resumable free API experiments; incomplete generations never enter the KG."""
from __future__ import annotations

import hashlib
import json
import time
from collections import Counter, defaultdict
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait

from .extraction import PROMPT_VERSION, cached_extraction, extract_paper
from .knowledge import load_text_overlay, text_fields
from .review import text_hash
from .slm import OpenRouterSLM, SLMError, SLMRateLimitError
from .storage import csv_rows, paper_id, read_json, write_json


def selected_papers(root, limit):
    buckets = defaultdict(list)
    for paper in csv_rows(root / "data/dataset/papers_5000.csv"):
        buckets[int(paper["year"])].append(paper)
    for year in buckets:
        buckets[year].sort(key=lambda p: hashlib.sha256(p["arxiv_id"].encode()).hexdigest())
    selected = []
    while buckets and len(selected) < limit:
        for year in sorted(list(buckets)):
            selected.append(buckets[year].pop(0))
            if not buckets[year]:
                del buckets[year]
            if len(selected) >= limit:
                break
    return selected


def run_api_batch(root, output, limit=100, workers=3, max_seconds=600, client=None, development=False,
                  sample_path=None, split="tune"):
    if not 1 <= workers <= 3 or limit < 1 or max_seconds < 1:
        raise ValueError("workers 1..3; limit và thời gian phải dương")
    overlay = load_text_overlay(root / "data/enrichment/paper_texts.jsonl")
    sample_sha256 = None
    if sample_path:
        raw_bytes = sample_path.read_bytes()
        sample_sha256 = hashlib.sha256(raw_bytes).hexdigest()
        sample = [r for line in raw_bytes.splitlines() if line.strip()
                  and (r := json.loads(line))["split"] == split]
        by_id = {paper_id(r["arxiv_id"]): r for r in csv_rows(root / "data/dataset/papers_5000.csv")}
        if not sample or len({r["paper_id"] for r in sample}) != len(sample):
            raise ValueError("Tập mẫu API rỗng hoặc trùng paper_id")
        selected = []
        for row in sample[:limit]:
            pid = row["paper_id"]
            if pid not in by_id or text_hash(text_fields(by_id[pid], overlay.get(pid))) != row["text_sha256"]:
                raise ValueError(f"Văn bản mẫu API không còn khớp: {pid}")
            selected.append(by_id[pid])
        selection = f"frozen paper sample: {split}"
    elif development:
        reference = [json.loads(line) for line in (root / "data/evaluation/ai_development.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
        ids = {r["paper_id"] for r in reference if r["split"] == "tune"}
        selected = [p for p in csv_rows(root / "data/dataset/papers_5000.csv") if paper_id(p["arxiv_id"]) in ids][:limit]
        selection = "frozen AI-assisted tune reference papers"
    else:
        selected = selected_papers(root, limit)
        selection = "year-stratified stable hash independent of predictions"
    client = client or OpenRouterSLM(timeout=75)
    client.check_available()  # verifies <=9B registry and zero prices before any request
    results = []
    pending = []
    cache = output / "extraction_cache"
    report_path = output / (f"api_{split}_batch_report.json" if sample_path else
                            "api_development_batch_report.json" if development else "api_batch_report.json")
    previous = read_json(report_path, {})
    previous_length_failures = {r["paper_id"] for r in previous.get("results", [])
                                if r.get("status") == "failed" and "finish_reason=length" in r.get("error", "")}
    for paper in selected:
        pid = paper_id(paper["arxiv_id"])
        fields = text_fields(paper, overlay.get(pid))
        cached = cached_extraction(pid, fields, client.model, cache)
        if cached is not None:
            results.append({"paper_id": pid, "status": "cached", "records": len(cached["records"])})
        else:
            pending.append((pid, fields))
    # A few persistent long-generation failures must not block untouched papers
    # on every resume. Selection stays fixed; only retry order changes.
    pending.sort(key=lambda item: item[0] in previous_length_failures)
    start = time.monotonic()
    failures, cost = 0, 0.
    report = {"runner_version": "bounded-api-v2", "model": client.metadata(), "prompt_version": PROMPT_VERSION,
              "requested_papers": len(selected), "selection": selection, "sample_sha256": sample_sha256,
              "max_seconds": max_seconds, "workers": workers,
              "retry_order": "prior length failures after untouched/transient papers"}
    def save(reason):
        write_json(report_path, {**report, "results": results, "status_counts": dict(Counter(r["status"] for r in results)),
                   "stop_reason": reason, "elapsed_seconds": round(time.monotonic() - start, 2),
                   "measured_cost_usd": cost, "unprocessed_papers": len(selected) - len(results)})
    def process(item):
        pid, fields = item
        # Independent sessions; copied verified capabilities avoid redundant catalog requests.
        worker = OpenRouterSLM(api_key=client.api_key, model=client.model, timeout=75)
        worker.supported_parameters = client.supported_parameters
        worker.reasoning = client.reasoning
        return extract_paper(pid, fields, worker, cache)
    iterator = iter(pending)
    stopped = "completed"
    with ThreadPoolExecutor(max_workers=workers) as pool:
        active = {}
        def submit_one():
            item = next(iterator, None)
            if item:
                active[pool.submit(process, item)] = item[0]
        for _ in range(workers):
            submit_one()
        while active:
            completed, _ = wait(active, timeout=1, return_when=FIRST_COMPLETED)
            for future in completed:
                pid = active.pop(future)
                try:
                    value = future.result()
                    usage = value.get("usage", {}).get("usage", {})
                    measured = float(usage.get("cost", 0))
                    cost += measured
                    failures = 0
                    results.append({"paper_id": pid, "status": "success", "records": len(value["records"]),
                                    "rejected": len(value["rejected"]), "cost_usd": measured,
                                    "request_id": value.get("usage", {}).get("request_id"),
                                    "completion_tokens": usage.get("completion_tokens")})
                except (SLMError, ValueError) as exc:
                    failures += 1
                    results.append({"paper_id": pid, "status": "failed", "error": str(exc)})
                    if isinstance(exc, SLMRateLimitError):
                        stopped = "rate_limited"
                print(f"API batch {len(results)}/{len(selected)}: {pid} {results[-1]['status']}", flush=True)
                if stopped == "completed" and failures >= 3:
                    stopped = "three_consecutive_failures"
                elif stopped == "completed" and time.monotonic() - start >= max_seconds:
                    stopped = "time_budget"
                if stopped == "completed":
                    submit_one()
                save(stopped if stopped != "completed" else "running" if active else "completed")
    save(stopped)
    return {**report, "status_counts": dict(Counter(r["status"] for r in results)), "stop_reason": stopped,
            "measured_cost_usd": cost, "unprocessed_papers": len(selected) - len(results)}
