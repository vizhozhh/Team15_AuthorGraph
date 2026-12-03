"""Run P1 OpenAlex topic enrichment pilot on 96 frozen arXiv IDs."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import time
import urllib.error
import urllib.parse
import urllib.request
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

from research_graph.storage import load_env, write_json

OPENALEX_WORKS_URL = "https://api.openalex.org/works"


def _norm_doi(doi: str | None) -> str:
    if not doi:
        return ""
    d = doi.strip().lower()
    d = re.sub(r"^https?://(?:dx\.)?doi\.org/", "", d)
    return re.sub(r"v\d+$", "", d)


def _norm_arxiv_url(url: str | None) -> str:
    if not url:
        return ""
    m = re.search(r"arxiv\.org/(?:abs|pdf)/([a-z-]+/\d+|\d{4}\.\d{4,5})(?:v\d+)?", url.strip().lower())
    return m.group(1) if m else ""


def match_work_for_paper(paper_id: str, paper_doi: str, works: list[dict]) -> dict:
    """Match a single OpenAlex Work strictly; reject ambiguous multi-Work matches."""
    target_arxiv_doi = f"10.48550/arxiv.{paper_id.lower()}"
    target_pub_doi = _norm_doi(paper_doi)
    arxiv_matches = []
    pub_matches = []
    for w in works:
        w_doi = _norm_doi(w.get("doi"))
        loc_dois = {_norm_doi(loc.get("doi")) for loc in (w.get("locations") or []) if loc.get("doi")}
        loc_arxiv = {_norm_arxiv_url(loc.get("landing_page_url")) for loc in (w.get("locations") or [])}
        loc_arxiv |= {_norm_arxiv_url(loc.get("pdf_url")) for loc in (w.get("locations") or [])}
        all_dois = ({w_doi} if w_doi else set()) | loc_dois
        if target_arxiv_doi in all_dois or paper_id.lower() in loc_arxiv:
            arxiv_matches.append(w)
        elif target_pub_doi and target_pub_doi in all_dois:
            pub_matches.append(w)

    candidates = arxiv_matches if arxiv_matches else pub_matches
    method = "arxiv_doi_or_location" if arxiv_matches else ("published_doi_fallback" if pub_matches else "none")
    unique_ids = {w.get("id") for w in candidates if w.get("id")}
    if len(unique_ids) > 1:
        return {"paper_id": paper_id, "status": "ambiguous", "match_method": method, "candidate_ids": sorted(unique_ids)}
    if not candidates:
        return {"paper_id": paper_id, "status": "not_found", "match_method": method}
    w = candidates[0]
    pt = w.get("primary_topic")
    if not pt or not pt.get("id"):
        return {"paper_id": paper_id, "status": "no_topic", "match_method": method, "work_id": w.get("id")}
    return {
        "paper_id": paper_id,
        "status": "matched",
        "match_method": method,
        "work_id": w.get("id"),
        "work_doi": w.get("doi"),
        "primary_topic": {
            "id": pt.get("id"),
            "display_name": pt.get("display_name"),
            "score": pt.get("score"),
            "subfield": (pt.get("subfield") or {}).get("display_name"),
            "field": (pt.get("field") or {}).get("display_name"),
            "domain": (pt.get("domain") or {}).get("display_name"),
        },
        "topics_count": len(w.get("topics") or []),
    }


def _fetch_batch(dois: list[str], api_key: str = "") -> list[dict]:
    results = []
    page = 1
    filter_val = "|".join(dois)
    while True:
        params = {
            "filter": f"doi:{filter_val}",
            "select": "id,doi,locations,primary_topic,topics",
            "per-page": "100",
            "page": str(page),
        }
        if api_key:
            params["api_key"] = api_key
        url = f"{OPENALEX_WORKS_URL}?{urllib.parse.urlencode(params)}"
        req = urllib.request.Request(url, headers={"User-Agent": "Team15-AuthorGraph-Research/1.0"})
        try:
            with urllib.request.urlopen(req, timeout=20) as resp:
                payload = json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            if exc.code == 429:
                wait = int(exc.headers.get("Retry-After", "2") or 2)
                time.sleep(min(wait, 10))
                with urllib.request.urlopen(req, timeout=20) as resp:
                    payload = json.loads(resp.read().decode("utf-8"))
            else:
                raise
        batch = payload.get("results") or []
        results.extend(batch)
        total = int((payload.get("meta") or {}).get("count") or 0)
        if len(results) >= total or not batch:
            break
        page += 1
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=Path("results/research_asia/v5/openalex_pilot/pilot_manifest.json"))
    parser.add_argument("--output", type=Path, default=Path("results/research_asia/v5/openalex_pilot"))
    parser.add_argument("--batch-size", type=int, default=24)
    args = parser.parse_args()

    load_env()
    api_key = os.getenv("OPENALEX_API_KEY", "").strip()
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    papers = manifest["papers"]

    cache_path = args.output / "works_cache.json"
    if cache_path.exists():
        cached = json.loads(cache_path.read_text(encoding="utf-8"))
        works = cached.get("works", [])
        retrieved_at = cached.get("retrieved_at")
        from_cache = True
    else:
        works = []
        for i in range(0, len(papers), args.batch_size):
            chunk = papers[i:i + args.batch_size]
            dois = [f"10.48550/arxiv.{p['paper_id']}" for p in chunk]
            works.extend(_fetch_batch(dois, api_key=api_key))
        # Published DOI fallback for any unmatched paper that has a CSV DOI
        matched_ids = {match_work_for_paper(p["paper_id"], "", works)["paper_id"] for p in papers if match_work_for_paper(p["paper_id"], "", works)["status"] != "not_found"}
        fallback_dois = [ _norm_doi(p["doi"]) for p in papers if p["paper_id"] not in matched_ids and _norm_doi(p["doi"]) ]
        for i in range(0, len(fallback_dois), args.batch_size):
            works.extend(_fetch_batch(fallback_dois[i:i + args.batch_size], api_key=api_key))
        retrieved_at = datetime.now(timezone.utc).isoformat()
        from_cache = False
        raw_json = json.dumps(works, sort_keys=True, ensure_ascii=False).encode("utf-8")
        write_json(cache_path, {
            "retrieved_at": retrieved_at,
            "sha256": hashlib.sha256(raw_json).hexdigest(),
            "work_count": len(works),
            "works": works,
        })

    records = [match_work_for_paper(p["paper_id"], p.get("doi", ""), works) for p in papers]
    status_counts = dict(sorted(Counter(r["status"] for r in records).items()))
    matched = status_counts.get("matched", 0)
    ambiguous = status_counts.get("ambiguous", 0)
    coverage = matched / len(papers) if papers else 0.0

    by_year = {}
    for yr in sorted({p["year"] for p in papers}):
        yr_pids = {p["paper_id"] for p in papers if p["year"] == yr}
        yr_matched = sum(1 for r in records if r["paper_id"] in yr_pids and r["status"] == "matched")
        by_year[str(yr)] = {"total": len(yr_pids), "matched": yr_matched, "coverage": yr_matched / len(yr_pids)}

    by_tier = {}
    for tier in sorted({p["tier"] for p in papers}):
        t_pids = {p["paper_id"] for p in papers if p["tier"] == tier}
        t_matched = sum(1 for r in records if r["paper_id"] in t_pids and r["status"] == "matched")
        by_tier[tier] = {"total": len(t_pids), "matched": t_matched, "coverage": t_matched / len(t_pids)}

    summary = {
        "total_requested": len(papers),
        "from_cache": from_cache,
        "retrieved_at": retrieved_at,
        "status_counts": status_counts,
        "primary_topic_coverage": coverage,
        "ambiguous_count": ambiguous,
        "gate_coverage_85pct": coverage >= 0.85,
        "gate_zero_ambiguous": ambiguous == 0,
        "expansion_gate_passed": (coverage >= 0.85 and ambiguous == 0),
        "by_year": by_year,
        "by_tier": by_tier,
        "cost_usd": 0.0,
        "records": records,
    }
    write_json(args.output / "pilot_results.json", summary)
    print(f"OpenAlex P1: matched={matched}/{len(papers)} ({coverage:.2%}), ambiguous={ambiguous}, gate_passed={summary['expansion_gate_passed']}")


if __name__ == "__main__":
    main()
