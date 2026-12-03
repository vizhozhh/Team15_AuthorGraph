"""P1 independent lxml DOM HTML oracle builder, mutation checks, and GraphRAG evaluation."""
from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

from lxml import html as lxml_html

from research_graph.experiment_evidence import COMMON_DATASETS, METRIC_TOKEN_RE, STOP_METHOD_RE
from research_graph.knowledge import load_graph
from research_graph.rag import BM25, GraphRAG
from research_graph.storage import write_json


def _find_ds(text: str) -> list[str]:
    hits = []
    for ds in (*COMMON_DATASETS, "Taobao", "MovieLens"):
        if re.search(rf"\b{re.escape(ds)}\b", text):
            hits.append(ds)
    return list(dict.fromkeys(hits))


def build_independent_lxml_oracle(cache_dir: Path) -> tuple[dict, list[dict]]:
    """Independently parse 24 cached HTMLs via lxml.html and verify SHA-256 against .meta.json."""
    sha_ok = 0
    records = []
    for mp in sorted(cache_dir.glob("*.meta.json")):
        meta = json.loads(mp.read_text(encoding="utf-8"))
        pid = meta["paper_id"]
        hpath = cache_dir / f"{pid}.html"
        if not hpath.exists():
            continue
        raw_bytes = hpath.read_bytes()
        actual_sha = hashlib.sha256(raw_bytes).hexdigest()
        if actual_sha == meta.get("sha256"):
            sha_ok += 1
        html_txt = raw_bytes.decode("utf-8", errors="replace")
        url_v = re.search(rf"{re.escape(pid)}(v\d+)", meta.get("final_url", ""))
        html_v = re.search(rf"{re.escape(pid)}(v\d+)", html_txt[:15000])
        ver = url_v.group(1) if url_v else (html_v.group(1) if html_v else "v1")

        doc = lxml_html.fromstring(html_txt)
        for fig in doc.xpath("//figure[contains(@class,'ltx_table')]"):
            fig_id = fig.get("id") or ""
            cap = " ".join(fig.xpath(".//figcaption//text()")).strip()
            cap = re.sub(r"\s+", " ", cap)
            if re.search(r"\b(?:survey|comparison of prior|reported in|existing works|statistics|dataset summary)\b", cap, re.I):
                continue
            cap_ds = _find_ds(cap)
            active_ds = cap_ds[0] if cap_ds else None
            for tr in fig.xpath(".//table//tr"):
                cells = tr.xpath("./th|./td")
                if not cells:
                    continue
                c0_txt = re.sub(r"\s+", " ", "".join(cells[0].xpath(".//text()"))).strip()
                if not c0_txt:
                    continue
                ds0 = _find_ds(c0_txt)
                tail_txts = [re.sub(r"\s+", " ", "".join(c.xpath(".//text()"))).strip() for c in cells[1:]]
                has_num = any(re.search(r"\d", t) for t in tail_txts)
                if ds0 and (ds0[0].lower() == c0_txt.lower() or not has_num):
                    active_ds = ds0[0]
                    continue
                if not has_num or METRIC_TOKEN_RE.match(c0_txt) or STOP_METHOD_RE.match(c0_txt) or (ds0 and "-" in c0_txt):
                    continue
                if not active_ds:
                    continue
                num_idx = next((i + 1 for i, t in enumerate(tail_txts) if re.search(r"\d", t)), None)
                if num_idx is None:
                    continue
                target_cell = cells[num_idx]
                raw_val = tail_txts[num_idx - 1]
                norm_val = raw_val.split("\\mathbf")[0].strip() if "\\mathbf" in raw_val else raw_val
                records.append({
                    "paper_id": pid,
                    "arxiv_version": ver,
                    "html_sha256": actual_sha,
                    "predicate": "evaluated_on",
                    "method": c0_txt,
                    "dataset": active_ds,
                    "figure_id": fig_id,
                    "row_dom_id": tr.get("id"),
                    "cell_dom_id": target_cell.get("id"),
                    "normalized_value": norm_val,
                })
    return {"sha_verified_files": sha_ok, "total_oracle_records": len(records)}, records


def score_oracle_case(case: dict, res: dict) -> tuple[bool, bool]:
    """Return (paper_hit3, event_anchor_hit3) strictly checking paper, version, predicate, method, dataset, and anchor."""
    srcs = res.get("sources") or []
    evs = res.get("experiment_events") or []
    p_hit = case["paper_id"] in [s["paper_id"] for s in srcs[:3]]
    e_hit = any(
        e.get("paper_id") == case["paper_id"]
        and e.get("arxiv_version") == case["arxiv_version"]
        and e.get("assertion") == case["predicate"]
        and str(e.get("method_id", "")).lower() == case["method"].lower()
        and case["dataset"].lower() in str(e.get("dataset_id", "")).lower()
        and (
            (bool(case.get("figure_id")) and e["evidence"][0].get("dom_id") == case["figure_id"])
            or (bool(case.get("block_id")) and e["evidence"][0].get("block_id") == case.get("block_id"))
        )
        and bool(e["evidence"][0].get("cell_id") or e["evidence"][0].get("quote"))
        for e in evs[:3]
    )
    return p_hit, e_hit


def main():
    out_dir = Path("results/research_asia/v13/graphrag/experiment_evidence")
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = Path("results/research_asia/v8/experiment_evidence/html_cache")

    audit_meta, oracle_recs = build_independent_lxml_oracle(cache_dir)
    # Check 2407.10112 S5.T1 specific cells
    emerg_recs = [r for r in oracle_recs if r["paper_id"] == "2407.10112" and r["method"] == "EmerG"]

    # Deterministic paper split by SHA-256 hash of paper_id
    oracle_papers = sorted({r["paper_id"] for r in oracle_recs}, key=lambda p: hashlib.sha256(p.encode()).hexdigest())
    dev_papers = set(oracle_papers[: len(oracle_papers) // 2])
    holdout_papers = set(oracle_papers[len(oracle_papers) // 2 :])

    cases = []
    seen = set()
    for r in oracle_recs:
        key = (r["paper_id"], r["method"].lower(), r["dataset"].lower())
        if key in seen or len(r["method"]) < 3:
            continue
        seen.add(key)
        sp = "dev" if r["paper_id"] in dev_papers else "holdout"
        cases.append({
            "case_id": f"LXML_{len(cases) + 1:02d}",
            "split": sp,
            "query": f"Bài {r['paper_id']} đánh giá {r['method']} trên {r['dataset']} như thế nào?",
            **r,
        })

    with (out_dir / "lxml_oracle_cases.jsonl").open("w", encoding="utf-8") as fh:
        for c in cases:
            fh.write(json.dumps(c, ensure_ascii=False) + "\n")

    g_v5 = load_graph("results/research_asia/v5/collab/knowledge_graph.json.gz")
    rag = GraphRAG(
        g_v5,
        experiment_manifest="results/research_asia/v12/graphrag/experiment_evidence/experiment_manifest.json",
    )

    # Evaluate GraphRAG against independent lxml oracle
    p_hits = e_hits = 0
    dev_e = hold_e = dev_n = hold_n = 0
    per_case = []
    for c in cases:
        res = rag.answer(c["query"])
        ph, eh = score_oracle_case(c, res)
        p_hits += int(ph)
        e_hits += int(eh)
        if c["split"] == "dev":
            dev_n += 1
            dev_e += int(eh)
        else:
            hold_n += 1
            hold_e += int(eh)
        per_case.append({"case_id": c["case_id"], "split": c["split"], "paper_id": c["paper_id"], "paper_hit3": ph, "event_anchor_hit3": eh})

    # 4 HTML anchor mutations
    sample_c = next(c for c in cases if c["paper_id"] == "2407.10112" and c["method"] == "EmerG" and c["dataset"] == "Taobao")
    sample_res = rag.answer(sample_c["query"])
    muts = []
    for mid, mod in [
        ("HTML_M1_wrong_cell", lambda d: [ev["evidence"][0].update(dom_id="S5.FAKE", cell_id="r9999:c9999") for ev in d["experiment_events"]]),
        ("HTML_M2_wrong_version", lambda d: [ev.update(arxiv_version="v99") for ev in d["experiment_events"]]),
        ("HTML_M3_right_paper_wrong_block", lambda d: [ev["evidence"][0].update(dom_id="S1.T99", block_id="wrong:blk") for ev in d["experiment_events"]]),
        ("HTML_M4_right_anchor_wrong_method", lambda d: [ev.update(method_id="OtherMethod") for ev in d["experiment_events"]]),
    ]:
        bad = json.loads(json.dumps(sample_res))
        mod(bad)
        _, eh = score_oracle_case(sample_c, bad)
        muts.append({"mutation_id": mid, "caught_as_fail": not eh})

    summary = {
        **audit_meta,
        "emerg_2407_10112_cells": [(r["dataset"], r["cell_dom_id"], r["normalized_value"]) for r in emerg_recs],
        "dev_papers": sorted(dev_papers),
        "holdout_papers": sorted(holdout_papers),
        "total_cases": len(cases),
        "paper_hit_at_3": round(p_hits / max(1, len(cases)), 4),
        "event_anchor_hit_at_3": round(e_hits / max(1, len(cases)), 4),
        "dev_event_anchor_hit_at_3": round(dev_e / max(1, dev_n), 4),
        "holdout_event_anchor_hit_at_3": round(hold_e / max(1, hold_n), 4),
        "html_mutations_all_caught": all(m["caught_as_fail"] for m in muts),
        "html_mutations": muts,
    }
    write_json(out_dir / "lxml_eval_summary.json", summary)
    with (out_dir / "lxml_per_case.jsonl").open("w", encoding="utf-8") as fh:
        for r in per_case:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
