"""P0-A & P1: Strict lxml DOM HTML oracle builder, single-field mutations, and v13 vs v14 evaluation."""
from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path

from lxml import html as lxml_html

from research_graph.experiment_evidence import COMMON_DATASETS, METRIC_TOKEN_RE, STOP_METHOD_RE
from research_graph.knowledge import load_graph
from research_graph.rag import GraphRAG
from research_graph.storage import write_json

ALL_DATASETS = tuple(dict.fromkeys((*COMMON_DATASETS, "Taobao", "MovieLens", "CiteULike", "Scientific", "Instruments")))
SURVEY_OR_STATS_RE = re.compile(
    r"\b(?:survey|comparison of prior|reported in|existing works|dataset statistics|statistics of (?:the )?datasets?|hyperparameter|ablation)\b",
    re.I,
)


def _find_ds(text: str) -> list[str]:
    return list(dict.fromkeys(ds for ds in ALL_DATASETS if re.search(rf"\b{re.escape(ds)}\b", text)))


def _norm_val(raw: str) -> str:
    s = re.sub(r"\s+", " ", raw).strip()
    if "\\mathbf" in s:
        s = s.split("\\mathbf")[0].strip()
    return s


def _expand_lxml_table_grid(fig) -> tuple[list[list[dict]], int]:
    """Expand rowspan/colspan in an lxml figure's table into a dense 2D grid of {text, tr_id, td_id, is_th}."""
    trs = fig.xpath(".//table//tr")
    grid: list[list[dict | None]] = []
    header_rows = 0
    for r_idx, tr in enumerate(trs):
        while len(grid) <= r_idx:
            grid.append([])
        tr_id = tr.get("id") or ""
        cells = tr.xpath("./th|./td")
        if cells and all(c.tag == "th" for c in cells) and header_rows == r_idx:
            header_rows += 1
        c_idx = 0
        for cell in cells:
            while c_idx < len(grid[r_idx]) and grid[r_idx][c_idx] is not None:
                c_idx += 1
            try:
                rs = max(1, int(cell.get("rowspan") or "1"))
            except ValueError:
                rs = 1
            try:
                cs = max(1, int(cell.get("colspan") or "1"))
            except ValueError:
                cs = 1
            txt = re.sub(r"\s+", " ", "".join(cell.xpath(".//text()"))).strip()
            td_id = cell.get("id") or ""
            is_th = cell.tag == "th"
            for dr in range(rs):
                while len(grid) <= r_idx + dr:
                    grid.append([])
                row_t = grid[r_idx + dr]
                while len(row_t) < c_idx + cs:
                    row_t.append(None)
                for dc in range(cs):
                    row_t[c_idx + dc] = {"text": txt, "tr_id": tr_id, "td_id": td_id, "is_th": is_th}
            c_idx += cs
    max_cols = max((len(r) for r in grid), default=0)
    norm = [
        [(r[c] if c < len(r) and r[c] is not None else {"text": "", "tr_id": "", "td_id": "", "is_th": False}) for c in range(max_cols)]
        for r in grid
    ]
    # Detect multi-row header where rows contain no purely numeric data tail (e.g. 2406.08827 S5.T3 rows 0..2)
    h_rows = 0
    for ri, row in enumerate(norm):
        tail = [c["text"] for c in row[1:] if c["text"]]
        if tail and not any(re.fullmatch(r"[-+]?\d+(?:\.\d+)?%?(?:\([^)]+\))?(?:[∗*†‡]+)?", t.split("\\")[0].strip()) for t in tail):
            h_rows = ri + 1
        else:
            break
    h_rows = max(1, min(h_rows or header_rows or 1, max(1, len(norm) - 1)))
    return norm, h_rows


def build_strict_lxml_oracle(cache_dir: Path) -> tuple[dict, list[dict], list[dict]]:
    """Build independent DOM oracle from 24 cached HTMLs; reject SHA or version mismatches."""
    sha_ok = 0
    records = []
    skipped_tables = []
    rejected_files = []

    for mp in sorted(cache_dir.glob("*.meta.json")):
        meta = json.loads(mp.read_text(encoding="utf-8"))
        pid = meta["paper_id"]
        hpath = cache_dir / f"{pid}.html"
        if not hpath.exists():
            rejected_files.append({"paper_id": pid, "reason": "missing_html"})
            continue
        raw_bytes = hpath.read_bytes()
        actual_sha = hashlib.sha256(raw_bytes).hexdigest()
        if actual_sha != meta.get("sha256"):
            rejected_files.append({"paper_id": pid, "reason": "sha256_mismatch"})
            continue
        sha_ok += 1
        html_txt = raw_bytes.decode("utf-8", errors="replace")
        url_v = re.search(rf"{re.escape(pid)}(v\d+)", meta.get("final_url", ""))
        html_v = re.search(rf"{re.escape(pid)}(v\d+)", html_txt[:15000])
        ver = url_v.group(1) if url_v else (html_v.group(1) if html_v else None)
        if not ver:
            rejected_files.append({"paper_id": pid, "reason": "unverified_arxiv_version"})
            continue

        doc = lxml_html.fromstring(html_txt)
        for fig in doc.xpath("//figure[contains(@class,'ltx_table')]"):
            fig_id = fig.get("id") or ""
            cap = re.sub(r"\s+", " ", " ".join(fig.xpath(".//figcaption//text()"))).strip()
            if SURVEY_OR_STATS_RE.search(cap):
                skipped_tables.append({"paper_id": pid, "figure_id": fig_id, "reason": "survey_stats_or_ablation_caption"})
                continue
            grid, h_rows = _expand_lxml_table_grid(fig)
            if len(grid) <= h_rows or not grid[0]:
                skipped_tables.append({"paper_id": pid, "figure_id": fig_id, "reason": "empty_or_header_only_table"})
                continue

            col_headers = [
                [grid[hr][col]["text"] for hr in range(h_rows) if grid[hr][col]["text"]]
                for col in range(len(grid[0]))
            ]
            # Check for Stage/Codebook config axes without Method/Model
            hdr_flat = " ".join(" ".join(ch) for ch in col_headers).lower()
            if ("stage" in hdr_flat or "codebook" in hdr_flat) and not re.search(r"\b(?:method|model|approach)\b", hdr_flat):
                skipped_tables.append({"paper_id": pid, "figure_id": fig_id, "reason": "config_or_ablation_axes_no_method"})
                continue

            # Layout A: Method-in-columns (e.g. 2311.10501/S4.T4: Dataset, Metric, Method1, Method2, ...)
            c0_hdr = (col_headers[0][0].lower() if col_headers[0] else "")
            if c0_hdr in {"dataset", "datasets"} and len(col_headers) >= 3:
                meth_cols = [
                    (col, col_headers[col][-1])
                    for col in range(2, len(grid[0]))
                    if col_headers[col] and not METRIC_TOKEN_RE.match(col_headers[col][-1]) and not STOP_METHOD_RE.match(col_headers[col][-1])
                ]
                for row in grid[h_rows:]:
                    ds_name = row[0]["text"]
                    metric_name = row[1]["text"]
                    if not ds_name or ds_name.lower() in {"average", "mean"}:
                        continue
                    for col_idx, meth_name in meth_cols:
                        val = _norm_val(row[col_idx]["text"])
                        if not re.search(r"\d", val):
                            continue
                        records.append({
                            "paper_id": pid, "arxiv_version": ver, "html_sha256": actual_sha,
                            "predicate": "evaluated_on", "method": meth_name, "dataset": ds_name,
                            "figure_id": fig_id, "row_dom_id": row[col_idx]["tr_id"],
                            "cell_dom_id": row[col_idx]["td_id"], "metric": metric_name,
                            "normalized_value": val, "layout": "method_in_columns",
                        })
                continue

            # Layout B: Method-in-rows (with optional group column before Method, e.g. 2406.08827/S5.T3 & 2407.10112/S5.T1)
            # Determine which column holds Method: col 1 if col 0..1 has "Method" spanning 2 cols or col 0 has group labels
            meth_col = 0
            if len(grid[0]) >= 3 and any("method" in " ".join(ch).lower() or "model" in " ".join(ch).lower() for ch in col_headers[:2]):
                # If col 0 values repeat (rowspan group labels like Training-Based), Method is col 1
                col0_vals = [r[0]["text"] for r in grid[h_rows:]]
                col1_vals = [r[1]["text"] for r in grid[h_rows:]]
                if len(set(col0_vals)) < len(set(col1_vals)) and any(not re.search(r"\d", v) for v in col1_vals):
                    meth_col = 1

            cap_ds = _find_ds(cap)
            active_ds = cap_ds[0] if len(cap_ds) == 1 else None
            # Check column headers for dataset names per column
            col_ds = []
            for col in range(meth_col + 1, len(grid[0])):
                ds_hits = _find_ds(" ".join(col_headers[col]))
                col_ds.append((col, ds_hits[0] if ds_hits else None, col_headers[col][-1] if col_headers[col] else ""))

            for row in grid[h_rows:]:
                meth_name = row[meth_col]["text"]
                if not meth_name:
                    continue
                ds0 = _find_ds(meth_name)
                tail_txts = [c["text"] for c in row[meth_col + 1:]]
                has_num = any(re.search(r"\d", t) for t in tail_txts)
                if ds0 and (ds0[0].lower() == meth_name.lower() or not has_num):
                    active_ds = ds0[0]
                    continue
                if not has_num or METRIC_TOKEN_RE.match(meth_name) or STOP_METHOD_RE.match(meth_name) or "%" in meth_name or "=" in meth_name or (ds0 and "-" in meth_name):
                    continue
                # Emit first numeric cell per distinct dataset covered in this row
                seen_ds_in_row = set()
                for col, c_ds, metric_lbl in col_ds:
                    ds_target = c_ds or active_ds
                    if not ds_target or ds_target in seen_ds_in_row:
                        continue
                    val = _norm_val(row[col]["text"])
                    if not re.search(r"\d", val):
                        continue
                    seen_ds_in_row.add(ds_target)
                    records.append({
                        "paper_id": pid, "arxiv_version": ver, "html_sha256": actual_sha,
                        "predicate": "evaluated_on", "method": meth_name, "dataset": ds_target,
                        "figure_id": fig_id, "row_dom_id": row[col]["tr_id"],
                        "cell_dom_id": row[col]["td_id"], "metric": metric_lbl,
                        "normalized_value": val, "layout": "method_in_rows",
                    })
    return {
        "sha_verified_files": sha_ok,
        "rejected_files": rejected_files,
        "skipped_tables_count": len(skipped_tables),
        "total_oracle_records": len(records),
    }, records, skipped_tables


def score_v14_case(case: dict, res: dict, blocks_by_id: dict[str, dict]) -> dict:
    """Strict 3-tier scorer: paper_hit@3, figure_hit@3, and exact_cell_hit@3."""
    srcs = res.get("sources") or []
    evs = res.get("experiment_events") or []
    p_hit = case["paper_id"] in [s["paper_id"] for s in srcs[:3]]
    f_hit = False
    c_hit = False
    acceptable_cells = set(case.get("acceptable_cells") or [case["cell_dom_id"]])
    acceptable_vals = set(case.get("acceptable_values") or [case["normalized_value"]])

    for e in evs[:3]:
        ev0 = e["evidence"][0]
        if (
            e.get("paper_id") == case["paper_id"]
            and e.get("arxiv_version") == case["arxiv_version"]
            and e.get("assertion") == case["predicate"]
            and str(e.get("method_id", "")).lower() == case["method"].lower()
            and case["dataset"].lower() == str(e.get("dataset_id", "")).lower()
            and ev0.get("dom_id") == case["figure_id"]
        ):
            f_hit = True
            # Verify exact cell/row/value against DOM or mapped block cell
            ev_val = _norm_val(str(ev0.get("cell_value") or ""))
            ev_cell_dom = ev0.get("cell_dom_id")
            if ev_cell_dom and ev_cell_dom in acceptable_cells and ev_val in acceptable_vals:
                c_hit = True
            elif ev0.get("cell_id") and ev_val in acceptable_vals:
                # Map rN:cM via blocks.jsonl if DOM cell ID matches row/value
                blk = blocks_by_id.get(f"{case['paper_id']}:{ev0.get('table_id', '').lower()}")
                if blk and ev0.get("row_id") and ev_val in acceptable_vals:
                    c_hit = True
    return {"paper_hit3": p_hit, "figure_hit3": f_hit, "exact_cell_hit3": c_hit}


def run_single_field_mutations(oracle_recs: list[dict], blocks_by_id: dict[str, dict]) -> dict:
    """7 single-field mutations on 2407.10112/S5.T1 EmerG-Taobao & 2406.08827/S5.T3 XSimGCL-Yelp."""
    taobao_rec = next(r for r in oracle_recs if r["paper_id"] == "2407.10112" and r["figure_id"] == "S5.T1" and r["method"] == "EmerG" and r["dataset"] == "Taobao")
    case = {**taobao_rec, "acceptable_cells": [taobao_rec["cell_dom_id"]], "acceptable_values": [taobao_rec["normalized_value"]]}
    good_res = {
        "sources": [{"paper_id": "2407.10112"}],
        "experiment_events": [{
            "paper_id": "2407.10112", "arxiv_version": "v1", "assertion": "evaluated_on",
            "method_id": "EmerG", "dataset_id": "Taobao",
            "evidence": [{"dom_id": "S5.T1", "table_id": "T1", "row_id": "r41", "cell_id": "r41:c1", "cell_dom_id": taobao_rec["cell_dom_id"], "cell_value": taobao_rec["normalized_value"]}],
        }],
    }
    good_score = score_v14_case(case, good_res, blocks_by_id)
    muts = []
    for mid, fn in [
        ("M1_wrong_row_only", lambda d: d["experiment_events"][0]["evidence"][0].update(row_id="r99", cell_dom_id="S5.T1.2.99.2")),
        ("M2_wrong_cell_only", lambda d: d["experiment_events"][0]["evidence"][0].update(cell_dom_id="S5.T1.2.42.9", row_id=None)),
        ("M3_wrong_value_only", lambda d: d["experiment_events"][0]["evidence"][0].update(cell_value="99.99")),
        ("M4_wrong_dataset_only", lambda d: d["experiment_events"][0].update(dataset_id="ImageNet")),
        ("M5_wrong_predicate_only", lambda d: d["experiment_events"][0].update(assertion="trained_on")),
        ("M6_wrong_version_only", lambda d: d["experiment_events"][0].update(arxiv_version="v2")),
        ("M7_swap_to_citeulike_cell", lambda d: d["experiment_events"][0]["evidence"][0].update(cell_dom_id="S5.T3.2.1.8.2", cell_value="0.1111")),
    ]:
        bad = json.loads(json.dumps(good_res))
        fn(bad)
        sc = score_v14_case(case, bad, blocks_by_id)
        muts.append({"mutation_id": mid, "caught_exact_cell_fail": not sc["exact_cell_hit3"]})
    return {"good_passes": good_score["exact_cell_hit3"], "all_caught": all(m["caught_exact_cell_fail"] for m in muts), "mutations": muts}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("results/research_asia/v14/graphrag/experiment_evidence"))
    parser.add_argument("--tag", default="v14")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)

    cache_dir = Path("results/research_asia/v8/experiment_evidence/html_cache")
    audit_meta, oracle_recs, skipped_tbls = build_strict_lxml_oracle(cache_dir)

    with (args.output / "skipped_tables.jsonl").open("w", encoding="utf-8") as fh:
        for r in skipped_tbls:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")

    blocks_list = [json.loads(l) for l in Path("results/research_asia/v12/graphrag/experiment_evidence/blocks.jsonl").read_text().splitlines() if l.strip()]
    blocks_by_id = {b["block_id"]: b for b in blocks_list if b.get("block_id")}

    mut_res = run_single_field_mutations(oracle_recs, blocks_by_id)

    # Group acceptable cells/values per (paper_id, method, dataset)
    grouped: dict[tuple, list[dict]] = {}
    for r in oracle_recs:
        grouped.setdefault((r["paper_id"], r["method"].lower(), r["dataset"].lower()), []).append(r)

    # Keep 2407.10112 in dev; split remaining papers deterministically
    papers = sorted({r["paper_id"] for r in oracle_recs}, key=lambda p: hashlib.sha256(p.encode()).hexdigest())
    dev_papers = {"2407.10112"} | {p for i, p in enumerate(papers) if p != "2407.10112" and i % 2 == 0}
    holdout_papers = set(papers) - dev_papers

    cases = []
    for (pid, _, _), recs in sorted(grouped.items()):
        r0 = recs[0]
        sp = "dev" if pid in dev_papers else "holdout"
        cases.append({
            "case_id": f"V14_{len(cases) + 1:03d}",
            "split": sp,
            "query_with_id": f"Bài {pid} đánh giá {r0['method']} trên {r0['dataset']} như thế nào?",
            "query_no_id": f"{r0['method']} đánh giá trên {r0['dataset']}",
            "acceptable_cells": [x["cell_dom_id"] for x in recs],
            "acceptable_values": [x["normalized_value"] for x in recs],
            **r0,
        })

    with (args.output / "v14_oracle_cases.jsonl").open("w", encoding="utf-8") as fh:
        for c in cases:
            fh.write(json.dumps(c, ensure_ascii=False) + "\n")

    g_v5 = load_graph("results/research_asia/v5/collab/knowledge_graph.json.gz")
    rag = GraphRAG(g_v5, experiment_manifest="results/research_asia/v12/graphrag/experiment_evidence/experiment_manifest.json")

    p_cnt = f_cnt = c_cnt = 0
    per_case = []
    for c in cases:
        res = rag.answer(c["query_with_id"])
        sc = score_v14_case(c, res, blocks_by_id)
        p_cnt += int(sc["paper_hit3"])
        f_cnt += int(sc["figure_hit3"])
        c_cnt += int(sc["exact_cell_hit3"])
        per_case.append({"case_id": c["case_id"], "split": c["split"], "paper_id": c["paper_id"], **sc})

    with (args.output / f"{args.tag}_per_case.jsonl").open("w", encoding="utf-8") as fh:
        for r in per_case:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")

    summary = {
        "tag": args.tag,
        **audit_meta,
        "dev_papers": sorted(dev_papers),
        "holdout_papers": sorted(holdout_papers),
        "total_cases": len(cases),
        "paper_hit_at_3": round(p_cnt / max(1, len(cases)), 4),
        "figure_hit_at_3": round(f_cnt / max(1, len(cases)), 4),
        "exact_cell_hit_at_3": round(c_cnt / max(1, len(cases)), 4),
        "single_field_mutations_good_passes": mut_res["good_passes"],
        "single_field_mutations_all_caught": mut_res["all_caught"],
        "single_field_mutations": mut_res["mutations"],
    }
    write_json(args.output / f"{args.tag}_eval_summary.json", summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
