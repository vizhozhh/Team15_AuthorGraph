"""P0-A & P1: Paired-tuple lxml DOM HTML oracle, 8 single-field mutations, decoupled replay & A/B/C scorer."""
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

ALL_DATASETS = tuple(dict.fromkeys((*COMMON_DATASETS, "Taobao", "MovieLens", "CiteULike", "Scientific", "Instruments", "Lazada", "Criteo")))
SURVEY_OR_STATS_RE = re.compile(
    r"\b(?:survey|comparison of prior|reported in|existing works|dataset statistics|statistics of (?:the )?datasets?|statistics of datasets?|hyperparameter|ablation)\b",
    re.I,
)
BAD_ORACLE_METHOD_RE = re.compile(
    r"^(?:#|avg\.?|auuc|qini|krini|u@|r@|p@|n@|hr@|ndcg|recall|precision|map|mrr|hit|auc|f1|rmse|mae|logloss)",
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
            for dr in range(rs):
                while len(grid) <= r_idx + dr:
                    grid.append([])
                row_t = grid[r_idx + dr]
                while len(row_t) < c_idx + cs:
                    row_t.append(None)
                for dc in range(cs):
                    row_t[c_idx + dc] = {"text": txt, "tr_id": tr_id, "td_id": td_id}
            c_idx += cs
    max_cols = max((len(r) for r in grid), default=0)
    norm = [
        [(r[c] if c < len(r) and r[c] is not None else {"text": "", "tr_id": "", "td_id": ""}) for c in range(max_cols)]
        for r in grid
    ]
    h_rows = 0
    for ri, row in enumerate(norm):
        tail = [c["text"] for c in row[1:] if c["text"]]
        if tail and not any(re.fullmatch(r"[-+]?\d+(?:\.\d+)?%?(?:\([^)]+\))?(?:[∗*†‡]+)?", t.split("\\")[0].strip()) for t in tail):
            h_rows = ri + 1
        else:
            break
    h_rows = max(1, min(h_rows or header_rows or 1, max(1, len(norm) - 1)))
    return norm, h_rows


def build_v15_lxml_oracle(cache_dir: Path) -> tuple[dict, list[dict], list[dict]]:
    sha_ok = 0
    records = []
    skipped_tables = []

    for mp in sorted(cache_dir.glob("*.meta.json")):
        meta = json.loads(mp.read_text(encoding="utf-8"))
        pid = meta["paper_id"]
        hpath = cache_dir / f"{pid}.html"
        if not hpath.exists():
            continue
        raw_bytes = hpath.read_bytes()
        actual_sha = hashlib.sha256(raw_bytes).hexdigest()
        if actual_sha != meta.get("sha256"):
            continue
        sha_ok += 1
        html_txt = raw_bytes.decode("utf-8", errors="replace")
        url_v = re.search(rf"{re.escape(pid)}(v\d+)", meta.get("final_url", ""))
        html_v = re.search(rf"{re.escape(pid)}(v\d+)", html_txt[:15000])
        ver = url_v.group(1) if url_v else (html_v.group(1) if html_v else None)
        if not ver:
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
            hdr_flat = " ".join(" ".join(ch) for ch in col_headers).lower()
            # Reject dataset statistics tables (e.g. #Users/#Items/#Interactions, 2207.05584/S4.T1, 2207.09051/S4.T1)
            if any(tok in hdr_flat for tok in ("#users", "#items", "#interactions", "# users", "# items", "# interactions", "sparsity")):
                skipped_tables.append({"paper_id": pid, "figure_id": fig_id, "reason": "dataset_statistics_table"})
                continue
            if ("stage" in hdr_flat or "codebook" in hdr_flat) and not re.search(r"\b(?:method|model|approach)\b", hdr_flat):
                skipped_tables.append({"paper_id": pid, "figure_id": fig_id, "reason": "config_or_ablation_axes_no_method"})
                continue

            c0_hdr = (col_headers[0][0].lower() if col_headers[0] else "")
            if c0_hdr in {"dataset", "datasets"} and len(col_headers) >= 3:
                meth_cols = [
                    (col, col_headers[col][-1])
                    for col in range(2, len(grid[0]))
                    if col_headers[col]
                    and not METRIC_TOKEN_RE.match(col_headers[col][-1])
                    and not STOP_METHOD_RE.match(col_headers[col][-1])
                    and not BAD_ORACLE_METHOD_RE.match(col_headers[col][-1])
                ]
                if not meth_cols:
                    skipped_tables.append({"paper_id": pid, "figure_id": fig_id, "reason": "no_valid_method_columns"})
                    continue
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

            meth_col = 0
            if len(grid[0]) >= 3 and any("method" in " ".join(ch).lower() or "model" in " ".join(ch).lower() for ch in col_headers[:2]):
                col0_vals = [r[0]["text"] for r in grid[h_rows:]]
                col1_vals = [r[1]["text"] for r in grid[h_rows:]]
                if len(set(col0_vals)) < len(set(col1_vals)) and any(not re.search(r"\d", v) for v in col1_vals):
                    meth_col = 1

            cap_ds = _find_ds(cap)
            active_ds = cap_ds[0] if len(cap_ds) == 1 else None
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
                if (
                    not has_num
                    or METRIC_TOKEN_RE.match(meth_name)
                    or STOP_METHOD_RE.match(meth_name)
                    or BAD_ORACLE_METHOD_RE.match(meth_name)
                    or "%" in meth_name or "=" in meth_name
                    or (ds0 and "-" in meth_name)
                ):
                    continue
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
        "skipped_tables_count": len(skipped_tables),
        "total_oracle_records": len(records),
    }, records, skipped_tables


def score_paired_tuple(case: dict, res: dict) -> dict:
    """Paired-tuple scorer: checks paper, figure, and exact (cell_dom_id, row_dom_id, normalized_value, html_sha256) together."""
    srcs = res.get("sources") or []
    evs = res.get("experiment_events") or []
    p_hit = case["paper_id"] in [s["paper_id"] for s in srcs[:3]]
    f_hit = False
    c_hit = False
    if not p_hit:
        return {"paper_hit3": False, "figure_hit3": False, "exact_cell_hit3": False}

    acceptable_tuples = case["acceptable_evidence"]
    for e in evs[:3]:
        ev0 = e["evidence"][0]
        ev_val = _norm_val(str(ev0.get("cell_value") or ""))
        for acc in acceptable_tuples:
            if (
                e.get("paper_id") == acc["paper_id"]
                and e.get("arxiv_version") == acc["arxiv_version"]
                and e.get("assertion") == acc["predicate"]
                and str(e.get("method_id", "")).lower() == acc["method"].lower()
                and acc["dataset"].lower() == str(e.get("dataset_id", "")).lower()
                and ev0.get("dom_id") == acc["figure_id"]
            ):
                f_hit = True
                # Paired exact cell check: requires matching cell_dom_id, row_dom_id, normalized_value, AND html_sha256 (no rN:cM fallback!)
                if (
                    ev0.get("cell_dom_id") == acc["cell_dom_id"]
                    and (not acc.get("row_dom_id") or ev0.get("row_dom_id") == acc["row_dom_id"])
                    and ev_val == acc["normalized_value"]
                    and ev0.get("source_sha256") == acc["html_sha256"]
                ):
                    c_hit = True
    return {"paper_hit3": p_hit, "figure_hit3": f_hit, "exact_cell_hit3": c_hit}


def run_v15_8_mutations(oracle_recs: list[dict]) -> dict:
    """8 single-field mutations on EmerG-Taobao real evidence tuple."""
    t_rec = next(r for r in oracle_recs if r["paper_id"] == "2407.10112" and r["figure_id"] == "S5.T1" and r["method"] == "EmerG" and r["dataset"] == "Taobao")
    case = {"paper_id": t_rec["paper_id"], "acceptable_evidence": [t_rec]}
    good_res = {
        "sources": [{"paper_id": "2407.10112"}],
        "experiment_events": [{
            "paper_id": "2407.10112", "arxiv_version": t_rec["arxiv_version"], "assertion": "evaluated_on",
            "method_id": "EmerG", "dataset_id": "Taobao",
            "evidence": [{
                "dom_id": t_rec["figure_id"], "row_dom_id": t_rec["row_dom_id"],
                "cell_dom_id": t_rec["cell_dom_id"], "cell_value": t_rec["normalized_value"],
                "source_sha256": t_rec["html_sha256"],
            }],
        }],
    }
    good_ok = score_paired_tuple(case, good_res)["exact_cell_hit3"]
    muts = []
    for mid, fn in [
        ("M1_wrong_row_dom_id", lambda d: d["experiment_events"][0]["evidence"][0].update(row_dom_id="S5.T1.2.99")),
        ("M2_wrong_cell_dom_id", lambda d: d["experiment_events"][0]["evidence"][0].update(cell_dom_id="S5.T1.2.42.9")),
        ("M3_wrong_value_other_cell", lambda d: d["experiment_events"][0]["evidence"][0].update(cell_value="13.99(0.05)")),
        ("M4_wrong_html_sha256", lambda d: d["experiment_events"][0]["evidence"][0].update(source_sha256="0" * 64)),
        ("M5_missing_sources", lambda d: d.update(sources=[])),
        ("M6_wrong_dataset", lambda d: d["experiment_events"][0].update(dataset_id="MovieLens")),
        ("M7_wrong_predicate", lambda d: d["experiment_events"][0].update(assertion="trained_on")),
        ("M8_wrong_version", lambda d: d["experiment_events"][0].update(arxiv_version="v2")),
    ]:
        bad = json.loads(json.dumps(good_res))
        fn(bad)
        sc = score_paired_tuple(case, bad)
        muts.append({"mutation_id": mid, "caught": not sc["exact_cell_hit3"]})
    return {"good_passes": good_ok, "all_caught": all(m["caught"] for m in muts), "mutations": muts}


def replay_engine(cases: list[dict], manifest_path: Path, raw_out: Path) -> None:
    """Replay engine + manifest over cases and write raw responses JSONL."""
    g_v5 = load_graph("results/research_asia/v5/collab/knowledge_graph.json.gz")
    rag = GraphRAG(g_v5, experiment_manifest=manifest_path)
    raw_out.parent.mkdir(parents=True, exist_ok=True)
    with raw_out.open("w", encoding="utf-8") as fh:
        for c in cases:
            res = rag.answer(c["query_with_id"])
            fh.write(json.dumps({"case_id": c["case_id"], "split": c["split"], "layout": c["layout"], "paper_id": c["paper_id"], "response": res}, ensure_ascii=False) + "\n")


def score_raw_file(cases: list[dict], raw_path: Path) -> dict:
    case_map = {c["case_id"]: c for c in cases}
    p_cnt = f_cnt = c_cnt = total = 0
    by_layout = {}
    by_split = {}
    for line in raw_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        c = case_map[row["case_id"]]
        sc = score_paired_tuple(c, row["response"])
        total += 1
        p_cnt += int(sc["paper_hit3"])
        f_cnt += int(sc["figure_hit3"])
        c_cnt += int(sc["exact_cell_hit3"])
        for bucket, key in ((by_layout, c["layout"]), (by_split, c["split"])):
            st = bucket.setdefault(key, {"total": 0, "paper_hit3": 0, "figure_hit3": 0, "exact_cell_hit3": 0})
            st["total"] += 1
            st["paper_hit3"] += int(sc["paper_hit3"])
            st["figure_hit3"] += int(sc["figure_hit3"])
            st["exact_cell_hit3"] += int(sc["exact_cell_hit3"])
    return {
        "total_cases": total,
        "paper_hit_at_3": round(p_cnt / max(1, total), 4),
        "figure_hit_at_3": round(f_cnt / max(1, total), 4),
        "exact_cell_hit_at_3": round(c_cnt / max(1, total), 4),
        "by_layout": by_layout,
        "by_split": by_split,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=["capture-a", "eval-abc"], default="capture-a")
    parser.add_argument("--output", type=Path, default=Path("results/research_asia/v15/graphrag/benchmark"))
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)

    cache_dir = Path("results/research_asia/v8/experiment_evidence/html_cache")
    audit_meta, oracle_recs, skipped_tbls = build_v15_lxml_oracle(cache_dir)
    mut_res = run_v15_8_mutations(oracle_recs)
    write_json(args.output / "v15_mutations.json", mut_res)

    grouped: dict[tuple, list[dict]] = {}
    for r in oracle_recs:
        grouped.setdefault((r["paper_id"], r["method"].lower(), r["dataset"].lower()), []).append(r)

    papers = sorted({r["paper_id"] for r in oracle_recs}, key=lambda p: hashlib.sha256(p.encode()).hexdigest())
    dev_papers = {"2407.10112", "2311.10501", "2207.09051", "2406.08827"} | {
        p for i, p in enumerate(papers) if p not in {"2407.10112", "2311.10501", "2207.09051", "2406.08827"} and i % 2 == 0
    }
    cases = []
    for (pid, _, _), recs in sorted(grouped.items()):
        r0 = recs[0]
        cases.append({
            "case_id": f"V15_{len(cases) + 1:03d}",
            "split": "dev" if pid in dev_papers else "holdout",
            "paper_id": pid,
            "layout": r0["layout"],
            "query_with_id": f"Bài {pid} đánh giá {r0['method']} trên {r0['dataset']} như thế nào?",
            "acceptable_evidence": recs,
        })
    cases_path = args.output / "v15_oracle_cases.jsonl"
    with cases_path.open("w", encoding="utf-8") as fh:
        for c in cases:
            fh.write(json.dumps(c, ensure_ascii=False) + "\n")
    with (args.output / "skipped_tables.jsonl").open("w", encoding="utf-8") as fh:
        for r in skipped_tbls:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")

    man_v12 = Path("results/research_asia/v12/graphrag/experiment_evidence/experiment_manifest.json")
    if args.mode == "capture-a":
        raw_a = args.output / "raw_A_v14_v12.jsonl"
        replay_engine(cases, man_v12, raw_a)
        sc_a = score_raw_file(cases, raw_a)
        write_json(args.output / "summary_A.json", {**audit_meta, "mutations_all_caught": mut_res["all_caught"], "config_A": sc_a})
        print(json.dumps({"oracle": audit_meta, "mutations_all_caught": mut_res["all_caught"], "config_A": sc_a}, ensure_ascii=False, indent=2))
    else:
        man_v15 = Path("results/research_asia/v15/graphrag/experiment_evidence_v15/experiment_manifest.json")
        raw_a = args.output / "raw_A_v14_v12.jsonl"
        raw_b = args.output / "raw_B_v15_v12.jsonl"
        raw_c = args.output / "raw_C_v15_v15.jsonl"
        replay_engine(cases, man_v12, raw_b)
        replay_engine(cases, man_v15, raw_c)
        res = {
            "oracle": audit_meta,
            "mutations_all_caught": mut_res["all_caught"],
            "A_v14_v12": score_raw_file(cases, raw_a) if raw_a.exists() else None,
            "B_v15_v12": score_raw_file(cases, raw_b),
            "C_v15_v15": score_raw_file(cases, raw_c),
        }
        write_json(args.output / "summary_ABC.json", res)
        print(json.dumps(res, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
