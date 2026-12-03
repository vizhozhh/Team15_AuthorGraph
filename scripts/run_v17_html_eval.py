"""V17 HTML oracle, explicit k=3 & diagnostic @12 scorer, 237-question intersection & 151-case metric recovery."""
from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path

from lxml import html as lxml_html

from research_graph.experiment_evidence import (
    COMMON_DATASETS,
    CONFIG_ROW_RE,
    CONFIG_TABLE_RE,
    METRIC_TOKEN_RE,
    STOP_METHOD_RE,
    _extract_metric_from_text,
    _extract_phase_from_text,
)
from research_graph.knowledge import load_graph
from research_graph.rag import GraphRAG
from research_graph.storage import write_json

ALL_DATASETS = tuple(dict.fromkeys((*COMMON_DATASETS, "Taobao", "MovieLens", "CiteULike", "Pinterest", "Scientific", "Instruments", "Lazada", "Criteo")))
SURVEY_OR_STATS_RE = re.compile(r"\b(?:survey|comparison of prior|reported in|existing works|ablation)\b", re.I)
BAD_ORACLE_METHOD_RE = re.compile(
    r"^(?:#|avg\.?|auuc|qini|krini|u@|r@|p@|n@|hr@|ndcg|recall|precision|map|mrr|hit|auc|f1|rmse|mae|logloss)",
    re.I,
)


def _find_ds(text: str) -> list[str]:
    return list(dict.fromkeys(ds for ds in ALL_DATASETS if re.search(rf"\b{re.escape(ds)}\b", text, re.I)))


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
        if tail and all((not re.search(r"\d", t)) or bool(_extract_metric_from_text(t)) for t in tail):
            h_rows = ri + 1
        else:
            break
    h_rows = max(1, min(h_rows or header_rows or 1, max(1, len(norm) - 1)))
    return norm, h_rows


def build_v17_lxml_oracle(cache_dir: Path) -> tuple[dict, list[dict], list[dict]]:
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
        if meta.get("sha256") != actual_sha:
            raise AssertionError(f"SHA mismatch on {hpath}")
        sha_ok += 1
        m_ver = re.search(rf"{re.escape(pid)}(v\d+)", meta.get("final_url", ""))
        if not m_ver:
            m_ver = re.search(rf"{re.escape(pid)}(v\d+)", raw_bytes[:15000].decode("utf-8", errors="ignore"))
        ver = m_ver.group(1) if m_ver else "v1"
        src_uri = meta.get("final_url") or f"https://arxiv.org/html/{pid}{ver}"

        doc = lxml_html.fromstring(raw_bytes)
        for fig in doc.xpath("//figure[starts-with(@id, 'S') and .//table]"):
            fig_id = fig.get("id") or ""
            cap = re.sub(r"\s+", " ", "".join(fig.xpath("./figcaption//text()"))).strip()
            grid, h_rows = _expand_lxml_table_grid(fig)
            if not grid or len(grid) <= h_rows or len(grid[0]) < 2:
                skipped_tables.append({"paper_id": pid, "figure_id": fig_id, "reason": "empty_or_narrow_table"})
                continue
            col_headers = [
                [grid[hr][c]["text"] for hr in range(h_rows) if grid[hr][c]["text"]]
                for c in range(len(grid[0]))
            ]
            flat_hdr = " ".join(" ".join(ch) for ch in col_headers)
            if CONFIG_TABLE_RE.search(cap + " " + flat_hdr) or SURVEY_OR_STATS_RE.search(cap):
                skipped_tables.append({"paper_id": pid, "figure_id": fig_id, "reason": "config_stats_or_survey_table"})
                continue

            h0_txt = " ".join(col_headers[0]).lower()
            is_meth_cols = (
                "dataset" in h0_txt
                and "method" not in h0_txt
                and not _find_ds(flat_hdr)
                and any(
                    ch and not METRIC_TOKEN_RE.match(ch[-1]) and not STOP_METHOD_RE.match(ch[-1]) and not CONFIG_ROW_RE.match(ch[-1])
                    for ch in col_headers[1:]
                )
            )
            if is_meth_cols:
                active_ds = None
                for row in grid[h_rows:]:
                    c0 = row[0]["text"]
                    ds_hits = _find_ds(c0)
                    if ds_hits:
                        active_ds = ds_hits[0]
                    ds_name = ds_hits[0] if ds_hits else active_ds
                    if not ds_name:
                        continue
                    for col_idx in range(1, len(row)):
                        val = _norm_val(row[col_idx]["text"])
                        if not re.search(r"\d", val):
                            continue
                        hdr_parts = col_headers[col_idx]
                        hp_str = " / ".join(hdr_parts)
                        meth_name = hdr_parts[-1] if hdr_parts else ""
                        if not meth_name or METRIC_TOKEN_RE.match(meth_name) or STOP_METHOD_RE.match(meth_name) or CONFIG_ROW_RE.match(meth_name) or re.search(r"^(?:improv|ours|setting|metric|dataset)", meth_name, re.I):
                            continue
                        metric_name = _extract_metric_from_text(hp_str) or _extract_metric_from_text(row[1]["text"]) or _extract_metric_from_text(c0)
                        phase_name = _extract_phase_from_text(hp_str) or _extract_phase_from_text(cap)
                        records.append({
                            "paper_id": pid, "arxiv_version": ver, "source_uri": src_uri, "html_sha256": actual_sha,
                            "predicate": "evaluated_on", "method": meth_name, "dataset": ds_name,
                            "figure_id": fig_id, "row_dom_id": row[col_idx]["tr_id"],
                            "cell_dom_id": row[col_idx]["td_id"], "metric": metric_name, "phase": phase_name,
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
            active_hdrs = [" / ".join(ch) for ch in col_headers]
            col_ds = []
            for col in range(meth_col + 1, len(grid[0])):
                ds_hits = _find_ds(" ".join(col_headers[col]))
                col_ds.append((col, ds_hits[0] if ds_hits else None))

            for row in grid[h_rows:]:
                meth_name = row[meth_col]["text"]
                if not meth_name:
                    continue
                ds0 = _find_ds(meth_name)
                tail_txts = [c["text"] for c in row[meth_col + 1:]]
                has_num = any(re.search(r"\d", t) for t in tail_txts)
                if ds0 and (ds0[0].lower() == meth_name.lower() or not has_num):
                    active_ds = ds0[0]
                    for ci in range(meth_col + 1, len(row)):
                        sub_txt = row[ci]["text"].strip()
                        if sub_txt:
                            if _extract_metric_from_text(sub_txt):
                                base_hp = re.sub(r"\s*/\s*[^/]+$", "", active_hdrs[ci]) if _extract_metric_from_text(active_hdrs[ci]) else active_hdrs[ci]
                                active_hdrs[ci] = f"{base_hp} / {sub_txt}".strip(" /")
                            else:
                                active_hdrs[ci] = sub_txt
                    continue
                if (
                    not has_num
                    or CONFIG_ROW_RE.match(meth_name)
                    or METRIC_TOKEN_RE.match(meth_name)
                    or STOP_METHOD_RE.match(meth_name)
                    or BAD_ORACLE_METHOD_RE.match(meth_name)
                    or "%" in meth_name or "=" in meth_name
                    or (ds0 and "-" in meth_name)
                ):
                    continue
                seen_in_row = set()
                for col, c_ds in col_ds:
                    ds_target = c_ds or active_ds
                    if not ds_target:
                        continue
                    hp_str = active_hdrs[col] if col < len(active_hdrs) else ""
                    metric_lbl = _extract_metric_from_text(hp_str)
                    phase_lbl = _extract_phase_from_text(hp_str) or _extract_phase_from_text(cap)
                    dedup_key = (ds_target, (metric_lbl or "").lower(), (phase_lbl or "").lower())
                    if dedup_key in seen_in_row:
                        continue
                    val = _norm_val(row[col]["text"])
                    if not re.search(r"\d", val):
                        continue
                    seen_in_row.add(dedup_key)
                    records.append({
                        "paper_id": pid, "arxiv_version": ver, "source_uri": src_uri, "html_sha256": actual_sha,
                        "predicate": "evaluated_on", "method": meth_name, "dataset": ds_target,
                        "figure_id": fig_id, "row_dom_id": row[col]["tr_id"],
                        "cell_dom_id": row[col]["td_id"], "metric": metric_lbl, "phase": phase_lbl,
                        "normalized_value": val, "layout": "method_in_rows",
                    })
    return {
        "sha_verified_files": sha_ok,
        "skipped_tables_count": len(skipped_tables),
        "total_oracle_records": len(records),
    }, records, skipped_tables


def score_paired_tuple(case: dict, res: dict, k: int = 3) -> dict:
    """Explicit top-k paired-tuple scorer."""
    if not isinstance(k, int) or k < 1:
        raise ValueError("k must be >= 1")
    srcs = res.get("sources") or []
    evs = res.get("experiment_events") or []
    p_hit = case["paper_id"] in [s["paper_id"] for s in srcs[:k]]
    f_hit = False
    c_hit = False
    if not p_hit:
        return {"paper_hit": False, "figure_hit": False, "exact_cell_hit": False}

    acceptable_tuples = case["acceptable_evidence"]
    for e in evs[:k]:
        if CONFIG_ROW_RE.match(str(e.get("method_id") or "")):
            continue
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
                metric_ok = (not acc.get("metric")) or (str(e.get("metric") or "").lower() == str(acc["metric"]).lower())
                phase_ok = (not acc.get("phase")) or (str(e.get("phase") or "").lower() == str(acc["phase"]).lower())
                uri_ok = (not acc.get("source_uri")) or (ev0.get("source_uri") == acc["source_uri"])
                if (
                    ev0.get("cell_dom_id") == acc["cell_dom_id"]
                    and (not acc.get("row_dom_id") or ev0.get("row_dom_id") == acc["row_dom_id"])
                    and ev_val == acc["normalized_value"]
                    and ev0.get("source_sha256") == acc["html_sha256"]
                    and metric_ok
                    and phase_ok
                    and uri_ok
                ):
                    c_hit = True
    return {"paper_hit": p_hit, "figure_hit": f_hit, "exact_cell_hit": c_hit}


def _compute_case_hash(q: str, constraints: dict, split: str, recs: list[dict]) -> str:
    payload = {
        "question": q,
        "constraints": constraints,
        "split": split,
        "evidence": sorted(
            (
                r["paper_id"], r["arxiv_version"], r["predicate"], r["method"], r["dataset"],
                r["figure_id"], r.get("row_dom_id") or "", r["cell_dom_id"],
                r.get("metric") or "", r.get("phase") or "", r["normalized_value"],
                r.get("source_uri") or "", r["html_sha256"],
            )
            for r in recs
        ),
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()[:16]


def replay_engine(cases: list[dict], manifest_path: Path, raw_out: Path) -> None:
    g_v5 = load_graph("results/research_asia/v5/collab/knowledge_graph.json.gz")
    rag = GraphRAG(g_v5, experiment_manifest=manifest_path)
    raw_out.parent.mkdir(parents=True, exist_ok=True)
    with raw_out.open("w", encoding="utf-8") as fh:
        for c in cases:
            res = rag.answer(c["query_with_id"])
            fh.write(json.dumps({
                "case_id": c["case_id"],
                "case_hash": c["case_hash"],
                "question": c["query_with_id"],
                "split": c["split"],
                "layout": c["layout"],
                "paper_id": c["paper_id"],
                "response": res,
            }, ensure_ascii=False) + "\n")


def score_raw_file(cases: list[dict], raw_path: Path, k: int = 3) -> dict:
    case_map = {c["case_id"]: c for c in cases}
    seen_ids: set[str] = set()
    p_cnt = f_cnt = c_cnt = total = 0
    by_layout: dict[str, dict] = {}
    by_split: dict[str, dict] = {}
    by_paper: dict[str, dict] = {}
    for line in raw_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        cid = row.get("case_id")
        if cid in seen_ids:
            raise ValueError(f"Duplicate case_id in raw replay: {cid}")
        if cid not in case_map:
            raise ValueError(f"Unknown case_id in raw replay: {cid}")
        seen_ids.add(cid)
        c = case_map[cid]
        if row.get("case_hash") != c["case_hash"]:
            raise ValueError(f"case_hash mismatch for {cid}")
        if row.get("question") != c["query_with_id"] or (row.get("response") or {}).get("question") != c["query_with_id"]:
            raise ValueError(f"question / response.question mismatch for {cid}")

        sc = score_paired_tuple(c, row["response"], k=k)
        total += 1
        p_cnt += int(sc["paper_hit"])
        f_cnt += int(sc["figure_hit"])
        c_cnt += int(sc["exact_cell_hit"])
        for bucket, key in ((by_layout, c["layout"]), (by_split, c["split"]), (by_paper, c["paper_id"])):
            st = bucket.setdefault(key, {"total": 0, "paper_hit": 0, "figure_hit": 0, "exact_cell_hit": 0})
            st["total"] += 1
            st["paper_hit"] += int(sc["paper_hit"])
            st["figure_hit"] += int(sc["figure_hit"])
            st["exact_cell_hit"] += int(sc["exact_cell_hit"])
    if len(seen_ids) != len(case_map):
        missing = sorted(set(case_map) - seen_ids)
        raise ValueError(f"Missing {len(missing)} case_ids in raw replay: {missing[:5]}")
    max_paper = max(by_paper.items(), key=lambda kv: kv[1]["exact_cell_hit"], default=("", {"exact_cell_hit": 0}))
    return {
        "k": k,
        "total_cases": total,
        f"paper_hit_at_{k}": round(p_cnt / max(1, total), 4),
        f"figure_hit_at_{k}": round(f_cnt / max(1, total), 4),
        f"exact_cell_hit_at_{k}": round(c_cnt / max(1, total), 4),
        "exact_cell_count": c_cnt,
        "largest_paper_exact_contribution": {
            "paper_id": max_paper[0],
            "exact_cell_hit": max_paper[1]["exact_cell_hit"],
            "share_of_total_exact": round(max_paper[1]["exact_cell_hit"] / max(1, c_cnt), 4),
        },
        "by_layout": by_layout,
        "by_split": by_split,
        "by_paper": by_paper,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("results/research_asia/v17/graphrag/benchmark"))
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)

    cache_dir = Path("results/research_asia/v8/experiment_evidence/html_cache")
    audit_meta, oracle_recs, _ = build_v17_lxml_oracle(cache_dir)

    grouped: dict[tuple, list[dict]] = {}
    for r in oracle_recs:
        grouped.setdefault((r["paper_id"], r["method"].lower(), r["dataset"].lower()), []).append(r)

    papers = sorted({r["paper_id"] for r in oracle_recs}, key=lambda p: hashlib.sha256(p.encode()).hexdigest())
    dev_papers = {"2407.10112", "2311.10501", "2207.09051", "2406.08827", "2207.05584", "2512.12740", "2511.18997"} | {
        p for i, p in enumerate(papers) if p not in {"2407.10112", "2311.10501", "2207.09051", "2406.08827", "2207.05584", "2512.12740", "2511.18997"} and i % 2 == 0
    }
    cases = []
    for (pid, _, _), recs in sorted(grouped.items()):
        r0 = recs[0]
        q = f"Bài {pid} đánh giá {r0['method']} trên {r0['dataset']} như thế nào?"
        split = "dev" if pid in dev_papers else "holdout"
        constraints = {"paper_id": pid, "method": r0["method"], "dataset": r0["dataset"]}
        cases.append({
            "case_id": f"V17_{len(cases) + 1:03d}",
            "case_hash": _compute_case_hash(q, constraints, split, recs),
            "split": split,
            "layout": r0["layout"],
            "paper_id": pid,
            "query_with_id": q,
            "constraints": constraints,
            "acceptable_evidence": recs,
        })
    with (args.output / "v17_oracle_cases.jsonl").open("w", encoding="utf-8") as fh:
        for c in cases:
            fh.write(json.dumps(c, ensure_ascii=False) + "\n")

    man_v12 = Path("results/research_asia/v12/graphrag/experiment_evidence/experiment_manifest.json")
    man_v16 = Path("results/research_asia/v16/graphrag/experiment_evidence_v16/experiment_manifest.json")
    man_v17 = Path("results/research_asia/v17/graphrag/experiment_evidence_v17/experiment_manifest.json")
    raw_b12 = args.output / "raw_v17_v12.jsonl"
    raw_v16 = args.output / "raw_v17_v16.jsonl"
    raw_v17 = args.output / "raw_v17_v17.jsonl"
    replay_engine(cases, man_v12, raw_b12)
    replay_engine(cases, man_v16, raw_v16)
    replay_engine(cases, man_v17, raw_v17)

    sc_12_at3 = score_raw_file(cases, raw_b12, k=3)
    sc_16_at3 = score_raw_file(cases, raw_v16, k=3)
    sc_17_at3 = score_raw_file(cases, raw_v17, k=3)
    sc_17_at12 = score_raw_file(cases, raw_v17, k=12)

    # 237-question intersection using response.question from raw_A_v14_v12.jsonl
    raw_a_path = Path("results/research_asia/v15/graphrag/benchmark/raw_A_v14_v12.jsonl")
    inter_237 = None
    if raw_a_path.exists():
        a_by_q = {
            (json.loads(l).get("response") or {}).get("question"): json.loads(l)["response"]
            for l in raw_a_path.read_text(encoding="utf-8").splitlines()
            if l.strip() and (json.loads(l).get("response") or {}).get("question")
        }
        v16_by_q = {json.loads(l)["question"]: json.loads(l)["response"] for l in raw_v16.read_text(encoding="utf-8").splitlines() if l.strip()}
        v17_by_q = {json.loads(l)["question"]: json.loads(l)["response"] for l in raw_v17.read_text(encoding="utf-8").splitlines() if l.strip()}
        common = [c for c in cases if c["query_with_id"] in a_by_q]
        inter_237 = {}
        for lbl, mp in [("A_v14_v12", a_by_q), ("v17_engine_v16_bundle", v16_by_q), ("v17_engine_v17_bundle", v17_by_q)]:
            p_h = f_h = c_h = 0
            for c in common:
                sc = score_paired_tuple(c, mp[c["query_with_id"]], k=3)
                p_h += int(sc["paper_hit"])
                f_h += int(sc["figure_hit"])
                c_h += int(sc["exact_cell_hit"])
            inter_237[lbl] = {"total": len(common), "paper_hit_at_3": p_h, "figure_hit_at_3": f_h, "exact_cell_hit_at_3": c_h}
        write_json(args.output / "intersection_237.json", inter_237)

    res = {
        "oracle": audit_meta,
        "v17_engine_v12_at3": sc_12_at3,
        "v17_engine_v16_at3": sc_16_at3,
        "v17_engine_v17_at3": sc_17_at3,
        "v17_engine_v17_at12_diagnostic": sc_17_at12,
        "intersection_by_response_question": inter_237,
    }
    write_json(args.output / "summary_v17.json", res)
    print(json.dumps({
        "oracle": audit_meta,
        "v16_bundle_at3": {"paper": sc_16_at3["paper_hit_at_3"], "fig": sc_16_at3["figure_hit_at_3"], "cell": sc_16_at3["exact_cell_hit_at_3"], "cell_cnt": sc_16_at3["exact_cell_count"]},
        "v17_bundle_at3": {"paper": sc_17_at3["paper_hit_at_3"], "fig": sc_17_at3["figure_hit_at_3"], "cell": sc_17_at3["exact_cell_hit_at_3"], "cell_cnt": sc_17_at3["exact_cell_count"], "holdout": sc_17_at3["by_split"].get("holdout"), "by_layout": sc_17_at3["by_layout"]},
        "v17_bundle_at12": {"cell": sc_17_at12["exact_cell_hit_at_12"], "cell_cnt": sc_17_at12["exact_cell_count"]},
        "intersection_by_response_question": inter_237,
    }, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
