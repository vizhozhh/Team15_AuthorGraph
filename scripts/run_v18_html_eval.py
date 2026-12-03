"""V18 HTML oracle (excluding #Fields/#Training/ablation/attack rows), cause-of-miss breakdown, and v17 vs v18 comparison."""
from __future__ import annotations

import argparse
import hashlib
import json
import re
from collections import Counter
from pathlib import Path

from lxml import html as lxml_html

from research_graph.experiment_evidence import (
    ABLATION_OR_ATTACK_ROW_RE,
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


def build_v18_lxml_oracle(cache_dir: Path) -> tuple[dict, list[dict], list[dict]]:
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
                        if (
                            not meth_name
                            or METRIC_TOKEN_RE.match(meth_name)
                            or STOP_METHOD_RE.match(meth_name)
                            or CONFIG_ROW_RE.match(meth_name)
                            or ABLATION_OR_ATTACK_ROW_RE.search(meth_name)
                            or re.search(r"^(?:improv|ours|setting|metric|dataset)", meth_name, re.I)
                        ):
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
                    or ABLATION_OR_ATTACK_ROW_RE.search(meth_name)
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
        "question": q, "constraints": constraints, "split": split,
        "evidence": sorted(
            (r["paper_id"], r["arxiv_version"], r["predicate"], r["method"], r["dataset"],
             r["figure_id"], r.get("row_dom_id") or "", r["cell_dom_id"],
             r.get("metric") or "", r.get("phase") or "", r["normalized_value"],
             r.get("source_uri") or "", r["html_sha256"])
            for r in recs
        ),
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()[:16]


def replay_engine(cases: list[dict], manifest_path: Path, raw_out: Path) -> GraphRAG:
    g_v5 = load_graph("results/research_asia/v5/collab/knowledge_graph.json.gz")
    rag = GraphRAG(g_v5, experiment_manifest=manifest_path)
    raw_out.parent.mkdir(parents=True, exist_ok=True)
    with raw_out.open("w", encoding="utf-8") as fh:
        for c in cases:
            res = rag.answer(c["query_with_id"])
            fh.write(json.dumps({
                "case_id": c["case_id"], "case_hash": c["case_hash"], "question": c["query_with_id"],
                "split": c["split"], "layout": c["layout"], "paper_id": c["paper_id"], "response": res,
            }, ensure_ascii=False) + "\n")
    return rag


def score_raw_file(cases: list[dict], raw_path: Path, k: int = 3) -> tuple[dict, dict[str, bool]]:
    case_map = {c["case_id"]: c for c in cases}
    seen_ids: set[str] = set()
    p_cnt = f_cnt = c_cnt = total = 0
    by_layout, by_split, by_paper = {}, {}, {}
    hits_by_id: dict[str, bool] = {}
    for line in raw_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        cid = row.get("case_id")
        if cid in seen_ids or cid not in case_map:
            raise ValueError(f"Invalid or duplicate case_id: {cid}")
        seen_ids.add(cid)
        c = case_map[cid]
        if row.get("case_hash") != c["case_hash"] or row.get("question") != c["query_with_id"] or (row.get("response") or {}).get("question") != c["query_with_id"]:
            raise ValueError(f"Mismatch on {cid}")
        sc = score_paired_tuple(c, row["response"], k=k)
        hits_by_id[cid] = sc["exact_cell_hit"]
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
        raise ValueError("Missing cases in raw")
    return {
        "k": k, "total_cases": total,
        f"paper_hit_at_{k}": round(p_cnt / max(1, total), 4),
        f"figure_hit_at_{k}": round(f_cnt / max(1, total), 4),
        f"exact_cell_hit_at_{k}": round(c_cnt / max(1, total), 4),
        "exact_cell_count": c_cnt,
        "by_layout": by_layout, "by_split": by_split, "by_paper": by_paper,
    }, hits_by_id


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("results/research_asia/v18/graphrag/benchmark"))
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)

    cache_dir = Path("results/research_asia/v8/experiment_evidence/html_cache")
    audit_meta, oracle_recs, _ = build_v18_lxml_oracle(cache_dir)

    grouped: dict[tuple, list[dict]] = {}
    for r in oracle_recs:
        grouped.setdefault((r["paper_id"], r["method"].lower(), r["dataset"].lower()), []).append(r)

    papers = sorted({r["paper_id"] for r in oracle_recs}, key=lambda p: hashlib.sha256(p.encode()).hexdigest())
    dev_papers = {"2407.10112", "2311.10501", "2207.09051", "2406.08827", "2207.05584", "2512.12740", "2511.18997", "2202.06701"} | {
        p for i, p in enumerate(papers) if p not in {"2407.10112", "2311.10501", "2207.09051", "2406.08827", "2207.05584", "2512.12740", "2511.18997", "2202.06701"} and i % 2 == 0
    }
    cases = []
    for (pid, _, _), recs in sorted(grouped.items()):
        r0 = recs[0]
        q = f"Bài {pid} đánh giá {r0['method']} trên {r0['dataset']} như thế nào?"
        split = "dev" if pid in dev_papers else "holdout"
        constraints = {"paper_id": pid, "method": r0["method"], "dataset": r0["dataset"]}
        cases.append({
            "case_id": f"V18_{len(cases) + 1:03d}",
            "case_hash": _compute_case_hash(q, constraints, split, recs),
            "split": split, "layout": r0["layout"], "paper_id": pid,
            "query_with_id": q, "constraints": constraints, "acceptable_evidence": recs,
            "has_metric_label": any(bool(r.get("metric")) for r in recs),
        })
    with (args.output / "v18_oracle_cases.jsonl").open("w", encoding="utf-8") as fh:
        for c in cases:
            fh.write(json.dumps(c, ensure_ascii=False) + "\n")

    man_v17 = Path("results/research_asia/v17/graphrag/experiment_evidence_v17/experiment_manifest.json")
    man_v18 = Path("results/research_asia/v18/graphrag/experiment_evidence_v18/experiment_manifest.json")
    raw_17 = args.output / "raw_v18_v17.jsonl"
    raw_18 = args.output / "raw_v18_v18.jsonl"
    replay_engine(cases, man_v17, raw_17)
    rag_18 = replay_engine(cases, man_v18, raw_18)

    sc_17_at3, h17 = score_raw_file(cases, raw_17, k=3)
    sc_18_at3, h18 = score_raw_file(cases, raw_18, k=3)
    sc_18_at12, _ = score_raw_file(cases, raw_18, k=12)

    gained = sum(1 for cid in h18 if h18[cid] and not h17[cid])
    lost = sum(1 for cid in h18 if not h18[cid] and h17[cid])

    # Cause-of-miss breakdown for v18_v18 @3
    ledger_18 = [json.loads(l) for l in (man_v18.parent / "experiment_events.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    ledger_keys = {(e["paper_id"], str(e.get("method_id", "")).lower(), str(e.get("dataset_id", "")).lower()) for e in ledger_18}
    loaded_keys = {(e["paper_id"], str(e.get("method_id", "")).lower(), str(e.get("dataset_id", "")).lower()) for e in rag_18.all_verified_exp_events}
    raw18_map = {json.loads(l)["case_id"]: json.loads(l)["response"] for l in raw_18.read_text(encoding="utf-8").splitlines() if l.strip()}
    causes = Counter()
    for c in cases:
        if h18[c["case_id"]]:
            continue
        k3 = (c["paper_id"], c["constraints"]["method"].lower(), c["constraints"]["dataset"].lower())
        if k3 not in ledger_keys:
            causes["missing_in_ledger"] += 1
        elif k3 not in loaded_keys:
            causes["rejected_by_loader"] += 1
        elif score_paired_tuple(c, raw18_map[c["case_id"]], k=12)["exact_cell_hit"]:
            causes["below_top_3"] += 1
        else:
            causes["filtered_or_mismatched_route"] += 1

    res = {
        "oracle": audit_meta,
        "v18_engine_v17_bundle_at3": sc_17_at3,
        "v18_engine_v18_bundle_at3": sc_18_at3,
        "v18_engine_v18_bundle_at12_diagnostic": sc_18_at12,
        "v17_to_v18_delta": {"gained": gained, "lost": lost},
        "miss_causes_v18_at3": dict(causes),
    }
    write_json(args.output / "summary_v18.json", res)
    print(json.dumps({
        "oracle": audit_meta,
        "v17_at3": {"paper": sc_17_at3["paper_hit_at_3"], "cell": sc_17_at3["exact_cell_hit_at_3"], "cnt": sc_17_at3["exact_cell_count"]},
        "v18_at3": {"paper": sc_18_at3["paper_hit_at_3"], "cell": sc_18_at3["exact_cell_hit_at_3"], "cnt": sc_18_at3["exact_cell_count"], "holdout": sc_18_at3["by_split"].get("holdout")},
        "v18_at12": {"cell": sc_18_at12["exact_cell_hit_at_12"], "cnt": sc_18_at12["exact_cell_count"]},
        "delta_v17_to_v18": {"gained": gained, "lost": lost},
        "miss_causes_v18_at3": dict(causes),
    }, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
