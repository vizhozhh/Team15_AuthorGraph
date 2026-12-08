"""V19 HTML evaluation: unchanged v18 oracle (407 cases), cleaned v19 oracle + errata, and locked negative/v19 probes."""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import tempfile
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

ALL_DATASETS = tuple(dict.fromkeys((
    *COMMON_DATASETS,
    "Taobao", "MovieLens", "CiteULike", "Pinterest", "Scientific", "Instruments", "Lazada", "Criteo",
    "Amazon-CD", "Coat", "Frappe", "iPinYou", "Yahoo! R3",
)))
SURVEY_OR_STATS_RE = re.compile(r"\b(?:survey|comparison of prior|reported in|existing works|ablation)\b", re.I)
BAD_ORACLE_METHOD_RE = re.compile(
    r"^(?:#|avg\.?|auuc|qini|krini|u@|r@|p@|n@|hr@|ndcg|recall|precision|map|mrr|hit|auc|f1|rmse|mae|logloss|mse)",
    re.I,
)


def _find_ds(text: str) -> list[str]:
    return list(dict.fromkeys(ds for ds in ALL_DATASETS if re.search(rf"(?<![A-Za-z0-9_-]){re.escape(ds)}(?![A-Za-z0-9_-])", text, re.I)))


def _norm_val(raw: str) -> str:
    s = re.sub(r"\s+", " ", raw).strip()
    if "\\mathbf" in s:
        s = s.split("\\mathbf")[0].strip()
    return s


def _expand_lxml_table_grid(fig) -> list[tuple[list[list[dict]], int]]:
    """Expand every <table> inside a <figure> so stacked tables (e.g. 2207.09051/S4.T2) are both extracted."""
    out = []
    for tbl in fig.xpath(".//table"):
        trs = tbl.xpath(".//tr")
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
        out.append((norm, h_rows))
    return out


def build_v19_lxml_oracle(cache_dir: Path) -> tuple[dict, list[dict], list[dict]]:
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
            for grid, h_rows in _expand_lxml_table_grid(fig):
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
                h1_txt = " ".join(col_headers[1]).lower() if len(col_headers) > 1 else ""
                is_meth_cols = (
                    bool(re.search(r"\b(?:datasets?|metrics?|benchmarks?|settings?)\b", h0_txt))
                    and not bool(re.search(r"\b(?:methods?|models?|baselines?|backbones?)\b", h0_txt))
                    and not bool(re.search(r"\b(?:methods?|models?|baselines?|backbones?)\b", h1_txt))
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
                            if re.search(r"\b(?:settings?|metrics?|datasets?)\b", hp_str, re.I):
                                continue
                            meth_name = hdr_parts[-1] if hdr_parts else ""
                            if (
                                not meth_name
                                or METRIC_TOKEN_RE.match(meth_name)
                                or STOP_METHOD_RE.match(meth_name)
                                or CONFIG_ROW_RE.match(meth_name)
                                or ABLATION_OR_ATTACK_ROW_RE.search(meth_name)
                                or re.search(r"^(?:improv|ours|setting|metric|dataset|\\Delta)", meth_name, re.I)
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

                col0_vals = [r[0]["text"] for r in grid[h_rows:]]
                col1_vals = [r[1]["text"] for r in grid[h_rows:]]
                meth_col = 1 if (
                    len(grid[0]) >= 3
                    and re.search(r"\b(?:methods?|models?|baselines?|backbones?)\b", h1_txt)
                    and (
                        not re.search(r"\b(?:methods?|models?|baselines?|backbones?)\b", h0_txt)
                        or (re.search(r"\b(?:models?|backbones?|base|datasets?)\b", h0_txt) and len(set(col0_vals)) < len(set(col1_vals)))
                    )
                ) else 0
                has_col0_ds = (meth_col == 1 and bool(re.search(r"\bdatasets?\b", h0_txt)))

                cap_ds = _find_ds(cap)
                active_ds = cap_ds[0] if len(cap_ds) == 1 else None
                active_hdrs = [" / ".join(ch) for ch in col_headers]
                col_ds = []
                for col in range(meth_col + 1, len(grid[0])):
                    ds_hits = _find_ds(" ".join(col_headers[col]))
                    col_ds.append((col, ds_hits[0] if ds_hits else None))

                for row in grid[h_rows:]:
                    if has_col0_ds:
                        c0_txt = row[0]["text"].strip()
                        c0_hits = _find_ds(c0_txt)
                        if c0_hits:
                            active_ds = c0_hits[0]
                        elif c0_txt and not METRIC_TOKEN_RE.match(c0_txt) and not STOP_METHOD_RE.match(c0_txt) and not re.search(r"\d", c0_txt):
                            active_ds = c0_txt
                    meth_name = row[meth_col]["text"].strip()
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


def _miss_breakdown(cases: list[dict], hits_by_id: dict[str, bool], rag: GraphRAG, manifest_path: Path, raw_path: Path) -> dict:
    ledger = [json.loads(l) for l in (manifest_path.parent / "experiment_events.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    ledger_keys = {(e["paper_id"], str(e.get("method_id", "")).lower(), str(e.get("dataset_id", "")).lower()) for e in ledger}
    loaded_keys = {(e["paper_id"], str(e.get("method_id", "")).lower(), str(e.get("dataset_id", "")).lower()) for e in rag.all_verified_exp_events}
    raw_map = {json.loads(l)["case_id"]: json.loads(l)["response"] for l in raw_path.read_text(encoding="utf-8").splitlines() if l.strip()}
    causes = Counter()
    for c in cases:
        if hits_by_id[c["case_id"]]:
            continue
        k3 = (c["paper_id"], c["constraints"]["method"].lower(), c["constraints"]["dataset"].lower())
        if k3 not in ledger_keys:
            causes["missing_in_ledger"] += 1
        elif k3 not in loaded_keys:
            causes["rejected_by_loader"] += 1
        elif score_paired_tuple(c, raw_map[c["case_id"]], k=12)["exact_cell_hit"]:
            causes["below_top_3"] += 1
        else:
            causes["filtered_or_mismatched_route"] += 1
    return dict(causes)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("results/research_asia/v19/graphrag/benchmark"))
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)

    man_v12 = Path("results/research_asia/v12/graphrag/experiment_evidence/experiment_manifest.json")
    man_v18 = Path("results/research_asia/v18/graphrag/experiment_evidence_v18/experiment_manifest.json")
    man_v19 = Path("results/research_asia/v19/graphrag/experiment_evidence_v19/experiment_manifest.json")

    # Part A: Replay on UNCHANGED v18 oracle (407 cases)
    v18_cases = [json.loads(l) for l in Path("results/research_asia/v18/graphrag/benchmark/v18_oracle_cases.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    v18_summary = json.loads(Path("results/research_asia/v18/graphrag/benchmark/summary_v18.json").read_text(encoding="utf-8"))
    raw_v19_on_v18_cases_b18 = args.output / "raw_v19engine_v18bundle_on_v18oracle.jsonl"
    raw_v19_on_v18_cases_b19 = args.output / "raw_v19engine_v19bundle_on_v18oracle.jsonl"
    rag_18 = replay_engine(v18_cases, man_v18, raw_v19_on_v18_cases_b18)
    rag_19 = replay_engine(v18_cases, man_v19, raw_v19_on_v18_cases_b19)
    sc_19_18_v18o, hits_19_18 = score_raw_file(v18_cases, raw_v19_on_v18_cases_b18, k=3)
    sc_19_19_v18o, hits_19_19 = score_raw_file(v18_cases, raw_v19_on_v18_cases_b19, k=3)
    sc_19_19_v18o_12, _ = score_raw_file(v18_cases, raw_v19_on_v18_cases_b19, k=12)

    raw_v18_old = Path("results/research_asia/v18/graphrag/benchmark/raw_v18_v18.jsonl")
    _, hits_18_18 = score_raw_file(v18_cases, raw_v18_old, k=3)

    # Part B: Build cleaned v19 oracle + errata
    cache_dir = Path("results/research_asia/v8/experiment_evidence/html_cache")
    audit_meta, oracle_recs, _ = build_v19_lxml_oracle(cache_dir)
    grouped: dict[tuple, list[dict]] = {}
    for r in oracle_recs:
        grouped.setdefault((r["paper_id"], r["method"].lower(), r["dataset"].lower()), []).append(r)

    papers = sorted({r["paper_id"] for r in oracle_recs}, key=lambda p: hashlib.sha256(p.encode()).hexdigest())
    dev_papers = {"2407.10112", "2311.10501", "2207.09051", "2406.08827", "2207.05584", "2512.12740", "2511.18997", "2202.06701"} | {
        p for i, p in enumerate(papers) if p not in {"2407.10112", "2311.10501", "2207.09051", "2406.08827", "2207.05584", "2512.12740", "2511.18997", "2202.06701"} and i % 2 == 0
    }
    v19_cases = []
    for (pid, _, _), recs in sorted(grouped.items()):
        r0 = recs[0]
        q = f"Bài {pid} đánh giá {r0['method']} trên {r0['dataset']} như thế nào?"
        split = "dev" if pid in dev_papers else "holdout"
        constraints = {"paper_id": pid, "method": r0["method"], "dataset": r0["dataset"]}
        v19_cases.append({
            "case_id": f"V19_{len(v19_cases) + 1:03d}",
            "case_hash": _compute_case_hash(q, constraints, split, recs),
            "split": split, "layout": r0["layout"], "paper_id": pid,
            "query_with_id": q, "constraints": constraints, "acceptable_evidence": recs,
            "has_metric_label": any(bool(r.get("metric")) for r in recs),
        })
    with (args.output / "v19_oracle_cases.jsonl").open("w", encoding="utf-8") as fh:
        for c in v19_cases:
            fh.write(json.dumps(c, ensure_ascii=False) + "\n")

    v18_qset = {c["query_with_id"] for c in v18_cases}
    v19_qset = {c["query_with_id"] for c in v19_cases}
    write_json(args.output / "oracle_errata.json", {
        "v18_total_cases": len(v18_cases),
        "v19_total_cases": len(v19_cases),
        "removed_from_v18": sorted(v18_qset - v19_qset),
        "added_in_v19": sorted(v19_qset - v18_qset),
    })

    raw_19_12 = args.output / "raw_v19_v12.jsonl"
    raw_19_18 = args.output / "raw_v19_v18.jsonl"
    raw_19_19 = args.output / "raw_v19_v19.jsonl"
    replay_engine(v19_cases, man_v12, raw_19_12)
    replay_engine(v19_cases, man_v18, raw_19_18)
    replay_engine(v19_cases, man_v19, raw_19_19)

    sc_c12, _ = score_raw_file(v19_cases, raw_19_12, k=3)
    sc_c18, h_c18 = score_raw_file(v19_cases, raw_19_18, k=3)
    sc_c19, h_c19 = score_raw_file(v19_cases, raw_19_19, k=3)
    sc_c19_12, _ = score_raw_file(v19_cases, raw_19_19, k=12)

    # Part C: Locked Negative & V19 Probes + save audit/after.jsonl
    neg_probes = [
        ("NEG_recall999", "XSimGCL trên Yelp đạt Recall@999 bao nhiêu?", "metric_not_found_in_evidence"),
        ("NEG_ndcg999", "XSimGCL trên Yelp đạt nDCG@999 bao nhiêu?", "metric_not_found_in_evidence"),
        ("NEG_qqqbench", "Trong 2407.10112, EmerG trên qqqbench đạt kết quả gì?", "unresolved_entity"),
        ("NEG_scithings", "Trong 2311.10501, ZESRec trên Scientific-things đạt kết quả gì?", "unresolved_entity"),
        ("NEG_warmup_d", "Trong 2407.10112v1, EmerG trên Taobao đạt F1 Warm-Up D bao nhiêu?", None),
        ("NEG_stage_d", "Trong 2407.10112v1, EmerG trên Taobao đạt F1 warm-up stage D bao nhiêu?", None),
        ("NEG_batch_size", "batch size trên Taobao đạt bao nhiêu?", "hyperparameter_not_experiment_eval"),
        ("NEG_direction", "Taobao được đánh giá trên EmerG thế nào?", "experiment_direction_mismatch"),
        ("NEG_trained_on", "Bài 2407.10112 có huấn luyện EmerG trên Taobao không?", "experiment_assertion_mismatch"),
    ]
    neg_results = []
    for nid, q, exp_intent in neg_probes:
        r = rag_19.answer(q)
        ok = (r["mode"] == "insufficient_evidence" and r["sources"] == [] and (exp_intent is None or (r.get("query_plan") or {}).get("intent") == exp_intent))
        neg_results.append({"id": nid, "ok": ok, "mode": r["mode"], "intent": (r.get("query_plan") or {}).get("intent"), "sources": len(r["sources"])})

    from kaggle_qwen35.btl_runner import InvalidOutput, _validate_asia
    v19_probes = [
        ("P1_holdout_2507_03895_avazu", "Bài 2507.03895 đánh giá AutoField+ trên Avazu như thế nào?", lambda r: any(e.get("method_id") == "AutoField+" and e.get("dataset_id") == "Avazu" for e in (r.get("experiment_events") or []))),
        ("P2_holdout_2308_07048_uipc", "Bài 2308.07048 đánh giá UIPC-MF-L1L^{1} trên ML-1M như thế nào?", lambda r: any(e.get("method_id") == "UIPC-MF-L1L^{1}" and e.get("dataset_id") == "ML-1M" for e in (r.get("experiment_events") or []))),
        ("P3_holdout_2509_20904_plusknn", "Bài 2509.20904 đánh giá +KNN-10 trên Amazon như thế nào?", lambda r: any(e.get("method_id") == "+KNN-10" and e.get("dataset_id") == "Amazon" for e in (r.get("experiment_events") or []))),
        ("P4_dev_2207_09051_s4t2_cml", "Bài 2207.09051 đánh giá CML trên Amazon-Book như thế nào?", lambda r: any(e.get("method_id") == "CML" and e.get("dataset_id") == "Amazon-Book" and e["evidence"][0].get("dom_id") == "S4.T2" for e in (r.get("experiment_events") or []))),
        ("P5_dev_2311_10501_online_retail", "Bài 2311.10501 đánh giá CoWPiRec trên Online Retail như thế nào?", lambda r: any(e.get("method_id") == "CoWPiRec" and e.get("dataset_id") == "Online Retail" for e in (r.get("experiment_events") or []))),
        ("P6_dev_2507_04651_mamba_mm", "Bài 2507.04651 đánh giá Mamba4Rec (MM) trên MovieLens như thế nào?", lambda r: bool(r.get("experiment_events")) and all(e.get("method_id") == "Mamba4Rec (MM)" for e in r["experiment_events"])),
        ("P7_dev_2411_10676_bprmf_top3", "Bài 2411.10676 đánh giá BPRMF trên CiteULike như thế nào?", lambda r: any(e["evidence"][0].get("dom_id") == "S5.T7" for e in (r.get("experiment_events") or [])[:3])),
    ]
    after_rows = []
    for pid_lbl, q, fn in v19_probes:
        r = rag_19.answer(q)
        evs = r.get("experiment_events") or []
        after_rows.append({
            "probe": pid_lbl, "ok": fn(r), "mode": r["mode"],
            "intent": (r.get("query_plan") or {}).get("intent"), "sources": len(r["sources"]),
            "top3": [(e.get("method_id"), e.get("dataset_id"), e["evidence"][0].get("dom_id"), e.get("metric"), e["evidence"][0].get("cell_dom_id")) for e in evs[:3]],
        })
    try:
        _validate_asia(
            {"datasets": [{"dataset": "real world datasets", "field": "abstract", "quote": "We evaluate on real world datasets."}]},
            {"fields": {"abstract": "We evaluate on real world datasets."}},
        )
        p8_after = {"probe": "P8_kaggle_asia_generic_phrase", "ok": False, "status": "accepted_unexpectedly"}
    except InvalidOutput as exc:
        p8_after = {"probe": "P8_kaggle_asia_generic_phrase", "ok": True, "status": "rejected_as_expected", "reason": str(exc)}
    after_rows.append(p8_after)
    Path("results/research_asia/v19/audit/after.jsonl").write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in after_rows) + "\n", encoding="utf-8")

    summary = {
        "unchanged_v18_oracle_407": {
            "v18_engine_v18_bundle_at3": v18_summary["v18_engine_v18_bundle_at3"],
            "v19_engine_v18_bundle_at3": sc_19_18_v18o,
            "v19_engine_v19_bundle_at3": sc_19_19_v18o,
            "v19_engine_v19_bundle_at12": sc_19_19_v18o_12,
            "delta_v18_to_v19_on_v18oracle": {
                "gained_v19_engine_only": sum(1 for cid in hits_19_18 if hits_19_18[cid] and not hits_18_18[cid]),
                "lost_v19_engine_only": sum(1 for cid in hits_19_18 if not hits_19_18[cid] and hits_18_18[cid]),
                "gained_v19_full": sum(1 for cid in hits_19_19 if hits_19_19[cid] and not hits_18_18[cid]),
                "lost_v19_full": sum(1 for cid in hits_19_19 if not hits_19_19[cid] and hits_18_18[cid]),
            },
            "miss_causes_v19_v19": _miss_breakdown(v18_cases, hits_19_19, rag_19, man_v19, raw_v19_on_v18_cases_b19),
        },
        "cleaned_v19_oracle": {
            "oracle": audit_meta,
            "v19_engine_v12_bundle_at3": sc_c12,
            "v19_engine_v18_bundle_at3": sc_c18,
            "v19_engine_v19_bundle_at3": sc_c19,
            "v19_engine_v19_bundle_at12": sc_c19_12,
            "miss_causes_v19_v19": _miss_breakdown(v19_cases, h_c19, rag_19, man_v19, raw_19_19),
        },
        "negative_probes": neg_results,
        "v19_red_probes_after": after_rows,
    }
    write_json(args.output / "summary_v19.json", summary)
    print(json.dumps({
        "unchanged_v18_oracle_407": {
            "v18_full": {"cell": v18_summary["v18_engine_v18_bundle_at3"]["exact_cell_count"], "holdout": v18_summary["v18_engine_v18_bundle_at3"]["by_split"]["holdout"]},
            "v19_engine_v18b": {"cell": sc_19_18_v18o["exact_cell_count"], "holdout": sc_19_18_v18o["by_split"]["holdout"]},
            "v19_full": {"paper": sc_19_19_v18o["paper_hit_at_3"], "cell": sc_19_19_v18o["exact_cell_count"], "pct": sc_19_19_v18o["exact_cell_hit_at_3"], "holdout": sc_19_19_v18o["by_split"]["holdout"], "by_layout": sc_19_19_v18o["by_layout"]},
            "v19_full_at12": sc_19_19_v18o_12["exact_cell_count"],
            "miss_causes": summary["unchanged_v18_oracle_407"]["miss_causes_v19_v19"],
        },
        "cleaned_v19_oracle": {
            "total": sc_c19["total_cases"],
            "v12_cell": sc_c12["exact_cell_count"],
            "v18_cell": sc_c18["exact_cell_count"],
            "v19_paper": sc_c19["paper_hit_at_3"],
            "v19_cell": sc_c19["exact_cell_count"],
            "v19_pct": sc_c19["exact_cell_hit_at_3"],
            "v19_holdout": sc_c19["by_split"].get("holdout"),
            "v19_by_layout": sc_c19["by_layout"],
            "miss_causes": summary["cleaned_v19_oracle"]["miss_causes_v19_v19"],
        },
        "neg_passed": f"{sum(1 for x in neg_results if x['ok'])}/{len(neg_results)}",
        "v19_probes_passed": f"{sum(1 for x in after_rows if x['ok'])}/{len(after_rows)}",
    }, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
