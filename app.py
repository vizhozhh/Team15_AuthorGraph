"""Local academic research app. Launch: .venv/bin/streamlit run app.py"""
from __future__ import annotations

import hashlib
import html
import json
import os
import time
from collections import Counter
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

import research_graph.slm as slm_mod
from research_graph.knowledge import load_graph
from research_graph.rag import GraphRAG, compute_bundle_fingerprint, resolve_default_experiment_manifest
from research_graph.slm import (
    DEFAULT_LOCAL_MODEL,
    DEFAULT_MODEL,
    LOCAL_MODELS,
    MODELS,
    LocalOllamaSLM,
    OpenRouterSLM,
    SLMError,
    list_local_ollama_models,
)
from research_graph.storage import DEFAULT_OUTPUT, load_env, normalise, read_json
from research_graph.trends import concept_papers
from research_graph.ui_format import clean_rows, clean_value_text, humanize_column
from research_graph.visual import graph_dot, neighborhood

st.set_page_config(page_title="Research Atlas · Nhóm 15", page_icon="◈", layout="wide")
load_env()
OUTPUT = Path(os.getenv("RESEARCH_OUTPUT", str(DEFAULT_OUTPUT)))

_CUSTOM_CSS = """
<style>
.block-container { padding-top: 1.4rem; padding-bottom: 2.2rem; }
div[data-testid="stMetric"] {
    background: rgba(148, 163, 184, 0.08);
    border: 1px solid rgba(148, 163, 184, 0.22);
    border-radius: 12px;
    padding: 0.75rem 0.95rem;
}
.ra-pills { display: flex; flex-wrap: wrap; gap: 6px; margin: 0.15rem 0 0.65rem 0; }
.ra-pill {
    display: inline-flex; align-items: center; gap: 4px;
    padding: 2px 10px; border-radius: 999px; font-size: 0.78rem; font-weight: 500;
    border: 1px solid rgba(148, 163, 184, 0.30);
    background: rgba(148, 163, 184, 0.10);
}
.ra-pill-accent {
    border-color: rgba(13, 148, 136, 0.45);
    background: rgba(13, 148, 136, 0.12);
    color: #0d9488;
}
.ra-pill-warn {
    border-color: rgba(217, 119, 6, 0.45);
    background: rgba(217, 119, 6, 0.12);
    color: #d97706;
}
.ra-quick-label { font-size: 0.85rem; opacity: 0.78; margin: 0.25rem 0 0.4rem 0; font-weight: 500; }
.ra-event-row {
    border-left: 3px solid #0d9488;
    padding: 0.35rem 0.7rem;
    margin: 0.35rem 0;
    background: rgba(13, 148, 136, 0.06);
    border-radius: 0 8px 8px 0;
    font-size: 0.88rem;
}
</style>
"""
st.markdown(_CUSTOM_CSS, unsafe_allow_html=True)

_QUICK_PROMPTS = [
    ("Tác giả nổi bật KG", "Tác giả nào nổi bật nhất về knowledge graphs?"),
    ("So sánh Cộng đồng 0 & 1", "So sánh Cộng đồng 0 và Cộng đồng 1"),
    ("Taobao đa bài báo", "So sánh kết quả trên Taobao qua các bài báo?"),
    ("ML-1M HR@10 đa bài", "Tổng hợp kết quả thực nghiệm đa bài trên ML-1M theo HR@10?"),
    ("Philip S. Yu vs Jie Tang", "So sánh Philip S. Yu và Jie Tang"),
    ("Đường kết nối tác giả", "Tìm đường kết nối đồng tác giả giữa Philip S. Yu và Xiangnan He"),
]


def _experiment_paths(graph_path: Path, graph=None, prefer_v24: bool = False):
    exp_manifest = os.getenv("RESEARCH_EXPERIMENT_MANIFEST")
    exp_ledger = os.getenv("RESEARCH_EXPERIMENT_LEDGER")
    if not exp_manifest and not exp_ledger:
        v24_cand = Path("results/research_asia/v24/graphrag/experiment_evidence_v24/experiment_manifest.json")
        if prefer_v24 and v24_cand.exists():
            exp_manifest = str(v24_cand)
        elif graph is not None:
            resolved = resolve_default_experiment_manifest(graph, graph_path)
            exp_manifest = str(resolved) if resolved else None
        else:
            local_cand = graph_path.parent / "experiment_evidence/experiment_manifest.json"
            v21_cand = Path("results/research_asia/v21/graphrag/experiment_evidence_v21/experiment_manifest.json")
            v20_cand = Path("results/research_asia/v20/graphrag/experiment_evidence_v20/experiment_manifest.json")
            default_cand = Path("results/research_asia/v12/graphrag/experiment_evidence/experiment_manifest.json")
            if local_cand.exists():
                exp_manifest = str(local_cand)
            elif v21_cand.exists():
                exp_manifest = str(v21_cand)
            elif v20_cand.exists():
                exp_manifest = str(v20_cand)
            elif default_cand.exists():
                exp_manifest = str(default_cand)
    return exp_manifest, exp_ledger, compute_bundle_fingerprint(exp_manifest, exp_ledger)


@st.cache_resource
def load_engine(path, modified, exp_sig="", prefer_v24=False):
    graph = load_graph(Path(path))
    exp_manifest, exp_ledger, _ = _experiment_paths(Path(path), graph, prefer_v24=prefer_v24)
    return graph, GraphRAG(graph, experiment_ledger=exp_ledger, experiment_manifest=exp_manifest)


@st.cache_data(show_spinner=False)
def focus_topics(path, modified):
    graph, _ = load_engine(path, modified)
    return concept_papers(graph, True, {"Topic"})


@st.cache_data(ttl=10, show_spinner=False)
def _probe_ollama_tags(url: str) -> tuple[bool, list[str], str]:
    try:
        return True, list_local_ollama_models(base_url=url, timeout=1.2), ""
    except SLMError as exc:
        return False, [], str(exc)


def _installed_match(name: str, installed: list[str]) -> bool:
    aliases = {name, f"{name}:latest"}
    return any(m in aliases or (name.endswith(":latest") and m == name.removesuffix(":latest")) for m in installed)


def show_paths(graph, paths, key_prefix: str = "main"):
    if not paths:
        st.info("Không có đường đi trong giới hạn hop đã chọn.")
        return
    choices = {p.get("id", f"Đường {i + 1}"): p for i, p in enumerate(paths)}
    selected = st.selectbox("Đường suy luận", list(choices), key=f"path_sel_{key_prefix}")
    path = choices[selected]
    st.graphviz_chart(graph_dot(graph, path["nodes"], path["edges"]), width="stretch")
    st.dataframe(
        [
            {
                "Nguồn": graph.nodes[e["source"]]["name"],
                "Quan hệ": e["relation"],
                "Đích": graph.nodes[e["target"]]["name"],
                "Bằng chứng": ", ".join(e.get("paper_ids", [])[:8]),
                "Trích đoạn": e.get("quote", ""),
            }
            for e in path["edges"]
        ],
        hide_index=True,
        width="stretch",
    )


def _render_analytics_minichart(rows: list[dict]) -> None:
    if len(rows) < 3 or len(rows) > 25:
        return
    metric_col = next(
        (
            c
            for c in ("scoped_papers", "coauthor_pagerank", "citation_pagerank", "n_papers", "papers", "size", "paper_count", "score")
            if c in rows[0]
            and all(isinstance(r.get(c), (int, float)) for r in rows[:10])
            # the ranking key is the column the answer is already sorted by (non-increasing)
            and all(float(rows[i][c]) >= float(rows[i + 1][c]) for i in range(min(len(rows), 10) - 1))
        ),
        None,
    )
    label_col = next((c for c in ("name", "organization", "label", "author_id", "community_id") if c in rows[0]), None)
    if not metric_col or not label_col:
        return
    top_rows = rows[:10]
    df = pd.DataFrame(
        [
            {
                "Thực thể": f"Cộng đồng {r[label_col]}" if label_col == "community_id" else str(r[label_col]),
                "Giá trị": float(r[metric_col]),
            }
            for r in top_rows
            if isinstance(r.get(metric_col), (int, float))
        ]
    )
    if len(df) < 3:
        return
    labels = df["Thực thể"].tolist()  # keep the answer's ranking order (same as text and table)
    is_count = all(float(v).is_integer() for v in df["Giá trị"])
    value_fmt = "d" if is_count else (".4f" if "pagerank" in metric_col else ",")
    x_axis = alt.Axis(tickMinStep=1, format="d") if is_count else alt.Axis(tickCount=5, format=value_fmt)
    chart = (
        alt.Chart(df)
        .mark_bar(color="#0d9488", cornerRadiusTopRight=4, cornerRadiusBottomRight=4)
        .encode(
            x=alt.X("Giá trị:Q", title=humanize_column(metric_col), axis=x_axis),
            y=alt.Y("Thực thể:N", sort=labels, title=None, axis=alt.Axis(labelLimit=240, labelOverlap=False)),
            tooltip=[alt.Tooltip("Thực thể:N"), alt.Tooltip("Giá trị:Q", title=humanize_column(metric_col), format=value_fmt)],
        )
        .properties(height=max(150, 30 * len(df)), padding={"left": 6, "right": 40, "top": 8, "bottom": 6})
    )
    st.altair_chart(chart, width="stretch")


def _entry_is_value(e: dict) -> bool:
    """Keep numeric cells; drop paragraph-quote fragments (e.g. 'As can be seen, ...')."""
    if e.get("normalized_value") is not None:
        return True
    raw = str(e.get("value") or "")
    return len(raw) <= 24 and "," not in raw


def _flatten_cross_rows(cross_rows: list[dict]) -> list[dict]:
    flat = []
    for row in cross_rows:
        shown = [e for e in (row.get("entries") or []) if _entry_is_value(e)]
        flat.append({
            "Dataset": row["dataset"],
            "Metric": row.get("metric") or "—",
            "Phase": row.get("phase") or "",
            "Số bài": row["paper_count"],
            "Đối chiếu chuẩn hóa": (
                (
                    "Có" if row.get("comparable_across_papers")
                    else ("Không — chưa rõ metric" if not row.get("metric") else "Chỉ 1 bài")
                )
                + (f" ({row['scale_note']})" if row.get("scale_note") else "")
            ),
            "Top bài báo": f"{row['top_method']} = {clean_value_text(row['top_value'])} ({row['top_paper']})",
            "Chi tiết": "; ".join(
                f"{e['method_id']}={clean_value_text(e['value'])} ({e['paper_id']}#{e['cell']})" for e in shown[:5]
            ),
        })
    return flat


def _render_cross_paper_minichart(cross_rows: list[dict]) -> None:
    comp = next(
        (
            r
            for r in cross_rows
            if r.get("comparable_across_papers") and not r.get("scale_note") and len(r.get("entries") or []) >= 2
        ),
        None,
    )
    if not comp:
        return
    entries = []
    for e in comp["entries"][:8]:
        try:
            val = float(e["value"])
        except (TypeError, ValueError):
            continue
        entries.append({
            "Mô hình": f"{e['method_id']} ({e['paper_id']})",
            "Giá trị": val,
            "Bài báo": str(e["paper_id"]),
            "Ô HTML": str(e.get("cell") or ""),
        })
    if len(entries) < 2:
        return
    df = pd.DataFrame(entries)
    order = df.sort_values("Giá trị", ascending=False)["Mô hình"].tolist()
    metric_lbl = comp.get("metric") or "Score"
    chart = (
        alt.Chart(df)
        .mark_bar(cornerRadiusTopRight=4, cornerRadiusBottomRight=4)
        .encode(
            x=alt.X("Giá trị:Q", title=f"{comp['dataset']} · {metric_lbl}"),
            y=alt.Y("Mô hình:N", sort=order, title=None, axis=alt.Axis(labelLimit=240)),
            color=alt.Color("Bài báo:N", title="Bài báo"),
            tooltip=["Mô hình:N", "Bài báo:N", "Ô HTML:N", alt.Tooltip("Giá trị:Q", format=".4f")],
        )
        .properties(height=max(140, 26 * len(df)))
    )
    st.altair_chart(chart, width="stretch")


def _render_sources_panel(sources: list[dict]) -> None:
    for source in sources:
        with st.expander(f"[{source['id']}] {source['title']} · {source['year']}"):
            link_parts = [f"[Xem trên arXiv]({source['url']})"]
            if source.get("work_id"):
                link_parts.append(f"OpenAlex Work: `{source['work_id']}`")
            st.markdown(" · ".join(link_parts))
            if source.get("verified_experiment_events"):
                st.markdown("**Bằng chứng thực nghiệm HTML đã xác minh**")
                for ev in source["verified_experiment_events"]:
                    ev0 = ev["evidence"][0]
                    ver = ev.get("arxiv_version", "v1")
                    cell_dom_id = ev0.get("cell_dom_id")
                    dom_id = ev0.get("dom_id")
                    target_frag = cell_dom_id or dom_id
                    anchor = target_frag or ev0.get("table_id") or ev0.get("block_id")
                    html_url = f"https://arxiv.org/html/{ev['paper_id']}{ver}" + (f"#{target_frag}" if target_frag else "")
                    raw_val = ev0.get("cell_value") or ev0.get("quote", "")[:140]
                    clean_val = clean_value_text(str(raw_val).split("\\mathbf")[0].strip() if "\\mathbf" in str(raw_val) else str(raw_val))
                    meta_tags = " | ".join(x for x in (ev.get("metric"), ev.get("phase")) if x)
                    badge = f" [{meta_tags}]" if meta_tags else ""
                    st.markdown(
                        f"- Event `{ev['event_id']}` ({ver}): **{ev['method_id']} → {ev['dataset_id']}**{badge} · `{anchor}` · giá trị `{clean_val}` · [Mở HTML nguồn]({html_url})"
                    )
            for field, text in source["fields"].items():
                st.text(f"{field}: {text}")


def _render_turn(ans: dict, graph, engine, turn_idx: int, is_latest: bool) -> None:
    with st.chat_message("user"):
        st.markdown(f"**{ans['question']}**")
        yr_info = f"{ans['filters']['start_year']}–{ans['filters']['end_year']}"
        st.caption(f"Giai đoạn {yr_info} · Tối đa {ans['filters']['max_hops']} hop")

    with st.chat_message("assistant"):
        mode_map = {
            "local_slm": ("Local SLM (Ollama)", "ra-pill-accent"),
            "openrouter_slm": ("OpenRouter SLM", "ra-pill-accent"),
            "retrieval_only": ("GraphRAG Offline", "ra-pill"),
            "insufficient_evidence": ("Thiếu bằng chứng", "ra-pill-warn"),
        }
        mode_label, mode_cls = mode_map.get(ans["mode"], (ans["mode"], "ra-pill"))
        slm_name = (ans.get("slm") or {}).get("model")
        if slm_name and ans["mode"] in {"local_slm", "openrouter_slm"}:
            mode_label = f"{mode_label} · {slm_name}"
        count_label = "ứng viên từ khóa" if ans.get("query_plan", {}).get("intent") == "document_discovery" else "bài phù hợp"
        used_years = ans.get("recent_years") or ans.get("filters", {}).get("allowed_years")
        yr_pill = f"Kỳ: {', '.join(str(y) for y in used_years)}" if used_years else ""
        exp_status = ans.get("experiment_layer_status", engine.experiment_layer_status)
        latency = ans.get("_elapsed_ms")

        pills = [
            f"<span class='ra-pill {mode_cls}'>{html.escape(mode_label)}</span>",
            f"<span class='ra-pill'>{ans['matching_papers']} {count_label}</span>",
            f"<span class='ra-pill'>{len(ans['paths'])} đường bằng chứng</span>",
            f"<span class='ra-pill'>HTML: {html.escape(str(exp_status))}</span>",
        ]
        if yr_pill:
            pills.append(f"<span class='ra-pill'>{html.escape(yr_pill)}</span>")
        if latency is not None:
            pills.append(f"<span class='ra-pill'>{latency} ms</span>")
        st.markdown(f"<div class='ra-pills'>{''.join(pills)}</div>", unsafe_allow_html=True)

        if ans.get("partial_2026"):
            st.warning("Cảnh báo phạm vi: năm 2026 chỉ là dữ liệu một phần của corpus.")
        if ans["filters"].get("temporal_rule"):
            st.caption(f"Câu hỏi về hiện tại: dùng giai đoạn {ans['filters']['start_year']}–{ans['filters']['end_year']} trong mẫu.")
        if ans.get("generation") == "extractive_graph_facts":
            sel_ids = ", ".join(ans.get("selected_fact_ids") or [])
            supp_ids = ", ".join(ans.get("supplemented_fact_ids") or [])
            supp_note = f" (bổ sung an toàn: {supp_ids})" if supp_ids else ""
            st.caption(f"SLM chọn và sắp xếp các fact đã truy xuất [{sel_ids}]{supp_note}; số liệu, tên thực thể và trích dẫn được hiển thị từ đồ thị.")
        api_cost = ans.get("usage", {}).get("usage", {}).get("cost")
        if api_cost is not None and ans.get("mode") != "local_slm":
            st.caption(f"Chi phí lượt API do OpenRouter báo: {api_cost} USD")
        if ans.get("api_error"):
            st.warning(ans["api_error"])

        st.markdown(clean_value_text(ans["answer"]))

        if ans.get("analytics_rows"):
            tbl_title = (
                "**Bảng so sánh cộng đồng / thực thể nghiên cứu**"
                if (ans.get("query_plan") or {}).get("intent") in {"community_compare", "entity_compare"}
                else "**Bảng tổng hợp phân tích mạng xã hội**"
            )
            st.markdown(tbl_title)
            if is_latest:
                _render_analytics_minichart(ans["analytics_rows"])
            st.dataframe(clean_rows(ans["analytics_rows"]), hide_index=True, width="stretch")
        if ans.get("experiment_summary"):
            st.markdown("**Tổng hợp thực nghiệm HTML đã xác minh**")
            st.dataframe(clean_rows(ans["experiment_summary"]), hide_index=True, width="stretch")
        if ans.get("experiment_comparison"):
            st.markdown("**Bảng so sánh trực tiếp từ HTML nguồn**")
            flat_cmp = [
                {
                    "Bài báo": row["paper_id"],
                    "Dataset": row["dataset"],
                    "Metric": row.get("metric") or "",
                    "Phase": row.get("phase") or "",
                    **row.get("values", {}),
                }
                for row in ans["experiment_comparison"]
            ]
            st.dataframe(clean_rows(flat_cmp), hide_index=True, width="stretch")
        if ans.get("experiment_cross_paper"):
            st.markdown("**Bảng tổng hợp thực nghiệm chéo nhiều bài báo**")
            flat_cross = _flatten_cross_rows(ans["experiment_cross_paper"])
            if is_latest:
                _render_cross_paper_minichart(ans["experiment_cross_paper"])
            st.dataframe(flat_cross, hide_index=True, width="stretch")

        if is_latest:
            st.download_button(
                "Tải JSON câu trả lời",
                json.dumps(ans, ensure_ascii=False, indent=2).encode("utf-8"),
                file_name="graphrag_answer.json",
                mime="application/json",
                key=f"dl_ans_{turn_idx}",
            )
            ev_tabs = st.tabs([f"Nguồn bài báo ({len(ans['sources'])})", f"Đường suy luận ({len(ans['paths'])})", "Cách hệ thống xử lý câu hỏi"])
            with ev_tabs[0]:
                if ans["sources"]:
                    _render_sources_panel(ans["sources"])
                else:
                    st.info("Không có nguồn bài báo phù hợp.")
            with ev_tabs[1]:
                show_paths(graph, ans["paths"], key_prefix=f"turn_{turn_idx}")
            with ev_tabs[2]:
                st.json(ans.get("query_plan", {}))
        else:
            with st.expander(f"Bằng chứng lượt này ({len(ans['sources'])} nguồn · {len(ans['paths'])} đường)"):
                _render_sources_panel(ans["sources"])
                if ans["paths"]:
                    show_paths(graph, ans["paths"], key_prefix=f"hist_{turn_idx}")


def _build_slm_client(use_slm: bool, provider: str, local_model: str, ollama_url: str, api_model: str, api_key: str, typed_key: str):
    if not use_slm:
        return None
    if typed_key.strip() or provider == "OpenRouter API (miễn phí)":
        return slm_mod.OpenRouterSLM(api_key=api_key, model=api_model)
    return slm_mod.LocalOllamaSLM(model=local_model, base_url=ollama_url)


st.title("Research Atlas")
st.caption("Nhóm 15 · Mạng xã hội học thuật · Biểu diễn xu hướng & Hỏi đáp GraphRAG (Local Qwen 3.5 / OpenRouter)")
graph_path = OUTPUT / "knowledge_graph.json.gz"
if not graph_path.exists():
    st.info("Chưa có kết quả. Dựng dữ liệu từ CSV bằng lệnh dưới đây rồi tải lại trang.")
    st.code(".venv/bin/python -m research_graph build --mode baseline --exact-distances", language="bash")
    st.stop()

with st.sidebar:
    st.subheader("Phạm vi & Dữ liệu")
    pinned_manifest = bool(os.getenv("RESEARCH_EXPERIMENT_MANIFEST") or os.getenv("RESEARCH_EXPERIMENT_LEDGER"))
    prefer_v24 = st.checkbox(
        "Dùng bundle HTML v24 (22/24 bài, +2312.06424)",
        value=False,
        disabled=pinned_manifest,
        help="Mở khóa thêm 90 sự kiện bảng LaTeXML từ bài 2312.06424 và tổng hợp đa bài.",
    )

_, _, _exp_sig = _experiment_paths(graph_path, prefer_v24=prefer_v24)
_kg_file_sig = hashlib.sha256(graph_path.read_bytes()).hexdigest() if graph_path.exists() else ""
graph, engine = load_engine(str(graph_path), f"{graph_path.stat().st_mtime_ns}:{_kg_file_sig}", _exp_sig, prefer_v24=prefer_v24)
analysis = read_json(OUTPUT / "network_analysis.json", {})
quality = read_json(OUTPUT / "quality_report.json", {})
communities = read_json(OUTPUT / "communities.json", [])
years = sorted({d["year"] for d in engine.papers.values()})
scope = graph.graph.get("geographic_scope", {})
complete_year = scope.get("complete_through_year", max(years))
ranking_order = ["coauthor_pagerank", "citation_pagerank"] if scope else ["citation_pagerank", "coauthor_pagerank"]

with st.sidebar:
    if scope:
        st.caption(f"{scope['name']} · theo cơ quan ghi trên từng bài")
    year_range = st.slider("Năm công bố", min(years), max(years),
                           (min(years), max(min(years), min(complete_year, max(years)))))
    st.caption("Mọi kết luận giới hạn trong tập bài được tuyển chọn. Năm cuối có thể chưa đầy đủ.")
    st.divider()
    st.subheader("Mô hình AI (≤9B)")
    provider = st.radio("Nguồn SLM", ["Local Ollama (Qwen 3.5)", "OpenRouter API (miễn phí)"], index=0, key="slm_provider")
    ollama_url = os.getenv("OLLAMA_BASE_URL", "http://127.0.0.1:11434")
    ollama_ok, installed_local, ollama_err = _probe_ollama_tags(ollama_url)

    model_options = list(MODELS)
    configured_model = os.getenv("SLM_MODEL", DEFAULT_MODEL)
    api_model_idx = model_options.index(configured_model) if configured_model in model_options else 0

    local_options = list(LOCAL_MODELS)
    default_local_idx = local_options.index(DEFAULT_LOCAL_MODEL) if DEFAULT_LOCAL_MODEL in local_options else 0

    if provider == "Local Ollama (Qwen 3.5)":
        local_model = st.selectbox(
            "Model Local ≤9B (Ollama)",
            local_options,
            index=default_local_idx,
            format_func=lambda m: f"{m} ({'đã cài' if _installed_match(m, installed_local) else 'chưa tải'})",
        )
        if not ollama_ok:
            st.caption("Ollama chưa chạy nền (`ollama serve`).")
        elif _installed_match(local_model, installed_local):
            st.success(f"Sẵn sàng chạy local `{local_model}` (0 USD)")
        else:
            st.info(f"Chưa có `{local_model}` trên máy. Chạy: `ollama pull {local_model}`")
        if st.button("Kiểm tra Ollama"):
            try:
                client = LocalOllamaSLM(model=local_model, base_url=ollama_url)
                client.check_available()
                value, _ = client.complete_json("Return JSON only: {\"status\":\"ok\"}", {"test": "connection"}, max_tokens=256)
                st.success(f"Ollama `{local_model}` sẵn sàng!" if value.get("status") == "ok" else "Ollama phản hồi hợp lệ")
            except SLMError as exc:
                st.error(str(exc))
        with st.expander("Cấu hình OpenRouter API (tùy chọn)"):
            model = st.selectbox("Model miễn phí ≤9B", model_options, index=api_model_idx)
            typed_key = st.text_input("OpenRouter API key", type="password", help="Để trống để dùng OPENROUTER_API_KEY trong .env.")
            st.markdown("[Tạo API key](https://openrouter.ai/settings/keys)")
    else:
        local_model = os.getenv("LOCAL_SLM_MODEL", DEFAULT_LOCAL_MODEL)
        model = st.selectbox("Model miễn phí ≤9B", model_options, index=api_model_idx)
        typed_key = st.text_input("OpenRouter API key", type="password", help="Để trống để dùng OPENROUTER_API_KEY trong .env. Không ghi key vào file kết quả.")
        if st.button("Kiểm tra API"):
            try:
                client = OpenRouterSLM(api_key=typed_key or os.getenv("OPENROUTER_API_KEY", ""), model=model)
                client.check_available()
                if not client.configured:
                    st.warning("Model miễn phí còn khả dụng; cần nhập key để suy luận.")
                else:
                    value, _ = client.complete_json("Return JSON only: {\"status\":\"ok\"}", {"test": "connection"}, max_tokens=1024)
                    st.success("API kết nối thành công" if value.get("status") == "ok" else "API phản hồi thành công")
            except SLMError as exc:
                st.error(str(exc))
        st.markdown("[Tạo API key](https://openrouter.ai/settings/keys)")

    api_key = typed_key or os.getenv("OPENROUTER_API_KEY", "")
    if provider == "OpenRouter API (miễn phí)":
        st.caption("Đã có key" if api_key else "Chưa có key · vẫn xem được phân tích và bằng chứng")

counts = graph.graph.get("node_counts", {})
cols = st.columns(4)
cols[0].metric("Bài báo", f"{len(engine.papers):,}")
cols[1].metric("Tác giả", f"{counts.get('Author', 0):,}")
cols[2].metric("Cộng đồng", f"{counts.get('Community', 0):,}")
cols[3].metric("Cạnh trong KG truy xuất", f"{graph.number_of_edges():,}")
tabs = st.tabs(["Xu hướng", "Cộng đồng & hạt nhân", "Hỏi đáp GraphRAG", "Khám phá đồ thị", "Chất lượng & thực nghiệm"])

with tabs[0]:
    from research_graph.overview_ui import show_research_overview

    show_research_overview(graph, graph_path, year_range)

with tabs[1]:
    st.subheader("Nhóm nghiên cứu trong mạng đồng tác giả")
    st.caption("Cộng đồng được phát hiện bằng Louvain. Hạt nhân là các tác giả đạt k-core cao nhất trong cộng đồng; "
               "PageRank và phân hoạch dùng toàn giai đoạn. Bộ lọc năm chỉ giới hạn bài liên quan, chưa tái dựng thứ hạng lịch sử.")
    if communities:
        selected_community = st.selectbox("Cộng đồng", communities,
                                         format_func=lambda c: f"Cộng đồng {c['community_id']} · {c['size']} tác giả · lõi k={c['max_core']}")
        cid = selected_community["community_id"]
        st.dataframe(selected_community["nucleus"], hide_index=True, width="stretch")
        if "nucleus_members" in selected_community:
            st.caption(f"Đang hiển thị 5 đại diện; toàn bộ hạt nhân có {selected_community['nucleus_size']} tác giả.")
            with st.expander("Toàn bộ thành viên hạt nhân"):
                st.dataframe(selected_community["nucleus_members"], hide_index=True, width="stretch")
        members = {n for n, d in graph.nodes(data=True) if d["type"] == "Author" and d.get("community_id") == cid}
        community_papers = {p for a in members for p in engine.papers_for_entity(a)
                            if year_range[0] <= graph.nodes[p]["year"] <= year_range[1]}
        topics = Counter({graph.nodes[c]["name"]: len(papers & community_papers)
                          for c, papers in focus_topics(str(graph_path), graph_path.stat().st_mtime_ns).items() if papers & community_papers})
        st.write(f"{len(community_papers)} bài trong giai đoạn đang chọn")
        st.dataframe([{"Chủ đề": name, "Số bài": count} for name, count in topics.most_common(12)], hide_index=True)
        profile_path = OUTPUT / "community_topic_years.csv"
        if profile_path.exists():
            profile = pd.read_csv(profile_path)
            profile = profile[(profile["community_id"] == cid) & profile["year"].between(*year_range)]
            top_topics = profile.groupby("topic")["papers"].sum().nlargest(6).index
            if not profile.empty:
                st.markdown("**Thay đổi chủ đề của cộng đồng theo năm**")
                st.line_chart(profile[profile["topic"].isin(top_topics)].pivot_table(index="year", columns="topic", values="share"),
                              y_label="Tỷ trọng trong bài của cộng đồng", x_label="Năm")
                st.caption("Theo dõi hoạt động của cộng đồng cố định từ toàn giai đoạn; chưa phải mô hình cộng đồng động.")
        visible = sorted(members, key=lambda n: (-graph.nodes[n].get(ranking_order[0], 0), n))[:35]
        st.graphviz_chart(graph_dot(graph, visible, max_edges=70), width="stretch")
    metrics_path = OUTPUT / "author_metrics.csv"
    if metrics_path.exists():
        st.markdown("**Xếp hạng tác giả trên hai mạng riêng biệt**")
        ranking = pd.read_csv(metrics_path, dtype={"author_id": str})
        rank_column = st.selectbox("Xếp theo", [*ranking_order, "core_number"])
        st.dataframe(ranking.sort_values(rank_column, ascending=False).head(30), hide_index=True, width="stretch")
        st.download_button("Tải toàn bộ xếp hạng", metrics_path.read_bytes(), file_name="author_metrics.csv", mime="text/csv")

with tabs[2]:
    hdr_l, hdr_r = st.columns([4, 1])
    hdr_l.subheader("Trò chuyện nghiên cứu trên Đồ thị Tri thức")
    hdr_l.caption("Đặt câu hỏi tự nhiên, chọn nhanh gợi ý bên dưới hoặc bật **AI (Local Qwen 3.5 / OpenRouter)** ở ô gửi.")
    # Filled after the query is processed so the button also appears right after the first turn.
    clear_slot = hdr_r.empty()

    st.markdown("<div class='ra-quick-label'>Gợi ý câu hỏi nhanh</div>", unsafe_allow_html=True)
    quick_question = None
    for row_idx in range(0, len(_QUICK_PROMPTS), 3):
        q_cols = st.columns(3)
        for col_idx, (chip_label, chip_query) in enumerate(_QUICK_PROMPTS[row_idx:row_idx + 3]):
            if q_cols[col_idx].button(chip_label, key=f"quick_chip_{row_idx}_{col_idx}", width="stretch"):
                quick_question = chip_query

    with st.form("question_form"):
        question = st.text_input("Câu hỏi", value="Nhóm nào đang nghiên cứu large language models?")
        ctrl_l, ctrl_r = st.columns([2, 1])
        use_slm = ctrl_l.checkbox("Tổng hợp bằng AI (Local Qwen 3.5 / API)", value=False)
        submit = ctrl_r.form_submit_button("Phân tích câu hỏi", type="primary", width="stretch")
        with st.expander("Tùy chọn nâng cao (số hop, vai trò arXiv, tầng dữ liệu)"):
            opt_cols = st.columns(4)
            hops = opt_cols[0].slider("Số hop tối đa", 1, 6, 4)
            role_map = {"Mặc định (theo câu hỏi)": None, "Chính (primary)": "primary", "Cross-list": "crosslist_only", "Mọi vai trò": "any_role"}
            selected_role = opt_cols[1].selectbox("Vai trò danh mục", list(role_map))
            tiers_avail = sorted({d.get("tier", "") for d in engine.papers.values() if d.get("tier")})
            selected_tier = opt_cols[2].selectbox("Tầng dữ liệu", ["Mặc định", *tiers_avail])
            include_2026 = opt_cols[3].checkbox("Bao gồm 2026 (một phần)", value=False)

    current_ui_state = (str(graph_path), _kg_file_sig, tuple(year_range), selected_role, selected_tier, include_2026, hops, _exp_sig)
    active_query = quick_question if quick_question is not None else (question if submit else None)

    if active_query is not None:
        if not active_query.strip():
            st.warning("Nhập câu hỏi để truy xuất bằng chứng.")
        elif use_slm and (typed_key.strip() or provider == "OpenRouter API (miễn phí)") and not api_key:
            st.warning("Nhập OpenRouter API key ở thanh bên, hoặc chuyển sang Local Ollama (Qwen 3.5) / bỏ chọn tổng hợp AI.")
        else:
            with st.spinner("Truy xuất bài báo, bảng thực nghiệm và đường suy luận trên đồ thị..."):
                t0 = time.perf_counter()
                client = _build_slm_client(use_slm, provider, local_model, ollama_url, model, api_key, typed_key)
                ans_res = engine.answer(
                    active_query, client, max_hops=hops,
                    start_year=year_range[0], end_year=year_range[1],
                    role=role_map[selected_role],
                    tier=None if selected_tier == "Mặc định" else selected_tier,
                    allow_partial_2026=True if include_2026 else None,
                )
                ans_res["_elapsed_ms"] = int(round((time.perf_counter() - t0) * 1000))
                ans_res["kg_sha256"] = graph.graph.get("snapshot_sha256")
                ans_res["experiment_layer_status"] = ans_res.get("experiment_layer_status", engine.experiment_layer_status)
                manifest_file = (OUTPUT / "openalex_manifest.json") if (OUTPUT / "openalex_manifest.json").exists() else (OUTPUT / "category_manifest.json")
                manifest_meta = read_json(manifest_file, {}) if manifest_file.exists() else {}
                ans_res["cohort_manifest_sha256"] = hashlib.sha256(manifest_file.read_bytes()).hexdigest() if manifest_file.exists() else None
                if manifest_meta.get("cache_sha256"):
                    ans_res["openalex_cache_sha256"] = manifest_meta.get("cache_sha256")
                ans_res["_ui_state"] = current_ui_state
                st.session_state["rag_answer"] = ans_res
                hist = list(st.session_state.get("chat_history") or [])
                hist = [h for h in hist if h.get("_ui_state") == current_ui_state]
                hist.append(ans_res)
                st.session_state["chat_history"] = hist[-12:]

    answer = st.session_state.get("rag_answer")
    if st.session_state.get("chat_history"):
        if clear_slot.button("Xoá hội thoại", key="clear_chat_btn", width="stretch"):
            st.session_state["chat_history"] = []
            st.session_state.pop("rag_answer", None)
            st.session_state["chat_gen"] = int(st.session_state.get("chat_gen", 0)) + 1
            st.rerun()
    if answer and answer.get("_ui_state") != current_ui_state:
        st.info("Bộ lọc, lớp bằng chứng hoặc snapshot vừa thay đổi; bấm **Phân tích câu hỏi** để làm mới kết quả.")
        answer = None

    if answer:
        hist = [h for h in (st.session_state.get("chat_history") or []) if h.get("_ui_state") == current_ui_state]
        turns = hist if hist else [answer]
        # A fresh container key per conversation generation and turn count makes Streamlit
        # replace the whole thread instead of reusing stale blocks by position.
        thread_key = f"chat_thread_{int(st.session_state.get('chat_gen', 0))}_{len(turns)}"
        with st.container(key=thread_key):
            for idx, turn in enumerate(turns):
                _render_turn(turn, graph, engine, idx, is_latest=(idx == len(turns) - 1))

with tabs[3]:
    st.subheader("Khám phá một phần đồ thị")
    st.caption("Giới hạn 70 nút và 150 cạnh để giữ sơ đồ đọc được. Tên và bằng chứng hiển thị ở bảng chi tiết.")
    present_types = {d.get("type") for _, d in graph.nodes(data=True) if d.get("type")}
    base_order = ["Topic", "Author", "Organization", "Paper", "Method", "Task", "Dataset", "Community", "ArxivCategory", "OpenAlexTopic"]
    node_types = [t for t in base_order if t in present_types] + sorted(present_types - set(base_order))
    kind = st.selectbox("Loại thực thể", node_types)
    search = st.text_input("Lọc tên thực thể")
    candidates = [n for n, d in graph.nodes(data=True) if d["type"] == kind and normalise(search) in normalise(d["name"])]
    candidates.sort(key=lambda n: graph.nodes[n]["name"])
    if candidates:
        centre = st.selectbox("Thực thể", candidates[:300], format_func=lambda n: graph.nodes[n]["name"] + " · " + n)
        depth = st.slider("Độ sâu hiển thị", 1, 3, 1)
        visible = neighborhood(graph, centre, depth)
        st.graphviz_chart(graph_dot(graph, visible), width="stretch")
        st.json(graph.nodes[centre])
    else:
        st.info("Không có thực thể khớp bộ lọc.")
    source, target = st.columns(2)
    source_id = source.text_input("Node nguồn (ID)")
    target_id = target.text_input("Node đích (ID)")
    if st.button("Tìm đường đi tối đa 4 hop"):
        try:
            path = engine.shortest_evidence_path(source_id, target_id, start_year=year_range[0], end_year=year_range[1])
            if path:
                st.graphviz_chart(graph_dot(graph, path["nodes"], path["edges"]), width="stretch")
                st.json(path)
            else:
                st.info("Chưa tìm được đường đi trong giới hạn tìm kiếm.")
        except ValueError as exc:
            st.warning(str(exc))

with tabs[4]:
    st.subheader("Kết quả có thể kiểm chứng")
    coverage = graph.graph.get("coverage", {})
    st.dataframe([{"Nguồn trích xuất": k, "Số bài / liên kết": v} for k, v in coverage.items()], hide_index=True)
    human = read_json(OUTPUT / "gold_evaluation.json", {})
    if (human.get("split") == "test" and human.get("papers_scored", 0) > 0
            and human.get("independent_human_papers") == human.get("papers_scored")
            and human.get("graph_snapshot") == graph.graph.get("snapshot_sha256")):
        st.success(f"Đã chấm {human['papers_scored']} bài test trên gold có hai người gán nhãn và phân xử.")
        st.dataframe([{"Đối tượng": label, **human[key]} for label, key in (("Thực thể", "entities_micro"), ("Quan hệ", "relations_micro"))], hide_index=True)
        st.caption("Điểm trên mẫu test phân tầng năm; không suy thành độ chính xác của toàn corpus.")
    else:
        st.info("Độ phủ và kiểm tra trích đoạn không đồng nghĩa độ chính xác ngữ nghĩa. Precision/recall/F1 chờ bộ gold được gán nhãn độc lập.")
    auto = read_json(OUTPUT / "evaluation/automatic_evaluation.json", {})
    if auto and auto.get("graph_snapshot") == graph.graph.get("snapshot_sha256"):
        st.markdown("**Đối chiếu với nhãn tự động từ văn bản**")
        st.caption(f"Đã có nhãn cho {auto['distinct_labeled_papers']}/{auto['sample_size']} bài trong mẫu. "
                   "Điểm đo mức khớp với nhãn AI của từng nguồn và dùng tên chuẩn hóa ở cấp bài.")
        by_source = []
        for source_name, reference in auto["references"].items():
            for variant, scores in reference["splits"].get("test", {}).items():
                by_source.append({"Nguồn nhãn": source_name, "Đồ thị": variant, "Bài test": scores["papers_scored"],
                                  "F1 thực thể": scores["entities_micro"]["f1"], "F1 quan hệ": scores["relations_micro"]["f1"]})
        if by_source:
            st.dataframe(by_source, hide_index=True, width="stretch", column_config={
                "F1 thực thể": st.column_config.NumberColumn(format="%.3f"),
                "F1 quan hệ": st.column_config.NumberColumn(format="%.3f")})
        with st.expander("Tải nhãn và xem chi tiết theo loại"):
            for filename, label in (("codex_reference.jsonl", "Nhãn do Codex tạo"),
                                    ("automatic_reference.jsonl", "Nhãn qua OpenRouter"),
                                    ("automatic_evaluation.json", "Chỉ số theo loại và theo bài")):
                path = OUTPUT / "evaluation" / filename
                if path.exists() and path.stat().st_size:
                    st.download_button(label, path.read_bytes(), file_name=filename)
    with st.expander("Chi tiết kiểm tra cấu trúc"):
        st.json(quality)
    benchmark = read_json(OUTPUT / "rag_benchmark.json")
    if benchmark and graph.graph.get("snapshot_sha256") and benchmark.get("graph_snapshot") != graph.graph["snapshot_sha256"]:
        st.info("Kết quả so sánh truy xuất thuộc phiên bản đồ thị trước; cần tạo lại trước khi diễn giải.")
        benchmark = None
    if benchmark:
        st.markdown("**So sánh truy xuất trên bộ câu hỏi chẩn đoán**")
        st.caption("30 câu metadata có tập tài liệu đầy đủ, 4 câu không có đáp án, 6 câu đường đi và 12 câu diễn đạt nội dung trên tập phát triển. "
                   "Chưa đo chất lượng câu trả lời bằng gold người.")
        st.dataframe([{"Phương án": name, **values} for name, values in benchmark["summary"].items()], hide_index=True)
        st.metric("Đường liên hệ 4–6 hop tìm đúng", f"{benchmark['path_successes']}/{benchmark['path_questions']}")
        semantic = benchmark.get("semantic_development", {})
        if semantic:
            st.dataframe([{"Truy xuất nội dung (tune)": name, **values} for name, values in semantic["summary"].items()], hide_index=True)
    comparison = read_json(OUTPUT / "development_comparison.json")
    if comparison and graph.graph.get("snapshot_sha256") and comparison.get("graph_snapshot") != graph.graph["snapshot_sha256"]:
        comparison = None
    if comparison:
        st.markdown("**Phân tích lỗi trên bộ tham chiếu phát triển**")
        st.caption("11 bài tune, một lượt AI hỗ trợ đọc văn bản. Các điểm bên dưới không phải độ chính xác trên gold độc lập.")
        st.dataframe([{"Phương án": name, "Entity F1": value["entities_micro"]["f1"], "Relation F1": value["relations_micro"]["f1"],
                       "Entity recall": value["entities_micro"]["recall"], "Relation precision": value["relations_micro"]["precision"]}
                      for name, value in comparison["variants"].items()], hide_index=True)
    stability = read_json(OUTPUT / "community_stability.json")
    if stability:
        with st.expander("Độ ổn định cộng đồng qua seed và resolution"):
            st.caption("ARI trên LCC giúp tránh việc các thành phần nhỏ cố định làm điểm ổn định toàn mạng cao quá mức.")
            st.dataframe(stability["runs"], hide_index=True)
    identity = read_json(OUTPUT / "identity_audit.json")
    if identity:
        st.caption(f"Rà soát danh tính: {identity['same_name_groups']} nhóm trùng tên, {identity['candidate_pairs']} cặp cần kiểm tra bằng chứng.")
    batch = read_json(OUTPUT / "api_batch_report.json")
    if batch:
        with st.expander("Tiến độ và chi phí thí nghiệm API"):
            st.json({k: value for k, value in batch.items() if k != "results"})
    for filename, label, mime in [("annotation_sample.csv", "Tải mẫu đánh giá cạnh", "text/csv"),
                                  ("gold_template.jsonl", "Tải template gold thực thể/quan hệ", "application/x-ndjson")]:
        annotation_path = OUTPUT / filename
        if annotation_path.exists():
            st.download_button(label, annotation_path.read_bytes(), file_name=filename, mime=mime)
    world = analysis.get("small_world", {})
    if world:
        st.markdown("**Kiểm chứng thế giới nhỏ**")
        a, b, c = st.columns(3)
        a.metric("Số thành phần liên thông", world["components"])
        b.metric("ASPL trên LCC (đo chính xác)" if world["lcc_distances"]["method"] == "exact" else "ASPL trên LCC (ước lượng)",
                 f"{world['lcc_distances']['mean']:.3f}")
        c.metric("LCC / toàn mạng", f"{world['lcc_fraction']:.1%}")
        st.caption("Mạng không liên thông nên khoảng cách trung bình toàn mạng không hữu hạn. "
                   "So sánh với mạng ngẫu nhiên bảo toàn bậc chỉ đánh giá trên LCC.")
        st.json({k: v for k, v in world.items() if k != "component_sizes"})
    report_path = OUTPUT / "REPORT.md"
    if report_path.exists():
        st.download_button("Tải báo cáo thực nghiệm", report_path.read_bytes(), file_name="REPORT.md", mime="text/markdown")
    for filename in ("evaluation/paper_sample.jsonl", "rag_benchmark.json", "community_core_members.csv", "identity_review.csv"):
        artifact = OUTPUT / filename
        if artifact.exists():
            st.download_button(f"Tải {artifact.name}", artifact.read_bytes(), file_name=artifact.name)
    with st.expander("Gán nhãn và phân xử bộ đánh giá"):
        from research_graph.review_ui import annotation_panel
        annotation_panel(OUTPUT)
