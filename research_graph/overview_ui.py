"""Research overview with rich interactive Altair charts and source-backed community maps."""
from __future__ import annotations

import altair as alt
import pandas as pd
import streamlit as st

from .arxiv_categories import CROSSLIST_REL, PRIMARY_REL, category_community_view, compute_category_trends
from .openalex_topics import compute_openalex_topic_trends, openalex_community_view
from .overview import GROUP_LIMIT, GROUP_MIN, TOPIC_MIN, topic_community_view, topic_overview
from .visual import topic_map_dot

_TEAL = "#0d9488"
_ROSE = "#e11d48"
_SLATE = "#64748b"
_AMBER = "#d97706"
_PAD = {"left": 6, "right": 34, "top": 14, "bottom": 6}


@st.cache_data(show_spinner=False)
def load_overview(_graph, path, modified, year, window, minimum):
    return topic_overview(_graph, year, window, minimum)


@st.cache_data(show_spinner=False)
def load_category_overview(_graph, path, modified, snapshot_sha, baseline_years, recent_years, role, tier):
    return compute_category_trends(_graph, baseline_years=baseline_years, recent_years=recent_years, role=role, tier=tier)


def _diverging_delta_chart(
    rows: list[dict],
    category_col: str,
    labels: list[str],
    x_title: str,
    tooltip_cols: list[alt.Tooltip],
) -> alt.LayerChart:
    """Horizontal diverging bar chart with zero rule and non-clipping value labels."""
    frame = pd.DataFrame(rows)
    frame["delta_label"] = frame["delta"].map(lambda v: f"{v:+.2f} pp")
    lo = min(0.0, float(frame["delta"].min()))
    hi = max(0.0, float(frame["delta"].max()))
    span = max(0.5, hi - lo)
    domain = [lo - 0.18 * span if lo < 0 else -0.05 * span, hi + 0.22 * span]

    base = alt.Chart(frame)
    bars = base.mark_bar(cornerRadius=4, size=20).encode(
        x=alt.X("delta:Q", title=x_title, scale=alt.Scale(domain=domain)),
        y=alt.Y(f"{category_col}:N", sort=labels, title=None, axis=alt.Axis(labelLimit=260)),
        color=alt.condition(alt.datum.delta >= 0, alt.value(_TEAL), alt.value(_ROSE)),
        tooltip=tooltip_cols,
    )
    pos_txt = base.transform_filter(alt.datum.delta >= 0).mark_text(
        align="left", baseline="middle", dx=6, fontSize=11, fontWeight="bold", color=_TEAL
    ).encode(x="delta:Q", y=alt.Y(f"{category_col}:N", sort=labels), text="delta_label:N")
    neg_txt = base.transform_filter(alt.datum.delta < 0).mark_text(
        align="right", baseline="middle", dx=-6, fontSize=11, fontWeight="bold", color=_ROSE
    ).encode(x="delta:Q", y=alt.Y(f"{category_col}:N", sort=labels), text="delta_label:N")
    zero_rule = alt.Chart(pd.DataFrame([{"x": 0.0}])).mark_rule(
        strokeDash=[4, 4], color=_SLATE, strokeWidth=1.2
    ).encode(x="x:Q")
    return (zero_rule + bars + pos_txt + neg_txt).properties(height=max(180, 34 * len(frame)), padding=_PAD)


def _dumbbell_share_chart(
    rows: list[dict],
    category_col: str,
    labels: list[str],
    before_label: str,
    after_label: str,
) -> alt.LayerChart:
    """Two-period comparison dumbbell chart showing baseline vs recent proportion."""
    wide = pd.DataFrame(rows)
    wide["direction"] = wide.apply(lambda r: "Tăng" if r["after"] >= r["before"] else "Giảm", axis=1)
    long_rows = []
    for r in rows:
        dir_label = f"{after_label} (Tăng)" if r["after"] >= r["before"] else f"{after_label} (Giảm)"
        long_rows.append({
            category_col: r[category_col],
            "period": before_label,
            "share": r["before"],
            "papers": r["papers"],
            "delta": r["delta"],
        })
        long_rows.append({
            category_col: r[category_col],
            "period": dir_label,
            "share": r["after"],
            "papers": r["papers"],
            "delta": r["delta"],
        })
    long_df = pd.DataFrame(long_rows)
    color_domain = [before_label, f"{after_label} (Tăng)", f"{after_label} (Giảm)"]
    color_range = [_SLATE, _TEAL, _ROSE]

    share_axis = alt.Axis(format=".1%", tickCount=6)
    rules = alt.Chart(wide).mark_rule(strokeWidth=2.5, opacity=0.65, color="#94a3b8").encode(
        x=alt.X("before:Q", title="Tỷ trọng trong cửa sổ", axis=share_axis),
        x2="after:Q",
        y=alt.Y(f"{category_col}:N", sort=labels, title=None, axis=alt.Axis(labelLimit=340)),
    )
    points = alt.Chart(long_df).mark_circle(size=95, opacity=0.95).encode(
        x=alt.X("share:Q", title="Tỷ trọng trong cửa sổ", axis=share_axis),
        y=alt.Y(f"{category_col}:N", sort=labels, title=None, axis=alt.Axis(labelLimit=340)),
        color=alt.Color("period:N", title="Giai đoạn", scale=alt.Scale(domain=color_domain, range=color_range)),
        tooltip=[
            alt.Tooltip(f"{category_col}:N", title="Hạng mục"),
            alt.Tooltip("period:N", title="Kỳ"),
            alt.Tooltip("share:Q", title="Tỷ trọng", format=".2%"),
            alt.Tooltip("delta:Q", title="Chênh lệch (điểm %)", format="+.2f"),
            alt.Tooltip("papers:Q", title="Bài kỳ sau"),
        ],
    )
    return (rules + points).properties(height=max(180, 34 * len(wide)), padding=_PAD)


def _yearly_trajectory_chart(
    series_rows: list[dict],
    category_col: str,
    y_field: str,
    y_title: str,
    y_format: str,
) -> alt.LayerChart:
    """Interactive multi-year trajectory chart with clickable legend highlighting."""
    frame = pd.DataFrame(series_rows)
    sel = alt.selection_point(fields=[category_col], bind="legend")
    base = alt.Chart(frame)
    lines = base.mark_line(strokeWidth=2.6).encode(
        x=alt.X("year:O", title="Năm công bố"),
        y=alt.Y(f"{y_field}:Q", title=y_title, axis=alt.Axis(format=y_format)),
        color=alt.Color(f"{category_col}:N", title="Chú giải (nhấn để lọc)"),
        opacity=alt.condition(sel, alt.value(1.0), alt.value(0.18)),
    ).add_params(sel)
    pts = base.mark_circle(size=64).encode(
        x=alt.X("year:O", title="Năm công bố"),
        y=alt.Y(f"{y_field}:Q"),
        color=alt.Color(f"{category_col}:N", title="Chú giải (nhấn để lọc)"),
        opacity=alt.condition(sel, alt.value(1.0), alt.value(0.2)),
        tooltip=[
            alt.Tooltip(f"{category_col}:N", title="Hạng mục"),
            alt.Tooltip("year:O", title="Năm"),
            alt.Tooltip("share:Q", title="Tỷ trọng", format=".2%"),
            alt.Tooltip("papers:Q", title="Số bài"),
        ],
    )
    return (lines + pts).properties(height=380, padding=_PAD).configure_legend(
        orient="right", labelLimit=340, titleLimit=240, symbolLimit=12
    )


def _arxiv_yearly_series(
    graph,
    codes: list[str],
    label_by_code: dict[str, str],
    role: str,
    tier: str | None,
    year_range: tuple[int, int],
    include_2026: bool,
) -> list[dict]:
    allowed_rels = {
        "primary": {PRIMARY_REL},
        "crosslist_only": {CROSSLIST_REL},
        "any_role": {PRIMARY_REL, CROSSLIST_REL},
    }[role]
    year_totals: dict[int, int] = {}
    paper_year: dict[str, int] = {}
    for node, attrs in graph.nodes(data=True):
        if attrs.get("type") != "Paper":
            continue
        if tier is not None and attrs.get("tier") != tier:
            continue
        yr = int(attrs["year"])
        if not (year_range[0] <= yr <= year_range[1]):
            continue
        if yr == 2026 and not include_2026:
            continue
        paper_year[node] = yr
        year_totals[yr] = year_totals.get(yr, 0) + 1

    code_set = set(codes)
    counts: dict[tuple[int, str], set[str]] = {}
    for u, v, d in graph.edges(data=True):
        if d.get("relation") not in allowed_rels or u not in paper_year:
            continue
        if graph.nodes[v].get("type") != "ArxivCategory":
            continue
        code = graph.nodes[v].get("code")
        if code in code_set:
            counts.setdefault((paper_year[u], code), set()).add(u)

    rows = []
    for yr in sorted(year_totals):
        denom = year_totals[yr]
        if denom <= 0:
            continue
        for code in codes:
            n = len(counts.get((yr, code), ()))
            rows.append({
                "category": label_by_code.get(code, code),
                "year": yr,
                "papers": n,
                "share": n / denom,
            })
    return rows


def _show_arxiv_category_overview(graph, graph_path, year_range):
    controls = st.columns(4)
    role_options = {"Chính (primary)": "primary", "Cross-list": "crosslist_only", "Mọi vai trò": "any_role"}
    role_label = controls[0].selectbox("Vai trò danh mục", list(role_options))
    role = role_options[role_label]
    tiers = sorted({d.get("tier", "") for _, d in graph.nodes(data=True) if d.get("type") == "Paper" and d.get("tier")})
    tier_choice = controls[1].selectbox("Tầng dữ liệu", ["Toàn mẫu", *tiers])
    tier = None if tier_choice == "Toàn mẫu" else tier_choice
    include_2026 = controls[2].checkbox("Xem riêng 2026 (dữ liệu một phần)", value=False)
    minimum = controls[3].select_slider("Số bài gần đây tối thiểu", [1, 3, 5, 10, 20], value=5)

    baseline_years = (2022, 2023)
    recent_years = (2026,) if include_2026 else (2024, 2025)
    after_label = "2026 (một phần)" if include_2026 else "2024–2025"
    report = load_category_overview(
        graph, str(graph_path), graph_path.stat().st_mtime_ns,
        graph.graph.get("snapshot_sha256", ""), baseline_years, recent_years, role, tier
    )
    if include_2026:
        st.warning("Năm 2026 là dữ liệu một phần của corpus, mặc định đứng ngoài so sánh xu hướng 2022–2023 vs 2024–2025.")
    st.caption(
        f"So sánh {baseline_years[0]}–{baseline_years[-1]} ({report['baseline_total']:,} bài) "
        f"với {after_label} ({report['recent_total']:,} bài) · Vai trò: {role_label} · Tầng: {tier_choice}."
    )

    rows = [r for r in report["categories"] if r["recent_papers"] >= minimum and r["share_change_pp"] is not None]
    flips = [r for r in report["categories"] if r.get("sensitivity", {}).get("sign_flip_vs_a_venue")]

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Kỳ đối chiếu (2022–2023)", f"{report['baseline_total']:,} bài")
    k2.metric(f"Kỳ sau ({after_label})", f"{report['recent_total']:,} bài")
    if rows:
        top_up = max(rows, key=lambda r: r["share_change_pp"])
        k3.metric(f"Tăng mạnh nhất · {top_up['share_change_pp']:+.2f} pp", top_up["category_code"])
    else:
        k3.metric("Tăng mạnh nhất", "—")
    k4.metric("Đảo dấu theo tầng A_venue", f"{len(flips)} danh mục")
    if rows:
        top_rows = rows[:12]
        labels = [f"{r['category_code']} ({r['category_name']})" for r in top_rows]
        chart_rows = [
            {
                "category": f"{r['category_code']} ({r['category_name']})",
                "delta": r["share_change_pp"],
                "before": r["baseline_share"] or 0.0,
                "after": r["recent_share"] or 0.0,
                "papers": r["recent_papers"],
                "a_venue_pp": (r.get("sensitivity") or {}).get("a_venue", {}).get("share_change_pp"),
            }
            for r in top_rows
        ]
        label_by_code = {r["category_code"]: f"{r['category_code']} ({r['category_name']})" for r in top_rows}
        sub_tabs = st.tabs(["Thay đổi tỷ trọng (+/-)", "Quỹ đạo theo năm", "So sánh 2 kỳ (Dumbbell)"])
        with sub_tabs[0]:
            st.altair_chart(
                _diverging_delta_chart(
                    chart_rows,
                    "category",
                    labels,
                    "Thay đổi tỷ trọng (điểm phần trăm)",
                    [
                        alt.Tooltip("category:N", title="Danh mục"),
                        alt.Tooltip("before:Q", title="2022–2023", format=".2%"),
                        alt.Tooltip("after:Q", title=after_label, format=".2%"),
                        alt.Tooltip("papers:Q", title="Bài kỳ sau"),
                        alt.Tooltip("delta:Q", title="Chênh lệch (điểm %)", format="+.2f"),
                        alt.Tooltip("a_venue_pp:Q", title="Độ nhạy A_venue (điểm %)", format="+.2f"),
                    ],
                ),
                width="stretch",
            )
        with sub_tabs[1]:
            series_rows = _arxiv_yearly_series(
                graph, [r["category_code"] for r in top_rows[:6]], label_by_code, role, tier, year_range, include_2026
            )
            if series_rows:
                metric_mode = st.radio("Đơn vị trục tung", ["Tỷ trọng (%)", "Số bài báo"], horizontal=True, key="cat_traj_unit")
                if metric_mode == "Tỷ trọng (%)":
                    st.altair_chart(_yearly_trajectory_chart(series_rows, "category", "share", "Tỷ trọng bài trong năm", ".1%"), width="stretch")
                else:
                    st.altair_chart(_yearly_trajectory_chart(series_rows, "category", "papers", "Số bài báo", "d"), width="stretch")
            else:
                st.info("Chưa đủ chuỗi năm để vẽ quỹ đạo.")
        with sub_tabs[2]:
            st.altair_chart(_dumbbell_share_chart(chart_rows, "category", labels, "2022–2023", after_label), width="stretch")

    if flips:
        flip_text = "; ".join(
            f"{r['category_code']}: toàn mẫu {r['share_change_pp']:+.2f} pp vs A_venue {r['sensitivity']['a_venue']['share_change_pp']:+.2f} pp"
            for r in flips[:5]
        )
        st.info(f"Đảo dấu theo cơ cấu tầng tuyển chọn ({flip_text}). Đây là chênh lệch quan sát trong corpus do quy tắc tuyển chọn ưu tiên hội nghị/từ khóa.")

    all_cats = [r for r in report["categories"] if r["recent_papers"] > 0]
    if not all_cats:
        return
    st.subheader("Từ danh mục arXiv đến cộng đồng nghiên cứu")
    opts = st.columns([2, 1])
    group_min = opts[1].select_slider("Số bài tối thiểu mỗi cộng đồng", [1, 2, 3, 5, 10], value=GROUP_MIN, key="cat_group_min")
    codes = [r["category_code"] for r in all_cats]
    default_idx = codes.index("cs.IR") if "cs.IR" in codes else 0
    selected_code = opts[0].selectbox(
        "Danh mục arXiv", codes, index=default_idx,
        format_func=lambda c: f"{c} — {next(r['category_name'] for r in all_cats if r['category_code'] == c)}",
    )
    view = category_community_view(graph, selected_code, min(recent_years), max(recent_years), role=role, tier=tier, minimum=group_min, limit=GROUP_LIMIT)
    if view["paths"]:
        st.graphviz_chart(topic_map_dot(graph, view), width="stretch")
        st.caption(f"{view['unique_papers']} bài duy nhất · {view['total_groups']} cộng đồng có bài (hiển thị tối đa {GROUP_LIMIT}).")
        evidence = [
            {
                "Cộng đồng": p["group"],
                "Số bài": next(g["relevant_papers"] for g in view["visible_groups"] if g["community_id"] == p["group"]),
                "Tác giả đại diện": p["author"],
                "Bài bằng chứng": p["title"],
                "Năm": p["year"],
                "arXiv": p["url"],
            }
            for p in view["paths"]
        ]
        st.dataframe(evidence, hide_index=True, width="stretch", column_config={"arXiv": st.column_config.LinkColumn(display_text="Mở bài")})
    else:
        st.info("Chưa có nhánh cộng đồng đạt ngưỡng trong cửa sổ đã chọn.")
    with st.expander("Bảng xu hướng danh mục arXiv & kiểm tra độ nhạy theo tầng"):
        table_rows = [
            {
                "Mã": r["category_code"],
                "Tên danh mục": r["category_name"],
                "2022–2023": f"{r['baseline_papers']}/{r['baseline_denominator']}",
                "Tỷ trọng 22–23 (%)": round(100 * r["baseline_share"], 2) if r["baseline_share"] is not None else None,
                "Kỳ sau": f"{r['recent_papers']}/{r['recent_denominator']}",
                "Tỷ trọng kỳ sau (%)": round(100 * r["recent_share"], 2) if r["recent_share"] is not None else None,
                "Chênh lệch (điểm %)": round(r["share_change_pp"], 2) if r["share_change_pp"] is not None else None,
                "A_venue (điểm %)": round(r["sensitivity"]["a_venue"]["share_change_pp"], 2) if r.get("sensitivity", {}).get("a_venue", {}).get("share_change_pp") is not None else None,
            }
            for r in report["categories"]
        ]
        df_cats = pd.DataFrame(table_rows)
        st.dataframe(df_cats, hide_index=True, width="stretch")
        st.download_button("Tải bảng xu hướng arXiv", df_cats.to_csv(index=False).encode("utf-8-sig"), file_name="arxiv_category_trends.csv", mime="text/csv")


def _show_openalex_overview(graph, graph_path):
    st.info("Phạm vi thử nghiệm: **158 bài** có `cs.IR` là danh mục chính trong hai kỳ (2022–2023: 56 bài, 2024–2025: 102 bài). Nhãn nguồn: **Chủ đề dự đoán từ OpenAlex** (`OpenAlex Work.primary_topic`).")
    rep = compute_openalex_topic_trends(graph)
    certain_up = sum(
        1 for r in rep["topics"]
        if not r["direction_undetermined"] and (r.get("matched_share_change_pp") or 0) > 0
    )
    c1, c2, c3, c4 = st.columns(4)
    c1.metric(f"2022–2023 đã ghép · {rep['baseline_matched']/rep['baseline_cohort_total']:.1%}", f"{rep['baseline_matched']}/{rep['baseline_cohort_total']}")
    c2.metric(f"2024–2025 đã ghép · {rep['recent_matched']/rep['recent_cohort_total']:.1%}", f"{rep['recent_matched']}/{rep['recent_cohort_total']}")
    c3.metric("Chưa phân loại (2024–2025)", f"{rep['recent_cohort_total'] - rep['recent_matched']} bài")
    c4.metric("Tăng chắc chắn qua cận sai số", f"{certain_up}/{len(rep['topics'])}")

    table_rows = []
    forest_rows = []
    share_rows = []
    for r in rep["topics"]:
        iv_lo, iv_hi = r["uncertainty_interval_pp"]
        direction = "Chưa xác định" if r["direction_undetermined"] else ("Tăng" if (r["matched_share_change_pp"] or 0) > 0 else "Giảm")
        table_rows.append({
            "Mã": r["topic_id"],
            "Chủ đề dự đoán từ OpenAlex": r["topic_name"],
            "2022–2023 (đã ghép)": f"{r['baseline_papers']}/{r['baseline_matched']}",
            "2024–2025 (đã ghép)": f"{r['recent_papers']}/{r['recent_matched']}",
            "Chênh lệch đã ghép (điểm %)": round(r["matched_share_change_pp"], 2) if r["matched_share_change_pp"] is not None else None,
            "Khoảng do bài thiếu (điểm %)": f"[{iv_lo:+.2f}, {iv_hi:+.2f}]" if iv_lo is not None else None,
            "Kết luận chiều": direction,
            "Số bài thấp": "Có" if r["low_support"] else "Không",
        })
        if iv_lo is not None and iv_hi is not None and r["matched_share_change_pp"] is not None:
            label = f"{r['topic_id']} · {r['topic_name']}"
            forest_rows.append({
                "topic": label,
                "mid": r["matched_share_change_pp"],
                "iv_lo": iv_lo,
                "iv_hi": iv_hi,
                "direction": direction,
                "recent_papers": max(1, r["recent_papers"]),
                "baseline_papers": r["baseline_papers"],
                "interval_text": f"[{iv_lo:+.2f}, {iv_hi:+.2f}] pp",
            })
            share_rows.append({
                "topic": label,
                "before": r["baseline_matched_share"] or 0.0,
                "after": r["recent_matched_share"] or 0.0,
                "delta": r["matched_share_change_pp"],
                "papers": r["recent_papers"],
            })

    oa_tabs = st.tabs(["Biểu đồ khoảng bất định (Forest Plot)", "Tỷ trọng 2 kỳ & Bảng dữ liệu"])
    with oa_tabs[0]:
        if forest_rows:
            forest_rows.sort(key=lambda x: x["mid"], reverse=True)
            f_labels = [x["topic"] for x in forest_rows]
            f_df = pd.DataFrame(forest_rows)
            color_scale = alt.Scale(domain=["Tăng", "Chưa xác định", "Giảm"], range=[_TEAL, _AMBER, _ROSE])
            zero = alt.Chart(pd.DataFrame([{"x": 0.0}])).mark_rule(strokeDash=[4, 4], color=_SLATE, strokeWidth=1.3).encode(x="x:Q")
            whiskers = alt.Chart(f_df).mark_rule(strokeWidth=2.6, opacity=0.75).encode(
                x=alt.X("iv_lo:Q", title="Khoảng thay đổi tỷ trọng có tính bài chưa ghép (điểm %)"),
                x2="iv_hi:Q",
                y=alt.Y("topic:N", sort=f_labels, title=None, axis=alt.Axis(labelLimit=360, labelOverlap=False)),
                color=alt.Color("direction:N", title="Kết luận chiều", scale=color_scale),
            )
            dots = alt.Chart(f_df).mark_circle(opacity=0.95).encode(
                x="mid:Q",
                y=alt.Y("topic:N", sort=f_labels, title=None, axis=alt.Axis(labelLimit=360, labelOverlap=False)),
                size=alt.Size(
                    "recent_papers:Q",
                    title="Bài 2024–2025",
                    scale=alt.Scale(range=[55, 280]),
                    legend=alt.Legend(symbolFillColor="#94a3b8", symbolStrokeColor="#94a3b8"),
                ),
                color=alt.Color("direction:N", title="Kết luận chiều", scale=color_scale),
                tooltip=[
                    alt.Tooltip("topic:N", title="Chủ đề"),
                    alt.Tooltip("mid:Q", title="Điểm giữa (điểm %)", format="+.2f"),
                    alt.Tooltip("interval_text:N", title="Khoảng bất định"),
                    alt.Tooltip("baseline_papers:Q", title="Bài 2022–2023"),
                    alt.Tooltip("recent_papers:Q", title="Bài 2024–2025"),
                    alt.Tooltip("direction:N", title="Kết luận"),
                ],
            )
            st.altair_chart(
                (zero + whiskers + dots)
                .properties(height=max(260, 30 * len(f_df)), padding=_PAD)
                .configure_legend(orient="bottom", direction="horizontal"),
                width="stretch",
            )
            st.caption("Thanh ngang cắt qua đường 0 đồng nghĩa chiều tăng/giảm chưa xác định chắc chắn nếu tính cả bài chưa ghép được với OpenAlex.")
    with oa_tabs[1]:
        if share_rows:
            share_rows.sort(key=lambda x: x["after"], reverse=True)
            s_labels = [x["topic"] for x in share_rows[:12]]
            st.altair_chart(_dumbbell_share_chart(share_rows[:12], "topic", s_labels, "2022–2023", "2024–2025"), width="stretch")
        df_oa = pd.DataFrame(table_rows)
        st.dataframe(df_oa, hide_index=True, width="stretch")
        st.download_button("Tải bảng chủ đề OpenAlex", df_oa.to_csv(index=False).encode("utf-8-sig"), file_name="openalex_topics_cs_ir.csv", mime="text/csv")

    t_choices = [r["topic_id"] for r in rep["topics"] if r["recent_papers"] > 0]
    if t_choices:
        sel = st.selectbox("Chủ đề OpenAlex cần xem cộng đồng (2024–2025)", t_choices,
                           format_func=lambda tid: f"{tid} — {next(r['topic_name'] for r in rep['topics'] if r['topic_id'] == tid)}")
        view = openalex_community_view(graph, sel, 2024, 2025, max_hops=3, limit=3)
        if view["paths"]:
            st.graphviz_chart(topic_map_dot(graph, view), width="stretch")
            st.caption(f"{view['unique_papers']} bài duy nhất · {view['total_groups']} cộng đồng · {view['total_group_paper_pairs']} cặp bài–cộng đồng (hiển thị tối đa 3 đường đại diện).")


def show_research_overview(graph, graph_path, year_range):
    has_arxiv_cats = any(d.get("type") == "ArxivCategory" for _, d in graph.nodes(data=True))
    has_openalex = any(d.get("type") == "OpenAlexTopic" for _, d in graph.nodes(data=True))
    modes = []
    if has_arxiv_cats:
        modes.append("Danh mục arXiv")
    if has_openalex:
        modes.append("Chủ đề dự đoán từ OpenAlex")
    modes.append("Chủ đề trích xuất")
    if len(modes) > 1:
        mode = st.radio("Lớp phân tích", modes, horizontal=True)
    else:
        mode = modes[0]
    # A distinct container key per mode forces Streamlit to drop the previous mode's
    # elements instead of reusing them by position (prevents stale KPI cards/charts).
    mode_key = {"Danh mục arXiv": "arxiv", "Chủ đề dự đoán từ OpenAlex": "openalex"}.get(mode, "extracted")
    with st.container(key=f"trend_mode_{mode_key}"):
        if mode == "Danh mục arXiv":
            _show_arxiv_category_overview(graph, graph_path, year_range)
        elif mode == "Chủ đề dự đoán từ OpenAlex":
            _show_openalex_overview(graph, graph_path)
        else:
            _show_extracted_topic_overview(graph, graph_path, year_range)


def _show_extracted_topic_overview(graph, graph_path, year_range):
    st.subheader("Chủ đề tăng và cộng đồng liên quan")
    controls = st.columns(3)
    window = controls[0].select_slider("Cửa sổ so sánh", [1, 2, 3], value=2, format_func=lambda n: f"{n} năm")
    minimum = controls[1].select_slider("Số bài gần đây tối thiểu", [3, 5, 10, 20, 30], value=TOPIC_MIN)
    end_year = controls[2].selectbox("Năm kết thúc so sánh", list(range(year_range[1], year_range[0] - 1, -1)))
    overview = load_overview(graph, str(graph_path), graph_path.stat().st_mtime_ns, end_year, window, minimum)
    trends = overview["trends"]
    earlier = "–".join(map(str, [min(trends["baseline_years"]), max(trends["baseline_years"])])) if window > 1 else str(trends["baseline_years"][0])
    recent = "–".join(map(str, [min(trends["recent_years"]), max(trends["recent_years"])])) if window > 1 else str(trends["recent_years"][0])
    st.caption(f"So sánh {earlier} ({trends['baseline_total']:,} bài) với {recent} ({trends['recent_total']:,} bài). "
               "Tỷ trọng tính trên toàn bộ bài trong mỗi cửa sổ. Năm cuối của corpus có thể chưa đầy đủ.")
    rows = overview["topics"]
    topics = [r for r in trends["topics"] if r["recent_papers"]]
    if not topics and not rows:
        return

    candidates = {r["topic_id"]: r for r in topics}
    ordered = list(dict.fromkeys([r["topic_id"] for r in [*rows, *topics]]))
    start, end = min(trends["recent_years"]), max(trends["recent_years"])
    scoped = bool(graph.graph.get("geographic_scope"))
    default_focus = ordered[0] if ordered else None
    if scoped and ordered:
        for topic in (r["topic_id"] for r in rows):
            if topic_community_view(graph, topic, start, end, minimum=GROUP_MIN)["paths"]:
                default_focus = topic
                break

    if rows:
        cards = st.columns(3)
        cards[0].metric("Chủ đề tăng được hiển thị", f"{len(rows)}/{overview['eligible_topics']}")
        cards[1].metric("Bài có ít nhất một chủ đề trong biểu đồ", f"{overview['visible_distinct_papers']:,}")
        cards[2].metric("Độ phủ trên các bài gần đây có chủ đề", f"{overview['paper_coverage']:.1%}")

        labels = [row["topic"] for row in rows]
        chart_rows = [
            {
                "topic": row["topic"],
                "delta": 100 * row["share_change"],
                "before": row["baseline_share"] or 0.0,
                "after": row["recent_share"] or 0.0,
                "papers": row["recent_papers"],
            }
            for row in rows
        ]
        line_ids = list(dict.fromkeys(([default_focus] if default_focus else []) + [r["topic_id"] for r in rows[:5]]))
        series = [r for r in trends["series"] if r["topic_id"] in line_ids and year_range[0] <= r["year"] <= end_year]

        t_tabs = st.tabs(["Tăng trưởng kỳ gần đây", "Quỹ đạo theo năm", "So sánh 2 kỳ & Bảng đầy đủ"])
        with t_tabs[0]:
            st.altair_chart(
                _diverging_delta_chart(
                    chart_rows,
                    "topic",
                    labels,
                    "Tăng tỷ trọng (điểm phần trăm)",
                    [
                        alt.Tooltip("topic:N", title="Chủ đề"),
                        alt.Tooltip("before:Q", title=earlier, format=".1%"),
                        alt.Tooltip("after:Q", title=recent, format=".1%"),
                        alt.Tooltip("papers:Q", title="Bài gần đây"),
                        alt.Tooltip("delta:Q", title="Chênh lệch (điểm %)", format="+.2f"),
                    ],
                ),
                width="stretch",
            )
        with t_tabs[1]:
            if series:
                unit = st.radio("Đơn vị quỹ đạo", ["Tỷ trọng (%)", "Số bài báo"], horizontal=True, key="ext_traj_unit")
                if unit == "Tỷ trọng (%)":
                    st.altair_chart(_yearly_trajectory_chart(series, "topic", "share", "Tỷ trọng bài báo", ".1%"), width="stretch")
                else:
                    st.altair_chart(_yearly_trajectory_chart(series, "topic", "papers", "Số bài báo", "d"), width="stretch")
            else:
                st.info("Chưa có chuỗi thời gian trong khoảng năm đã chọn.")
        with t_tabs[2]:
            st.altair_chart(_dumbbell_share_chart(chart_rows, "topic", labels, earlier, recent), width="stretch")
            display = [
                {
                    "Chủ đề": r["topic"],
                    "Bài gần đây": r["recent_papers"],
                    "Bài đối chiếu": r["baseline_papers"],
                    f"Tỷ trọng {recent} (%)": round(100 * r["recent_share"], 2) if r["recent_share"] is not None else None,
                    "Chênh lệch (điểm %)": round(100 * r["share_change"], 2) if r["share_change"] is not None else None,
                }
                for r in trends["topics"]
            ]
            frame = pd.DataFrame(display)
            st.dataframe(frame, hide_index=True, width="stretch")
            st.download_button("Tải toàn bộ bảng xu hướng", frame.to_csv(index=False).encode("utf-8-sig"), file_name="research_trends.csv", mime="text/csv")
    else:
        st.info("Chưa có chủ đề tăng đạt ngưỡng trong hai cửa sổ. Có thể xem các chủ đề có bài bên dưới.")
        with st.expander("Toàn bộ bảng xu hướng chủ đề trích xuất"):
            display = [
                {
                    "Chủ đề": r["topic"],
                    "Bài gần đây": r["recent_papers"],
                    "Bài đối chiếu": r["baseline_papers"],
                    f"Tỷ trọng {recent} (%)": round(100 * r["recent_share"], 2) if r["recent_share"] is not None else None,
                    "Chênh lệch (điểm %)": round(100 * r["share_change"], 2) if r["share_change"] is not None else None,
                }
                for r in trends["topics"]
            ]
            frame = pd.DataFrame(display)
            st.dataframe(frame, hide_index=True, width="stretch")
            st.download_button("Tải toàn bộ bảng xu hướng", frame.to_csv(index=False).encode("utf-8-sig"), file_name="research_trends.csv", mime="text/csv")

    if not topics:
        return
    st.subheader("Từ chủ đề đến nhóm nghiên cứu")
    options = st.columns([2, 1])
    group_min = options[1].select_slider("Số bài tối thiểu mỗi cộng đồng", [1, 2, 3, 5, 10], value=GROUP_MIN)
    focus = options[0].selectbox("Chủ đề cần theo dõi", ordered, index=ordered.index(default_focus),
                                 format_func=lambda t: candidates[t]["topic"])
    view = topic_community_view(graph, focus, start, end, minimum=group_min)
    ranking = "đồng tác giả" if scoped else "trích dẫn"
    st.caption(f"Chọn tối đa {GROUP_LIMIT} cộng đồng theo số bài về chủ đề, rồi theo PageRank {ranking} trong mẫu. "
               "Mỗi nhánh ưu tiên một bài có chủ đề trong tiêu đề.")
    if view["paths"]:
        st.graphviz_chart(topic_map_dot(graph, view), width="stretch")
        st.caption(f"{len(view['nodes'])} nút · {len(view['edges'])} cạnh bằng chứng · "
                   f"các cộng đồng hiển thị có {view['covered_distinct_papers']}/{view['topic_papers']} bài khác nhau "
                   f"về chủ đề trong cửa sổ đang chọn. Có {view['available_groups']} cộng đồng có ít nhất một bài.")
        evidence = [
            {
                "Cộng đồng": path["group"],
                "Số bài": next(g["relevant_papers"] for g in view["groups"] if g["community_id"] == path["group"]),
                "Tác giả đại diện": path["author"],
                "Bài bằng chứng": path["title"],
                "Năm": path["year"],
                "Vị trí chủ đề": {"title": "Tiêu đề", "abstract": "Tóm tắt", "fulltext": "Toàn văn"}.get(path["topic_evidence_field"], ""),
                "arXiv": path["url"],
            }
            for path in view["paths"]
        ]
        st.dataframe(evidence, hide_index=True, width="stretch", column_config={"arXiv": st.column_config.LinkColumn(display_text="Mở bài")})
    else:
        st.info("Chưa có nhánh bằng chứng đáp ứng ngưỡng cộng đồng trong cửa sổ này.")
    figure = graph_path.parent / "research_overview.png"
    if figure.exists():
        st.download_button("Tải hình tổng quan mặc định", figure.read_bytes(), file_name=figure.name, mime="image/png")
