"""Research overview with interactive charts and a source-backed topic map."""

import altair as alt
import pandas as pd
import streamlit as st

from .arxiv_categories import category_community_view, compute_category_trends
from .openalex_topics import compute_openalex_topic_trends, openalex_community_view
from .overview import GROUP_LIMIT, GROUP_MIN, TOPIC_MIN, topic_community_view, topic_overview
from .visual import topic_map_dot


@st.cache_data(show_spinner=False)
def load_overview(_graph, path, modified, year, window, minimum):
    return topic_overview(_graph, year, window, minimum)


@st.cache_data(show_spinner=False)
def load_category_overview(_graph, path, modified, snapshot_sha, baseline_years, recent_years, role, tier):
    return compute_category_trends(_graph, baseline_years=baseline_years, recent_years=recent_years, role=role, tier=tier)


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
    report = load_category_overview(
        graph, str(graph_path), graph_path.stat().st_mtime_ns,
        graph.graph.get("snapshot_sha256", ""), baseline_years, recent_years, role, tier
    )
    if include_2026:
        st.warning("Năm 2026 là dữ liệu một phần của corpus, mặc định đứng ngoài so sánh xu hướng 2022–2023 vs 2024–2025.")
    st.caption(
        f"So sánh {baseline_years[0]}–{baseline_years[-1]} ({report['baseline_total']:,} bài) "
        f"với {'2026' if include_2026 else '2024–2025'} ({report['recent_total']:,} bài) · Vai trò: {role_label} · Tầng: {tier_choice}."
    )

    rows = [r for r in report["categories"] if r["recent_papers"] >= minimum and r["share_change_pp"] is not None]
    if rows:
        top_rows = rows[:12]
        labels = [f"{r['category_code']} ({r['category_name']})" for r in top_rows]
        chart_rows = [
            {
                "category": f"{r['category_code']} ({r['category_name']})",
                "delta": r["share_change_pp"],
                "before": r["baseline_share"],
                "after": r["recent_share"],
                "papers": r["recent_papers"],
            }
            for r in top_rows
        ]
        bar = alt.Chart(pd.DataFrame(chart_rows)).mark_bar(color="#0284c7", cornerRadiusTopRight=4, cornerRadiusBottomRight=4).encode(
            x=alt.X("delta:Q", title="Thay đổi tỷ trọng (điểm phần trăm)"),
            y=alt.Y("category:N", sort=labels, title=None, axis=alt.Axis(labelLimit=260)),
            tooltip=[
                alt.Tooltip("category:N", title="Danh mục"),
                alt.Tooltip("before:Q", title="2022–2023", format=".2%"),
                alt.Tooltip("after:Q", title="Kỳ sau", format=".2%"),
                alt.Tooltip("papers:Q", title="Bài kỳ sau"),
                alt.Tooltip("delta:Q", title="Chênh lệch (điểm %)", format=".2f"),
            ],
        ).properties(height=max(160, 34 * len(top_rows)))
        st.altair_chart(bar, width="stretch")

    flips = [r for r in report["categories"] if r.get("sensitivity", {}).get("sign_flip_vs_a_venue")]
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
    c1, c2, c3 = st.columns(3)
    c1.metric("2022–2023 đã ghép", f"{rep['baseline_matched']}/{rep['baseline_cohort_total']} ({rep['baseline_matched']/rep['baseline_cohort_total']:.1%})")
    c2.metric("2024–2025 đã ghép", f"{rep['recent_matched']}/{rep['recent_cohort_total']} ({rep['recent_matched']/rep['recent_cohort_total']:.1%})")
    c3.metric("Chưa phân loại (2024–2025)", f"{rep['recent_cohort_total'] - rep['recent_matched']} bài")

    table_rows = []
    for r in rep["topics"]:
        iv_lo, iv_hi = r["uncertainty_interval_pp"]
        table_rows.append({
            "Mã": r["topic_id"],
            "Chủ đề dự đoán từ OpenAlex": r["topic_name"],
            "2022–2023 (đã ghép)": f"{r['baseline_papers']}/{r['baseline_matched']}",
            "2024–2025 (đã ghép)": f"{r['recent_papers']}/{r['recent_matched']}",
            "Chênh lệch đã ghép (điểm %)": round(r["matched_share_change_pp"], 2) if r["matched_share_change_pp"] is not None else None,
            "Khoảng do bài thiếu (điểm %)": f"[{iv_lo:+.2f}, {iv_hi:+.2f}]" if iv_lo is not None else None,
            "Kết luận chiều": "Chưa xác định" if r["direction_undetermined"] else ("Tăng" if r["matched_share_change_pp"] > 0 else "Giảm"),
            "Số bài thấp": "Có" if r["low_support"] else "Không",
        })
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
        if mode == "Danh mục arXiv":
            _show_arxiv_category_overview(graph, graph_path, year_range)
            return
        if mode == "Chủ đề dự đoán từ OpenAlex":
            _show_openalex_overview(graph, graph_path)
            return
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
    if rows:
        labels = [row["topic"] for row in rows]
        chart_rows = [{"topic": row["topic"], "delta": 100 * row["share_change"],
                       "before": row["baseline_share"], "after": row["recent_share"], "papers": row["recent_papers"]}
                      for row in rows]
        bar = alt.Chart(pd.DataFrame(chart_rows)).mark_bar(color="#158f82", cornerRadiusTopRight=4, cornerRadiusBottomRight=4).encode(
            x=alt.X("delta:Q", title="Tăng tỷ trọng (điểm phần trăm)"),
            y=alt.Y("topic:N", sort=labels, title=None, axis=alt.Axis(labelLimit=250)),
            tooltip=[alt.Tooltip("topic:N", title="Chủ đề"), alt.Tooltip("before:Q", title=earlier, format=".1%"),
                     alt.Tooltip("after:Q", title=recent, format=".1%"), alt.Tooltip("papers:Q", title="Bài gần đây"),
                     alt.Tooltip("delta:Q", title="Chênh lệch (điểm %)", format=".2f")],
        ).properties(height=max(155, 36 * len(rows)))
        cards = st.columns(3)
        cards[0].metric("Chủ đề tăng được hiển thị", f"{len(rows)}/{overview['eligible_topics']}")
        cards[1].metric("Bài có ít nhất một chủ đề trong biểu đồ", f"{overview['visible_distinct_papers']:,}")
        cards[2].metric("Độ phủ trên các bài gần đây có chủ đề", f"{overview['paper_coverage']:.1%}")
        st.altair_chart(bar, width="stretch")
    else:
        st.info("Chưa có chủ đề tăng đạt ngưỡng trong hai cửa sổ. Có thể xem các chủ đề có bài bên dưới.")
    topics = [r for r in trends["topics"] if r["recent_papers"]]
    if not topics:
        return
    candidates = {r["topic_id"]: r for r in topics}
    ordered = list(dict.fromkeys([r["topic_id"] for r in [*rows, *topics]]))
    st.subheader("Từ chủ đề đến nhóm nghiên cứu")
    options = st.columns([2, 1])
    group_min = options[1].select_slider("Số bài tối thiểu mỗi cộng đồng", [1, 2, 3, 5, 10], value=GROUP_MIN)
    start, end = min(trends["recent_years"]), max(trends["recent_years"])
    scoped = bool(graph.graph.get("geographic_scope"))
    default_focus = ordered[0]
    if scoped:
        for topic in (r["topic_id"] for r in rows):
            if topic_community_view(graph, topic, start, end, minimum=group_min)["paths"]:
                default_focus = topic
                break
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
        evidence = [{ "Cộng đồng": path["group"], "Số bài": next(g["relevant_papers"] for g in view["groups"] if g["community_id"] == path["group"]),
                     "Tác giả đại diện": path["author"], "Bài bằng chứng": path["title"], "Năm": path["year"],
                     "Vị trí chủ đề": {"title": "Tiêu đề", "abstract": "Tóm tắt", "fulltext": "Toàn văn"}.get(path["topic_evidence_field"], ""),
                     "arXiv": path["url"]}
                    for path in view["paths"]]
        st.dataframe(evidence, hide_index=True, width="stretch", column_config={"arXiv": st.column_config.LinkColumn(display_text="Mở bài")})
    else:
        st.info("Chưa có nhánh bằng chứng đáp ứng ngưỡng cộng đồng trong cửa sổ này.")
    figure = graph_path.parent / "research_overview.png"
    if figure.exists():
        st.download_button("Tải hình tổng quan mặc định", figure.read_bytes(), file_name=figure.name, mime="image/png")
    with st.expander("Diễn biến theo năm và toàn bộ bảng xu hướng"):
        line_ids = list(dict.fromkeys([focus] + [r["topic_id"] for r in rows[:4]]))
        series = [r for r in trends["series"] if r["topic_id"] in line_ids and year_range[0] <= r["year"] <= end_year]
        if series:
            frame = pd.DataFrame(series).pivot(index="year", columns="topic", values="share")
            st.line_chart(frame, y_label="Tỷ trọng bài báo", x_label="Năm công bố")
        display = [{"Chủ đề": r["topic"], "Bài gần đây": r["recent_papers"], "Bài đối chiếu": r["baseline_papers"],
                    f"Tỷ trọng {recent} (%)": round(100 * r["recent_share"], 2) if r["recent_share"] is not None else None,
                    "Chênh lệch (điểm %)": round(100 * r["share_change"], 2) if r["share_change"] is not None else None}
                   for r in trends["topics"]]
        frame = pd.DataFrame(display)
        st.dataframe(frame, hide_index=True, width="stretch")
        st.download_button("Tải toàn bộ bảng xu hướng", frame.to_csv(index=False).encode("utf-8-sig"), file_name="research_trends.csv", mime="text/csv")
