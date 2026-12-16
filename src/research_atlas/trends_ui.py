"""Interactive topic trends with publication and community drill-down."""
import json
import altair as alt
import pandas as pd
import streamlit as st

from .common import vn_number, ROOT, sha256
from .dashboard import group_name, percent, period, points, publication_table
from .insights import VENUES, publication_cohort, trend_significance

RISING = "#0f766e"
FALLING = "#d97706"
EARLIER = "#94a3b8"
LATER = "#0f766e"


def filter_movers(rows, minimum, direction):
    eligible = [row for row in rows if max(row.baseline_count, row.recent_count) >= minimum]
    rising = [row for row in eligible if row.change_pp > 0]
    falling = sorted((row for row in eligible if row.change_pp < 0), key=lambda row: row.change_pp)
    if direction == "Tăng":
        listed, shown = rising, rising[:10]
    elif direction == "Giảm":
        listed, shown = falling, falling[:10]
    else:
        listed, shown = eligible, rising[:5] + falling[:5][::-1]
    return listed, rising, falling, shown


def ranking_frame(rows, view, selected_topic=None):
    return pd.DataFrame([{
        "topic": row.name, "before": row.baseline_share, "after": row.recent_share,
        "before_fmt": percent(row.baseline_share), "after_fmt": percent(row.recent_share),
        "before_papers": row.baseline_count, "after_papers": row.recent_count,
        "before_total": len(view.baseline_papers), "after_total": len(view.recent_papers),
        "change": row.change_pp, "signed": points(row.change_pp).removesuffix(" đpt"),
        "is_selected": row.name == selected_topic,
    } for row in rows])


def ranking_chart(frame, earlier, later, mode, selected_topic):
    select = alt.selection_point(name="topic_pick", fields=["topic"], toggle=False, clear=False)
    has_selected = bool(selected_topic and selected_topic in set(frame["topic"]))
    topic_axis = alt.Y("topic:N", title=None, sort=frame["topic"].tolist(),
                       axis=alt.Axis(labelLimit=210, labelOverlap=False))
    tooltip = [
        alt.Tooltip("topic:N", title="Chủ đề"),
        alt.Tooltip("before_fmt:N", title=f"Tỷ trọng {earlier}"),
        alt.Tooltip("before_papers:Q", title=f"Số bài {earlier}"),
        alt.Tooltip("after_fmt:N", title=f"Tỷ trọng {later}"),
        alt.Tooltip("after_papers:Q", title=f"Số bài {later}"),
        alt.Tooltip("signed:N", title="Thay đổi (đpt)"),
    ]
    base = alt.Chart(frame)
    if mode == "So sánh hai kỳ":
        max_share = max(float(frame["before"].max()), float(frame["after"].max()), 0.02)
        hi = min(1.0, max_share * 1.14)
        positions = alt.X("before:Q", title="Tỷ trọng bài gắn chủ đề",
                          scale=alt.Scale(domain=[0, hi], nice=False), axis=alt.Axis(format="%", tickCount=5))
        links = base.mark_rule(color=EARLIER, strokeWidth=2.2).encode(x=positions, x2="after:Q", y=topic_axis)
        dots = (
            base.transform_fold(["before", "after"], as_=["period", "share"])
            .transform_calculate(period_label=f"datum.period === 'before' ? '{earlier}' : '{later}'")
            .mark_point(filled=True, size=115, cursor="pointer")
            .encode(
                x=alt.X("share:Q", title="Tỷ trọng bài gắn chủ đề",
                        scale=alt.Scale(domain=[0, hi], nice=False), axis=alt.Axis(format="%", tickCount=5)),
                y=topic_axis,
                color=alt.Color("period_label:N", title=None,
                                scale=alt.Scale(domain=[earlier, later], range=[EARLIER, LATER]),
                                legend=alt.Legend(orient="top", direction="horizontal", padding=6, offset=6)),
                shape=alt.Shape("period_label:N", title=None,
                                scale=alt.Scale(domain=[earlier, later], range=["circle", "diamond"]),
                                legend=alt.Legend(orient="top", direction="horizontal", padding=6, offset=6)),
                opacity=alt.condition("datum.is_selected", alt.value(1.0), alt.value(0.62 if has_selected else 0.92)),
                tooltip=tooltip,
            )
            .add_params(select)
        )
        chart = links + dots
    else:
        lo, hi = min(0.0, float(frame["change"].min())), max(0.0, float(frame["change"].max()))
        span = max(hi - lo, 1.0)
        x_min = 0.0 if lo >= 0 else lo - max(span * 0.22, 0.7)
        x_max = 0.0 if hi <= 0 else hi + max(span * 0.22, 0.7)
        x = alt.X("change:Q", title="Thay đổi tỷ trọng (điểm phần trăm)",
                  scale=alt.Scale(domain=[x_min, x_max], nice=False),
                  axis=alt.Axis(tickCount=5, labelExpr="replace(datum.label, '.', ',')"))
        bars = base.mark_bar(size=20, cornerRadius=4, cursor="pointer").encode(
            x=x, y=topic_axis,
            color=alt.condition("datum.change > 0", alt.value(RISING), alt.value(FALLING)),
            opacity=alt.condition("datum.is_selected", alt.value(1.0), alt.value(0.65 if has_selected else 0.92)),
            stroke=alt.value("#0f172a"),
            strokeWidth=alt.condition("datum.is_selected", alt.value(1.8), alt.value(0)),
            tooltip=tooltip,
        ).add_params(select)
        labels = base.encode(x=x, y=topic_axis, text="signed:N")
        rise_text = labels.transform_filter("datum.change > 0").mark_text(align="left", dx=5, fontWeight=600, color="currentColor")
        fall_text = labels.transform_filter("datum.change < 0").mark_text(align="right", dx=-5, fontWeight=600, color="currentColor")
        zero = alt.Chart(pd.DataFrame({"zero": [0]})).mark_rule(color=EARLIER, strokeDash=[3, 3]).encode(x="zero:Q")
        chart = zero + bars + rise_text + fall_text
    return chart.properties(height=alt.Step(34), padding={"top": 6, "bottom": 4, "left": 4, "right": 8}).configure_view(stroke=None)


def topic_series(corpus, topic, cohorts, cutoff):
    rows = []
    for venue, annual in cohorts.items():
        for year, papers in sorted(annual.items()):
            if year <= cutoff and papers:
                matches = sum(topic in corpus.paper_topics.get(pid, ()) for pid in papers)
                share_val = matches / len(papers)
                rows.append({"venue": venue, "year": year, "count": matches, "total": len(papers),
                             "share": share_val, "share_fmt": percent(share_val)})
    return rows


def trajectory_chart(rows, recent_years, metric):
    share = metric == "Tỷ trọng"
    y = alt.Y("share:Q" if share else "count:Q",
              title="Tỷ trọng (%)" if share else "Số bài",
              axis=alt.Axis(format="%", tickCount=5) if share else alt.Axis(format="d", tickMinStep=1))
    frame = pd.DataFrame(rows)
    annual = sorted(frame["year"].unique().tolist())
    x = alt.X("year:O", title="Năm xuất bản", sort=annual, axis=alt.Axis(labelAngle=0, labelFlush=False))
    highlight = alt.Chart(pd.DataFrame({"year": list(recent_years)})).mark_rect(opacity=0.11, color=LATER).encode(x=x)
    venues = frame["venue"].unique().tolist()
    legend = (alt.Legend(orient="top", direction="horizontal", symbolType="stroke", symbolStrokeWidth=3, padding=6)
              if len(venues) > 1 else None)
    series = alt.Chart(frame).mark_line(point=alt.OverlayMarkDef(filled=True, size=72), strokeWidth=2.8).encode(
        x=x, y=y,
        color=alt.Color("venue:N", title=None, scale=alt.Scale(domain=venues, range=[LATER, FALLING][:len(venues)]),
                        legend=legend),
        strokeDash=alt.StrokeDash("venue:N", legend=None),
        tooltip=[alt.Tooltip("venue:N", title="Hội nghị"), alt.Tooltip("year:O", title="Năm"),
                 alt.Tooltip("count:Q", title="Bài gắn chủ đề"), alt.Tooltip("total:Q", title="Tổng số bài"),
                 alt.Tooltip("share_fmt:N", title="Tỷ trọng")])
    return (highlight + series).properties(height=265, padding={"top": 6, "bottom": 4, "left": 4, "right": 8}).configure_view(stroke=None)


def _resolve_topic(view, shown):
    rows = {row.name: row for row in view.trends}
    if not rows:
        return None
    if st.session_state.get("v2_trend_topic") not in rows:
        previous = st.session_state.get("v2_last_trend_topic")
        default = shown[0].name if shown else view.trends[0].name
        st.session_state["v2_trend_topic"] = previous if previous in rows else default
    return st.session_state["v2_trend_topic"]


def show_ranking(view, venue, tests):
    earlier, later = period(view.baseline_years), period(view.recent_years)
    with st.container(horizontal=True, vertical_alignment="center", gap="medium"):
        st.subheader("Chủ đề tăng và giảm")
    with st.container(key="v2_trend_controls", horizontal=True, vertical_alignment="center", gap="medium"):
        mode = st.radio("Cách hiển thị", ["Thay đổi tỷ trọng", "So sánh hai kỳ"], horizontal=True,
                        label_visibility="collapsed", key="v2_trend_chart_mode")
        with st.popover("Lọc chủ đề"):
            direction = st.radio("Chiều thay đổi", ["Tăng và giảm", "Tăng", "Giảm"], key="v2_trend_direction")
            minimum = st.number_input("Số bài tối thiểu ở ít nhất một kỳ", min_value=1, max_value=100, value=5,
                                      key="v2_trend_support")

    listed, rising, falling, shown = filter_movers(view.trends, minimum, direction)
    selected_topic = _resolve_topic(view, shown)
    if shown:
        chart_key = f"v2_topic_chart_{venue}_{later}_{mode}"

        def select_topic():
            selected = st.session_state[chart_key]["selection"]["topic_pick"]
            if selected:
                st.session_state["v2_trend_topic"] = selected[0]["topic"]

        st.altair_chart(ranking_chart(ranking_frame(shown, view, selected_topic), earlier, later, mode, selected_topic),
                        key=chart_key, on_select=select_topic, selection_mode="topic_pick", width="stretch")
        scope_note = f"Top {len(shown)}/{len(listed)} chủ đề" if len(shown) < len(listed) else f"{len(listed)} chủ đề"
        action_hint = "một điểm" if mode == "So sánh hai kỳ" else "một thanh"
        visible_topics = {row.name for row in shown}
        selected_note = (f"Đang theo dõi bên dưới: **{selected_topic}**"
                         if selected_topic in visible_topics
                         else f"Đang theo dõi bên dưới: **{selected_topic}** (ngoài bộ lọc hiện tại)")
        st.caption(f"{scope_note} ({len(rising)} tăng · {len(falling)} giảm, ngưỡng ≥ {minimum} bài). "
                   f"Bấm {action_hint} để đổi chủ đề · {selected_note}.")
    else:
        st.info("Chưa có chủ đề phù hợp với chiều thay đổi và ngưỡng số bài đã chọn.")

    if listed:
        with st.expander(f"Bảng số liệu · {len(listed)} chủ đề"):
            before_share, after_share = f"Tỷ trọng {earlier} (%)", f"Tỷ trọng {later} (%)"
            frame = pd.DataFrame([{"Chủ đề": row.name, f"Bài {earlier}": row.baseline_count, f"Bài {later}": row.recent_count,
                                   before_share: row.baseline_share * 100, after_share: row.recent_share * 100,
                                   "Thay đổi (đpt)": row.change_pp, "p Fisher": f"{tests[row.name][0]:.3g}",
                                   "q BH": f"{tests[row.name][1]:.3g}"} for row in listed])
            st.dataframe(frame, hide_index=True, height=min(420, 38 + len(frame) * 36), column_config={
                before_share: st.column_config.NumberColumn(format="%.2f"),
                after_share: st.column_config.NumberColumn(format="%.2f"),
                "Thay đổi (đpt)": st.column_config.NumberColumn(format="%+.2f"),
            })
    return shown


def show_topic_evidence(corpus, view, topic):
    topic_ids = view.topic_papers[topic]
    recent = topic_ids & view.recent_papers
    baseline = topic_ids & view.baseline_papers
    groups = view.rank_groups(topic)
    latest_tab, past_tab, groups_tab = st.tabs([f"Bài {period(view.recent_years)} ({len(recent)})",
                                               f"Bài {period(view.baseline_years)} ({len(baseline)})",
                                               f"Nhóm nghiên cứu ({len(groups)})"])
    with latest_tab:
        publication_table(corpus, recent, topic=topic, compact=True)
    with past_tab:
        publication_table(corpus, baseline, topic=topic, compact=True)
    with groups_tab:
        if not groups:
            st.caption("Chưa có cụm đủ bằng chứng về chủ đề này trong kỳ gần đây.")
            return
        group_rows = []
        for group in groups[:5]:
            papers = group.recent_papers & recent
            group_rows.append({"Nhóm đại diện": group_name(corpus, group),
                               "Bài về chủ đề": len(papers), "Thành viên trong cụm": len(group.members)})
        st.dataframe(group_rows, hide_index=True)

        def open_groups():
            st.session_state["v2_page"] = "Nhóm nghiên cứu"
            st.session_state["v2_group_topic"] = topic

        st.button("Xem nhóm và bài viết chung", key="v2_open_trend_groups", on_click=open_groups)


def show_trends(corpus, view, venue):
    earlier, later = period(view.baseline_years), period(view.recent_years)
    st.markdown(f"**{venue}** · {vn_number(len(view.baseline_papers))} bài ({earlier}) → {vn_number(len(view.recent_papers))} bài ({later})")
    tests = trend_significance(view)
    shown = show_ranking(view, venue, tests)
    if not view.trends:
        return

    st.subheader("Theo dõi một chủ đề")
    rows = {row.name: row for row in view.trends}
    names = sorted(rows)
    _resolve_topic(view, shown)
    topic = st.selectbox("Chủ đề", names, key="v2_trend_topic")
    st.session_state["v2_last_trend_topic"] = topic
    selected = rows[topic]

    metric_col, compare_col = st.columns([1, 1], vertical_alignment="center")
    metric = metric_col.radio("Đơn vị theo năm", ["Tỷ trọng", "Số bài"], horizontal=True, label_visibility="collapsed",
                              key="v2_trend_metric")
    other = next(name for name in VENUES if name != venue)
    compare = compare_col.checkbox(f"Đối chiếu {other}", key="v2_trend_compare")

    with st.container(key="v2_trend_shares"):
        c1, c2, c3 = st.columns(3)
    if metric == "Số bài":
        c1.metric(f"Kỳ {earlier}", f"{selected.baseline_count} bài",
                  delta=f"{percent(selected.baseline_share)} ({selected.baseline_count}/{len(view.baseline_papers)})",
                  delta_color="off", delta_arrow="off", border=True)
        c2.metric(f"Kỳ {later}", f"{selected.recent_count} bài",
                  delta=f"{percent(selected.recent_share)} ({selected.recent_count}/{len(view.recent_papers)})",
                  delta_color="off", delta_arrow="off", border=True)
    else:
        c1.metric(f"Kỳ {earlier}", percent(selected.baseline_share),
                  delta=f"{selected.baseline_count}/{len(view.baseline_papers)} bài",
                  delta_color="off", delta_arrow="off", border=True)
        c2.metric(f"Kỳ {later}", percent(selected.recent_share),
                  delta=f"{selected.recent_count}/{len(view.recent_papers)} bài",
                  delta_color="off", delta_arrow="off", border=True)
    diff_papers = selected.recent_count - selected.baseline_count
    if metric == "Số bài":
        c3.metric("Thay đổi", f"{diff_papers:+d} bài",
                  delta=f"{points(selected.change_pp)} so với kỳ trước",
                  delta_color="normal" if diff_papers != 0 else "off",
                  delta_arrow="auto" if diff_papers != 0 else "off", border=True)
    else:
        diverged = (selected.change_pp < 0 and diff_papers > 0) or (selected.change_pp > 0 and diff_papers < 0)
        c3.metric("Thay đổi", points(selected.change_pp),
                  delta=f"{diff_papers:+d} bài so với kỳ trước",
                  delta_color="off" if diverged else "normal",
                  delta_arrow="off" if diverged else "auto", border=True)

    p, q = tests[topic]
    result = "Có bằng chứng tỷ trọng thay đổi" if q <= .05 else "Chưa đủ bằng chứng tỷ trọng thay đổi"
    st.caption(f"{result} ở ngưỡng 5% · Fisher hai phía p = {p:.3g} · "
               f"q = {q:.3g} sau hiệu chỉnh Benjamini–Hochberg trên 21 chủ đề cùng hội nghị và kỳ so sánh.")
    cohorts = {venue: view.papers_by_year}
    if compare:
        cohorts[other] = publication_cohort(corpus, other, view.papers_by_year)
    st.altair_chart(trajectory_chart(topic_series(corpus, topic, cohorts, view.recent_years[-1]), view.recent_years, metric),
                    width="stretch")
    st.caption(f"Vùng tô nhạt là kỳ gần đây ({later}). Biểu đồ kết thúc ở năm {view.recent_years[-1]}.")

    show_topic_evidence(corpus, view, topic)
    with st.expander("Cách đọc số liệu"):
        st.write("Tỷ trọng lấy số bài gắn chủ đề chia cho toàn bộ bài đủ điều kiện của hội nghị trong kỳ. "
                 "Một bài có thể gắn nhiều chủ đề dựa trên từ khóa trong tiêu đề hoặc tóm tắt.")
        st.write("Mỗi hội nghị dùng mẫu số riêng theo năm xuất bản. "
                 "Một chủ đề qua bộ lọc khi đạt ngưỡng số bài ở ít nhất một trong hai kỳ.")
    show_topic_map(topic, names)


def show_topic_map(topic, available):
    data = json.loads((ROOT/"data/social/topic_map.json").read_text(encoding="utf-8"))
    if data["focus_sha256"] != sha256(ROOT/"data/focus3155/manifest.json"):
        st.warning("Bản đồ chủ đề cần được tính lại cho tập bài hiện tại.")
        return
    points = data["topics"]
    near = points[topic]["neighbors"][:3]
    with st.expander("Bản đồ liên hệ giữa 21 chủ đề · toàn bộ 3.155 bài"):
        st.caption("Kích thước điểm theo số bài. Màu cam đánh dấu chủ đề đang xem, màu xanh đánh dấu "
                   "ba chủ đề gần nhất theo cosine trên 512 chiều. UMAP chỉ dùng để hiển thị. "
                   "Bản đồ dùng tất cả các năm và hội nghị, độc lập với dự báo.")
        scores = {r["name"]: r for r in points[topic]["neighbors"]}
        frame = pd.DataFrame([dict(name=name, x=t["x"], y=t["y"], papers=t["count"],
                                   color="#c2410c" if name == topic else
                                   "#0f766e" if name in [r["name"] for r in near] else "#94a3b8",
                                   shared=scores.get(name, {}).get("shared", t["count"]),
                                   cosine=scores.get(name, {}).get("cosine", 1.))
                              for name, t in points.items()])
        base = alt.Chart(frame).encode(
            x=alt.X("x:Q", axis=None, scale=alt.Scale(zero=False, padding=50)),
            y=alt.Y("y:Q", axis=None, scale=alt.Scale(zero=False, padding=34)))
        dots = base.mark_circle(opacity=.85).encode(
            size=alt.Size("papers:Q", scale=alt.Scale(range=[90, 950]), legend=None),
            color=alt.Color("color:N", scale=None),
            tooltip=[alt.Tooltip("name:N", title="Chủ đề"), alt.Tooltip("papers:Q", title="Bài"),
                     alt.Tooltip("cosine:Q", title="Cosine", format=".3f"),
                     alt.Tooltip("shared:Q", title="Bài chung")])
        label = base.transform_filter(alt.datum.name == topic).mark_text(
            dy=-24, fontWeight=600, color="currentColor").encode(text="name:N")
        st.altair_chart((dots + label).properties(height=310).interactive(), width="stretch")

        def pick(name):
            st.session_state["v2_trend_topic"] = name

        for col, item in zip(st.columns(3), near):
            name = item["name"]
            col.button(name, key="near_"+name, on_click=pick, args=(name,), disabled=name not in available)
            col.caption(f"{item['shared']} bài chung · cosine {item['cosine']:.3f}")
