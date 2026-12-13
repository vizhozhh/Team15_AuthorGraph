"""Dashboard for the 2025 time holdout and gated topic prospects."""
from collections import Counter
from statistics import mean

import altair as alt
import pandas as pd
import streamlit as st

from .dashboard import group_name, percent, points, publication_table
from .forecast import HOLDOUT_YEAR, METHOD_LABELS, MIN_GROWTH_PP, MIN_SUPPORT, predict, prospect_groups, shortlist


def error_pp(value):
    return f"{value:.3f}".replace(".", ",") + " đpt"


def comparison_chart(history, actual, row):
    end = max(history)
    measured = [{
        "Năm": year, "Tỷ trọng": obs.share(row.topic), "Dữ liệu": "Quan sát",
        "Tỷ trọng (hiển thị)": percent(obs.share(row.topic)),
    } for year, obs in sorted((history | {end + 1: actual}).items())]
    predicted = [
        {"Năm": end, "Tỷ trọng": row.last_share, "Dữ liệu": "Dự báo", "Tỷ trọng (hiển thị)": percent(row.last_share)},
        {"Năm": end + 1, "Tỷ trọng": row.predicted_share, "Dữ liệu": "Dự báo",
         "Tỷ trọng (hiển thị)": percent(row.predicted_share)},
    ]
    labels = ["Quan sát", "Dự báo"]
    return (
        alt.Chart(pd.DataFrame(measured + predicted))
        .mark_line(point=alt.OverlayMarkDef(filled=True, size=62), strokeWidth=2.6)
        .encode(
            x=alt.X("Năm:O", title="Năm xuất bản", axis=alt.Axis(labelAngle=0, labelFlush=False)),
            y=alt.Y("Tỷ trọng:Q", title="Tỷ trọng (%)", axis=alt.Axis(format="%", tickCount=5)),
            color=alt.Color("Dữ liệu:N", title=None, scale=alt.Scale(domain=labels, range=["#0f766e", "#d97706"]),
                            legend=alt.Legend(orient="top", direction="horizontal", symbolType="stroke", symbolStrokeWidth=3, padding=6)),
            strokeDash=alt.StrokeDash("Dữ liệu:N", scale=alt.Scale(domain=labels, range=[[1, 0], [6, 4]]), legend=None),
            tooltip=[alt.Tooltip("Năm:O"), alt.Tooltip("Dữ liệu:N"),
                     alt.Tooltip("Tỷ trọng (hiển thị):N", title="Tỷ trọng")],
        )
        .properties(height=250, padding={"top": 6, "bottom": 4, "left": 4, "right": 8})
        .configure_view(stroke=None)
    )


def topic_group_sources(corpus, history, topic):
    recent = sorted(history)[-2:]
    topic_papers = frozenset().union(*(history[year].topics.get(topic, ()) for year in recent))
    groups = [group for group in prospect_groups(corpus, history) if group.topic_counts.get(topic)]
    ranked = sorted(groups, key=lambda group: -group.topic_counts[topic])[:3]
    if not ranked:
        st.caption("Chưa có cụm đủ bằng chứng cộng tác nội bộ về chủ đề này trong hai năm gần nhất.")
        return
    for group in ranked:
        papers = group.recent_papers & topic_papers
        st.markdown(f"**{group_name(corpus, group)} · {len(papers)} bài chung về chủ đề**")
        publication_table(corpus, papers, topic=topic, compact=True)


def show_forecast(corpus, venue, history, actual, check):
    end = max(history)
    st.subheader(f"Kiểm dự báo {HOLDOUT_YEAR} · {venue}")
    training_count = sum(len(obs.papers) for obs in history.values())
    st.caption(f"Dùng {training_count} bài xuất bản 2020–{end} để dự báo; đối chiếu riêng với "
               f"{len(actual.papers)} bài năm {HOLDOUT_YEAR}. Mô hình chọn từ kiểm cuốn chiếu 2023–2024: **{METHOD_LABELS[check.method]}**.")

    c1, c2, c3 = st.columns(3)
    diff = check.mae - check.baseline_mae
    c1.metric("Sai số dự báo (MAE)", error_pp(check.mae),
              delta="Bằng mốc giữ nguyên" if abs(diff) < 1e-9 else f"{diff:+.3f}".replace(".", ",") + " đpt vs giữ nguyên",
              delta_color="off" if abs(diff) < 1e-9 else "inverse",
              delta_arrow="off" if abs(diff) < 1e-9 else "auto", border=True)
    min_growth_label = f"+{MIN_GROWTH_PP:g}".replace(".", ",")
    c2.metric(f"Mốc giữ nguyên ({end})", error_pp(check.baseline_mae),
              delta="Giữ nguyên năm trước (naive)", delta_color="off", delta_arrow="off", border=True)
    c3.metric("Tăng đúng chiều",
              f"{check.correctly_rising}/{len(check.shortlist)}" if check.shortlist else "Chưa đạt",
              delta=f"Cần ≥ {MIN_SUPPORT} bài & {min_growth_label} đpt",
              delta_color="off", delta_arrow="off", border=True)

    if check.passed:
        current = history | {HOLDOUT_YEAR: actual}
        potential = shortlist(predict(current, check.method))
        if potential:
            next_year = HOLDOUT_YEAR + 1
            st.subheader(f"Chủ đề tiềm năng {next_year}")
            st.caption(f"Ước lượng từ dữ liệu đến {HOLDOUT_YEAR}. Giá trị {next_year} chưa được đối chiếu.")
            topic = st.selectbox("Chủ đề tiềm năng", [row.topic for row in potential], key=f"v2_fc_pot_{venue}")
            st.dataframe([{"Chủ đề": row.topic, f"Quan sát {HOLDOUT_YEAR}": percent(row.last_share),
                           f"Dự báo {next_year}": percent(row.predicted_share), "Thay đổi": points(row.growth_pp),
                           "Bài hai năm trước": row.support} for row in potential], hide_index=True)
            tab_groups, tab_papers = st.tabs(["Nhóm nghiên cứu hỗ trợ", f"Bài năm {HOLDOUT_YEAR}"])
            with tab_groups:
                topic_group_sources(corpus, current, topic)
            with tab_papers:
                ids = actual.topics.get(topic, ())
                if ids:
                    publication_table(corpus, ids, topic=topic, compact=True)
                else:
                    st.caption(f"Chưa có bài gắn chủ đề năm {HOLDOUT_YEAR}.")
        else:
            st.info(f"Chưa có chủ đề nào đủ ngưỡng tăng và số bài để đưa vào dự báo {HOLDOUT_YEAR + 1}.")
    else:
        detail = (" Kiểm cuốn chiếu chọn chính mốc giữ nguyên nên mô hình chuỗi thời gian đơn giản không vượt baseline; "
                  "chuyển sang phương pháp **Tín hiệu đồ thị** để xem hồi quy Ridge và chỉ số đồng tác giả/trích dẫn."
                  if check.method == "naive" else "")
        st.info("Chưa đủ căn cứ công bố chủ đề tiềm năng. Dự báo cần vượt mốc giữ nguyên và đúng chiều tăng "
                f"ở phần lớn danh sách có ít nhất hai chủ đề đủ hỗ trợ.{detail}")

    st.subheader("Dự báo và quan sát theo chủ đề")
    rows = {row.topic: row for row in check.predicted}
    names = sorted(rows)
    default = check.shortlist[0].topic if check.shortlist else "Large Language Models"
    topic = st.selectbox("Chủ đề đối chiếu", names, index=names.index(default) if default in names else 0,
                         key=f"v2_fc_topic_{venue}")
    row = rows[topic]
    st.altair_chart(comparison_chart(history, actual, row), width="stretch")

    obs_share = actual.share(topic)
    m1, m2, m3 = st.columns(3)
    m1.metric(f"Quan sát {end}", percent(row.last_share),
              delta=f"{len(history[end].topics.get(topic, ()))}/{len(history[end].papers)} bài",
              delta_color="off", delta_arrow="off", border=True)
    m2.metric(f"Dự báo {HOLDOUT_YEAR}", percent(row.predicted_share),
              delta=f"{100 * (row.predicted_share - row.last_share):+.2f}".replace(".", ",") + f" đpt vs {end}",
              delta_color="off", delta_arrow="off", border=True)
    m3.metric(f"Quan sát {HOLDOUT_YEAR}", percent(obs_share),
              delta=f"{len(actual.topics.get(topic, ()))}/{len(actual.papers)} bài · sai số "
                    f"{100 * abs(row.predicted_share - obs_share):.2f}".replace(".", ",") + " đpt",
              delta_color="off", delta_arrow="off", border=True)

    recent = sorted(history)[-2:]
    evidence = frozenset().union(*(history[year].topics.get(topic, ()) for year in recent))
    actual_ids = actual.topics.get(topic, ())
    hist_tab, holdout_tab = st.tabs([
        f"Nhóm & bài {recent[0]}–{recent[-1]} ({len(evidence)})",
        f"Bài đối chiếu {HOLDOUT_YEAR} ({len(actual_ids)})",
    ])
    with hist_tab:
        topic_group_sources(corpus, history, topic)
        st.markdown(f"**Bài gắn chủ đề giai đoạn {recent[0]}–{recent[-1]}**")
        publication_table(corpus, evidence, topic=topic, compact=True)
    with holdout_tab:
        publication_table(corpus, actual_ids, topic=topic, compact=True)

    with st.expander("Toàn bộ chủ đề & so sánh phương pháp"):
        tab_all, tab_methods = st.tabs(["Theo chủ đề", "So sánh phương pháp (CV)"])
        with tab_all:
            ordered = sorted(check.predicted,
                             key=lambda r: (-actual.share(r.topic), -len(actual.topics.get(r.topic, ())), r.topic))
            table = []
            for r in ordered:
                observed = actual.share(r.topic)
                table.append({"Chủ đề": r.topic, f"Dự báo {HOLDOUT_YEAR}": percent(r.predicted_share),
                              f"Quan sát {HOLDOUT_YEAR}": percent(observed),
                              f"Bài {HOLDOUT_YEAR}": len(actual.topics.get(r.topic, ())),
                              "Sai số tuyệt đối": error_pp(100 * abs(r.predicted_share - observed))})
            st.dataframe(table, hide_index=True, height=min(380, 38 + 36 * len(table)))
        with tab_methods:
            scores = check.scores_by_year
            st.dataframe([{"Mô hình": label, **{str(year): error_pp(values[method]) for year, values in scores.items()},
                           "MAE trung bình": error_pp(mean(values[method] for values in scores.values()))}
                          for method, label in METHOD_LABELS.items()], hide_index=True)
            st.caption(f"Ứng viên ngoài mốc tốt nhất qua kiểm cuốn chiếu: **{METHOD_LABELS[check.challenger]}** "
                       f"(MAE năm {HOLDOUT_YEAR} là {error_pp(check.challenger_mae)}). "
                       f"Danh sách triển vọng xét tối đa 3 chủ đề có ≥ {MIN_SUPPORT} bài ở hai năm trước và tăng ≥ "
                       f"{f'{MIN_GROWTH_PP:g}'.replace('.', ',')} đpt.")
