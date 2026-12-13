"""Graph forecast comparison and evidence on the Research Atlas dashboard."""
from statistics import mean

import streamlit as st

from .chat import evidence_link
from .dashboard import percent, points, publication_table
from .forecast import HOLDOUT_YEAR
from .forecast_ui import comparison_chart, topic_group_sources
from .graph_forecast import METHOD_LABELS, annual_signals, forecast_at_end, rising_topics


def mae_label(value):
    return f"{value:.3f}".replace(".", ",") + " đpt"


def _citation_rows(corpus, snapshot, topic):
    events = [(source, target) for source, target in snapshot.citations if topic in corpus.paper_topics.get(target, ())]
    rows = []
    for source, target in events:
        citing, cited = corpus.papers[source], corpus.papers[target]
        rows.append({"Bài dẫn": citing["title"], "Nguồn bài dẫn": evidence_link(citing),
                     "Bài được dẫn": cited["title"], "Năm bài đích": cited["publication_year"],
                     "Nguồn bài đích": evidence_link(cited),
                     "Mã sự kiện": corpus.citation_events[source, target]["citation_id"]})
    return rows


def show_signal_tabs(corpus, history, signals, topic, *, extra_tab=None):
    cutoff = max(history)
    snapshot = signals[cutoff]
    topic_papers = history[cutoff].topics.get(topic, ())
    team_papers = set(topic_papers).intersection(snapshot.coauthors_by_paper)
    authors = frozenset().union(*(snapshot.coauthors_by_paper[pid] for pid in team_papers))
    cit_rows = _citation_rows(corpus, snapshot, topic)

    titles = [f"Nhóm & bài đến {cutoff}"]
    if extra_tab is not None:
        titles.append(extra_tab[0])
    if cit_rows:
        titles.append(f"Trích dẫn {cutoff} ({len(cit_rows)})")
    tabs = st.tabs(titles)
    idx = 0
    with tabs[idx]:
        topic_group_sources(corpus, history, topic)
        st.markdown(f"**{len(authors)} tác giả có cạnh cộng tác trên {len(team_papers)} bài gắn chủ đề năm {cutoff}**")
        publication_table(corpus, team_papers, topic=topic, compact=True)
    idx += 1
    if extra_tab is not None:
        with tabs[idx]:
            publication_table(corpus, extra_tab[1], topic=topic, compact=True)
        idx += 1
    if cit_rows:
        with tabs[idx]:
            st.dataframe(
                cit_rows, hide_index=True, height=min(350, 38 + 35 * len(cit_rows)),
                column_order=["Bài dẫn", "Nguồn bài dẫn", "Bài được dẫn", "Năm bài đích", "Nguồn bài đích"],
                column_config={"Bài dẫn": st.column_config.TextColumn(width="large"),
                               "Bài được dẫn": st.column_config.TextColumn(width="medium"),
                               "Nguồn bài dẫn": st.column_config.LinkColumn(display_text="Mở", width="small"),
                               "Nguồn bài đích": st.column_config.LinkColumn(display_text="Mở", width="small"),
                               "Năm bài đích": st.column_config.NumberColumn(format="%d", width="small")},
            )


def show_outlook(corpus, history, method, venue):
    cutoff = max(history)
    signals = annual_signals(corpus, history)
    _, predicted = forecast_at_end(history, signals, method)
    ideas = rising_topics(predicted)
    if not ideas:
        st.caption("Chưa có chủ đề tăng dự báo đủ số bài để hiển thị.")
        return
    st.subheader(f"Chủ đề tiềm năng {cutoff + 1}")
    st.caption(f"Thử nghiệm từ dữ liệu đến hết {cutoff}; các mức tăng nhỏ (+0,2 đpt) chưa được đối chiếu bằng số liệu {cutoff + 1}.")
    st.dataframe([{"Chủ đề": row.topic, f"Quan sát {cutoff}": percent(row.last_share),
                   f"Dự báo {cutoff + 1}": percent(row.predicted_share), "Thay đổi": points(row.growth_pp),
                   "Bài hai năm gần nhất": row.support} for row in ideas], hide_index=True)
    topic = st.selectbox("Xem bằng chứng cho chủ đề tiềm năng", [row.topic for row in ideas], key=f"v2_gf_pot_{venue}")
    show_signal_tabs(corpus, history, signals, topic)


def show_graph_forecast(corpus, venue, history, actual, signals, check):
    cutoff = max(history)
    st.subheader(f"Kiểm dự báo bằng đồ thị {HOLDOUT_YEAR} · {venue}")
    st.caption(f"Tín hiệu khóa đến hết {cutoff}. Sai số đo trên {len(check.predicted)} chủ đề và {len(actual.papers)} bài năm {HOLDOUT_YEAR}. "
               f"Mô hình chọn từ kiểm cuốn chiếu 2023–2024: **{METHOD_LABELS[check.model.method]}**.")

    c1, c2, c3 = st.columns(3)
    c1.metric("Mô hình đồ thị", mae_label(check.graph_mae),
              delta=f"{check.graph_mae - check.baseline_mae:+.3f}".replace(".", ",") + " đpt vs giữ nguyên",
              delta_color="inverse", border=True)
    c2.metric("Đối chứng chỉ tỷ trọng (Ridge)", mae_label(check.time_mae),
              delta=f"{check.time_mae - check.baseline_mae:+.3f}".replace(".", ",") + " đpt vs giữ nguyên",
              delta_color="inverse", border=True)
    c3.metric(f"Mốc giữ nguyên ({cutoff})", mae_label(check.baseline_mae),
              delta="Giữ nguyên năm trước (naive)", delta_color="off", delta_arrow="off", border=True)

    candidates = rising_topics(check.predicted)
    rising_note = (f"Năm {HOLDOUT_YEAR}, {check.correctly_rising}/{len(candidates)} chủ đề dự báo tăng thực sự tăng tỷ trọng. "
                   if candidates else "")
    if check.passed:
        if check.graph_mae > check.time_mae:
            st.info(f"{rising_note}Mô hình đồ thị ({mae_label(check.graph_mae)}) thấp hơn mốc giữ nguyên "
                    f"{mae_label(check.baseline_mae - check.graph_mae)}, **nhưng đối chứng chỉ tỷ trọng (Ridge) vẫn tốt hơn** "
                    f"({mae_label(check.time_mae)}). Tín hiệu đồng tác giả/trích dẫn chưa vượt mô hình chỉ dùng chuỗi tỷ trọng.")
        else:
            st.success(f"{rising_note}Mô hình đồ thị vượt cả mốc giữ nguyên ({mae_label(check.baseline_mae)}) "
                       f"và đối chứng chỉ tỷ trọng ({mae_label(check.time_mae)}).")
        show_outlook(corpus, history | {HOLDOUT_YEAR: actual}, check.model.method, venue)
    else:
        st.info(f"Mô hình đồ thị chưa vượt mốc giữ nguyên tỷ trọng ({mae_label(check.graph_mae)} so với {mae_label(check.baseline_mae)}). "
                "Danh sách triển vọng năm tiếp theo chưa đủ điều kiện hiển thị.")

    st.subheader(f"Đối chiếu từng chủ đề năm {HOLDOUT_YEAR}")
    rows = {row.topic: row for row in check.predicted}
    options = sorted(rows)
    default = options.index("Large Language Models") if "Large Language Models" in rows else 0
    topic = st.selectbox("Chủ đề đối chiếu bằng đồ thị", options, index=default, key=f"v2_gf_topic_{venue}")
    row = rows[topic]
    st.altair_chart(comparison_chart(history, actual, row), width="stretch")

    obs_share = actual.share(topic)
    m1, m2, m3 = st.columns(3)
    m1.metric(f"Quan sát {cutoff}", percent(row.last_share),
              delta=f"{len(history[cutoff].topics.get(topic, ()))}/{len(history[cutoff].papers)} bài",
              delta_color="off", delta_arrow="off", border=True)
    m2.metric(f"Dự báo {HOLDOUT_YEAR}", percent(row.predicted_share),
              delta=f"{100 * (row.predicted_share - row.last_share):+.2f}".replace(".", ",") + f" đpt vs {cutoff}",
              delta_color="off", delta_arrow="off", border=True)
    m3.metric(f"Quan sát {HOLDOUT_YEAR}", percent(obs_share),
              delta=f"{len(actual.topics.get(topic, ()))}/{len(actual.papers)} bài · sai số "
                    f"{100 * abs(row.predicted_share - obs_share):.2f}".replace(".", ",") + " đpt",
              delta_color="off", delta_arrow="off", border=True)

    actual_ids = actual.topics.get(topic, ())
    show_signal_tabs(corpus, history, signals, topic, extra_tab=(f"Bài đối chiếu {HOLDOUT_YEAR} ({len(actual_ids)})", actual_ids))

    with st.expander("Toàn bộ chủ đề & so sánh phương pháp"):
        tab_topics, tab_methods = st.tabs(["Theo chủ đề", "So sánh phương pháp (CV)"])
        with tab_topics:
            ordered = sorted(check.predicted,
                             key=lambda r: (-actual.share(r.topic), -len(actual.topics.get(r.topic, ())), r.topic))
            st.dataframe([{
                "Chủ đề": r.topic, "Dự báo đồ thị": percent(r.predicted_share),
                "Mốc giữ nguyên": percent(r.last_share), f"Quan sát {HOLDOUT_YEAR}": percent(actual.share(r.topic)),
                f"Bài {HOLDOUT_YEAR}": len(actual.topics.get(r.topic, ())),
                "Sai số đồ thị": mae_label(100 * abs(r.predicted_share - actual.share(r.topic))),
            } for r in ordered], hide_index=True, height=min(380, 38 + 36 * len(ordered)))
        with tab_methods:
            scores = check.scores_by_year
            st.dataframe([{"Phương pháp": label, **{str(year): mae_label(values[method]) for year, values in scores.items()},
                           "MAE trung bình": mae_label(mean(values[method] for values in scores.values()))}
                          for method, label in METHOD_LABELS.items()], hide_index=True)
            snapshot = signals[cutoff]
            citing_count = len({left for left, _ in snapshot.citations})
            st.caption(f"Năm {cutoff} có {len(snapshot.coauthors_by_paper)} bài có cạnh đồng tác giả và {len(snapshot.citations)} cặp "
                       f"trích dẫn từ {citing_count} bài dẫn (đã loại cặp có tác giả trùng ID).")
