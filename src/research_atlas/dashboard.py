"""Streamlit views for research communities and publication evidence."""
import networkx as nx
import pandas as pd
import streamlit as st

from .chat import evidence_link
from .common import vn_number
from .community_map import (
    NODE_LIMITS, author_display_labels, community_chart, community_collaboration, edge_id, representative_map,
)


def period(years):
    return f"{years[0]}–{years[-1]}"


def percent(value):
    return f"{value:.1%}".replace(".", ",")


def points(value):
    return f"{value:+.2f}".replace(".", ",") + " đpt"


def group_name(corpus, group):
    """One naming rule for a cluster everywhere: its two most active members."""
    return ", ".join(corpus.names[a] for a in group.members[:2])


def publication_table(corpus, paper_ids, *, topic=None, compact=False):
    rows = []
    for identity in sorted(paper_ids, key=lambda p: (-corpus.papers[p]["publication_year"], corpus.papers[p]["title"], p)):
        paper = corpus.papers[identity]
        row = {"Bài báo": paper["title"], "Năm": paper["publication_year"], "Nguồn": evidence_link(paper), "Paper ID": identity}
        if topic:
            evidence = corpus.topic_evidence[identity, topic]
            field = "Tiêu đề" if evidence["field"] == "title" else "Tóm tắt"
            row["Từ khóa khớp"] = f'{field} · {evidence["quote"]}'
        rows.append(row)
    if not rows:
        st.caption("Giai đoạn này chưa có bài gắn chủ đề đã chọn.")
        return
    # Paper ID stays in the data for checks and export, hidden from visible columns so titles have room.
    order = ["Bài báo", "Năm", "Từ khóa khớp", "Nguồn"] if topic else ["Bài báo", "Năm", "Nguồn"]
    st.dataframe(pd.DataFrame(rows), hide_index=True, height=min(360, 38 + 36 * len(rows)), column_order=order,
                 column_config={"Bài báo": st.column_config.TextColumn(width="large"),
                                "Từ khóa khớp": st.column_config.TextColumn(width="medium"),
                                "Nguồn": st.column_config.LinkColumn(display_text="Mở bài", width="small"),
                                "Năm": st.column_config.NumberColumn(format="%d", width="small")})


def show_community_map(corpus, view, group, topic, context):
    with st.container(horizontal=True, vertical_alignment="bottom", gap="medium"):
        scope = st.segmented_control(
            "Phạm vi sơ đồ", ["Bài về chủ đề", "Toàn cụm"],
            default="Bài về chủ đề" if topic else "Toàn cụm",
            required=True, disabled=not topic, key=f"v2_map_scope_{context}",
            help=None if topic else "Chọn một chủ đề ở trên để thu hẹp sơ đồ về các bài của chủ đề đó.",
        )
        active_topic = topic if scope == "Bài về chủ đề" else None
        both_periods = view.baseline_papers | view.recent_papers
        scope_papers = both_periods & view.topic_papers[active_topic] if active_topic else both_periods
        graph = community_collaboration(corpus, group.members, scope_papers, view.recent_papers)
        papers = frozenset().union(*(data["papers"] for _, _, data in graph.edges(data=True)))
        limit = NODE_LIMITS[0]
        if graph and len(graph) > limit:
            limit = st.segmented_control("Tác giả tối đa", NODE_LIMITS, default=NODE_LIMITS[0], required=True,
                                         key=f"v2_map_limit_{context}")
    if not graph:
        st.info("Cụm chưa có cạnh cộng tác trong phạm vi này.")
        return
    diagram = representative_map(graph, limit)
    ranks = nx.pagerank(graph, weight="weight")
    map_ctx = f"{context}_{active_topic}_{limit}"

    edge_key = f"v2_map_edge_{map_ctx}"
    chart_key = f"v2_map_chart_{map_ctx}"
    valid_edges = set(diagram.edges)

    def pick_edge():
        picked = st.session_state[chart_key]["selection"]["edge_pick"]
        # A click can arrive without the "edge" field (e.g. on a node or empty area); ignore those.
        edge_value = picked[0].get("edge") if picked and isinstance(picked[0], dict) else None
        if isinstance(edge_value, str):
            pair = tuple(edge_value.split("|"))
            if pair in valid_edges:
                st.session_state[edge_key] = pair

    selected = st.session_state.get(edge_key)
    if selected is not None and selected not in valid_edges:
        selected = None
        st.session_state[edge_key] = None
    with st.container(border=True):
        st.altair_chart(community_chart(corpus, graph, diagram, ranks, edge_id(selected) if selected else None),
                        key=chart_key, on_select=pick_edge, selection_mode="edge_pick", width="stretch")
    nucleus = (f"Nút cam là hạt nhân k-core {diagram.max_core} của nhóm đang vẽ."
               if diagram.max_core >= 2 else "Nhóm đang vẽ chưa có hạt nhân k-core từ 2 trở lên.")
    if diagram.components > 1:
        nucleus += (f" Sơ đồ vẽ nhóm liên thông lớn nhất ({diagram.component_size}/{len(graph)} tác giả); "
                    f"{diagram.components - 1} nhóm nhỏ khác không có cạnh nối tới nhóm này.")
    if diagram.detached:
        k, size, papers = diagram.detached
        nucleus += (f" Trong số đó có một khối k = {k} gồm {size} tác giả chung {papers} bài, "
                    "không vẽ vì tách rời" + (" (nhiều tác giả cùng một bài nên mọi cặp đều nối nhau)." if papers == 1 else "."))
    older = sum(not data["recent"] for _, _, data in graph.edges(data=True))
    scope_desc = ("tác giả viết về chủ đề này" if active_topic else "tác giả của cụm") + f" (cụm có {len(group.members)} thành viên)"
    if older:
        nucleus += f" Nét đứt là {older} cạnh chỉ có bài ở kỳ trước; nét liền có bài ở kỳ gần đây."
    labels_map = author_display_labels(corpus, group.members)
    st.caption(f"Đang vẽ {len(diagram.authors)}/{len(graph)} {scope_desc} và {len(diagram.edges)}/{graph.number_of_edges()} cạnh. "
               f"{nucleus} Nút lớn hơn có nhiều bài hơn; bấm cạnh để lọc bài bằng chứng.")

    def edge_label(pair):
        if pair is None:
            return f"Toàn bộ {len(papers)} bài trong phạm vi (cả hai kỳ)"
        left, right = pair
        return f'{labels_map[left]} — {labels_map[right]} · {graph.edges[pair]["weight"]} bài'

    edge = st.selectbox("Bằng chứng cho cạnh", [None, *diagram.edges], format_func=edge_label, key=edge_key)
    shown_papers = graph.edges[edge]["papers"] if edge is not None else papers

    papers_tab, members_tab, topics_tab, orgs_tab = st.tabs([
        f"Bài viết chung ({len(shown_papers)})", f"Thành viên ({len(group.members)})",
        f"Chủ đề ({len(group.topic_counts)})", f"Cơ quan ({len(group.organizations)})"])
    with papers_tab:
        publication_table(corpus, shown_papers, topic=active_topic, compact=True)
    with members_tab:
        cores = diagram.cores
        member_frame = pd.DataFrame([{
            "Tác giả": labels_map[a], "Bài chung gần đây": group.author_papers[a],
            "k-core": cores.get(a, 0), "PageRank": ranks.get(a, 0.0),
            "PageRank (cụm)": vn_number(ranks.get(a, 0.0), 4),
        } for a in group.members]).sort_values(["Bài chung gần đây", "PageRank"], ascending=False)
        st.dataframe(member_frame, hide_index=True, height=min(360, 38 + 36 * len(group.members)),
                     column_order=["Tác giả", "Bài chung gần đây", "k-core", "PageRank (cụm)"],
                     column_config={"Tác giả": st.column_config.TextColumn(width="medium")})
        st.caption("k-core và PageRank tính cục bộ trên các cạnh của cụm trong phạm vi sơ đồ.")
    with topics_tab:
        if group.topic_counts:
            topics = sorted(group.topic_counts, key=lambda name: (-group.topic_counts[name], name))
            st.dataframe([{"Chủ đề": name, "Số bài": group.topic_counts[name],
                           "Tỷ trọng bài của nhóm": percent(group.topic_counts[name] / len(group.recent_papers))}
                          for name in topics], hide_index=True, height=min(330, 38 + 36 * len(topics)))
        else:
            st.caption("Chưa có nhãn chủ đề cho các bài viết chung của cụm.")
    with orgs_tab:
        if group.organizations:
            st.dataframe([{"Cơ quan": corpus.organizations[o], "Bài có ghi cơ quan": count}
                          for o, count in sorted(group.organizations.items(), key=lambda item: (-item[1], item[0]))],
                         hide_index=True)
        else:
            st.caption("Chưa có liên kết cơ quan theo bài cho các thành viên nhóm trong giai đoạn này.")


def show_groups(corpus, view, venue):
    st.caption(f"{venue} · {period(view.baseline_years)} → {period(view.recent_years)} · "
               "Phân cụm Louvain trên cạnh đồng tác giả có bài trong hai kỳ (giữ cụm ≥ 3 tác giả, ≥ 2 bài gần đây).")
    options = ["Tất cả chủ đề", *sorted({topic for group in view.groups for topic in group.topic_counts})]
    if st.session_state.get("v2_group_topic") not in options:
        st.session_state["v2_group_topic"] = options[0]
    with st.container(key="v2_group_filters"):
        col_topic, col_group = st.columns([1, 2])
        choice = col_topic.selectbox("Lọc theo chủ đề", options, key="v2_group_topic")
        topic = None if choice == options[0] else choice
        groups = view.rank_groups(topic)
        if not groups:
            st.info("Chưa có nhóm đủ dữ liệu cộng tác trong phạm vi này.")
            return

        def label(index):
            group = groups[index]
            count = group.topic_counts[topic] if topic else len(group.recent_papers)
            return f"{index + 1}. {group_name(corpus, group)} · {count} bài"

        context = f"{venue}_{view.recent_years[-1]}_{topic}"
        selected = col_group.selectbox(f"Chọn nhóm ({len(groups)} nhóm)", range(len(groups)),
                                       format_func=label, key=f"v2_chosen_group_{context}")
    group = groups[selected]
    top_topic = max(group.topic_counts, key=group.topic_counts.get) if group.topic_counts else "—"
    with st.container(key="v2_group_metrics"):
        cols = st.columns([1, 1.05, 0.95, 1.55])
        cols[0].metric("Thành viên", len(group.members), border=True)
        cols[1].metric("Bài gần đây", len(group.recent_papers), border=True)
        cols[2].metric("Cạnh", len(group.recent_edges), border=True)
        cols[3].metric("Bài về chủ đề" if topic else "Chủ đề chính",
                       group.topic_counts[topic] if topic else top_topic, border=True)
    show_community_map(corpus, view, group, topic, f"{context}_{group.members[0]}")

    foot_left, foot_right = st.columns([3, 1], vertical_alignment="center")
    with foot_left.expander("Cách phân cụm và tính hạt nhân"):
        st.write("Louvain (seed 42) phân cụm theo số bài viết chung của từng cặp tác giả trong hai kỳ so sánh. "
                 "Cụm cần ít nhất 3 tác giả và 2 bài có cộng tác ở kỳ gần đây.")
        st.write("Sơ đồ chọn tác giả đại diện theo số bài, k-core và trọng số cạnh, ưu tiên cây khung lớn nhất "
                 "để không cắt đường nối thật.")

    def open_network():
        st.session_state["v2_page"] = "Mạng xã hội"

    foot_right.button("Xem PageRank toàn mạng", key="ra_open_network_from_groups", on_click=open_network, width="stretch")
