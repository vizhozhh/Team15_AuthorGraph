"""Whole-network SNA page: small world, PageRank, Louvain communities and k-core."""
import altair as alt
import pandas as pd
import streamlit as st

from .common import vn_number

REAL = "#0f766e"
RANDOM = "#94a3b8"


def _compare_chart(observed, random, title, digits):
    frame = pd.DataFrame([{"Mạng": "Đồng tác giả (LCC)", "Giá trị": observed},
                          {"Mạng": "Ngẫu nhiên giữ bậc", "Giá trị": random}])
    frame["Nhãn"] = [vn_number(v, digits) for v in frame["Giá trị"]]
    hi = max(observed, random, 0.01)
    y = alt.Y("Mạng:N", title=None, sort=None, axis=alt.Axis(labelLimit=160, labelOverlap=False))
    x = alt.X("Giá trị:Q", title=title, scale=alt.Scale(domain=[0, hi * 1.24], nice=False),
              axis=alt.Axis(tickCount=4, labelExpr="replace(datum.label, '.', ',')"))
    bars = alt.Chart(frame).mark_bar(cornerRadiusEnd=4, size=22).encode(
        x=x, y=y,
        color=alt.Color("Mạng:N", scale=alt.Scale(domain=["Đồng tác giả (LCC)", "Ngẫu nhiên giữ bậc"], range=[REAL, RANDOM]),
                        legend=None),
        tooltip=[alt.Tooltip("Mạng:N"), alt.Tooltip("Nhãn:N", title=title)])
    text = bars.mark_text(align="left", dx=6, fontWeight=600, color="currentColor").encode(text="Nhãn:N")
    return (bars + text).properties(height=alt.Step(38)).configure_view(stroke=None)


def _bar_chart(frame, value, value_title, extra_col, extra_label):
    hi = max(float(frame[value].max()), 1e-6)
    y = alt.Y("Tác giả:N", title=None, sort=None, axis=alt.Axis(labelLimit=180, labelOverlap=False))
    bars = alt.Chart(frame).mark_bar(color=REAL, cornerRadiusEnd=4, size=18).encode(
        x=alt.X(f"{value}:Q", title=value_title, scale=alt.Scale(domain=[0, hi * 1.24], nice=False),
                axis=alt.Axis(tickCount=4, labelExpr="replace(datum.label, '.', ',')")),
        y=y, tooltip=[alt.Tooltip("Tác giả:N"), alt.Tooltip("PageRank (hiển thị):N", title="PageRank"),
                      alt.Tooltip(f"{extra_col}:Q", title=extra_label), alt.Tooltip("Số bài:Q")])
    labels = bars.mark_text(align="left", dx=5, fontSize=11, fontWeight=600, color="currentColor").encode(
        text="PageRank (hiển thị):N")
    return (bars + labels).properties(height=alt.Step(30)).configure_view(stroke=None)


def show_small_world(s, *, heading=True):
    if heading:
        st.subheader("Chứng minh tính chất thế giới nhỏ")
    left, right = st.columns(2, gap="large")
    left.altair_chart(_compare_chart(s["aspl"], s["L_random"], "Khoảng cách ngắn nhất trung bình L", 2), width="stretch")
    right.altair_chart(_compare_chart(s["clustering"], s["C_random"], "Hệ số phân cụm C", 4), width="stretch")
    st.caption(
        f"Đồ thị có {vn_number(s['components'])} thành phần liên thông nên khoảng cách trung bình toàn mạng không hữu hạn; "
        f"L và C đo trên thành phần liên thông lớn nhất ({vn_number(s['lcc_nodes'])} tác giả, {vn_number(s['lcc_edges'])} cạnh). "
        f"σ = (C/C_rand) / (L/L_rand) = {vn_number(s['clustering'] / s['C_random'], 1)} / "
        f"{vn_number(s['aspl'] / s['L_random'], 2)} ≈ {vn_number(s['sigma'], 1)} > 1, đối chứng với "
        f"{s['random_graphs']} đồ thị ngẫu nhiên bảo toàn bậc.")
    with st.expander(f"Chi tiết {s['random_graphs']} đồ thị ngẫu nhiên đối chứng"):
        st.dataframe(pd.DataFrame([{
            "Seed": b["seed"], "L ngẫu nhiên": vn_number(b["L"], 3), "C ngẫu nhiên": vn_number(b["C"], 4)
        } for b in s["baselines"]]), hide_index=True, column_config={"Seed": st.column_config.NumberColumn(format="%d")})
        st.caption(f"Khoảng σ qua {s['random_graphs']} mẫu: {vn_number(s['sigma_range'][0], 1)}–{vn_number(s['sigma_range'][1], 1)}. "
                   "Đối chứng giữ nguyên bậc từng nút nhưng không giữ nguyên kích thước nhóm bài báo, nên bài đông tác giả góp phần làm C cao.")


def show_pagerank(pr, key="ra_pr_kind"):
    st.subheader("Xếp hạng ảnh hưởng tác giả (PageRank)")
    kind = st.segmented_control("Phép chiếu", ["Đồng tác giả (vô hướng)", "Trích dẫn (có hướng)"],
                                default="Đồng tác giả (vô hướng)", required=True,
                                key=key, label_visibility="collapsed")
    citation = kind.startswith("Trích dẫn")
    rows = pr["top_citation_pagerank" if citation else "top_coauthor_pagerank"]
    score, extra = ("citation_pagerank", "citation_in_weight") if citation else ("coauthor_pagerank", "coauthor_degree")
    extra_label = "Trích dẫn nhận" if citation else "Bậc đồng tác giả"
    frame = pd.DataFrame([{
        "Hạng": i, "Tác giả": r["name"], "PageRank": r[score],
        "PageRank (hiển thị)": vn_number(r[score], 5),
        extra_label: r[extra], "Số bài": r["papers_in_focus3155"],
    } for i, r in enumerate(rows, 1)])
    graph = pr["citation_author_graph" if citation else "coauthor_graph"]
    st.altair_chart(_bar_chart(frame.head(10), "PageRank", "Điểm PageRank", extra_label, extra_label), width="stretch")
    st.dataframe(
        frame, hide_index=True, height=392,
        column_order=["Hạng", "Tác giả", "PageRank (hiển thị)", extra_label, "Số bài"],
        column_config={
            "Hạng": st.column_config.NumberColumn(width="small"),
            "PageRank (hiển thị)": st.column_config.TextColumn("PageRank", width="small"),
            extra_label: st.column_config.NumberColumn(width="small"),
            "Số bài": st.column_config.NumberColumn(width="small"),
        },
    )
    if citation:
        note = (f"Đồ thị có hướng citing → cited gồm {vn_number(graph['nodes'])} tác giả, {vn_number(graph['edges'])} cạnh có trọng số "
                f"(dựng từ {vn_number(graph['internal_paper_citations'])} trích dẫn nội bộ, bỏ tự trích dẫn).")
    else:
        note = (f"Đồ thị vô hướng gồm {vn_number(graph['nodes'])} tác giả, {vn_number(graph['edges'])} cạnh; "
                "trọng số cạnh là số bài viết chung.")
    st.caption(f"{note} α = {vn_number(pr['alpha'], 2)}, tổng PageRank = {vn_number(graph['pagerank_sum'], 4)}.")


def show_communities(corpus, s, *, open_button=True):
    st.subheader("Cộng đồng Louvain và hạt nhân k-core")
    cols = st.columns(4)
    cols[0].metric("Cộng đồng Louvain", vn_number(s["communities"]), border=True,
                   help="Weighted Louvain (seed 42) trên toàn bộ đồ thị đồng tác giả 3.155 bài.")
    cols[1].metric("Modularity Q", vn_number(s["modularity"], 3), border=True)
    cols[2].metric("Cụm ≥ 3 tác giả", vn_number(s["communities_3plus"]), border=True)
    cols[3].metric("k-core lớn nhất", f"k = {s['max_core']}", border=True,
                   help=f"{len(s['core_members'])} tác giả thuộc k-core cao nhất.")
    frame = pd.DataFrame([{
        "Cộng đồng": f"{i}. {corpus.names[c['lead']]}", "Tác giả": c["size"], "Cạnh nội bộ": c["edges"]
    } for i, c in enumerate(s["top_communities"], 1)])
    hi = max(int(frame["Tác giả"].max()), 1)
    bars = alt.Chart(frame).mark_bar(color=REAL, cornerRadiusEnd=4, size=18).encode(
        x=alt.X("Tác giả:Q", title="Số tác giả trong cộng đồng", scale=alt.Scale(domain=[0, hi * 1.15], nice=False)),
        y=alt.Y("Cộng đồng:N", title=None, sort=None, axis=alt.Axis(labelLimit=210, labelOverlap=False)),
        tooltip=["Cộng đồng:N", "Tác giả:Q", "Cạnh nội bộ:Q"])
    labels = bars.mark_text(align="left", dx=5, fontSize=11, fontWeight=600, color="currentColor").encode(text="Tác giả:Q")
    st.altair_chart((bars + labels).properties(height=alt.Step(28)).configure_view(stroke=None), width="stretch")
    papers = s["core_papers"]
    origin = (f" Nhóm này cùng đứng tên trên bài «{corpus.papers[papers[0]]['title']}», nên k-core cực đại toàn mạng phản ánh một công trình đông tác giả; "
              "để xem hạt nhân k-core của từng nhóm theo hội nghị, mở trang Nhóm nghiên cứu.") if len(papers) == 1 else ""
    st.caption(f"Tên cộng đồng lấy theo tác giả có tổng trọng số cạnh cao nhất. k-core lớn nhất (k = {s['max_core']}) gồm "
               f"{len(s['core_members'])} tác giả.{origin}")

    def open_groups():
        st.session_state["v2_page"] = "Nhóm nghiên cứu"

    if open_button:
        st.button("Mở sơ đồ cụm và hạt nhân theo hội nghị", key="ra_open_groups", on_click=open_groups)


def show_network(corpus, summary, pagerank):
    s = summary
    st.caption("Toàn cảnh phân tích mạng xã hội trên 3.155 bài báo (phép chiếu đồng tác giả vô hướng và trích dẫn có hướng).")
    row1 = st.columns(3)
    row1[0].metric("Tác giả có cộng tác", vn_number(s["nodes"]), delta=f"{vn_number(s['edges'])} cạnh", delta_color="off", delta_arrow="off", border=True)
    row1[1].metric("Thành phần lớn nhất (LCC)", vn_number(s["lcc_nodes"]),
                   delta=f"{vn_number(100 * s['lcc_fraction'], 1)}% tác giả · {vn_number(s['lcc_edges'])} cạnh",
                   delta_color="off", delta_arrow="off", border=True)
    row1[2].metric("Hệ số thế giới nhỏ σ", vn_number(s["sigma"], 1),
                   delta="σ > 1 · đạt tính chất thế giới nhỏ", delta_color="normal", delta_arrow="off", border=True)
    row2 = st.columns(3)
    row2[0].metric("Khoảng cách TB (L · LCC)", vn_number(s["aspl"], 2),
                   delta=f"Ngẫu nhiên giữ bậc: {vn_number(s['L_random'], 2)}", delta_color="off", delta_arrow="off", border=True)
    row2[1].metric("Hệ số phân cụm (C · LCC)", vn_number(s["clustering"], 3),
                   delta=f"Ngẫu nhiên giữ bậc: {vn_number(s['C_random'], 4)}", delta_color="off", delta_arrow="off", border=True)
    row2[2].metric("Cộng đồng Louvain", vn_number(s["communities"]),
                   delta=f"Modularity Q = {vn_number(s['modularity'], 3)}", delta_color="off", delta_arrow="off", border=True)
    show_small_world(s)
    show_pagerank(pagerank)
    show_communities(corpus, s)
    show_identity_audit(corpus)
    show_org_network(corpus)


def show_org_network(corpus):
    import json
    from .common import ROOT, sha256
    from .chat import evidence_link

    report = json.loads((ROOT/"reports/social_focus3155.json").read_text(encoding="utf-8"))
    if report["focus_sha256"] != sha256(ROOT/"data/focus3155/manifest.json"):
        st.warning("Cần tính lại mạng cơ quan cho phiên bản dữ liệu này.")
        return
    net = report["organization_network"]
    st.subheader("Cộng tác giữa các cơ quan")
    st.write(f"**{vn_number(net['nodes'])} cơ quan** có {vn_number(net['edges'])} cặp cộng tác. "
             f"Thành phần lớn nhất gồm {vn_number(net['largest'])} cơ quan trong tổng số "
             f"{net['components']} thành phần liên thông.")
    st.caption("Xếp theo số bài chung của hai cơ quan cấp cao nhất. Mỗi cặp tác giả có hai tập cơ quan "
               "tách biệt được tính một lượt cho mỗi cặp cơ quan trên bài.")
    pairs = net["top"]
    choices = [f"{pair['a']} × {pair['b']}" for pair in pairs]
    st.dataframe([{"Cặp cơ quan": label, "Bài chung": len(pair["papers"]),
                   "Lượt cặp tác giả": pair["events"]} for label,pair in zip(choices,pairs)],
                 hide_index=True, width="stretch")
    selected = st.selectbox("Xem bài của một trong 10 cặp có nhiều bài chung nhất",choices,key="ra_org_pair")
    papers = sorted((corpus.papers[p] for p in pairs[choices.index(selected)]["papers"]),
                    key=lambda p:(-p["year"],p["title"]))
    st.dataframe([{"Năm":p["year"],"Bài báo":p["title"],"Nguồn":evidence_link(p)} for p in papers],
                 column_config={"Nguồn":st.column_config.LinkColumn(display_text="Mở bài")},
                 hide_index=True,width="stretch",height=270)
    with st.expander("11 quan hệ bổ sung và giới hạn diễn giải"):
        st.caption("Hai loại cạnh cùng cơ quan chỉ dựa trên năm quan sát affiliation. "
                   "Chúng không xác nhận thời hạn làm việc hay quan hệ cộng tác. "
                   "PageRank đồng tác giả và Louvain vẫn dùng riêng COAUTHOR_WITH.")
        flags = report["identity_review_required"]
        st.dataframe([{"Loại": k, "Số cạnh": n, "Cần rà soát ID tác giả": flags.get(k,0)}
                      for k,n in report["verified"].items()],hide_index=True)


def show_identity_audit(corpus):
    from .verification import authors, documents, identity_index, verified
    from .chat import evidence_link

    with st.expander("Đối chiếu định danh tác giả và cơ quan"):
        summary = verified("reports/author_resolution.json")["summary"]
        ror = verified("data/verification/ror.json")
        parents = verified("data/social/registry.json")["parents"]
        profiles = authors()["profiles"]
        records = identity_index()[1]
        docs = documents()
        st.caption("Các chỉ số mạng phía trên dùng ID gốc. Bảng này cho phép đối chiếu theo từng bài.")
        cols = st.columns(3)
        cols[0].metric("Hồ sơ cần rà soát", summary["review"])
        cols[1].metric("Nhóm tên đề xuất gộp", summary["merged_groups"])
        cols[2].metric("Bài có toàn văn", f"{len(docs)} / {len(corpus.papers):,}".replace(",", "."))
        labels = {"partitioned": "Một tên có nhiều cặp mã", "linked": "Nhiều hồ sơ cùng cặp mã",
                  "conflict": "Mã mâu thuẫn", "review": "Tất cả hồ sơ cần rà soát"}
        kind = st.selectbox("Trường hợp định danh", list(labels), format_func=labels.get, key="ra_id_kind")
        options = [a for a, p in profiles.items() if (p["review"] if kind == "review" else p["status"] == kind)]
        options.sort(key=lambda a: (-len(records[a]), corpus.names[a], a))
        who = st.selectbox("Tác giả", options, key="ra_id_who",
                           format_func=lambda a: f"{corpus.names[a]} · {len(records[a])} bài · {a}")
        profile = profiles[who]
        group = [a for a in profiles if set(profiles[a]["profile_ids"]) & set(profile["profile_ids"])]
        if profile["status"] == "linked":
            st.caption("Cùng cặp mã, tên tương thích và chung cơ quan hoặc đồng tác giả. Các ID gốc được giữ riêng.")
        elif profile["status"] == "partitioned":
            st.caption("Mỗi cặp mã được tách để kiểm tra. Cần xác minh trước khi kết luận số người thực tế.")
        if profile["legacy_only_ids"]:
            st.caption("Mã chỉ có trong hồ sơ nền · " + ", ".join(profile["legacy_only_ids"]))
        rows = []
        for a in group:
            for r in records[a]:
                pid = r["paper"]
                p = corpus.papers[pid]
                rows.append({"Năm": p["year"], "Tên trên bài": r["name"], "ORCID": r["orcid"] or "—",
                             "OpenAlex": r["openalex"] or "—",
                             "Cơ quan": ", ".join(corpus.organizations.get(o, o) for o in r["orgs"]),
                             "Nguồn": docs.get(pid, {}).get("url") or evidence_link(p),
                             "Tiêu đề": p["title"], "ID gốc": a, "Hồ sơ đề xuất": r["profile_id"]})
        st.dataframe(sorted(rows, key=lambda r: -r["Năm"]), hide_index=True,
                     column_config={"Nguồn": st.column_config.LinkColumn(display_text="Mở bài"),
                                    "Năm": st.column_config.NumberColumn(format="%d")})
        n = ror["summary"]["focus"]["confirmed"]
        st.markdown(f"**Cơ quan trực thuộc** · ROR xác nhận {n}/{len(parents)} cặp trong bản tra cứu hiện tại.")
        st.caption("Các cặp dưới đây cần kiểm tra lịch sử thay đổi. Chọn liên kết để xem hồ sơ ROR.")
        names = dict(corpus.organizations)
        names.update({r["id"]: r["name"] for r in verified("data/social/registry.json")["extra"]})
        exceptions = []
        for child, parent in parents.items():
            rec = ror["records"][child]
            if rec["status"] != "confirmed":
                exceptions.append({"Cơ quan": names.get(child, child), "Cấp trên cũ": names.get(parent, parent),
                                   "Cấp trên trong ROR": ", ".join(names.get(o, o) for o in rec.get("observed", [])) or "Chưa có",
                                   "ROR": rec.get("url")})
        if exceptions:
            st.dataframe(exceptions, hide_index=True, column_config={"ROR": st.column_config.LinkColumn(display_text="Mở ROR")})
