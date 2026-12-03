"""Local academic research app. Launch: .venv/bin/streamlit run app.py"""
from __future__ import annotations

import hashlib
import json
import os
from collections import Counter
from pathlib import Path

import pandas as pd
import streamlit as st

from research_graph.knowledge import load_graph
from research_graph.rag import GraphRAG, compute_bundle_fingerprint, resolve_default_experiment_manifest
from research_graph.slm import DEFAULT_MODEL, MODELS, OpenRouterSLM, SLMError
from research_graph.storage import DEFAULT_OUTPUT, load_env, normalise, read_json
from research_graph.trends import concept_papers
from research_graph.visual import graph_dot, neighborhood

st.set_page_config(page_title="Research Atlas · Nhóm 15", page_icon="◈", layout="wide")
load_env()
OUTPUT = Path(os.getenv("RESEARCH_OUTPUT", str(DEFAULT_OUTPUT)))


def _experiment_paths(graph_path: Path, graph=None):
    exp_manifest = os.getenv("RESEARCH_EXPERIMENT_MANIFEST")
    exp_ledger = os.getenv("RESEARCH_EXPERIMENT_LEDGER")
    if not exp_manifest and not exp_ledger:
        if graph is not None:
            resolved = resolve_default_experiment_manifest(graph, graph_path)
            exp_manifest = str(resolved) if resolved else None
        else:
            local_cand = graph_path.parent / "experiment_evidence/experiment_manifest.json"
            default_cand = Path("results/research_asia/v12/graphrag/experiment_evidence/experiment_manifest.json")
            if local_cand.exists():
                exp_manifest = str(local_cand)
            elif default_cand.exists():
                exp_manifest = str(default_cand)
    return exp_manifest, exp_ledger, compute_bundle_fingerprint(exp_manifest, exp_ledger)


@st.cache_resource
def load_engine(path, modified, exp_sig=""):
    graph = load_graph(Path(path))
    exp_manifest, exp_ledger, _ = _experiment_paths(Path(path), graph)
    return graph, GraphRAG(graph, experiment_ledger=exp_ledger, experiment_manifest=exp_manifest)


@st.cache_data(show_spinner=False)
def focus_topics(path, modified):
    graph, _ = load_engine(path, modified)
    return concept_papers(graph, True, {"Topic"})


def show_paths(graph, paths):
    if not paths:
        st.info("Không có đường đi trong giới hạn hop đã chọn.")
        return
    choices = {p.get("id", f"Đường {i + 1}"): p for i, p in enumerate(paths)}
    selected = st.selectbox("Đường suy luận", list(choices))
    path = choices[selected]
    st.graphviz_chart(graph_dot(graph, path["nodes"], path["edges"]), width="stretch")
    st.dataframe([{"Nguồn": graph.nodes[e["source"]]["name"], "Quan hệ": e["relation"],
                   "Đích": graph.nodes[e["target"]]["name"], "Bằng chứng": ", ".join(e.get("paper_ids", [])[:8]),
                   "Trích đoạn": e.get("quote", "")} for e in path["edges"]], hide_index=True, width="stretch")


st.title("Research Atlas")
st.caption("Nhóm 15 · Mạng xã hội học thuật · Phân tích xu hướng và hỏi đáp qua đồ thị tri thức")
graph_path = OUTPUT / "knowledge_graph.json.gz"
if not graph_path.exists():
    st.info("Chưa có kết quả. Dựng dữ liệu từ CSV bằng lệnh dưới đây rồi tải lại trang.")
    st.code(".venv/bin/python -m research_graph build --mode baseline --exact-distances", language="bash")
    st.stop()

_, _, _exp_sig = _experiment_paths(graph_path)
_kg_file_sig = hashlib.sha256(graph_path.read_bytes()).hexdigest() if graph_path.exists() else ""
graph, engine = load_engine(str(graph_path), f"{graph_path.stat().st_mtime_ns}:{_kg_file_sig}", _exp_sig)
analysis = read_json(OUTPUT / "network_analysis.json", {})
quality = read_json(OUTPUT / "quality_report.json", {})
communities = read_json(OUTPUT / "communities.json", [])
years = sorted({d["year"] for d in engine.papers.values()})
scope = graph.graph.get("geographic_scope", {})
complete_year = scope.get("complete_through_year", max(years))
ranking_order = ["coauthor_pagerank", "citation_pagerank"] if scope else ["citation_pagerank", "coauthor_pagerank"]

with st.sidebar:
    st.subheader("Phạm vi nghiên cứu")
    if scope:
        st.caption(f"{scope['name']} · theo cơ quan ghi trên từng bài")
    year_range = st.slider("Năm công bố", min(years), max(years),
                           (min(years), max(min(years), min(complete_year, max(years)))))
    st.caption("Mọi kết luận giới hạn trong tập bài được tuyển chọn. Năm cuối có thể chưa đầy đủ.")
    st.divider()
    st.subheader("Mô hình qua API")
    model_options = list(MODELS)
    configured_model = os.getenv("SLM_MODEL", DEFAULT_MODEL)
    model = st.selectbox("Model miễn phí ≤9B", model_options,
                         index=model_options.index(configured_model) if configured_model in model_options else 0)
    typed_key = st.text_input("OpenRouter API key", type="password", help="Để trống để dùng OPENROUTER_API_KEY trong .env. Không ghi key vào file kết quả.")
    api_key = typed_key or os.getenv("OPENROUTER_API_KEY", "")
    st.caption("Đã có key" if api_key else "Chưa có key · vẫn xem được phân tích và bằng chứng")
    if st.button("Kiểm tra API"):
        try:
            client = OpenRouterSLM(api_key=api_key, model=model)
            client.check_available()
            if not client.configured:
                st.warning("Model miễn phí còn khả dụng; cần nhập key để suy luận.")
            else:
                value, _ = client.complete_json("Return JSON only: {\"status\":\"ok\"}", {"test": "connection"}, max_tokens=1024)
                st.success("API kết nối thành công" if value.get("status") == "ok" else "API phản hồi thành công")
        except SLMError as exc:
            st.error(str(exc))
    st.markdown("[Tạo API key](https://openrouter.ai/settings/keys)")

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
    st.subheader("Hỏi từ chủ đề đến bài báo, tác giả và cộng đồng")
    st.caption("Ví dụ: Nhóm nào nghiên cứu large language models? · Xu hướng knowledge graphs năm 2025? · "
               "Philip S. Yu nghiên cứu chủ đề nào? · Tìm đường kết nối đồng tác giả giữa hai tên cụ thể.")
    with st.form("question_form"):
        question = st.text_input("Câu hỏi", value="Nhóm nào đang nghiên cứu large language models?")
        left, right = st.columns(2)
        hops = left.slider("Số hop tối đa", 1, 6, 4)
        use_api = right.checkbox("Tổng hợp bằng API miễn phí", value=bool(api_key))
        opt_cols = st.columns(3)
        role_map = {"Mặc định (theo câu hỏi)": None, "Chính (primary)": "primary", "Cross-list": "crosslist_only", "Mọi vai trò": "any_role"}
        selected_role = opt_cols[0].selectbox("Vai trò danh mục", list(role_map))
        tiers_avail = sorted({d.get("tier", "") for d in engine.papers.values() if d.get("tier")})
        selected_tier = opt_cols[1].selectbox("Tầng dữ liệu", ["Mặc định", *tiers_avail])
        include_2026 = opt_cols[2].checkbox("Bao gồm 2026 (một phần)", value=False)
        submit = st.form_submit_button("Phân tích câu hỏi", type="primary")
    if submit:
        if not question.strip():
            st.warning("Nhập câu hỏi để truy xuất bằng chứng.")
        elif use_api and not api_key:
            st.warning("Nhập API key ở thanh bên hoặc bỏ chọn tổng hợp để xem bằng chứng.")
        else:
            with st.spinner("Truy xuất bài báo và đường đi trên đồ thị..."):
                client = OpenRouterSLM(api_key=api_key, model=model) if use_api else None
                ans_res = engine.answer(
                    question, client, max_hops=hops,
                    start_year=year_range[0], end_year=year_range[1],
                    role=role_map[selected_role],
                    tier=None if selected_tier == "Mặc định" else selected_tier,
                    allow_partial_2026=True if include_2026 else None,
                )
                ans_res["kg_sha256"] = graph.graph.get("snapshot_sha256")
                ans_res["experiment_layer_status"] = ans_res.get("experiment_layer_status", engine.experiment_layer_status)
                manifest_file = (OUTPUT / "openalex_manifest.json") if (OUTPUT / "openalex_manifest.json").exists() else (OUTPUT / "category_manifest.json")
                manifest_meta = read_json(manifest_file, {}) if manifest_file.exists() else {}
                ans_res["cohort_manifest_sha256"] = hashlib.sha256(manifest_file.read_bytes()).hexdigest() if manifest_file.exists() else None
                if manifest_meta.get("cache_sha256"):
                    ans_res["openalex_cache_sha256"] = manifest_meta.get("cache_sha256")
                ans_res["_ui_state"] = (str(graph_path), _kg_file_sig, tuple(year_range), selected_role, selected_tier, include_2026, hops, _exp_sig)
                st.session_state["rag_answer"] = ans_res
    answer = st.session_state.get("rag_answer")
    current_ui_state = (str(graph_path), _kg_file_sig, tuple(year_range), selected_role, selected_tier, include_2026, hops, _exp_sig)
    if answer and answer.get("_ui_state") != current_ui_state:
        st.info("Bộ lọc, lớp bằng chứng hoặc snapshot vừa thay đổi; bấm **Phân tích câu hỏi** để làm mới kết quả.")
        answer = None
    if answer:
        count_label = "ứng viên từ khóa" if answer.get("query_plan", {}).get("intent") == "document_discovery" else "bài phù hợp"
        used_years = answer.get("recent_years") or answer.get("filters", {}).get("allowed_years")
        yr_info = " · Kỳ thực tế: " + ", ".join(str(y) for y in used_years) if used_years else ""
        exp_status = answer.get("experiment_layer_status", engine.experiment_layer_status)
        st.caption(f"Chế độ: {answer['mode']} · {answer['matching_papers']} {count_label} · {len(answer['paths'])} đường bằng chứng{yr_info} · Lớp thực nghiệm HTML: {exp_status}")
        if answer.get("partial_2026"):
            st.warning("Cảnh báo phạm vi: năm 2026 chỉ là dữ liệu một phần của corpus.")
        if answer["filters"].get("temporal_rule"):
            st.caption(f"Câu hỏi về hiện tại: dùng giai đoạn {answer['filters']['start_year']}–{answer['filters']['end_year']} trong mẫu.")
        if answer.get("generation") == "extractive_graph_facts":
            st.caption("SLM chọn và sắp xếp các fact đã truy xuất; số liệu, tên thực thể và trích dẫn được hiển thị từ đồ thị.")
        api_cost = answer.get("usage", {}).get("usage", {}).get("cost")
        if api_cost is not None:
            st.caption(f"Chi phí lượt API do OpenRouter báo: {api_cost} USD")
        if answer.get("api_error"):
            st.warning(answer["api_error"])
        st.write(answer["answer"])
        st.download_button("Tải JSON câu trả lời", json.dumps(answer, ensure_ascii=False, indent=2).encode("utf-8"),
                           file_name="graphrag_answer.json", mime="application/json")
        with st.expander("Cách hệ thống xử lý câu hỏi"):
            st.json(answer.get("query_plan", {}))
        st.markdown("**Nguồn bài báo**")
        for source in answer["sources"]:
            with st.expander(f"[{source['id']}] {source['title']} · {source['year']}"):
                st.markdown(f"[Xem trên arXiv]({source['url']})")
                if source.get("work_id"):
                    st.markdown(f"OpenAlex Work: `{source['work_id']}`")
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
                        clean_val = str(raw_val).split("\\mathbf")[0].strip() if "\\mathbf" in str(raw_val) else str(raw_val)
                        meta_tags = " | ".join(x for x in (ev.get("metric"), ev.get("phase")) if x)
                        badge = f" [{meta_tags}]" if meta_tags else ""
                        st.markdown(f"- Event `{ev['event_id']}` ({ver}): **{ev['method_id']} → {ev['dataset_id']}**{badge} · `{anchor}` · giá trị `{clean_val}` · [Mở HTML nguồn]({html_url})")
                for field, text in source["fields"].items():
                    st.text(f"{field}: {text}")
        st.markdown("**Các bước liên kết trên đồ thị**")
        show_paths(graph, answer["paths"])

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
        for source, reference in auto["references"].items():
            for variant, scores in reference["splits"].get("test", {}).items():
                by_source.append({"Nguồn nhãn": source, "Đồ thị": variant, "Bài test": scores["papers_scored"],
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
