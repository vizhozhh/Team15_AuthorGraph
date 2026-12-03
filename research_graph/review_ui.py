"""Prediction-blind annotation UI; only explicit user submissions write human labels."""
import json

from .review import adjudicate, export_gold, load_sample, save_annotation
from .storage import read_json


def annotation_panel(output):
    import streamlit as st
    st.markdown("**Gán nhãn bài đánh giá độc lập**")
    st.caption("Đọc đầy đủ title và abstract, ghi cả khái niệm hệ thống có thể bỏ sót. Mẫu được đóng băng trước dự đoán. "
               "Hai người gán nhãn riêng, sau đó phân xử. Nhãn AI hỗ trợ được ghi riêng.")
    if not (output / "evaluation/paper_sample.jsonl").exists():
        return
    sample = load_sample(output)
    lookup = {r["paper_id"]: r for r in sample}
    pid = st.selectbox("Bài cần gán nhãn", list(lookup),
                       format_func=lambda p: f"{p} · {lookup[p]['year']} · {lookup[p]['split']} · {lookup[p]['fields']['title']}")
    row = lookup[pid]
    for field, value in row["fields"].items():
        st.markdown(f"**{field}**")
        st.write(value)
    st.caption('Mỗi mục: {"name":"random forest","type":"Method","mention":"random forests",'
               '"source_field":"abstract","relation":"USES_METHOD"}. Các type: Topic, Method, Task, Dataset.')
    with st.form("paper_annotation_" + pid):
        name = st.text_input("Tên / ID người gán nhãn")
        role = st.radio("Lượt gán nhãn", ["a", "b"], horizontal=True)
        reviewer = st.selectbox("Cách gán nhãn", ["human", "ai_assisted"])
        raw = st.text_area("Danh sách khái niệm (JSON)", value="[]", height=180)
        complete = st.checkbox("Đã đọc toàn bộ văn bản và gán cả những khái niệm bị bỏ sót")
        submitted = st.form_submit_button("Lưu lượt gán nhãn")
        if submitted:
            try:
                if not complete:
                    raise ValueError("Cần đọc và kiểm tra toàn bộ văn bản trước khi lưu")
                save_annotation(output, row, json.loads(raw), name, role, reviewer)
                st.success("Đã lưu nhãn và nguồn đánh giá")
            except (ValueError, TypeError) as exc:
                st.error(str(exc))
    with st.expander("Phân xử sau hai lượt gán nhãn"):
        records = [read_json(output / "evaluation/annotations" / f"{pid.replace('/', '_')}.{r}.json") for r in ("a", "b")]
        if not all(records):
            st.info("Chưa đủ hai lượt A/B")
        else:
            for record in records:
                st.write({"annotator": record["annotator"], "reviewer_type": record["reviewer_type"], "spans": record["spans"]})
            with st.form("paper_adjudication_" + pid):
                adjudicator = st.text_input("Người phân xử")
                final = st.text_area("Nhãn thống nhất (JSON)", "[]", height=160)
                reviewed = st.checkbox("Đã rà soát bất đồng và kiểm tra nhãn thống nhất với toàn bộ văn bản")
                if st.form_submit_button("Lưu nhãn thống nhất và xuất gold"):
                    try:
                        if not reviewed:
                            raise ValueError("Cần rà soát và xác nhận nhãn thống nhất")
                        adjudicate(output, row, json.loads(final), adjudicator)
                        export_gold(output)
                        st.success("Đã xuất human_gold.jsonl với thông tin hai người và người phân xử")
                    except (ValueError, TypeError) as exc:
                        st.error(str(exc))
    path = output / "evaluation/human_gold.jsonl"
    if path.exists():
        st.download_button("Tải gold đã phân xử", path.read_bytes(), file_name="human_gold.jsonl")
        if st.button("Chấm thực thể và quan hệ trên gold test"):
            from .evaluation import evaluate_gold
            from .knowledge import load_graph
            from .storage import write_json
            try:
                result = evaluate_gold(load_graph(output / "knowledge_graph.json.gz"), path, split="test")
                write_json(output / "gold_evaluation.json", result)
                from .report import write_report
                write_report(output)
                st.json(result)
            except ValueError as exc:
                st.warning(str(exc))
