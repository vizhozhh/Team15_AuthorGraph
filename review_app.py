"""Run locally with streamlit run review_app.py."""
from contextlib import closing
import json
import os
from pathlib import Path
import sys

import streamlit as st

sys.path.insert(0,str(Path(__file__).resolve().parent/"src"))
from research_atlas.common import ROOT
from research_atlas.review import PROMPTS, tasks, connect, votes, verdict, submit, summary

st.set_page_config(page_title="Chấm dữ liệu · Research Atlas", layout="centered")
st.title("Kiểm tra bằng chứng nghiên cứu")
st.caption("Hai người đọc độc lập. Nếu khác kết luận, người thứ ba phân xử. "
           "Chỉ lưu phiếu đã có căn cứ. Có thể bỏ qua ca thiếu nguồn.")
items = tasks()
path = Path(os.getenv("RA_REVIEW_DB") or ROOT/".local_review/votes.sqlite")
with closing(connect(path)) as db:
    records = votes(db)
stats = summary(items,records)
st.progress(stats["finalized"]/len(items),text=f'Đã chốt {stats["finalized"]}/{len(items)} phiếu')
with st.expander("Tiến độ và độ đồng thuận"):
    st.dataframe([{"Tập":k,**v} for k,v in stats["groups"].items()],hide_index=True)
    st.download_button("Tải báo cáo tổng hợp",json.dumps(stats,indent=2),"review_summary.json")
user = st.text_input("Mã người chấm",help="Dùng một mã cố định, riêng cho từng người.").strip().casefold()
names = dict(semantic="Phương pháp và dữ liệu",relations="14 loại quan hệ",topic="Phạm vi chủ đề",
             identity="Định danh",bridges="Cầu nối")
group = st.selectbox("Tập kiểm tra",list(names),format_func=names.get)
if not user:
    st.stop()
available = [i for i in items if i["task"]==group and verdict(records[i["id"]]) is None
             and all(r["user"]!=user for r in records[i["id"]])]
if not available:
    st.info("Bạn đã chấm hết các phiếu còn mở của tập này.")
    st.stop()
index = st.selectbox("Phiếu cần chấm",range(len(available)),format_func=lambda n: f"{n+1} / {len(available)}")
item = available[index]
data = item["evidence"]
if len(records[item["id"]])==2:
    st.warning("Cần phân xử. Hai kết luận đầu khác nhau.")
    for r in records[item["id"]]:
        st.text(("Đúng" if r["label"] else "Sai")+" · "+r["reason"])
st.subheader(PROMPTS[group])
if group=="semantic":
    st.write(data["title"])
    st.text(f'{data["method"]}  →  {data["target"]} ({data["target_type"]})')
    st.text(data["quote"])
else:
    st.json(data)
ids = data.get("paper_ids",[]) or [data.get("paper_id","")]
for pid in ids:
    if pid.startswith("paper:arxiv:"):
        st.link_button(pid,"https://arxiv.org/abs/"+pid.split(":")[-1])
    elif pid.startswith("paper:openalex:"):
        st.link_button(pid,"https://openalex.org/"+pid.split(":")[-1])
with st.form("vote_"+user+item["id"]):
    label = st.radio("Kết luận",["Đúng","Sai"],index=None,horizontal=True)
    reason = st.text_area("Lý do và nguồn đã đối chiếu")
    if st.form_submit_button("Lưu phiếu",type="primary"):
        if not label:
            st.error("Hãy chọn kết luận.")
        else:
            try:
                with closing(connect(path)) as db:
                    submit(db,item["id"],user,int(label=="Đúng"),reason)
            except ValueError as ex:
                st.error(str(ex))
            else:
                st.rerun()
