"""Local independent judgments. A different reviewer resolves disagreements."""
from collections import defaultdict
from hashlib import sha256 as digest
import json
import sqlite3

from .common import ROOT, read_jsonl, sha256
from .semantic import load_relations

PROMPTS = {
    "relations": "Cạnh có đúng hai đầu mút, loại, chiều và trọng số theo nguồn không?",
    "identity": "Các định danh và bài báo có thực sự thuộc cùng một tác giả không?",
    "bridges": "Định danh và các liên kết tạo cầu nối của tác giả này có đúng không?",
    "topic": "Bài có thuộc phạm vi khai phá, phân tích dữ liệu lớn hoặc khoa học dữ liệu không?",
    "semantic": "Câu gốc có nêu đúng phương pháp, đối tượng và mối liên hệ được đề xuất không?",
}
REVIEW = ROOT/"evaluation/review"


def tasks():
    items = []
    for group,info in json.loads((REVIEW/"manifest.json").read_text(encoding="utf-8")).items():
        path = REVIEW/(group+".jsonl")
        if sha256(path)!=info["sha256"]:
            raise ValueError("Review sample changed")
        items.extend(read_jsonl(path))
    papers = {p["paperId"]:p for p in read_jsonl(ROOT/"data/focus3155/papers.jsonl")}
    for r in load_relations(papers):
        m,t = r["spans"]
        evidence = dict(paper_id=r["paper_id"], title=papers[r["paper_id"]]["title"], quote=r["quote"],
                        method=m["name"], target=t["name"], target_type=t["kind"])
        key = digest(json.dumps(evidence, sort_keys=True).encode()).hexdigest()
        items.append(dict(id="semantic:"+key,task="semantic",evidence=evidence))
    return items


def connect(path):
    path.parent.mkdir(parents=True,exist_ok=True)
    db = sqlite3.connect(path)
    db.execute("""CREATE TABLE IF NOT EXISTS votes (
        item TEXT, reviewer TEXT, label INTEGER CHECK(label IN (0,1)), reason TEXT,
        created TEXT DEFAULT CURRENT_TIMESTAMP, PRIMARY KEY(item,reviewer))""")
    return db


def votes(db):
    records = defaultdict(list)
    for item, user, label, reason in db.execute("SELECT item,reviewer,label,reason FROM votes ORDER BY rowid"):
        records[item].append(dict(user=user,label=label,reason=reason))
    return records


def verdict(records):
    if len(records)<2:
        return None
    if records[0]["label"]==records[1]["label"]:
        return records[0]["label"]
    return records[2]["label"] if len(records)==3 else None


def submit(db,item,user,value,reason):
    user = user.strip().casefold()
    if not user or not reason.strip() or value not in (0,1):
        raise ValueError("Cần mã người chấm, quyết định và lý do.")
    with db:
        db.execute("BEGIN IMMEDIATE")
        records = votes(db)[item]
        if verdict(records) is not None or any(r["user"]==user for r in records):
            raise ValueError("Phiếu đã chốt hoặc bạn đã chấm phiếu này.")
        db.execute("INSERT INTO votes(item,reviewer,label,reason) VALUES(?,?,?,?)",
                   (item,user,value,reason.strip()))


def summary(items, records):
    groups = defaultdict(list)
    for item in items:
        key = item["task"]
        if key=="relations":
            key += "/"+item["evidence"]["relation"]
        if key=="semantic":
            key += "/"+item["evidence"]["target_type"]
        groups[key].append(records.get(item["id"],[]))
    result = {}
    for key,rows in groups.items():
        paired = [r for r in rows if len(r)>=2]
        done = [v for r in rows if (v:=verdict(r)) is not None]
        n = len(paired)
        kappa = agreement = None
        if n:
            agreement = sum(r[0]["label"]==r[1]["label"] for r in paired)/n
            a,b = [sum(r[i]["label"] for r in paired)/n for i in range(2)]
            expected = a*b+(1-a)*(1-b)
            if expected<1:
                kappa = round((agreement-expected)/(1-expected),4)
        result[key]=dict(total=len(rows), votes=sum(map(len,rows)), paired=n,
                         awaiting_adjudication=sum(verdict(r) is None for r in paired), finalized=len(done),
                         accepted=sum(done), positive_fraction=sum(done)/len(done) if done else None,
                         agreement=agreement, cohen_kappa=kappa)
    return dict(human_annotations_completed=bool(items) and all(g["total"]==g["finalized"] for g in result.values()),
                total=len(items),finalized=sum(g["finalized"] for g in result.values()),groups=result)
