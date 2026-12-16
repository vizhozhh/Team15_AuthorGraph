"""Paper-scoped hypotheses. Never infer an experiment by joining two independent mentions."""
from hashlib import sha256 as digest
import json
import re

from .common import ROOT, read_jsonl, sha256

STORE = ROOT / "data/semantic"
RELATIONS = {"Dataset": "CANDIDATE_USES_DATASET", "Task": "CANDIDATE_USED_FOR"}
STATUS = "machine_candidate"
LABELS = {"Dataset": "bộ dữ liệu", "Task": "bài toán", "Method": "phương pháp"}


def entity_id(kind, name):
    # Keep punctuation and case, particularly for ambiguous short acronyms.
    return "semantic:" + kind + ":" + digest(name.encode()).hexdigest()[:24]


def validate(row, papers):
    pid, field = row["paper_id"], row["field"]
    if pid not in papers or field not in {"title", "abstract"} or row["status"] != STATUS:
        raise ValueError("Invalid paper, field or review status")
    text = papers[pid][field]
    a, b = row["start"], row["end"]
    if not (0 <= a < b <= len(text) and text[a:b] == row["quote"]
            and digest(text.encode()).hexdigest() == row["text_sha256"]):
        raise ValueError(f"Evidence mismatch: {pid}")
    m, t = row["spans"]
    if (m["kind"] != "Method" or t["kind"] not in RELATIONS or row["relation"] != RELATIONS[t["kind"]]
            or max(m["start"], t["start"]) < min(m["end"], t["end"])):
        raise ValueError(f"Invalid relation: {pid}")
    for e in (m,t):
        i,j = e["start"], e["end"]
        if not (a <= i < j <= b and text[i:j] == e["name"] and e["id"] == entity_id(e["kind"],e["name"])):
            raise ValueError(f"Span mismatch: {pid}")


def load_relations(papers):
    info = json.loads((STORE/"manifest.json").read_text(encoding="utf-8"))
    path = STORE/"relations.jsonl"
    if sha256(path) != info["files"][path.name] or info["focus_manifest"] != sha256(ROOT/"data/focus3155/manifest.json"):
        raise ValueError("Incompatible semantic graph")
    rows = read_jsonl(path)
    seen = set()
    for row in rows:
        validate(row, papers)
        if row["paper_id"] in seen:
            raise ValueError("Duplicate semantic paper")
        seen.add(row["paper_id"])
    return rows


# Require an explicit relation request. Unrecognized named arguments must never
# turn an exact-pair question into a broad search for only one endpoint.
TRIGGER = re.compile(
    r"\b(?:bo du lieu|tap du lieu|dataset|benchmark|(?:bai toan|nhiem vu) .+ (?:ky thuat|phuong phap|mo hinh|thuat toan)|"
    r"(?:dung|su dung|ap dung|thu nghiem|danh gia|huan luyen) .+ (?:tren|cho bai toan)|"
    r"(?:cho|giai) (?:bai toan|nhiem vu)|(?:bai toan|nhiem vu) (?:gi|nao)|phuong phap nao .*(?:cho|giai))\b")
WORDS = set(("co nhung cac bai nao bao nhieu cong trinh nghien cuu tim liet ke hay cho minh toi xin hoi "
             "giup biet thu dung su ap phuong phap mo hinh ky thuat toan tren voi cho de giai quyet nhiem vu "
             "bo tap du lieu dataset benchmark nao gi da duoc khong thu nghiem danh gia kiem chung "
             "nam tai tu den kdd ieee bigdata big data trong la cua lien he giua va qua ung vien "
             "theo ung dung cu the tien huan luyen arxiv").split())
TRANSLATE = {"phat hien cong dong":"community detection", "du doan lien ket":"link prediction",
             "phat hien gian lan":"fraud detection", "phan loai nut":"node classification",
             "phat hien bat thuong":"anomaly detection", "lua chon dac trung":"feature selection",
             "phan loai anh":"image classification", "hoc sau":"deep learning"}


def semantic_answer(chat, question, text, eligible, result):
    from .common import normalise
    from .aliases import query_forms
    if not TRIGGER.search(text):
        return False
    explicit = bool(re.search(r"\b(bo du lieu|tap du lieu|dataset|benchmark|bai toan|nhiem vu)\b",text))
    requested = "Task" if re.search(r"\b(bai toan|nhiem vu)\b",text) else "Dataset"
    needs_eval = re.search(r"\b(danh gia|thu nghiem|kiem thu|kiem chung)\b", text)
    needs_pretrain = "tien huan luyen" in text
    q = text
    for vi, en in TRANSLATE.items():
        q = re.sub(r"\b"+vi+r"\b", en, q)
    for ref in chat.anchor_ids.findall(question):
        matches = chat.paper_ids.get(re.sub(r"v\d+$","",ref.casefold()),set())
        eligible = eligible & matches
        q = q.replace(normalise(ref), " ")
    q = re.sub(r"\b(?:19|20)\d\d\b"," ",q)
    rows = chat.semantic_rows
    hits = []
    for row in rows:
        if row["paper_id"] not in eligible or row["spans"][1]["kind"]!=requested:
            continue
        if requested=="Dataset" and ((needs_eval and row["usage"]!="evaluation")
                                     or (needs_pretrain and row["usage"]!="pretrain")):
            continue
        remain = q
        matched = 0
        for span in sorted(row["spans"],key=lambda e:-len(e["name"])):
            for name in query_forms(span["kind"],span["name"]):
                if not name or name in WORDS:
                    continue
                remain,n = re.subn(r"\b"+re.escape(name)+r"\b"," ",remain)
                if n:
                    matched += 1
                    break
        if not (set(remain.split()) - WORDS) and (matched or explicit):
            hits.append(row)
    # Keep descriptive searches (e.g. "giải bài toán ... khi ...") on BM25/dense.
    if not hits and requested=="Task" and not re.search(
            r"\b(ky thuat|phuong phap|mo hinh|thuat toan|dung|bai toan nao|bai toan gi|nhiem vu nao)\b",text):
        return False
    if not hits and not explicit and not re.search(r"\b(?:bai|cong trinh) (?:bao )?nao (?:su )?dung .+ tren ",text):
        return False
    result.update(intent="semantic_pair", scope="focus3155", semantic_paths=[])
    if not hits:
        result["answer"] = ("Chưa tìm thấy cặp có cùng câu dẫn chứng cho yêu cầu này. "
                            "Lớp ứng viên mới xét tối đa một cặp mỗi bài. Bạn có thể thử tên gốc của phương pháp và bộ dữ liệu.")
        return True
    hits.sort(key=lambda r:(-chat.data.papers[r["paper_id"]]["year"],r["paper_id"]))
    from .reviewed import LABELS
    index = chat.review_evidence
    withheld = [r for r in hits if index[r["paper_id"]]["ai_status"]!="both_support"]
    from .task_paths import pair_attested
    hits = [r for r in hits if index[r["paper_id"]]["ai_status"]=="both_support" and pair_attested(chat,r)]
    result.update(candidate_count=len(hits), withheld_ids=[r["paper_id"] for r in withheld])
    if not hits and not withheld:
        result["answer"] = "Đường dẫn trên đồ thị thiếu cạnh hoặc sai mã bài. Chưa đủ căn cứ trả lời."
        return True
    if not hits:
        result["status"] = "insufficient_evidence"
        lines = []
        for i,r in enumerate(withheld[:5],1):
            meta = index[r["paper_id"]]
            source = dict(chat._source(r["paper_id"],r["quote"]),source_ref=f"S{i}",review=meta)
            result["sources"].append(source)
            lines.append(f'- {LABELS[meta["ai_status"]]} · {source["title"]} [S{i}]')
        result["answer"] = ("Chưa đủ căn cứ xác nhận quan hệ này. Những bài sau cần được kiểm tra lại.\n\n"
                            + "\n".join(lines))
        return True
    result.update(status="answered")
    result["trace"] = ["Tìm bài có cả hai thực thể trong cùng một câu.",
                       "Đối chiếu mã bài, trường nguồn và vị trí của cả hai cụm từ."]
    lines = []
    for i,row in enumerate(hits[:5],1):
        source = dict(chat._source(row["paper_id"],row["quote"]),source_ref=f"S{i}",review=index[row["paper_id"]])
        result["sources"].append(source)
        result["semantic_paths"].append(row)
        m,t = row["spans"]
        verb = "với bộ dữ liệu" if requested=="Dataset" else "cho bài toán"
        if row.get("usage")=="pretrain":
            verb = "và bộ dữ liệu tiền huấn luyện"
        elif row.get("usage")=="evaluation":
            verb = "được đánh giá trên"
        lines.append(f'- **{m["name"]}** {verb} **{t["name"]}** — {source["title"]} ({source["year"]}) [S{i}]')
    intro = f"Tìm được **{len(hits)} bài** có cặp phù hợp."
    if len(hits)>5:
        intro += " Dưới đây là 5 bài gần nhất."
    result["answer"] = (intro+"\n\n"+"\n".join(lines)+"\n\nHai AI cùng ủng hộ các cặp này. Kết quả chưa được người đọc xác nhận. "
                        "Mở phần Kiểm chứng để xem câu gốc và từng bước liên kết.")
    if withheld:
        result["answer"] += f" Còn {len(withheld)} cặp chưa đủ đồng thuận, đã tách khỏi số đếm."
    return True


def validate_mention(r, papers):
    text = papers[r["paper_id"]]["abstract"]
    a,b = r["start"],r["end"]
    i,j = r["match_start"],r["match_end"]
    if not (r["status"]==STATUS and r["kind"] in {"Method","Dataset"} and
            0<=a<=i<j<=b<=len(text) and text[a:b]==r["quote"] and text[i:j]==r["name"]
            and r["id"]==entity_id(r["kind"],r["name"]) and digest(text.encode()).hexdigest()==r["text_sha256"]):
        raise ValueError("Invalid legacy mention")


def load_mentions(papers):
    info = json.loads((STORE/"manifest.json").read_text(encoding="utf-8"))
    path = STORE/"legacy_mentions.jsonl"
    if sha256(path)!=info["files"][path.name]:
        raise ValueError("Invalid mention ledger")
    rows = read_jsonl(path)
    for r in rows:
        validate_mention(r,papers)
    return rows
