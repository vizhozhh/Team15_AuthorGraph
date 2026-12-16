"""Link a task name, traverse typed edges, and attach a source to every step.

CRF co-mentions are isolated from the curated candidate graph. A missing edge in
the latter must never be reconstructed from the question or the raw text.
"""

from collections import defaultdict
from itertools import product
from functools import lru_cache
from hashlib import sha256 as digest
import json
import re

from .aliases import canonical_id, canonical_name, query_forms
from .common import ROOT, normalise, read_jsonl, sha256
from .evidence_graph import authorship_proof, citation_proofs, topic_proof
from .semantic import STORE, TRANSLATE, validate

# Entity names only. Query plans and result IDs do not depend on the task vocabulary.
TASK_NAMES = {
    **TRANSLATE,
    "nen mo hinh": "model compression",
    "suy luan do thi": "graph reasoning",
    "suy luan tren do thi": "graph reasoning",
    "uoc luong luc luong tap hop": "cardinality estimation",
    "uoc luong so phan tu phan biet": "cardinality estimation",
    "uoc luong luc luong": "cardinality estimation",
    "phat hien bot mang xa hoi": "social bot detection",
    "phat hien bot tren mang xa hoi": "social bot detection",
    "phat hien khuyet tat cau": "bridge defect detection",
    "phat hien hu hong cau": "bridge defect detection",
    "lien ket thuc the": "entity linking",
    "hieu anh tai lieu": "document image understanding",
    "hieu hinh anh tai lieu": "document image understanding",
    "nhan dang anh": "image recognition",
    "phat hien doi tuong": "object detection",
    "phat hien vat the": "object detection",
    "du bao giao thong": "traffic forecasting",
    "du bao luu luong giao thong": "traffic forecasting",
    "du doan luu luong giao thong": "traffic forecasting",
    "du bao do tre hang khong": "aviation delay prediction",
    "du doan cham chuyen bay": "aviation delay prediction",
    "phat hien tin gia": "fake news detection",
    "dien khuyet chuoi thoi gian da bien": "multivariate time series imputation",
    "bu khuyet chuoi thoi gian da bien": "multivariate time series imputation",
    "du bao chuoi thoi gian da bien": "multivariate time series forecasting",
    "phan loai chuoi thoi gian da bien": "multivariate time series classification",
    "phan loai chuoi thoi gian": "time series classification",
    "phat hien bat thuong chuoi thoi gian": "time series anomaly detection",
    "phat hien bat thuong trong chuoi thoi gian": "time series anomaly detection",
    "phat hien bat thuong tren chuoi thoi gian": "time series anomaly detection",
    "phan cum do thi": "graph clustering",
    "phan loai do thi": "graph classification",
    "phan loai van ban": "text classification",
    "phan tich cam xuc": "sentiment analysis",
    "nhan dang thuc the co ten": "named entity recognition",
    "trich xuat quan he": "relation extraction",
    "trich xuat thong tin": "information extraction",
    "dich may": "machine translation",
    "sinh van ban": "text generation",
    "tao van ban": "text generation",
    "truy hoi thong tin": "information retrieval",
    "hoi dap": "question answering",
    "hoc chuyen giao": "transfer learning",
    "hoc bieu dien do thi": "graph representation learning",
    "phat hien xam nhap": "intrusion detection",
    "du doan ty le nhap": "ctr prediction",
    "phat hien ung thu phoi": "lung cancer detection",
    "sinh quy dao": "trajectory generation",
    "hoan thien do thi tri thuc": "kg completion",
}
# Vietnamese generally puts a qualifier after the head noun. Compose names from
# the actual node inventory so a new modifier/base combination needs no new rule.
MODIFIERS = {
    "financial": ("tài chính",),
    "robust": ("bền vững", "có tính bền vững"),
    "multivariate": ("đa biến",),
    "real time": ("thời gian thực", "theo thời gian thực"),
    "traffic": ("giao thông",),
    "multimodal": ("đa phương thức",),
    "multilingual": ("đa ngôn ngữ",),
    "causal": ("nhân quả",),
    "industrial": ("công nghiệp",),
    "automatic": ("tự động",),
    "spatiotemporal": ("không gian thời gian",),
    "hierarchical": ("phân cấp",),
}
HEADS = {
    "time series forecasting": ("dự báo chuỗi thời gian", "dự đoán chuỗi thời gian"),
    "image recognition": ("nhận dạng ảnh", "nhận dạng hình ảnh", "nhận diện hình ảnh"),
    "document retrieval": ("truy xuất tài liệu", "truy hồi tài liệu"),
    "time series classification": ("phân loại chuỗi thời gian",),
    "forecasting": ("dự báo",),
    "semantic search": ("tìm kiếm ngữ nghĩa",),
    "image translation": ("dịch hình ảnh",),
    "compliance detection": ("phát hiện tuân thủ",),
}


def translated_forms(label):
    for prefix, modifiers in MODIFIERS.items():
        if label.startswith(prefix + " "):
            head = label[len(prefix) + 1 :]
            for term, m in product(HEADS.get(head, ()), modifiers):
                yield normalise(term + " " + m)


ASK_METHOD = re.compile(
    r"\b(?:ky thuat|giai thuat|bang cach nao|phuong phap|cach tiep can|mo hinh (?:nao|gi)|thuat toan|giai phap|dung gi|dung cach nao|dung cong nghe|huong tiep can|method|technique)\b"
)
AUTHOR = re.compile(
    r"\b(?:nhung ai|nhom nao|ben nao|ai (?:viet|la|da|dung ten)|tac gia nao|tac gia la ai|do ai|nha nghien cuu nao|gom nhung ai)\b"
)
ORG = re.compile(
    r"\b(?:co quan|don vi|truong|to chuc|dai hoc|vien nghien cuu) (?:nao|gi)\b|\b(?:thuoc|den tu) dau\b"
)
TOPIC = re.compile(r"\b(?:chu de|nhan|linh vuc) (?:nao|gi)\b")
CITE = re.compile(r"\b(?:trich dan|dan lai|tham khao)\b")
# Content words left after entity linking indicate an unhandled constraint.
FUNCTION_WORDS = set(
    (
        "cac nhung ai bai bao nghien cuu cong trinh nao gi la lam duoc da do cua mot con trong tren ve o tai vao "
        "voi cho co de khi can thi tu den nam dung su ap danh gia giai quyet chi ra thu nghiem de xuat chon "
        "tac gia nhom dung ten viet thuoc truong dai hoc to chuc co quan don vi vien sau phia nao "
        "noi toi minh ban ban hay giup xin cho biet liet ke tim xem dua neu nhac ky thuat phuong phap "
        "cach tiep can mo hinh thuat toan giai phap huong cong nghe chu de nhan gan linh vuc "
        "nhiem vu dan lai trich tham khao gi theo kdd ieee bigdata big data da "
        "xac nhan nhu the day bang chua paper method technique nen kho lay ket qua nay pham hoa thuong bo nghi muon thuc hien nguoi dau ben hoi the"
    ).split()
)


def intent(text):
    if CITE.search(text):
        if re.search(
            r"\b(?:trich dan|tham khao|dan lai) (?:nhung |cac )?(?:bai(?: bao)?|cong trinh|tai lieu) nao\b",
            text,
        ):
            return "outgoing"
        return "citing_author" if AUTHOR.search(text) else "incoming"
    if ORG.search(text):
        return "org"
    if TOPIC.search(text):
        return "topic"
    if AUTHOR.search(text):
        return "author"
    if ASK_METHOD.search(text):
        return "task"
    return None


@lru_cache(maxsize=1)
def raw_mentions():
    info = json.loads((STORE / "manifest.json").read_text())
    path = STORE / "mentions.jsonl"
    if sha256(path) != info["files"][path.name] or info["focus_manifest"] != sha256(
        ROOT / "data/focus3155/manifest.json"
    ):
        raise ValueError("Invalid NER snapshot")
    return read_jsonl(path)


def task_index(chat):
    """Compile the dictionary from node labels and NER spans, including unseen English task names."""
    names = defaultdict(set)
    known = set()
    for row in chat.semantic_rows:
        span = row["spans"][1]
        if span["kind"] != "Task":
            continue
        label = normalise(canonical_name("Task", span["name"]))
        known.add(label)
        for term in query_forms("Task", span["name"]):
            if len(term.split()) >= 2 or term == label:
                names[term].add(label)
    for r in raw_mentions():
        if r["paper_id"] in chat.data.papers and r["kind"] == "Task":
            label = normalise(canonical_name("Task", r["name"]))
            if 2 <= len(label.split()) <= 9:
                names[label].add(label)
    for term, label in TASK_NAMES.items():
        names[term].add(normalise(canonical_name("Task", label)))
    for label in known:
        for term in translated_forms(label):
            names[term].add(label)
    return names, known


def resolve(chat, question, text):
    kind = intent(text)
    if (
        not kind
        or len(text) > 950
        or re.search(
            r"\b(?:dataset|bo du lieu|benchmark|tong so|bao nhieu|dong tac gia|nhieu nhat|xep hang|top)\b", text
        )
    ):
        return None
    if not re.search(
        r"\b(?:bai toan|nhiem vu|ky thuat|phuong phap|tiep can|mo hinh|thuat toan|giai thuat|ve|nghien cuu|giai phap|dung gi)\b",
        text,
    ):
        return None
    clean = normalise(chat.anchor_ids.sub(" ", question))
    words = clean.split()
    names, _ = chat.task_dictionary
    matches = []
    for i in range(len(words)):
        for j in range(min(i + 10, len(words)), i, -1):
            term = " ".join(words[i:j])
            if term in names:
                matches.append((i, j, names[term]))
                break
    if not matches:
        return None
    i, j, labels = max(matches, key=lambda e: e[1] - e[0])
    if kind in {"author", "org"} and chat._topic(text) and "bai toan" not in text:
        return None
    if len(labels) != 1 or any((b <= i or a >= j) and b - a > 1 for a, b, _ in matches):
        return None
    extra = {w for w in words[:i] + words[j:] if not re.fullmatch(r"(?:19|20|21)\d\d", w)} - FUNCTION_WORDS
    if extra:
        # An unrecognized modifier cannot safely be dropped during lexical fallback.
        if (
            kind == "task"
            and re.search(r"\b(?:ky thuat|phuong phap|thuat toan|giai thuat) (?:gi|nao)\b", text)
            and not chat.anchor_ids.search(question)
        ):
            return next(iter(labels)), "unresolved"
        return None
    return next(iter(labels)), kind


def neighbors(graph, node, relation, direction):
    """Require the matching reverse index entry and identical paper witnesses."""
    for _, other, outward, weight, papers in graph.neighbors(node, {relation}, direction):
        if (relation, node, not outward, weight, papers) in graph.adjacency.get(other, ()):
            yield other, papers


def has_link(graph, pid, relation, target):
    return any(node == target and pid in refs for node, refs in neighbors(graph, pid, relation, "out"))


def pair_attested(chat, row):
    graph = chat.graph_tools.graph
    return all(
        has_link(graph, row["paper_id"], "MENTIONS_" + span["kind"].upper(), canonical_id(span))
        for span in row["spans"]
    )


def span_proof(pid, field, raw, span, start, end):
    if not (
        0 <= start <= span["start"] < span["end"] <= end <= len(raw)
        and raw[span["start"] : span["end"]] == span["name"]
    ):
        raise ValueError("Invalid evidence span")
    return dict(
        kind="semantic",
        paper_id=pid,
        field=field,
        record_id=span.get("id", pid + "#" + field),
        text=raw[start:end],
        start=start,
        end=end,
        match=span["name"],
        match_start=span["start"],
        match_end=span["end"],
    )


def path_edge(left, right, relation, pid, proofs, reverse=False):
    return dict(left=left, right=right, relation=relation, paper_id=pid, proofs=proofs, reverse=reverse)


def reviewed_starts(chat, label, eligible, anchor="task"):
    slot = {"task": 1, "method": 0}[anchor]
    relation = "MENTIONS_" + anchor.upper()
    graph = chat.graph_tools.graph
    for task, name in graph.labels.items():
        if not task.startswith(f"semantic:{anchor.title()}:") or normalise(name) != label:
            continue
        for pid, refs in neighbors(graph, task, relation, "in"):
            if pid not in eligible or pid not in refs:
                continue
            row = chat.task_records.get(pid)
            if (
                not row
                or canonical_id(row["spans"][slot]) != task
                or chat.review_evidence[pid]["ai_status"] != "both_support"
            ):
                continue
            validate(row, chat.data.papers)
            raw = chat.data.papers[pid][row["field"]]
            span = row["spans"][slot]
            proof = span_proof(pid, row["field"], raw, span, row["start"], row["end"])
            yield pid, path_edge(task, pid, relation, pid, [proof], True), row


def continue_walk(chat, kind, pid, row):
    graph = chat.graph_tools.graph
    d = chat.data
    if kind == "task":
        m = row["spans"][0]
        for mid, refs in neighbors(graph, pid, "MENTIONS_METHOD", "out"):
            if mid == canonical_id(m) and pid in refs:
                raw = d.papers[pid][row["field"]]
                proof = span_proof(pid, row["field"], raw, m, row["start"], row["end"])
                proof["candidate_relation"] = row["relation"]
                yield [path_edge(pid, mid, "MENTIONS_METHOD", pid, [proof])], m["name"]
    elif kind == "topic":
        for topic, refs in neighbors(graph, pid, "HAS_TOPIC", "out"):
            if pid in refs and (pid, topic) in d.topic_evidence:
                yield [path_edge(pid, topic, "HAS_TOPIC", pid, [topic_proof(d, pid, topic)])], topic
    elif kind in {"author", "org"}:
        for author, step in writers(graph, d, pid):
            if kind == "author":
                yield [step], d.names[author]
            else:
                for org, refs in neighbors(graph, author, "AFFILIATED_WITH", "out"):
                    if pid in refs and author in d.affiliations.get((pid, org), ()):
                        yield (
                            [
                                step,
                                path_edge(
                                    author, org, "AFFILIATED_WITH", pid, [authorship_proof(d, pid, author, org)]
                                ),
                            ],
                            d.organizations[org],
                        )
    else:
        incoming = kind != "outgoing"
        for other, refs in neighbors(graph, pid, "CITES", "in" if incoming else "out"):
            src, dst = (other, pid) if incoming else (pid, other)
            event = d.citation_events.get((src, dst))
            if src not in refs or not event or (event["citing_paper"], event["cited_paper"]) != (src, dst):
                continue
            proofs = citation_proofs(event)
            if not proofs:
                continue
            step = path_edge(pid, other, "CITES", src, proofs, incoming)
            if kind == "citing_author":
                for author, byline in writers(graph, d, other):
                    yield [step, byline], d.names[author]
            else:
                yield [step], d.papers[other]["title"]


def writers(graph, data, pid):
    for a, refs in neighbors(graph, pid, "AUTHORED", "in"):
        if pid in refs and (pid, a) in data.authorship_evidence and a in data.byline[pid]:
            yield a, path_edge(pid, a, "AUTHORED", pid, [authorship_proof(data, pid, a)], True)


# Tentative co-mentions only. Never add these edges to RelationGraph or to Neo4j.
ACTION = re.compile(
    r"\b(?:we (?:propose|present|introduce|develop|evaluate|use|apply|train)|we focus on evaluating|our (?:method|model|approach)|(?:verify|demonstrate) the effectiveness of)\b",
    re.I,
)
NEGATED = re.compile(
    r"\b(?:do(?:es)? not|not (?:used|applied|suited)|unlike|without using|failed to|previous work|prior work)\b",
    re.I,
)


def text_candidates(chat, label, eligible):
    sentences = defaultdict(list)
    for r in raw_mentions():
        pid = r["paper_id"]
        if pid in eligible and r["kind"] in {"Task", "Method"} and r["field"] == "abstract":
            sentences[pid, r["sentence_start"], r["sentence_end"]].append(r)
    candidates = {}
    for (pid, a, b), spans in sentences.items():
        tasks = [
            r for r in spans if r["kind"] == "Task" and normalise(canonical_name("Task", r["name"])) == label
        ]
        if not tasks or pid in chat.task_records and chat.review_evidence[pid]["ai_status"] != "both_support":
            continue
        raw = chat.data.papers[pid]["abstract"]
        sentence = raw[a:b]
        if not ACTION.search(sentence) or NEGATED.search(sentence):
            continue
        t = tasks[0]
        for m in spans:
            if m["kind"] != "Method" or m["confidence"] < 0.55 or normalise(m["name"]) == label:
                continue
            if max(t["start"], m["start"]) < min(t["end"], m["end"]):
                continue
            # Two stages in an enumeration, an input feature, or a competing
            # baseline don't establish that a method addresses the task.
            first, second = sorted((t, m), key=lambda x: x["start"])
            between = raw[first["end"] : second["start"]]
            if re.search(
                r"\b(?:compared (?:to|with)|versus|linking|such as|including|by exploiting|rather than|namely)\b|\be\.g\.",
                between,
                re.I,
            ):
                continue
            if not re.search(
                r"\b(?:for|to|on|address(?:es|ing)?|solv(?:e|es|ing)|using|with|via|apply|propose|present|introduce|evaluate|treats)\b",
                between,
                re.I,
            ):
                continue
            if any(x["text_sha256"] != digest(raw.encode()).hexdigest() for x in (m, t)):
                raise ValueError("Wrong CRF source")
            named = bool(re.search(r"(?:called|named|coined|effectiveness of)\s*$", raw[a : m["start"]], re.I))
            score = (named, m["confidence"] + t["confidence"], -m["start"])
            if pid in candidates and candidates[pid][0] >= score:
                continue
            pt, pm = [span_proof(pid, "abstract", raw, s, a, b) for s in (t, m)]
            steps = [
                path_edge(canonical_id(t), pid, "MENTIONS_TASK", pid, [pt], True),
                path_edge(pid, canonical_id(m), "MENTIONS_METHOD", pid, [pm]),
            ]
            candidates[pid] = (score, steps, m["name"])
    for pid, (_, steps, name) in candidates.items():
        yield pid, steps, name


def answer(chat, question, text, eligible, result):
    query = resolve(chat, question, text)
    if not query:
        return False
    label, kind = query
    if kind == "unresolved":
        result.update(
            intent="task_walk",
            walks=[],
            answer=f"Nhận ra bài toán «{label}», nhưng chưa xác định được đầy đủ điều kiện để chọn bài làm bằng chứng.",
        )
        return True
    for ref in chat.anchor_ids.findall(question):
        eligible = eligible & chat.paper_ids.get(re.sub(r"v\d+$", "", ref.rstrip(".,;?!)").casefold()), set())
    known = label in chat.task_dictionary[1]
    result.update(
        intent="task_walk",
        task_label=label,
        walk_kind=kind,
        walks=[],
        basis="relation_graph" if known else "crf_sentence",
    )
    if known:
        found = [
            (pid, [start, *rest], name)
            for pid, start, row in reviewed_starts(chat, label, eligible)
            for rest, name in continue_walk(chat, kind, pid, row)
        ]
    else:
        found = list(text_candidates(chat, label, eligible)) if kind == "task" else []
    return render_walks(chat, result, label, kind, found, known)


def render_walks(chat, result, label, kind, found, known=True, bridge=None):
    if not found:
        result["answer"] = f"Chưa tìm thấy đường dẫn đủ bằng chứng cho «{label}» với các điều kiện đã hỏi."
        return True
    d = chat.data
    found.sort(key=lambda x: (-d.papers[x[0]]["year"], x[0], x[1][1]["right"], x[2]))
    refs = {}

    def cite(pid, proof=None):
        if pid not in refs:
            source = dict(chat._source(pid, proof["text"] if proof else None), source_ref=f"S{len(refs) + 1}")
            if proof and known:
                source["review"] = chat.review_evidence[pid]
            refs[pid] = source
        return refs[pid]["source_ref"]

    lines = defaultdict(list)
    for pid, steps, name in found[:60]:
        ref = cite(pid, steps[0]["proofs"][0])
        other = steps[1]["right"] if steps[1]["relation"] == "CITES" else None
        if other:
            cite(other)
        lines[pid, other].append(name)
        via = [cite(other)] if other and len(steps) > 2 else []
        if steps[-1]["relation"] == "AFFILIATED_WITH":
            via.append(d.names[steps[-1]["left"]])
        result["walks"].append(dict(label=" · ".join([ref, *via, name]), edges=steps))
    result.update(sources=list(refs.values()), status="answered", walk_count=len(found))
    result["trace"] = [
        " → ".join(("← " if e["reverse"] else "") + e["relation"] for e in result["walks"][0]["edges"])
    ]
    title = {
        "task": "Phương pháp",
        "org": "Cơ quan ghi trên bài",
        "topic": "Chủ đề được gắn",
        "author": "Tác giả",
        "incoming": "Bài trích dẫn công trình gốc",
        "outgoing": "Tài liệu công trình gốc trích dẫn",
        "citing_author": "Tác giả của bài trích dẫn",
    }[kind]
    if bridge and kind not in {"incoming", "outgoing"}:
        title += " của " + ("bài trích dẫn" if bridge == "incoming" else "tài liệu được trích dẫn")
    intro = f"**{title}** · {label}"
    if not known:
        intro += "\n\nChỉ tìm thấy các tên cùng xuất hiện trong một câu. Cần đọc lại để xác nhận cách sử dụng."
    bullets = []
    for (pid, other), names in lines.items():
        items = ", ".join(sorted(set(names)))
        paper = d.papers[pid]
        key = f"«{paper['title']}» [{cite(pid)}]"
        if not other:
            bullets.append(f"- **{items}** · {key}")
        elif bridge and kind not in {"incoming", "outgoing"}:
            related = f"«{d.papers[other]['title']}» [{cite(other)}]"
            citing, cited = (related, key) if bridge == "incoming" else (key, related)
            bullets.append(
                f"- **{items}** · {related}. {citing if bridge == 'outgoing' else 'Bài này'} trích dẫn {cited if bridge == 'incoming' else 'tài liệu này'}."
            )
        elif kind == "outgoing":
            bullets.append(f"- {key} trích dẫn «{items}» [{cite(other)}].")
        else:
            who = f"**{items}** viết bài " if kind == "citing_author" else ""
            bullets.append(f"- {who}«{d.papers[other]['title']}» [{cite(other)}] trích dẫn {key}.")
    note = (
        "Liên kết ngữ nghĩa được hai lượt AI cùng ủng hộ, chưa được người đọc xác nhận."
        if known
        else "Đây là gợi ý từ mô hình nhận diện thực thể, chưa có cặp được duyệt trên đồ thị."
    )
    if len(found) > 60:
        note += f" Hiển thị 60/{len(found)} đường."
    result["answer"] = intro + "\n\n" + "\n".join(bullets) + "\n\n" + note
    if kind == "task" and known:
        result.update(intent="semantic_pair", candidate_count=len(found))
    return True
