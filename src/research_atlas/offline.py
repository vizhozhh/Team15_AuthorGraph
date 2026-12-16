"""Small deterministic routes that work without embeddings, model or network."""

from collections import defaultdict
from difflib import SequenceMatcher
from functools import lru_cache
import re
from .common import normalise, vn_number
from .verification import authors, verified

PUBLICATIONS = re.compile(
    r"\b(?:tac gia|nha nghien cuu|cong bo|xuat ban|bai bao|cong trinh|bao nhieu bai|may bai|bai (?:nao|cua)|viet bai|so bai|liet ke.*bai)\b"
)
ENTITY = re.compile(r"\b(?:tac gia|nha nghien cuu|co quan|to chuc|don vi|vien nghien cuu)\b")
TOTAL = re.compile(r"\b(?:bao nhieu|may|tong so|so luong|dem|tong cong)\b")
PEAK = re.compile(
    r"\b(?:nam (?:nao|gi)|nam co|nam dat|nam xuat ban nao)\b.*\b(?:nhieu nhat|nhieu (?:bai|cong trinh|cong bo)(?: bao)?(?: duoc cong bo)? nhat|cao nhat|lon nhat|dinh)\b|\b(?:nhieu|cao) nhat.*nam nao\b"
)
TOPICS = re.compile(
    r"\b(?:tap trung|chu yeu|noi bat|pho bien|nhieu nhat|dan dau|quan tam nhat|hang dau|nhieu bai nhat|top|xep hang|chu dao)\b"
)
SUBJECT = re.compile(r"\b(?:chu de|huong nghien cuu|linh vuc|mang nghien cuu)\b")
TASK = re.compile(
    r"\b(?:sequential decision making|(?:bai toan )?(?:ra )?quyet dinh (?:theo chuoi|tuan tu|lien tiep))\b"
)
TECHNIQUE = re.compile(
    r"\b(?:ky thuat|phuong phap|mo hinh|thuat toan|cach tiep can|dung gi|dung cach nao|giai phap|methods?|techniques?)\b"
)
STOP = set(
    "ong ba anh chi giao su tien si bai bao cong trinh tac gia nha nghien cuu viet cua nao cho toi minh biet trong tap kho du lieu co da nam voi nay ve bao nhieu tong so may va hay nhung cac chu de tim giup thuoc ben lam tu den tai la ai gi the nao".split()
)


def canonical(group):
    if len(group) < 2:
        return group
    profiles = authors()["profiles"]
    members = [profiles.get(i, {}) for i in group]
    if all(p.get("status") == "linked" and not p["review"] for p in members):
        codes = {tuple(p["orcid_ids"]) for p in members}
        targets = {tuple(p["profile_ids"]) for p in members}
        if len(codes) == len(targets) == 1 and len(next(iter(codes))) == 1:
            return next(iter(targets))
    return group


@lru_cache(maxsize=4)
def surname_index(index):
    by_surname = defaultdict(list)
    for alias, ids in index.aliases.items():
        if 2 <= len(alias) <= 5 and len(alias[-1]) >= 2:
            by_surname[alias[-1]].append((alias, tuple(sorted(ids))))
    return by_surname


def fuzzy_author(chat, text):
    if not PUBLICATIONS.search(text) or re.search(
        r"\b(?:viet chung|dong tac gia|hai tac gia|nhom|trich dan)\b", text
    ):
        return []
    words = text.split()
    candidates = {}
    for j, surname in enumerate(words):
        if surname in STOP:
            continue
        for alias, group in surname_index(chat.authors).get(surname, ()):
            for first in range(max(0, j - 4), j):
                given = words[first:j]
                if len(given[0]) < 3 or any(w in STOP or not w.isalpha() for w in given):
                    continue
                # Middle initials, when present, must agree. Require an exact surname.
                if len(given) > 1 and [s[0] for s in given[1:]] != [s[0] for s in alias[1:-1]]:
                    continue
                left, right = "".join(given), "".join(alias[:-1])
                if len(given) == 1 and len(alias) > 2 and all(len(w) == 1 for w in alias[1:-1]):
                    right = alias[0]
                if left.startswith("f") and right.startswith("ph"):
                    left = "ph" + left[1:]
                first_score = SequenceMatcher(None, left, right).ratio()
                score = SequenceMatcher(None, left + surname, right + surname).ratio()
                if first_score < 0.72 or score < 0.79 or (min(len(left), len(right)) < 5 and first_score < 0.9):
                    continue
                if len(left) + len(surname) < 7:
                    continue
                key = canonical(group)
                candidates[key] = max(candidates.get(key, 0), score)
    ranked = sorted(candidates, key=lambda g: (-candidates[g], g))
    if not ranked:
        return []
    best = candidates[ranked[0]]
    near = [g for g in ranked if best - candidates[g] < 0.055]
    return [tuple(dict.fromkeys(i for group in near for i in group))]


def global_kind(text):
    if re.search(
        r"\b(?:dong tac gia|nhom|cum|tac gia nao|co quan nao|to chuc nao|ai viet|trich dan|tang|giam|xu huong|ho con|nhom do)\b",
        text,
    ):
        return None
    if PEAK.search(text) and re.search(r"\b(?:bai|cong bo|cong trinh|xuat ban)\b", text):
        return "peak"
    if (
        TOTAL.search(text)
        and ENTITY.search(text)
        and not re.search(r"\b(?:bao nhieu|may|so luong) (?:bai|cong trinh)\b", text)
    ):
        return "entities"
    if (
        SUBJECT.search(text)
        and not ENTITY.search(text)
        and (
            TOPICS.search(text)
            or re.search(r"\b(?:kho|tap du lieu|toan bo|toan mang|cac bai|nam \d{4}|kdd|ieee)\b", text)
            and re.search(r"\b(?:nao|gi)\b", text)
        )
    ):
        return "topics"
    return None


def immediate(chat, q):
    text = normalise(q)
    if TECHNIQUE.search(text) and (TASK.search(text) or "bai toan" in text):
        return True
    if global_kind(text):
        return True
    if PUBLICATIONS.search(text) and not re.search(
        r"\b(?:dong tac gia|hop tac|cong tac|viet chung|trich dan|cung ai|co quan|to chuc|duong di)\b", text
    ):
        return len(chat.authors.matches(text) or fuzzy_author(chat, text)) == 1
    return False


def global_answer(chat, q, text, result, start, end, venue):
    kind = global_kind(text)
    if (
        not kind
        or chat.authors.matches(text, named_surface=q)
        or chat.organizations.matches(text, original=q)
        or chat._paper_mentions(q, text)
    ):
        return False
    topic = chat._topic(text)
    if kind == "topics" and topic:
        return False
    if kind == "entities" and re.search(
        r"\b(?:viet chung|cung viet|tung viet voi|cong tac voi|dong nghiep|thuoc truong)\b", text
    ):
        return False
    ids = chat._eligible(start, end, venue)
    if topic:
        ids = {p for p in ids if topic in chat.data.paper_topics[p]}
    when = (
        f"năm {start}"
        if start == end and start
        else " ".join(filter(None, [f"từ năm {start}" if start else "", f"đến năm {end}" if end else ""]))
    )
    scope = " · ".join(filter(None, [venue, when, topic]))
    if not ids:
        result.update(intent="global", answer="Không có bài khớp điều kiện " + scope + ".")
        return True
    if kind == "topics":
        limit = re.search(r"\btop ([1-8])\b", text)
        chat._rank_topics(result, venue, start, end, int(limit[1]) if limit else 3)
        if result["rows"]:
            lead = scope[:1].upper() + scope[1:] + ", " if scope else ""
            result["answer"] = (
                lead + f"{vn_number(len(ids))} bài có các chủ đề nổi bật sau. Một bài có thể gắn nhiều chủ đề."
            )
        return True
    if kind == "peak":
        years = defaultdict(set)
        for p in ids:
            years[chat.data.papers[p]["year"]].add(p)
        peak = max(map(len, years.values()))
        winners = sorted(y for y in years if len(years[y]) == peak)
        result.update(
            intent="year_peak",
            table={"rows": [{"Năm": str(y), "Bài báo": len(years[y])} for y in sorted(years)]},
        )
        answer = (
            f"Năm {' và '.join(map(str, winners))} có nhiều bài nhất với **{vn_number(peak)} bài**"
            + (" mỗi năm" if len(winners) > 1 else "")
            + "."
        )
        if scope:
            answer += " Điều kiện lọc gồm " + scope + "."
        chat._list(
            result,
            set.union(*(years[y] for y in winners)),
            3,
            answer,
            "",
            checks=[
                "Nhóm theo năm công bố trong dữ liệu.",
                "Đếm các mã bài khác nhau và giữ tất cả năm đồng hạng.",
            ],
        )
        return True
    metrics = {}
    if re.search(r"\b(?:tac gia|nha nghien cuu)\b", text):
        metrics["hồ sơ tác giả"] = len({a for p in ids for a in chat.data.byline[p]})
    if re.search(r"\b(?:co quan|to chuc|don vi|vien nghien cuu)\b", text):
        metrics["cơ quan"] = len({a for p in ids for a in chat.data.paper_orgs[p]})
    label = " và ".join(f"**{vn_number(n)} {name}**" for name, n in metrics.items())
    result.update(
        intent="corpus_entities",
        metrics=metrics,
        status="answered",
        answer=f"{vn_number(len(ids))} bài" + (" thuộc " + scope if scope else "") + " ghi nhận " + label + ".",
    )
    if "hồ sơ tác giả" in metrics:
        result["answer"] += " Mỗi ID tác giả gốc được đếm một lần."
    if "cơ quan" in metrics and not scope:
        parents = verified("data/social/registry.json")["extra"]
        n = len(parents)
        result["answer"] += (
            f" Tính thêm {n} tổ chức cấp trên trong danh mục ROR, đồ thị có {vn_number(metrics['cơ quan'] + n)} nút tổ chức."
        )
    result["trace"] = [
        "Lọc các bài theo câu hỏi.",
        "Lấy ID phân biệt trên AUTHORED và AFFILIATED_WITH theo mã bài.",
    ]
    return True


# Phrase-level evidence, not a new semantic edge in the published graph.
DECISION = re.compile(r"\bsequential[\s-]+decision[\s-]+making\b", re.I)
# Extract the method from the authors' own action verbs. Preserve the sentence for each leg.
RULES = [
    r"(?:employs|uses|applies) ([a-z -]{0,40}?(?:reinforcement learning|imitation learning|bayesian optimization))\b",
    r"we propose (?:a novel )?([a-z -]{1,55}?(?:reinforcement learning|imitation learning|bayesian optimization))\b",
    r"(?:algorithm|model|method|framework) (?:called|named) ([\w-]+)",
    r"we propose ([a-z][\w-]*(?: [a-z][\w-]*){0,4}) \([\w-]+\),",
    r"we introduce ([\w-]+), (?:a|an) ",
    r"from a ([a-z -]{3,42}?) perspective, we address",
    r"we consider the (imitation of [a-z-]+ demonstrations)",
]
TRANSLATIONS = {
    "reinforcement learning": "học tăng cường",
    "memory augmented context aware reinforcement learning": "học tăng cường có bộ nhớ và ngữ cảnh",
    "selective reinitialization": "khởi tạo lại có chọn lọc",
    "bayesian optimization": "tối ưu Bayes",
    "imitation of sub optimal demonstrations": "học bắt chước từ ví dụ chưa tối ưu",
}


def quote(pid, abstract, match, group=0):
    start, end = match.span(group)
    left = abstract.rfind(". ", 0, start) + 2
    if left == 1:
        left = 0
    right = abstract.find(". ", end)
    right = len(abstract) if right < 0 else right + 1
    return dict(
        kind="semantic",
        paper_id=pid,
        field="abstract",
        record_id=pid + "#abstract",
        text=abstract[left:right],
        start=left,
        end=right,
        match=match[group],
        match_start=start,
        match_end=end,
    )


def methods(chat, question, text, ids, result):
    if not TASK.search(text) or not TECHNIQUE.search(text):
        return False
    if re.search(r"\b(?:dataset|bo du lieu|danh gia tren)\b", text):
        return False
    for ref in chat.anchor_ids.findall(question):
        ids = ids & chat.paper_ids.get(re.sub(r"v\d+$", "", ref.casefold()), set())
    hits = []
    candidates = 0
    for pid in chat._newest(ids):
        abstract = chat.data.papers[pid].get("abstract") or ""
        task = DECISION.search(abstract)
        if not task:
            continue
        candidates += 1
        for rank, pattern in enumerate(RULES):
            match = re.search(pattern, abstract, re.I)
            if match:
                label = TRANSLATIONS.get(normalise(match[1]), "")
                hits.append((rank, pid, label, quote(pid, abstract, task), quote(pid, abstract, match, 1)))
                break
    result.update(intent="task_methods", task_paths=[], mention_count=candidates)
    if not hits:
        result["answer"] = (
            "Chưa có đủ bằng chứng về kỹ thuật cho bài toán ra quyết định tuần tự trong các bài phù hợp."
        )
        return True
    lines = []
    for index, (_, pid, label, task, method) in enumerate(sorted(hits), 1):
        source = dict(chat._source(pid, method["text"]), source_ref=f"S{index}")
        result["sources"].append(source)
        same = task["start"] == method["start"] and task["end"] == method["end"]
        result["task_paths"].append(dict(task=task, method=method, paper_id=pid, same_sentence=same))
        meaning = f" ({label})" if label else ""
        qualifier = "Cùng câu" if same else "Cùng tóm tắt"
        lines.append(
            f"- **{method['match']}**{meaning} · {source['title']} ({source['year']}) · {qualifier} [S{index}]"
        )
    intro = f"Trong {candidates} bài nhắc đến ra quyết định tuần tự, {len(hits)} bài có đoạn mô tả kỹ thuật liên quan."
    result.update(
        status="answered",
        answer=intro
        + "\n\n"
        + "\n".join(lines)
        + "\n\nMở từng nguồn để kiểm tra bài toán và kỹ thuật trong cùng tóm tắt. Một số bài chỉ nêu bài toán ở phần bối cảnh.",
        trace=[
            "Tìm cụm sequential decision-making trong tóm tắt.",
            "Đối chiếu cách tác giả mô tả phương pháp trong chính bài đó.",
        ],
    )
    return True
