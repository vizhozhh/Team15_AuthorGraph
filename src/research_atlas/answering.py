"""Compose short answers from source-bound facts and ordered graph witnesses."""
import json
import re

from .lexical import tokens
from .slm import SLMError
from .common import normalise
from .dense import DenseUnavailable

EXCERPT_LIMIT = 560
CHOICE_LIMIT = 4
MAX_SPANS = 18
CHOICE_MARGIN = .025
SENTENCE_BREAK = re.compile(r"(?<!\bet al\.)(?<!\be\.g\.)(?<!\bi\.e\.)(?<=[.!?])\s+(?=[A-Z0-9“‘(])", re.I)
PASSAGE_TERMS = {
    "huan luyen truoc": ("pretrain", "pre train", "pre training", "pretrained"),
    "gia lap": ("synthetic", "simulated", "simulation"),
    "sgd cuc bo": ("local sgd", "local stochastic gradient descent"),
    "lay trung binh": ("averaging", "averages", "average"),
    "den giao thong": ("traffic signal", "signal controlling", "traffic light"),
    "giao lo": ("intersection", "intersections"),
    "phoi hop": ("collaborator", "collaboration", "cooperation"),
    "dong thoi": ("concurrently", "jointly", "simultaneously", "at the same time"),
    "chon": ("select", "selects", "selection", "chooses", "choosing"),
    "bo nho": ("memory", "ram"),
    "ram": ("memory", "ram"),
    "dau vao": ("input", "inputs"),
    "tung doan": ("segment", "segments"),
    "hoi quy": ("regression", "regressions"),
    "dai luong nao": ("statistics", "parameters", "quantities"),
    "quyen rieng tu": ("privacy", "private"),
    "mo phong dau ra": ("mimics the output", "mimic the output", "reproduces the output"),
    "cau truc cay": ("tree", "trees"),
    "van ban": ("text", "textual"),
    "muc tieu": ("objective", "objectives"),
    "luot kham": ("visits", "visit"),
    "tinh diem": ("score", "scored", "scoring"),
    "loai do thi": ("graph", "graphs"),
    "chi dan chu": ("natural language", "text instruction", "textual instructions"),
    "chinh mot doan tin hieu": ("time series editing", "time series editor", "signal editing"),
    "thien lech": ("bias", "unbiased", "biased"),
    "nhan chuyen doi": ("label", "labels", "labeling"),
    "khoang tre": ("delay", "delayed", "lag"),
}
CONTRIBUTION = re.compile(
    r"\b(?:we (?:then |also |first )?(?:propose|present|introduce|describe|show|find|demonstrate|develop|design|"
    r"provide|study|analy[sz]e|investigate|apply)|this (?:paper|work|study) (?:proposes|presents|"
    r"introduces|demonstrates)|our (?:approach|method|framework|results))\b",
    re.I,
)
METHOD_DETAIL = re.compile(r"\b(?:the algorithm allows|are (?:then )?used to|can directly access|"
                           r"we (?:break down|train|construct|propose to)|takes in|is trained on|"
                           r"by (?:employing|using)|enables? .{0,65} to|depending on|which combines|"
                           r"(?:enhance|enforce|learn) .{0,65} (?:with|through|for))\b", re.I)
BACKGROUND = re.compile(r"\b(?:is (?:pivotal|crucial|critical|important) (?:for|to)|challenges arise)\b", re.I)


def excerpts(abstract, terms, question=""):
    """Return candidate verbatim spans, retaining character offsets into the abstract."""
    query = f" {normalise(question)} "
    facets = {aliases for label, aliases in PASSAGE_TERMS.items() if f" {label} " in query}
    boundaries = [0, *(m.end() for m in SENTENCE_BREAK.finditer(abstract)), len(abstract)]
    sentences = []
    for left, right in zip(boundaries, boundaries[1:]):
        raw = abstract[left:right]
        start = left + len(raw) - len(raw.lstrip())
        end = left + len(raw.rstrip())
        if start < end:
            sentences.append((start, end))
    singles = []
    for left, right in sentences:
        # Preserve both ends of unusually long sentences and align cuts to word boundaries.
        start = left
        while right - start > EXCERPT_LIMIT:
            end = abstract.rfind(" ", start + EXCERPT_LIMIT // 2, start + EXCERPT_LIMIT + 1)
            end = end if end > start else start + EXCERPT_LIMIT
            singles.append((start, end))
            overlap = abstract.find(" ", end - 115, end)
            start = overlap + 1 if overlap >= 0 else end
        singles.append((start, right))

    def features(left, right):
        quote = abstract[left:right]
        normalized = f" {normalise(quote)} "
        words = set(tokens(quote)) & terms
        matched = {facet for facet in facets if any(f" {alias} " in normalized for alias in facet)}
        return {"quote": quote, "start": left, "end": right, "field": "abstract", "words": words,
                "facets": matched, "contribution": bool(CONTRIBUTION.search(quote)),
                "method_detail": bool(METHOD_DETAIL.search(quote)), "window": False}

    candidates = [features(left, right) for left, right in singles]
    features_by_span = {(p["start"], p["end"]): p for p in candidates}
    for a, b in zip(sentences, sentences[1:]):
        if b[1] - a[0] > EXCERPT_LIMIT:
            continue
        first, second = features_by_span[a], features_by_span[b]
        if not all(p["words"] or p["facets"] or p["method_detail"] for p in (first, second)):
            continue
        window = features(a[0], b[1])
        window["window"] = True
        # Combine adjacent sentences only when together they supply more query detail.
        if (len(window["facets"]) > max(len(first["facets"]), len(second["facets"]))
                or len(window["words"]) > max(len(first["words"]), len(second["words"]))
                or (window["method_detail"] and len(window["facets"]) >
                    max((len(p["facets"]) for p in (first, second) if p["method_detail"]), default=0))):
            candidates.append(window)

    ranked = []
    for candidate in candidates:
        candidate["specificity"] = (.097 * min(len(candidate["facets"]), 4)
                                    + .020 * min(len(candidate["words"]), 4)
                                    + .042 * candidate["contribution"] + .067 * candidate["method_detail"]
                                    - .045 * (not candidate["method_detail"] and bool(BACKGROUND.search(candidate["quote"])))
                                    - .038 * candidate["window"])
        ranked.append(candidate)
    return sorted(ranked, key=lambda p: (-p["specificity"], p["start"], p["end"]))[:MAX_SPANS]


def pick_facts(groups, question, slm, result, prompt):
    """Only select an existing option from its own group. Required groups keep a default."""
    selected = {group: options[0]["id"] for group, options in groups.items()}
    variable = {group: options for group, options in groups.items() if len(options) > 1}
    if not variable or slm is None:
        return selected
    allowed = {group: [fact["id"] for fact in facts] for group, facts in variable.items()}
    schema = {
        "type": "object",
        "properties": {group: {"type": "string", "enum": ids} for group, ids in allowed.items()},
        "required": list(allowed),
        "additionalProperties": False,
    }
    example = {group: ids[0] for group, ids in allowed.items()}
    try:
        value, usage = slm.complete_json(
            "Chọn ID có sẵn theo từng nhóm. Chỉ trả JSON với các khóa giống ví dụ ở cấp ngoài cùng. "
            f"Ví dụ: {json.dumps(example)}. {prompt}",
            {"question": question, "options_by_group": variable}, max_tokens=120, schema=schema,
        )
        # Some local runtimes echo the grouping wrapper. Only accept known selections
        # from that wrapper, and only when any echoed question is identical to the input.
        if (isinstance(value, dict) and set(value) <= {"question", "groups", "options_by_group"}
                and value.get("question", question) == question):
            value = value.get("groups", value.get("options_by_group"))
        if not isinstance(value, dict) or not value or any(group not in allowed for group in value):
            raise SLMError("Dữ kiện model chọn không thuộc nhóm bằng chứng đã cấp.")
        value = {group: choice for group, choice in value.items() if choice is not None and choice != ""}
        if not value or any(not isinstance(choice, str) or choice not in allowed[group] for group, choice in value.items()):
            raise SLMError("Dữ kiện model chọn không thuộc nhóm bằng chứng đã cấp.")
        selected.update(value)
        result["mode"] = "local_qwen"
        result["model_usage"] = usage
        result["model_selection"] = {"chosen": sorted(value), "filled_by_backend": sorted(variable.keys() - value.keys())}
    except SLMError:
        result["mode"] = "fallback"
        result["model_selection"] = {"chosen": [], "filled_by_backend": sorted(variable)}
    return selected


def rank_excerpts(candidates, question, dense):
    if dense is None or not any(candidates):
        return [group[:1] for group in candidates]
    passages = [p["quote"] for group in candidates for p in group]
    try:
        scores = iter(dense.score_passages(question, passages))
    except DenseUnavailable:
        return [group[:1] for group in candidates]
    ranked = []
    for group in candidates:
        quality = [(.70 * next(scores) + p["specificity"], p) for p in group]
        quality.sort(key=lambda row: (-row[0], row[1]["start"]))
        if not quality:
            ranked.append([])
            continue
        best_score, best = quality[0]
        # The model breaks near ties but cannot discard a query facet already covered.
        ranked.append([p for score, p in quality[:2] if score >= best_score - CHOICE_MARGIN
                       and best["facets"] <= p["facets"] and best["words"] <= p["words"]])
    return ranked


def choose_excerpts(corpus, result, terms, question, slm, dense=None):
    groups = {}
    by_id = {}
    passages = [excerpts(corpus.papers[s["paper_id"]].get("abstract") or "", terms, question)
                for s in result["sources"]]
    shortlisted = rank_excerpts(passages[:CHOICE_LIMIT], question, dense)
    shortlisted.extend(group[:1] for group in passages[CHOICE_LIMIT:])
    for index, (source, candidates) in enumerate(zip(result["sources"], shortlisted, strict=True), 1):
        if not candidates:
            continue
        group = f"P{index}"
        options = []
        for seq, candidate in enumerate(candidates, 1):
            fact_id = f"{group}_{seq}"
            by_id[fact_id] = candidate
            options.append({"id": fact_id, "title": source["title"], "quote": candidate["quote"]})
        groups[group] = options
    # Preserve the retrieval result. Qwen only selects the strongest passage within a document.
    active = dict(list(groups.items())[:CHOICE_LIMIT])
    chosen = pick_facts(
        active, question, slm, result,
        "Mỗi nhóm là một bài cố định. Chọn đoạn trong abstract mô tả trực tiếp mục tiêu, đóng góp hoặc cách làm được hỏi. "
        "Ưu tiên câu nêu đóng góp kỹ thuật hoặc cách làm, tránh chỉ nhắc về bối cảnh của vấn đề. "
        "Lựa chọn đầu tiên ở mỗi nhóm đã được xếp theo độ liên quan. Giữ lựa chọn đó nếu câu thứ hai không rõ ràng tốt hơn.",
    )
    for index, source in enumerate(result["sources"], 1):
        group = f"P{index}"
        if group in groups:
            candidate = by_id[chosen.get(group, groups[group][0]["id"])]
            source["excerpt"] = candidate["quote"]
            source["excerpt_span"] = {k: candidate[k] for k in ("field", "start", "end")}
    if result["mode"] == "local_qwen":
        result["trace"].append("Qwen chọn đoạn trong abstract của từng bài đã truy xuất.")


def choose_witnesses(engine, result, question, slm):
    alternatives = result.pop("_witness_options", [])
    groups = {}
    by_id = {}
    for index, (edge, papers) in enumerate(zip(result["path"], alternatives, strict=True), 1):
        group = f"H{index}"
        options = []
        for seq, pid in enumerate(papers, 1):
            evidence = engine._source(pid)
            fact_id = f"{group}_{seq}"
            by_id[fact_id] = evidence
            options.append({"id": fact_id, "left": edge["source"], "right": edge["target"],
                            "paper": evidence["title"], "year": evidence["year"], "venue": evidence["venue"]})
        groups[group] = options
    chosen = pick_facts(
        groups, question, slm, result,
        "Mỗi nhóm là một hop cố định. Tất cả lựa chọn đã được đối chiếu byline cho đúng hai tác giả. "
        "Nếu có nhiều bài, chọn một bài phù hợp nhất với điều kiện của câu hỏi.",
    )
    sources = {}
    for index, edge in enumerate(result["path"], 1):
        source = by_id[chosen[f"H{index}"]]
        edge["paper_id"] = source["paper_id"]
        sources.setdefault(source["paper_id"], source)
    result["sources"] = list(sources.values())
    if result["mode"] == "local_qwen":
        result["trace"].append("Qwen chọn bài đại diện trong từng nhóm hop đã kiểm.")


def explain_passage(result, question, slm):
    """Synthesize a direct, natural Vietnamese reply grounded strictly in retrieved sources."""
    if not result["sources"] or not slm:
        return
    multi = result["intent"] == "text"
    selected = [s for s in result["sources"][: (3 if multi else 1)] if s.get("excerpt")]
    if not selected:
        return
    provided = [
        {
            "ref": f"S{idx}",
            "title": s["title"],
            "venue": s.get("venue") or "",
            "year": s.get("year") or "",
            "excerpt": s["excerpt"],
        }
        for idx, s in enumerate(selected, 1)
    ]
    system = (
        'Bạn là trợ lý nghiên cứu trả lời bằng tiếng Việt tự nhiên, mượt mà, đi thẳng vào câu trả lời. '
        'Chỉ xuất một JSON object với duy nhất khóa vietnamese.\n'
        'Quy tắc bắt buộc:\n'
        '1. Viết 2–4 câu (tối đa 110 từ) giải đáp trực tiếp trọng tâm câu hỏi (cách làm, thuật toán, phát hiện hoặc kết luận) '
        'chỉ từ các nguồn đã cấp; KHÔNG lặp lại câu hỏi và KHÔNG mở đầu máy móc kiểu "Bài khớp nhất với mô tả là...".\n'
        '2. Gắn nguồn bằng ngoặc vuông [S1], [S2], [S3] ngay sau ý lấy từ nguồn tương ứng (không viết (S1)).\n'
        '3. Giữ nguyên tên riêng, mô hình và thuật ngữ chuẩn (hoặc dịch tự nhiên như đồ thị con bất thường, mạng đồng tác giả). '
        'Chỉ dùng con số có trong tiêu đề, năm hoặc đoạn trích; số đếm thông thường viết bằng chữ nếu nguồn viết bằng chữ.\n'
        '4. Không bịa thông tin ngoài đoạn trích, không lặp lại mã bài, không chèn URL hoặc HTML.\n'
        '5. Nếu đoạn trích chỉ đề cập một phần câu hỏi, hãy tóm tắt trung thực đóng góp chính của bài dựa trên đoạn trích.'
    )
    payload = {"question": question, "sources": provided} if multi else {
        "question": question, "title": provided[0]["title"], "year": provided[0]["year"], "passage": provided[0]["excerpt"]
    }
    try:
        value, _ = slm.complete_json(system, payload, max_tokens=400, schema=None)
        gloss = value.get("vietnamese") if isinstance(value, dict) else None
        if isinstance(gloss, str):
            gloss = re.sub(r"\bcon đồ thị\b", "đồ thị con", gloss.strip(), flags=re.I)
            gloss = re.sub(r"\((S\d+)\)", r"[\1]", gloss)
        if not gloss or len(gloss) > 900 or re.search(r"https?://|[<>]", gloss):
            return
        allowed_refs = {item["ref"] for item in provided}
        used_refs = set(re.findall(r"\[(S\d+)\]", gloss))
        if used_refs - allowed_refs:
            return
        stripped = re.sub(r"\[S\d+\]", "", gloss)
        evidence_blob = " ".join(f'{item["title"]} {item["year"]} {item["excerpt"]}' for item in provided)
        allowed_nums = set(re.findall(r"\d+(?:[.,]\d+)*", evidence_blob.replace(",", ".")))
        gloss_nums = set(re.findall(r"\d+(?:[.,]\d+)*", stripped.replace(",", ".")))
        if not (gloss_nums <= allowed_nums):
            return
        result["passage_vi"] = gloss
        result["composed_multi"] = multi and len(provided) > 1
        result["mode"] = "local_qwen"
    except SLMError:
        result["mode"] = "fallback"


def format_answer(result):
    """Bind citations to the rendered answer, steps and sources through one map."""
    sources = result["sources"]
    lookup = {}
    for index, source in enumerate(sources, 1):
        source["source_ref"] = f"S{index}"
        lookup[source["paper_id"]] = source
    for path in result.get("support_paths", []):
        path["source_ref"] = lookup[path["paper_id"]]["source_ref"]
    answer = result["answer"]
    steps = []
    if result["intent"] == "trend" and result.get("composed_trend"):
        pass
    elif result["path"]:
        for index, edge in enumerate(result["path"], 1):
            source = lookup[edge["paper_id"]]
            steps.append({"step": index, "kind": "coauthor", "source_ref": source["source_ref"],
                          "paper_id": source["paper_id"], "title": source["title"], "year": source["year"],
                          "text": f'{edge["source"]} và {edge["target"]} cùng viết bài này.'})
        hop_refs = ", ".join(
            f'{edge["source"]} ↔ {edge["target"]} ({edge["papers_in_slice"]} bài chung [{step["source_ref"]}])'
            for edge, step in zip(result["path"], steps, strict=True)
        )
        answer = f"{answer}\n\nChuỗi đồng tác giả xác thực: {hop_refs}."
    elif result.get("citation_evidence"):
        anchor = result["anchor"]
        anchor["source_ref"] = "Gốc"
        for index, relation in enumerate(result["citation_evidence"], 1):
            citing = relation["citing_paper"]
            cited = relation["cited_paper"]
            incoming = citing in lookup
            source = lookup[citing if incoming else cited]
            citing_ref, cited_ref = (source["source_ref"], "Gốc") if incoming else ("Gốc", source["source_ref"])
            steps.append({"step": index, "kind": "citation", "source_ref": source["source_ref"],
                          "paper_id": source["paper_id"], "title": source["title"], "year": source["year"],
                          "text": f"[{citing_ref}] trích dẫn [{cited_ref}].", **relation})
        answer += "\n\n" + "\n".join(f'- «{s["title"]}» [{s["source_ref"]}].' for s in sources)
    elif result.get("joint_profiles"):
        count = len(sources)
        lines = []
        for profile in result["joint_profiles"][:count]:
            paper = profile["paper"]
            ref = lookup[paper["paper_id"]]["source_ref"]
            affiliations = []
            for author in profile["authors"]:
                organizations = ", ".join(org["name"] for org in author["organizations"])
                affiliations.append(f'{author["name"]} ({organizations or "bài thiếu dữ liệu cơ quan"})')
            topics = ", ".join(proof["name"] for proof in profile["topics"][:3]) or "chưa có nhãn trong đồ thị"
            lines.append(f'- «{paper["title"]}» ({paper["year"]}) [{ref}]. '
                         f'{", ".join(affiliations)}. Chủ đề gồm {topics}.')
        answer += "\n\n" + "\n".join(lines)
        if len(result["joint_profiles"]) > count:
            answer += "\n\nMục kiểm chứng có đầy đủ các bài."
    elif result["rows"]:
        lines = []
        for row in result["rows"]:
            ref = lookup[row["sample_paper_id"]]["source_ref"]
            label = row["label"].rsplit(" · ", 1)[0] if result["intent"] in {
                "coauthors", "author_ranking", "organization_ranking"
            } else row["label"]
            if result["intent"] == "trend":
                years = sorted(key for key in row if key.isdigit())
                change = f'{row["delta_pp"]:+.2f}'.replace(".", ",")
                lines.append(f'{label} tăng {change} điểm phần trăm ({row[years[0]]} → {row[years[1]]} bài) [{ref}].')
            elif result["intent"] == "group_evidence":
                lines.append(f'{label} — {row["detail"]} [{ref}].')
            elif result["intent"] == "group_ranking":
                lines.append(f'Cụm (đại diện: {label}) — {row["n_papers"]} bài trong cụm.')
            else:
                suffix = f" [{ref}]" if not result.get("paper_sets") else ""
                lines.append(f'{label} — {row["n_papers"]} bài{suffix}.')
        if result["intent"] == "group_ranking" and result.get("single_leader"):
            lines = lines[1:]
        if lines:
            answer += "\n\n" + "\n".join(f"- {line}" for line in lines)
    elif result["intent"] in {"text", "paper"} and sources:
        lead = sources[0]
        publication = " · ".join(str(x) for x in [lead["venue"], lead["year"]] if x)
        if result.get("byline_answer"):
            answer += f' [{lead["source_ref"]}]'
        elif result.get("passage_vi"):
            summary = result["passage_vi"]
            if not re.search(r"\[S\d+\]", summary):
                summary = f'{summary.rstrip(".")} [{lead["source_ref"]}].'
            if result["intent"] == "paper":
                answer = f'Về «{lead["title"]}» ({publication}): {summary}'
            else:
                extra = (f" Bạn có thể mở mục **Kiểm chứng** bên dưới để xem thêm {len(sources) - 1} bài liên quan và đoạn trích gốc."
                         if len(sources) > 1 else "")
                answer = f"{summary}{extra}"
        else:
            if result["intent"] == "paper":
                if lead.get("excerpt"):
                    answer = f'Công trình «{lead["title"]}» ({publication}) [{lead["source_ref"]}]: Trong tóm tắt, nhóm tác giả nêu “{lead["excerpt"]}”'
                else:
                    answer = f'Công trình «{lead["title"]}» ({publication}) [{lead["source_ref"]}]: Tập dữ liệu hiện chỉ ghi nhận thông tin thư mục của bài.'
            else:
                if lead.get("excerpt"):
                    extra = (f" Xem thêm {len(sources) - 1} bài liên quan và đoạn trích gốc trong mục **Kiểm chứng** bên dưới."
                             if len(sources) > 1 else "")
                    answer = f'Trong 3.155 bài đã lập chỉ mục, nghiên cứu gần nhất đề cập vấn đề này là «{lead["title"]}» ({publication}) [{lead["source_ref"]}]: “{lead["excerpt"]}”{extra}'
                else:
                    answer = f'Nghiên cứu liên quan nhất tìm thấy là «{lead["title"]}» ({publication}) [{lead["source_ref"]}].'
    elif sources:
        answer += "\n\n" + "\n".join(f'- «{s["title"]}» [{s["source_ref"]}].' for s in sources)
        if result.get("paper_sets"):
            total = len({pid for group in result["paper_sets"] for pid in group["paper_ids"]})
            if total > len(sources):
                answer += "\n\nDanh sách đầy đủ nằm trong mục kiểm chứng."
    result["answer_summary"] = answer
    result["evidence_steps"] = steps
    if steps:
        lines = [f'Bước {step["step"]}. {step["text"]} «{step["title"]}» ({step["year"]}) [{step["source_ref"]}].' for step in steps]
        result["answer"] = "\n".join([answer, *lines])
    else:
        result["answer"] = answer
