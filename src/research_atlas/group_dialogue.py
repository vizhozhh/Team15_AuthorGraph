"""Answer follow-ups about a ranked collaboration community in its original publication cohort."""
import re
from collections import defaultdict

from .common import normalise
from .answering import format_answer


ORDINALS = ("mot", "hai", "ba", "tu", "nam", "sau", "bay", "tam")
GROUP = r"(?:nhom|cum)(?: (?:tac gia|nghien cuu|dong tac gia))?(?: do| nay| tren| vua neu)?"
SUBJECT = rf"(?:{GROUP}|ho)"
GROUP_COUNT = rf"{GROUP} (?:co |da viet |da cong bo )?(?:tong cong )?(?:bao nhieu|may) bai(?: bao)?(?: ve (.+))?"


def followup_kind(text):
    if re.fullmatch(GROUP_COUNT, text):
        return "count"
    if re.fullmatch(rf"(?:{SUBJECT} )?(?:gom|bao gom|co) (?:nhung )?(?:ai|tac gia nao|thanh vien nao)"
                    rf"|(?:nhung ai|ai) (?:thuoc|trong) {GROUP}|(?:cac )?thanh vien (?:cua |trong )?{GROUP}(?: la ai)?", text):
        return "members"
    if re.fullmatch(rf"(?:{SUBJECT} )?(?:con )?(?:nghien cuu|quan tam)(?: ve| den)? (?:nhung |cac )?"
                    rf"(?:chu de|linh vuc|huong) (?:nao|gi)(?: khac| nua)?"
                    rf"|(?:{SUBJECT} )?(?:con )?nghien cuu gi(?: khac| nua)?", text):
        return "topics"
    if re.fullmatch(r"(?:nhung |cac )?(?:bai(?: bao)?|cong trinh) nao (?:duoc dung |duoc lay )?"
                    r"(?:lam (?:can cu|bang chung)|minh hoa|chung minh)(?: cho (?:cac |nhung )?(?:chu de|y|ket luan) (?:nay|do|tren))?"
                    r"|(?:can cu|dua) (?:vao |tren )?(?:nhung )?bai(?: bao)? nao", text):
        return "evidence"
    return None


def answer_group_followup(engine, text, previous, result):
    """Return True only for a group follow-up or a clarification tied to one."""
    previous = previous or {}
    prior = previous.get("context", {})
    text = re.sub(r"^(?:vay |the |cho (?:toi|minh) hoi )", "", text)
    if prior.get("topic"):
        text = text.removesuffix(" ngoai " + normalise(prior["topic"]))
    ordinal = re.search(r"\b(?:nhom|cum) (?:thu |so )?([1-8]|mot|hai|ba|tu|nam|sau|bay|tam|dau tien)\b", text)
    if ordinal:
        text = text[:ordinal.start()] + "nhom do" + text[ordinal.end():]
    evidence_topic = None
    if prior.get("intent") == "group_ranking" and " cho " in text:
        prefix, suffix = text.rsplit(" cho ", 1)
        if followup_kind(prefix) == "evidence":
            evidence_topic = engine._topic(suffix)
            if evidence_topic:
                text = prefix
    linked_topic = re.fullmatch(rf"{SUBJECT} (?:nghien cuu|lien he voi|lien quan den) (.+) qua bai(?: bao)? nao", text)
    if linked_topic and prior.get("intent") == "group_ranking":
        evidence_topic = engine._topic(linked_topic[1])
        if not evidence_topic:
            result.update(status="clarify", context=prior,
                          answer="Bạn muốn kiểm tra chủ đề nào trong các bài viết chung của nhóm?")
            return True
        text = "bai nao lam can cu"
    kind = followup_kind(text)
    if ordinal and text == "nhom do":
        kind = prior.get("pending_detail")
        evidence_topic = prior.get("pending_topic")
    if not kind:
        return False
    if kind == "count" and (count_topic := re.fullmatch(GROUP_COUNT, text)):
        requested_topic = count_topic[1]
        evidence_topic = engine._topic(requested_topic) if requested_topic else None
        if requested_topic and not evidence_topic and requested_topic not in {"chu de do", "chu de nay"}:
            result.update(status="clarify", intent="group_clarify", context=prior,
                          answer="Bạn muốn đếm bài của cụm theo chủ đề nào?")
            return True
        if requested_topic and not evidence_topic:
            evidence_topic = prior.get("topic")
    if prior.get("intent") != "group_ranking":
        if kind == "evidence" and previous.get("sources"):
            result.update(status="answered", intent="evidence", context=prior,
                          answer="Đây là các bài dùng làm căn cứ cho câu trả lời ngay trước.",
                          sources=[dict(source) for source in previous["sources"]])
            if previous.get("paper_sets"):
                result.update(paper_sets=previous["paper_sets"], count_steps=previous["count_steps"])
            format_answer(result)
            return True
        result.update(status="clarify", intent="group_clarify",
                      answer="Bạn muốn hỏi về nhóm nào? Hãy cho biết chủ đề hoặc hội nghị để tìm nhóm.")
        return True

    candidates = prior.get("group_options") or previous.get("rows", [])
    if ordinal and previous.get("rank_comparison"):
        candidates = previous["rank_comparison"]["standings"]
    index = 0
    if ordinal:
        token = ordinal[1]
        index = int(token) - 1 if token.isdigit() else (0 if token == "dau tien" else ORDINALS.index(token))
    if not candidates:
        result.update(status="clarify", answer="Lượt xếp hạng trước chưa tìm được nhóm. Bạn muốn thử chủ đề hoặc hội nghị nào?")
        return True
    if (len(candidates) > 1 and not ordinal) or index >= len(candidates):
        labels = "\n".join(f'- Nhóm {n}. {row["label"]}' for n, row in enumerate(candidates, 1))
        result.update(status="clarify", intent="group_clarify", answer=f"Bạn muốn xem nhóm số mấy trong danh sách vừa nêu?\n\n{labels}",
                      context={**prior, "group_options": candidates, "pending_detail": kind, "pending_topic": evidence_topic})
        return True
    selected = candidates[index]
    witness = selected["sample_paper_id"]
    first, last = prior["years"]
    if prior.get("full_graph"):
        venue = prior.get("venue")
        groups = engine._groups_in_period(venue, first, last)
        year_key = "year"
    else:
        venue = engine.data.papers[witness]["venue"]
        groups = engine._dashboard_groups(venue, first, last)
        year_key = "publication_year"
    anchors = set(selected["author_ids"])
    group = next((g for g in groups if anchors.issubset(g.members) and witness in g.recent_papers), None)
    if group is None:
        result.update(status="clarify", answer="Chưa đối chiếu được cụm với bài của lượt trước. Bạn hãy hỏi lại câu xếp hạng nhóm.")
        return True

    context = {**prior, "group_options": [selected]}
    context.pop("pending_detail", None)
    context.pop("pending_topic", None)
    if kind != "evidence":
        context.pop("basis_topic", None)
    result.update(intent=f"group_{'evidence' if kind == 'count' else kind}", status="answered", context=context,
                  filters={"from_year": first, "to_year": last, "venue": venue, "year_type": year_key})
    actual_years = [engine.data.papers[p][year_key] for p in group.recent_papers]
    first_seen = first if first is not None else min(actual_years)
    last_seen = last if last is not None else max(actual_years)
    period = str(first_seen) if first_seen == last_seen else f"{first_seen}–{last_seen}"
    label = selected["label"]
    if kind == "members":
        members_answer(engine.data, group, context["topic"], result, label, period)
    elif kind == "topics":
        topics_answer(engine.data, group, context["topic"], result, label, period)
    else:
        claims = context.get("claims")
        if kind == "count" or claims is None or evidence_topic or "basis_topic" in context:
            subject = evidence_topic if kind == "count" else (
                evidence_topic or context.get("basis_topic", context["topic"]))
            context["basis_topic"] = subject
            papers = sorted((p for p in group.recent_papers if not subject or subject in engine.data.paper_topics[p]),
                            key=lambda p: (p != witness, -engine.data.papers[p][year_key], p))
            result["paper_basis"] = [engine._source(p) for p in papers]
            for source in result["paper_basis"]:
                source["year"] = engine.data.papers[source["paper_id"]][year_key]
            claims = [{"label": subject or "Bài viết chung", "sample_paper_id": p, "topic": subject,
                       "author_ids": selected["author_ids"] if p == witness else []} for p in papers[:3]]
        evidence_answer(engine.data, group, claims, result, label, period)
    claims = result["context"]["claims"]
    result["sources"] = [engine._source(pid) for pid in dict.fromkeys(r["sample_paper_id"] for r in claims)]
    for source in result["sources"]:
        source["year"] = engine.data.papers[source["paper_id"]][year_key]
    if claims:
        result["support_paths"] = [publication_path(engine.data, group, claim) for claim in claims]
    format_answer(result)
    return True


def members_answer(corpus, group, topic, result, label, period):
    papers = {p for p in group.recent_papers if not topic or topic in corpus.paper_topics[p]}
    by_member = defaultdict(set)
    for a, b, _ in group.recent_edges:
        shared = papers.intersection(corpus.graph[a][b]["paper_ids"])
        by_member[a].update(shared)
        by_member[b].update(shared)
    members = sorted(group.members, key=lambda a: -len(by_member[a]))
    active = sum(n > 0 for n in group.author_papers.values())
    subject = f" về {topic}" if topic else ""
    result["answer"] = f"Cụm có {label} gồm {len(members)} thành viên."
    if active < len(members):
        result["answer"] += f" Trong {period}, {active} người có bài chung với thành viên khác trong cụm."
    if topic:
        result["answer"] += f" Có {sum(bool(by_member[a]) for a in members)} thành viên tham gia các bài{subject}."
    result["answer"] += f"\n\nĐây là các tác giả có nhiều bài chung{subject} nhất."
    result["member_roster"] = [{"Tác giả": corpus.names[a], "ID tác giả": a, "Bài chung trong kỳ": group.author_papers[a],
                                **({f"Bài về {topic}": len(by_member[a])} if topic else {})} for a in members]
    for a in members[:5]:
        if by_member[a]:
            pid = min(by_member[a], key=lambda p: (-corpus.papers[p]["year"], p))
            result["rows"].append({"label": corpus.names[a], "n_papers": len(by_member[a]), "sample_paper_id": pid,
                                   "author_ids": [a], "topic": topic})
    result["context"]["claims"] = result["rows"]


def topics_answer(corpus, group, original_topic, result, label, period):
    topics = sorted((name for name in group.topic_counts if name != original_topic),
                    key=lambda t: (-group.topic_counts[t], t))
    intro = f"Ngoài {original_topic}, cụm" if original_topic else "Cụm"
    result["answer"] = (f"{intro} có {label} nghiên cứu các chủ đề dưới đây, tính trên "
                        f"{len(group.recent_papers)} bài viết chung giai đoạn {period}.")
    if not topics:
        result["answer"] = f"Trong {period}, các bài viết chung của nhóm chưa có thêm nhãn chủ đề nào."
    used = set()
    for t in topics[:5]:
        papers = (p for p in group.recent_papers if t in corpus.paper_topics[p])
        pid = min(papers, key=lambda p: (p in used, corpus.topic_evidence[p, t]["field"] != "title",
                                         -corpus.papers[p]["year"], p))
        used.add(pid)
        result["rows"].append({"label": t, "topic": t, "n_papers": group.topic_counts[t], "sample_paper_id": pid})
    result["context"]["claims"] = result["rows"]


def evidence_answer(corpus, group, claims, result, label, period):
    result["context"]["claims"] = claims
    if not claims:
        topic = result["context"].get("basis_topic")
        result.update(status="insufficient_evidence",
                      answer=f"Nhóm có {label} chưa có bài viết chung gắn nhãn {topic} trong kỳ {period}." if topic else
                      "Lượt trước chưa xác định được chủ đề có bài làm căn cứ.")
        return
    result["answer"] = f"Dưới đây là bài minh họa cho từng mục vừa nêu của cụm {label} ({period})."
    if "paper_basis" in result:
        subject = f' về {claims[0]["topic"]}' if claims[0]["topic"] else ""
        result["answer"] = (f'Cụm {label} có {len(result["paper_basis"])} bài viết chung{subject} trong kỳ {period}. '
                            f'Dưới đây là {len(claims)} bài tiêu biểu.')
    for claim in claims:
        pid = claim["sample_paper_id"]
        paper = corpus.papers[pid]
        detail = f'«{paper["title"]}» ({paper["publication_year"] or paper["year"]})'
        if claim.get("topic"):
            proof = corpus.topic_evidence[pid, claim["topic"]]
            field = "tiêu đề" if proof["field"] == "title" else "tóm tắt"
            detail += f' · {field.capitalize()} có “{proof["quote"]}”'
        result["rows"].append({"label": claim["label"], "detail": detail, "sample_paper_id": pid})


def publication_path(corpus, group, claim):
    """Reconstruct authorship and topic edges for the exact paper cited by a claim."""
    pid = claim["sample_paper_id"]
    authors = set(claim.get("author_ids", ()))
    pair = next((a, b) for a, b, _ in group.recent_edges
                if authors.issubset((a, b))
                and {a, b}.issubset(corpus.byline[pid])
                and pid in corpus.graph[a][b]["paper_ids"])
    steps = [{
        "from_id": a, "from_label": corpus.names[a], "from_kind": "author",
        "relation": "AUTHORED", "to_id": pid, "to_label": corpus.papers[pid]["title"], "to_kind": "paper",
        "evidence": "Tên tác giả có trong danh sách tác giả của bài.",
    } for a in pair]
    topic = claim.get("topic")
    if topic:
        proof = corpus.topic_evidence[pid, topic]
        field = "Tiêu đề" if proof["field"] == "title" else "Tóm tắt"
        steps.append({"from_id": pid, "from_label": corpus.papers[pid]["title"], "from_kind": "paper",
                      "relation": "HAS_TOPIC", "to_id": proof["topic_id"], "to_label": topic, "to_kind": "topic",
                      "evidence": f'{field} có cụm “{proof["quote"]}”.'})
    return {"label": claim["label"], "paper_id": pid, "hops": 2 if topic else 1, "edges": steps}
