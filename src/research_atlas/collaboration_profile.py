"""Join the two authors, their affiliations and shared topics on the same Paper ID."""
import re

AFFILIATION = re.compile(r"\b(?:co quan|to chuc|affiliation|thuoc (?:truong|vien)|cong tac o dau)\b")
SUBJECT = re.compile(r"\b(?:chu de|linh vuc|huong nghien cuu|nghien cuu (?:gi|ve)|giai quyet van de)\b")
JOINT = re.compile(r"\b(?:cung|viet chung|bai chung|dong tac gia|qua bai|tren bai|trong bai|hop tac)\b")
PAIR_HINT = re.compile(r"\b(?:va|hai tac gia|2 tac gia|hai nguoi|2 nguoi|ca hai|ho)\b")


def profile_question(text, previous):
    affiliation, subject, joint = AFFILIATION.search(text), SUBJECT.search(text), JOINT.search(text)
    topic_question = subject and joint and not re.search(r"\b(?:bao nhieu|may) bai\b", text)
    if PAIR_HINT.search(text) and ((affiliation and (subject or joint)) or topic_question):
        return True
    if previous.get("intent") != "collaboration_profile":
        return False
    qualifier = re.sub(r"^(?:con|the con|vay con|con neu) ", "", text, count=1)
    if qualifier != text:
        return bool(re.match(r"(?:o |trong |vao |tren )?(?:nam\b|20\d\d\b|kdd\b|ieee big ?data\b|"
                             r"bai\b|toan bo do thi\b)|ve\b|chu de\b", qualifier))
    return bool(re.fullmatch(r"(?:nhung )?bai(?: bao)? nao lam can cu", text))


def answer_collaboration_profile(engine, result, matches, eligible, topic, paper_matches):
    result["intent"] = "collaboration_profile"
    pair = engine._checked_author_pair(result, matches)
    if pair is None:
        return
    corpus = engine.data
    a, b = pair
    names = [corpus.names[i] for i in pair]
    label = " và ".join(names)
    anchor = None
    if paper_matches:
        anchor, options = engine._match_one(paper_matches, "paper")
        if not anchor:
            engine._clarify(result, options, "Hãy nhập arXiv ID, DOI hoặc tiêu đề đầy đủ của bài cần kiểm.")
            return
        eligible = eligible & {anchor}
    common = engine.author_papers[a] & engine.author_papers[b] & eligible
    if topic:
        common = {pid for pid in common if topic in corpus.paper_topics[pid]}
    result["context"] = {"intent": result["intent"], "authors": list(pair), "topic": topic}
    if anchor:
        result["context"]["papers"] = [anchor]
    if not common and not topic and not anchor:
        # No joint paper is needed to compare affiliations: every author has AFFILIATED_WITH edges on all their papers.
        shared = engine.graph_tools.shared(list(pair), "org")
        result["trace"].append("Không có bài chung; so sánh các cạnh AFFILIATED_WITH của từng tác giả trên mọi bài của họ.")
        papers = list(dict.fromkeys(e["paper_id"] for e in shared.edges))[:6]
        result["sources"] = [engine._source(pid) for pid in papers]
        result["status"] = "answered"
        if shared.total:
            result["answer"] = (f"{label} chưa có bài chung, nhưng cùng gắn với {shared.total} cơ quan. " + shared.note.split(": ", 1)[-1] + ".")
        else:
            result["answer"] = f"{label} chưa có bài chung và không có cơ quan chung trong dữ liệu (đã kiểm các cơ quan ghi trên mọi bài của từng người)."
        return
    if not common:
        subject = f" gắn chủ đề {topic}" if topic else ""
        result["answer"] = (f"Chưa có bài chung{subject} của {label} theo điều kiện đã chọn. "
                            "Cần một bài có cả hai tác giả để đối chiếu cơ quan và chủ đề trên cùng công trình.")
        return

    profiles = []
    for pid in engine._newest(common):
        authors = []
        for author in pair:
            organizations = [{"id": org, "name": corpus.organizations[org]}
                             for org in sorted(corpus.paper_orgs[pid], key=lambda i: (corpus.organizations.get(i) or "", i))
                             if corpus.organizations.get(org) and author in corpus.affiliations[pid, org]]
            authors.append({"id": author, "name": corpus.names[author], "organizations": organizations,
                            "authorship": corpus.authorship_evidence[pid, author]})
        labels = {topic} if topic else corpus.paper_topics[pid]
        topics = [dict(corpus.topic_evidence[pid, name]) for name in sorted(labels)]
        profiles.append({"paper": engine._source(pid), "authors": authors, "topics": topics})
    # Show the most complete witnesses first. Keep every shared paper, even one with missing metadata.
    profiles.sort(key=lambda row: (-sum(bool(a["organizations"]) for a in row["authors"]), not row["topics"]))
    result["joint_profiles"] = profiles
    result["sources"] = [row["paper"] for row in profiles[:4]]
    subject = f" gắn {topic}" if topic else ""
    result["answer"] = (f"{label} có {len(profiles)} bài chung{subject}. "
                        "Cơ quan và chủ đề dưới đây được đối chiếu theo từng bài.")
    result["status"] = "answered"
