"""Multi-hop routes between two authors over several relation types, each hop backed by a real record.

A route is a chain of typed hops. Besides the co-author path found by FocusChat._path, two authors can be
tied through a shared organization, a shared topic, or the citation graph:

    org       A -AFFILIATED_WITH-> Org <-AFFILIATED_WITH- B
    org_pair  A -AFFILIATED_WITH-> OrgA  ~ same paper ~  OrgB <-AFFILIATED_WITH- B
    topic     A -AUTHORED-> paper -HAS_TOPIC-> Topic <-HAS_TOPIC- paper <-AUTHORED- B
    cites     A -AUTHORED-> paper -CITES_PAPER-> paper <-AUTHORED- B
    cocited   A -AUTHORED-> paper -CITES_PAPER-> paper <-CITES_PAPER- paper <-AUTHORED- B
"""
from collections import defaultdict

MAX_ORG_ROUTES = 2
MAX_TOPIC_ROUTES = 2
PAIR_SCAN_LIMIT = 60_000


def _orgs_of(corpus, author, papers):
    """Organizations recorded for this author on these papers -> papers where each appears."""
    found = defaultdict(set)
    for pid in papers:
        for org in corpus.paper_orgs[pid]:
            if author in corpus.affiliations[pid, org] and corpus.organizations.get(org):
                found[org].add(pid)
    return found


def _hop(corpus, left, right, relation, paper_id, detail):
    return {"from": left, "to": right, "relation": relation, "paper_id": paper_id, "detail": detail}


def _node(kind, identity, label):
    return {"kind": kind, "id": identity, "label": label}


def author_routes(chat, a, b, allowed):
    """Routes other than the co-author path, strongest first. Every hop names the paper that proves it."""
    corpus = chat.data
    name = corpus.names
    papers_a, papers_b = chat.author_papers[a] & allowed, chat.author_papers[b] & allowed
    if not papers_a or not papers_b:
        return []
    node_a, node_b = _node("author", a, name[a]), _node("author", b, name[b])
    routes = []

    orgs_a, orgs_b = _orgs_of(corpus, a, papers_a), _orgs_of(corpus, b, papers_b)
    shared = sorted(set(orgs_a) & set(orgs_b),
                    key=lambda o: (-(len(orgs_a[o]) + len(orgs_b[o])), corpus.organizations[o]))
    for org in shared[:MAX_ORG_ROUTES]:
        org_node = _node("org", org, corpus.organizations[org])
        pa, pb = chat._newest(orgs_a[org])[0], chat._newest(orgs_b[org])[0]
        routes.append({
            "kind": "org", "title": "Cùng cơ quan",
            "text": f'Cùng gắn với {org_node["label"]}: {name[a]} ({len(orgs_a[org])} bài) và {name[b]} ({len(orgs_b[org])} bài).',
            "chain": [node_a, org_node, node_b],
            "hops": [_hop(corpus, 0, 1, "AFFILIATED_WITH", pa, f"{name[a]} ghi cơ quan này trên bài."),
                     _hop(corpus, 2, 1, "AFFILIATED_WITH", pb, f"{name[b]} ghi cơ quan này trên bài.")],
            "paper_ids": [pa, pb]})
    if not shared and orgs_a and orgs_b:
        best = None
        for oa in sorted(orgs_a, key=lambda o: -len(orgs_a[o]))[:6]:
            for ob in sorted(orgs_b, key=lambda o: -len(orgs_b[o]))[:6]:
                together = chat.org_papers[oa] & chat.org_papers[ob] & allowed if oa != ob else set()
                if together and (best is None or len(together) > len(best[2])):
                    best = (oa, ob, together)
        if best:
            oa, ob, together = best
            node_oa, node_ob = _node("org", oa, corpus.organizations[oa]), _node("org", ob, corpus.organizations[ob])
            pa, pb, shared_paper = (chat._newest(orgs_a[oa])[0], chat._newest(orgs_b[ob])[0],
                                    chat._newest(together)[0])
            routes.append({
                "kind": "org_pair", "title": "Cơ quan từng hợp tác",
                "text": f'Cơ quan của {name[a]} ({node_oa["label"]}) và của {name[b]} ({node_ob["label"]}) '
                        f'cùng xuất hiện trên {len(together)} bài.',
                "chain": [node_a, node_oa, node_ob, node_b],
                "hops": [_hop(corpus, 0, 1, "AFFILIATED_WITH", pa, f"{name[a]} ghi cơ quan này trên bài."),
                         _hop(corpus, 1, 2, "SHARED_PAPER", shared_paper, "Hai cơ quan cùng có tác giả trên bài này."),
                         _hop(corpus, 3, 2, "AFFILIATED_WITH", pb, f"{name[b]} ghi cơ quan này trên bài.")],
                "paper_ids": [pa, shared_paper, pb]})

    by_topic_a, by_topic_b = defaultdict(set), defaultdict(set)
    for pid in papers_a:
        for topic in corpus.paper_topics[pid]:
            by_topic_a[topic].add(pid)
    for pid in papers_b:
        for topic in corpus.paper_topics[pid]:
            by_topic_b[topic].add(pid)
    common = sorted(set(by_topic_a) & set(by_topic_b),
                    key=lambda t: (-min(len(by_topic_a[t]), len(by_topic_b[t])), t))
    for topic in common[:MAX_TOPIC_ROUTES]:
        pa, pb = chat._newest(by_topic_a[topic])[0], chat._newest(by_topic_b[topic])[0]
        topic_id = corpus.topic_evidence[pa, topic]["topic_id"]
        node_pa = _node("paper", pa, corpus.papers[pa]["title"])
        node_pb = _node("paper", pb, corpus.papers[pb]["title"])
        node_t = _node("topic", topic_id, topic)
        routes.append({
            "kind": "topic", "title": "Cùng chủ đề",
            "text": f'Cùng viết về {topic}: {name[a]} {len(by_topic_a[topic])} bài, {name[b]} {len(by_topic_b[topic])} bài.',
            "chain": [node_a, node_pa, node_t, node_pb, node_b],
            "hops": [_hop(corpus, 0, 1, "AUTHORED", pa, f"{name[a]} có tên trên bài."),
                     _hop(corpus, 1, 2, "HAS_TOPIC", pa, "Chủ đề được gắn từ đoạn văn trong bài."),
                     _hop(corpus, 3, 2, "HAS_TOPIC", pb, "Chủ đề được gắn từ đoạn văn trong bài."),
                     _hop(corpus, 4, 3, "AUTHORED", pb, f"{name[b]} có tên trên bài.")],
            "paper_ids": [pa, pb]})

    cite = _citation_route(chat, a, b, papers_a, papers_b, node_a, node_b)
    if cite:
        routes.append(cite)
    return routes


def _citation_route(chat, a, b, papers_a, papers_b, node_a, node_b):
    corpus = chat.data
    name = corpus.names
    scanned = 0
    # The chain always runs from A to B; only the direction of the CITES_PAPER hop depends on who cites whom.
    for a_cites in (True, False):
        citing_side, cited_side = (papers_a, papers_b) if a_cites else (papers_b, papers_a)
        for pid in chat._newest(citing_side):
            hits = corpus.references[pid] & cited_side
            if not hits:
                continue
            target = chat._newest(hits)[0]
            pa, pb = (pid, target) if a_cites else (target, pid)
            who_cites, who_cited = (a, b) if a_cites else (b, a)
            return {
                "kind": "cites", "title": "Trích dẫn trực tiếp",
                "text": f'Bài của {name[who_cites]} trích dẫn bài của {name[who_cited]}: '
                        f'«{corpus.papers[pid]["title"]}» → «{corpus.papers[target]["title"]}».',
                "chain": [node_a, _node("paper", pa, corpus.papers[pa]["title"]),
                          _node("paper", pb, corpus.papers[pb]["title"]), node_b],
                "hops": [_hop(corpus, 0, 1, "AUTHORED", pa, f"{name[a]} có tên trên bài."),
                         _hop(corpus, 1, 2, "CITES_PAPER", pid, "Chiều mũi tên đi từ bài trích dẫn đến bài được trích dẫn.")
                         if a_cites else
                         _hop(corpus, 2, 1, "CITES_PAPER", pid, "Chiều mũi tên đi từ bài trích dẫn đến bài được trích dẫn."),
                         _hop(corpus, 3, 2, "AUTHORED", pb, f"{name[b]} có tên trên bài.")],
                "paper_ids": [pa, pb]}
    for pa in chat._newest(papers_a):
        refs_a = corpus.references[pa]
        if not refs_a:
            continue
        for pb in chat._newest(papers_b):
            scanned += 1
            if scanned > PAIR_SCAN_LIMIT:
                return None
            both = refs_a & corpus.references[pb]
            if both:
                mid = chat._newest(both)[0]
                chain = [node_a, _node("paper", pa, corpus.papers[pa]["title"]),
                         _node("paper", mid, corpus.papers[mid]["title"]),
                         _node("paper", pb, corpus.papers[pb]["title"]), node_b]
                return {
                    "kind": "cocited", "title": "Cùng trích dẫn một bài",
                    "text": f'Bài của {name[a]} và bài của {name[b]} cùng trích dẫn «{corpus.papers[mid]["title"]}».',
                    "chain": chain,
                    "hops": [_hop(corpus, 0, 1, "AUTHORED", pa, f"{name[a]} có tên trên bài."),
                             _hop(corpus, 1, 2, "CITES_PAPER", pa, "Chiều mũi tên đi từ bài trích dẫn đến bài được trích dẫn."),
                             _hop(corpus, 3, 2, "CITES_PAPER", pb, "Chiều mũi tên đi từ bài trích dẫn đến bài được trích dẫn."),
                             _hop(corpus, 4, 3, "AUTHORED", pb, f"{name[b]} có tên trên bài.")],
                    "paper_ids": [pa, mid, pb]}
    return None


def routes_text(routes, *, has_path):
    """Plain Vietnamese summary lines for the answer body."""
    if not routes:
        return ""
    lead = ("Ngoài đường đồng tác giả, hai người còn liên hệ qua các đường khác:" if has_path else
            "Chưa có đường đồng tác giả, nhưng hai người liên hệ qua các đường khác:")
    return "\n\n" + lead + "\n" + "\n".join(f"- {route['text']}" for route in routes)
