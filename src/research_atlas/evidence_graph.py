"""Project each answer's verified edges into a readable, source-linked subgraph."""
from dataclasses import dataclass, field
from html import escape
import json
from pathlib import Path
import re
from urllib.parse import urlsplit

from .answering import EXCERPT_LIMIT, SENTENCE_BREAK

ASSET = Path(__file__).with_name("assets") / "evidence_graph.html"
RELATIONS = {
    "MENTIONS_METHOD": "Nhắc đến phương pháp",
    "CANDIDATE_USES_DATASET": "Liên hệ với bộ dữ liệu",
    "CANDIDATE_USED_FOR": "Ứng dụng cho bài toán",
    "AUTHORED": "Viết bài",
    "HAS_TOPIC": "Gắn chủ đề",
    "COAUTHOR_WITH": "Đồng tác giả",
    "CITES_PAPER": "Trích dẫn",
    "AFFILIATED_WITH": "Cơ quan trên bài",
}
PROOF_LABELS = {"semantic": "Câu gốc của ứng viên", "byline": "Dòng tác giả", "affiliation": "Cơ quan trong dòng tác giả",
                "topic": "Đoạn gắn chủ đề", "citation": "Bản ghi tài liệu tham khảo"}


def authorship_proof(corpus, pid, author, org=None):
    record = corpus.authorship_evidence[pid, author]
    name = record["raw_name"] or corpus.names[author]
    return {"kind": "byline" if org is None else "affiliation", "paper_id": pid,
            "author_id": author, "organization_id": org, "field": record["source_field"],
            "record_id": record["authorship_id"],
            "text": name if org is None else f"{name} · {corpus.organizations[org]}"}


def topic_proof(corpus, pid, name):
    record = corpus.topic_evidence[pid, name]
    value = corpus.papers[pid][record["field"]]
    start, end = record["start"], record["end"]
    boundaries = [0, *(m.end() for m in SENTENCE_BREAK.finditer(value)), len(value)]
    left = max(i for i in boundaries if i <= start)
    right = min(i for i in boundaries if i >= end)
    if right - left > EXCERPT_LIMIT:
        after_word = value.rfind(" ", max(left, start - 190), start)
        before_word = value.find(" ", min(right, end + 190), right)
        left = left if start - left <= 190 else (after_word + 1 if after_word != -1 else start)
        right = right if right - end <= 190 else (before_word if before_word != -1 else end)
    raw = value[left:right]
    left += len(raw) - len(raw.lstrip())
    right -= len(raw) - len(raw.rstrip())
    return {"kind": "topic", "paper_id": pid, "record_id": record["topic_id"], "field": record["field"],
            "text": value[left:right], "start": left, "end": right, "match": record["quote"],
            "match_start": start, "match_end": end}


def citation_proofs(event):
    proofs = []
    for record in event["proofs"]:
        if "target_work_id" in record:
            locator = f'{record["work_id"]} · {record["field"]}'
            text = f'{record["field"]} = {record["target_work_id"]}'
        else:
            locator = f'{record["source_file"]} · dòng dữ liệu {record["row_index"]}'
            text = f'arXiv {record["arxiv_id"]} · tài liệu tham khảo {record["ref_index"]} ({record["match_method"]})'
        proofs.append({"kind": "citation", "paper_id": event["citing_paper"],
                       "record_id": event["citation_id"], "field": locator, "text": text, "record": record})
    return proofs


@dataclass
class EvidenceGraph:
    label: str
    nodes: dict = field(default_factory=dict)
    edges: list = field(default_factory=list)

    def node(self, identity, label, kind, column, row, *, focus=False):
        self.nodes.setdefault(identity, {"id": identity, "label": label, "kind": kind,
                                         "column": column, "row": row, "focus": focus})

    def edge(self, left, right, relation, source, detail, *, step=None, related=False, curve=0, proofs=()):
        self.edges.append({
            "id": f"E{len(self.edges) + 1}", "from": left, "to": right,
            "relation": relation, "label": RELATIONS[relation], "detail": detail,
            "source_ref": source["source_ref"], "paper_id": source["paper_id"],
            "step": step, "related": related, "curve": curve, "directed": relation != "COAUTHOR_WITH",
            "proofs": list(proofs),
        })


def evidence_graphs(result, corpus):
    sources = {s["paper_id"]: s for s in result["sources"]}
    if result.get("anchor"):
        sources[result["anchor"]["paper_id"]] = result["anchor"]
    graphs = []
    for row in result.get("semantic_paths", []):
        from .semantic import validate
        from .aliases import canonical_id, canonical_name
        validate(row, corpus.papers)
        pid = row["paper_id"]
        source = sources[pid]
        m,t = row["spans"]
        graph = EvidenceGraph(f'{source["source_ref"]} · {m["name"]} → {t["name"]}')
        graph.node(pid,source["title"],"paper",.5,0)
        for step,span in enumerate((m,t),1):
            graph.node(canonical_id(span),canonical_name(span["kind"],span["name"]),span["kind"].lower(),.5,step,focus=True)
            proof = dict(kind="semantic",paper_id=pid,record_id=row["batch"],field=row["field"],
                         start=row["start"],end=row["end"],text=row["quote"],match=span["name"],
                         match_start=span["start"],match_end=span["end"])
            graph.edge(pid if step==1 else canonical_id(m),canonical_id(span),"MENTIONS_METHOD" if step==1 else row["relation"],
                       source,"Ứng viên do máy nhận dạng, chưa chấm tay.",step=step,proofs=[proof])
        graphs.append(graph)
    for path in result.get("support_paths", []):
        graph = EvidenceGraph(path["label"])
        source = sources[path["paper_id"]]
        pid = source["paper_id"]
        authors = [edge for edge in path["edges"] if edge["relation"] == "AUTHORED"]
        for index, edge in enumerate(authors):
            graph.node(edge["from_id"], edge["from_label"], "author", index, 0, focus=True)
            graph.node(edge["to_id"], edge["to_label"], "paper", .5, 1)
            graph.edge(edge["from_id"], edge["to_id"], "AUTHORED", source, edge["evidence"], step=1,
                       proofs=[authorship_proof(corpus, pid, edge["from_id"])])
        topic = next((edge for edge in path["edges"] if edge["relation"] == "HAS_TOPIC"), None)
        if topic:
            graph.node(topic["to_id"], topic["to_label"], "topic", .5, 2, focus=True)
            graph.edge(topic["from_id"], topic["to_id"], "HAS_TOPIC", source, topic["evidence"], step=2,
                       proofs=[topic_proof(corpus, pid, topic["to_label"])])
        left, right = (a["from_id"] for a in authors)
        graph.edge(left, right, "COAUTHOR_WITH", source, "Hai tác giả cùng có tên trên bài báo này.",
                   related=True, curve=-24, proofs=[authorship_proof(corpus, pid, a) for a in (left, right)])
        # Use affiliation on this exact paper. Place a shared agency above both authors to keep its arrows clear.
        organizations = [next((o for o in sorted(corpus.paper_orgs.get(source["paper_id"], ()))
                               if author in corpus.affiliations[source["paper_id"], o] and corpus.organizations.get(o)), None)
                         for author in (left, right)]
        shared = organizations[0] == organizations[1]
        for index, (author, org) in enumerate(zip((left, right), organizations, strict=True)):
            if org is not None:
                graph.node(org, corpus.organizations[org], "org", .5 if shared else index, -.85 if shared else 1.7)
                graph.edge(author, org, "AFFILIATED_WITH", source,
                           f'Cơ quan được ghi cùng tên tác giả trên bài năm {source["year"]}.', related=True,
                           proofs=[authorship_proof(corpus, pid, author, org)])
        graphs.append(graph)

    if result["path"]:
        graph = EvidenceGraph("Đường đồng tác giả")
        for index, row in enumerate(result["path"]):
            left, right = row["source_id"], row["target_id"]
            graph.node(left, row["source"], "author", .12, index, focus=index == 0)
            graph.node(right, row["target"], "author", .12, index + 1, focus=index == len(result["path"]) - 1)
            source = sources[row["paper_id"]]
            graph.edge(left, right, "COAUTHOR_WITH", source,
                       f'Có {row["papers_in_slice"]} bài chung trong phạm vi câu hỏi. Bài dẫn có cả hai tác giả.',
                       step=index + 1,
                       proofs=[authorship_proof(corpus, source["paper_id"], a) for a in (left, right)])
        for index, row in enumerate(result["path"]):
            left, right = row["source_id"], row["target_id"]
            source = sources[row["paper_id"]]
            pid = source["paper_id"]
            graph.node(pid, source["title"], "paper", .92, index + .5)
            for author in (left, right):
                if not any(e["from"] == author and e["to"] == pid for e in graph.edges):
                    graph.edge(author, pid, "AUTHORED", source, "Danh sách tác giả trên bài.", related=True,
                               proofs=[authorship_proof(corpus, pid, author)])
        graphs.append(graph)

    for event in result.get("citation_evidence", []):
        citing, cited = (sources[event[k]] for k in ("citing_paper", "cited_paper"))
        graph = EvidenceGraph((cited if cited["source_ref"] != "Gốc" else citing)["title"])
        graph.node(citing["paper_id"], citing["title"], "paper", .5, 0, focus=citing["source_ref"] == "Gốc")
        graph.node(cited["paper_id"], cited["title"], "paper", .5, 1.25, focus=cited["source_ref"] == "Gốc")
        graph.edge(citing["paper_id"], cited["paper_id"], "CITES_PAPER", citing,
                   "Chiều mũi tên đi từ bài trích dẫn đến bài được trích dẫn.", step=1,
                   proofs=citation_proofs(corpus.citation_events[citing["paper_id"], cited["paper_id"]]))
        graphs.append(graph)
    return graphs


MAX_OVERVIEW_PAPERS = 5
AUTHORS_PER_PAPER = 2


def overview_graph(result, corpus):
    """Fallback evidence graph: the cited papers with some of their authors and one verified topic each.

    Used when an answer has sources but no dedicated path/citation/ranking graph, so every answer
    still ships a source-linked subgraph. Only records that exist in the corpus are drawn.
    """
    sources = [s for s in result.get("sources", []) if s.get("paper_id") in corpus.papers]
    if result.get("anchor") and result["anchor"].get("paper_id") in corpus.papers \
            and all(s["paper_id"] != result["anchor"]["paper_id"] for s in sources):
        sources.insert(0, result["anchor"])
    sources = sources[:MAX_OVERVIEW_PAPERS]
    if not sources:
        return None
    graph = EvidenceGraph("Bài báo dẫn chứng, tác giả và chủ đề")
    count = len(sources)
    for index, source in enumerate(sources):
        pid = source["paper_id"]
        column = index / (count - 1) if count > 1 else .5
        graph.node(pid, source["title"], "paper", column, 1, focus=index == 0)
        authors = sorted((a for a in corpus.byline.get(pid, ()) if (pid, a) in corpus.authorship_evidence),
                         key=lambda a: corpus.names[a])[:AUTHORS_PER_PAPER]
        for offset, author in enumerate(authors):
            shift = (offset - (len(authors) - 1) / 2) * min(.22, .8 / max(count, 1))
            graph.node(author, corpus.names[author], "author", min(1, max(0, column + shift)), 0)
            graph.edge(author, pid, "AUTHORED", source, "Tên tác giả có trên bài này.", step=1,
                       proofs=[authorship_proof(corpus, pid, author)])
        topic = next((name for name in sorted(corpus.paper_topics.get(pid, ()))
                      if (pid, name) in corpus.topic_evidence), None)
        if topic:
            topic_id = corpus.topic_evidence[pid, topic]["topic_id"]
            graph.node(topic_id, topic, "topic", column, 2)
            graph.edge(pid, topic_id, "HAS_TOPIC", source, "Chủ đề được gắn từ đoạn văn trong bài.", step=2,
                       proofs=[topic_proof(corpus, pid, topic)])
    return graph if graph.edges else None


def ranking_graph(comparison, corpus):
    graph = EvidenceGraph("So sánh các cụm dẫn đầu")
    standings = comparison["standings"][:3]
    topic = comparison["topic"]
    anchor_label = topic or "Bài viết chung"
    anchor = corpus.topic_evidence[standings[0]["sample_paper_id"], topic]["topic_id"] if topic else "metric:papers"
    graph.node(anchor, anchor_label, "topic" if topic else "metric", .5, 0, focus=True)
    for index, row in enumerate(standings):
        node = f'cluster:{row["rank"]}'
        column = index / (len(standings) - 1) if len(standings) > 1 else .5
        graph.node(node, row["label"], "cluster", column, 1.45, focus=index == 0)
        graph.edges.append({
            "id": f"E{index + 1}", "from": node, "to": anchor, "relation": "TOPIC_PAPER_COUNT",
            "label": f'{row["n_papers"]} bài', "step": None, "related": False, "curve": 0, "directed": False,
            "detail": f'Cụm có {row["n_papers"]} bài chung{" gắn " + topic if topic else ""}. '
                      "Mỗi bài có ít nhất hai tác giả cùng cụm đã được nối bằng cạnh đồng tác giả.",
            "paper_ids": row["paper_ids"],
        })
    return graph


def pair_papers_graph(result, corpus):
    a, b = result["context"]["authors"]
    graph = EvidenceGraph("Bài viết chung của hai tác giả")
    graph.node(a, corpus.names[a], "author", 0, 0, focus=True)
    graph.node(b, corpus.names[b], "author", 1, 0, focus=True)
    papers = result["paper_sets"][0]["paper_ids"]
    graph.edges.append({
        "id": "E1", "from": a, "to": b, "relation": "COAUTHOR_WITH", "label": f"{len(papers)} bài chung",
        "detail": "Mỗi bài được tính có cả hai tên trong danh sách tác giả.",
        "step": None, "related": False, "curve": 0, "directed": False, "paper_ids": papers,
    })
    source = result["sources"][0]
    paper_id = source["paper_id"]
    graph.node(paper_id, source["title"], "paper", .5, 1)
    for person in (a, b):
        graph.edge(person, paper_id, "AUTHORED", source, "Tên tác giả có trên bài này.", related=True,
                   proofs=[authorship_proof(corpus, paper_id, person)])
    return graph


def collaboration_profile_graph(profile, topic, corpus):
    source = profile["paper"]
    pid = source["paper_id"]
    graph = EvidenceGraph("Hai tác giả trên cùng bài")
    graph.node(pid, source["title"], "paper", .5, 1.75, focus=True)
    branches = [a["organizations"] for a in profile["authors"]]
    shared = all(branches) and branches[0][0]["id"] == branches[1][0]["id"]
    for column, author in enumerate(profile["authors"]):
        identity = author["id"]
        graph.node(identity, author["name"], "author", column, .7, focus=True)
        graph.edge(identity, pid, "AUTHORED", source, "Tác giả có tên trên bài này.", step=1,
                   proofs=[authorship_proof(corpus, pid, identity)])
        if author["organizations"]:
            org = author["organizations"][0]
            graph.node(org["id"], org["name"], "org", .5 if shared else column, -.35)
            graph.edge(identity, org["id"], "AFFILIATED_WITH", source,
                       "Cơ quan được ghi cho chính tác giả này trên cùng bài.", step=2,
                       proofs=[authorship_proof(corpus, pid, identity, org["id"])])
    if topic:
        graph.node(topic["topic_id"], topic["name"], "topic", .5, 2.8)
        field = "Tiêu đề" if topic["field"] == "title" else "Tóm tắt"
        graph.edge(pid, topic["topic_id"], "HAS_TOPIC", source,
                   f'{field} có đoạn khớp “{topic["quote"]}”.', step=3, proofs=[topic_proof(corpus, pid, topic["name"])])
    return graph


def graph_html(graph, sources, *, basis=()):
    """Pass graph data as inert JSON in an isolated frame. Links are restricted to HTTPS."""
    def paper(s):
        url = s.get("url") or ""
        parsed = urlsplit(url)
        return {"title": s["title"], "year": s["year"], "venue": s["venue"],
                "url": url if parsed.scheme == "https" and parsed.hostname else ""}
    data = {"nodes": list(graph.nodes.values()), "edges": graph.edges,
            "proof_labels": PROOF_LABELS,
            "papers": {s["source_ref"]: paper(s) for s in sources},
            "basis": {s["paper_id"]: paper(s) for s in basis}}
    serialized = json.dumps(data, ensure_ascii=False).replace("<", r"\u003c").replace(">", r"\u003e").replace("&", r"\u0026")
    replacements = {"__GRAPH_JSON__": serialized, "__GRAPH_LABEL__": escape(graph.label)}
    return re.sub(r"__GRAPH_(?:JSON|LABEL)__", lambda match: replacements[match[0]], ASSET.read_text(encoding="utf-8"))
