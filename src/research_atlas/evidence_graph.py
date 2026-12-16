"""Project each answer's verified edges into a readable, source-linked subgraph."""
from dataclasses import dataclass, field
from html import escape
import itertools
import json
from pathlib import Path
import re
from urllib.parse import urlsplit

from .aliases import canonical_id
from .answering import EXCERPT_LIMIT, SENTENCE_BREAK
from .relation_graph import RELATIONS as CATALOG, DERIVED_CAVEAT, derived_relation, derived_shared, kind_of

ASSET = Path(__file__).with_name("assets") / "evidence_graph.html"
RELATIONS = {
    "MENTIONS_METHOD": "Nhắc đến phương pháp",
    "TASK_IN_PAPER": "Được nhắc trong bài",
    "CANDIDATE_USES_DATASET": "Liên hệ với bộ dữ liệu",
    "CANDIDATE_USED_FOR": "Ứng dụng cho bài toán",
    "AUTHORED": "Viết bài",
    "HAS_TOPIC": "Gắn chủ đề",
    "COAUTHOR_WITH": "Đồng tác giả",
    "CITES_PAPER": "Trích dẫn",
    "AFFILIATED_WITH": "Cơ quan trên bài",
    "SHARED_PAPER": "Cùng có mặt trên bài",
    "QUERY": "Truy vấn",
    "CONTAINS": "Gồm",
    "INTERSECT": "Giao",
    "UNION": "Hợp",
    "DIFFERENCE": "Trừ",
    "WRITES_ABOUT": "Viết về",
    "RETRIEVED": "Truy xuất",
}
for _name, _spec in CATALOG.items():          # every relation of the catalogue has a Vietnamese label
    RELATIONS.setdefault(_name, _spec[3])
RELATIONS.setdefault("CITES", "Trích dẫn")
PROOF_LABELS = {"semantic": "Câu gốc của ứng viên", "byline": "Dòng tác giả", "affiliation": "Cơ quan trong dòng tác giả",
                "topic": "Đoạn gắn chủ đề", "citation": "Bản ghi tài liệu tham khảo"}


def relation_name(relation):
    """Edges are labelled with the relation's own identifier (AUTHORED, PART_OF ...), never a translation."""
    return "CITES" if relation == "CITES_PAPER" else relation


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
    links: list = field(default_factory=list)  # thin unlabeled lines, e.g. co-authorship inside a cluster
    sources: list = field(default_factory=list)  # extra papers that edge source_refs point at
    width: int = 0  # 0 lets the frame pick its default width
    steps: list = field(default_factory=list)  # reasoning steps [{n, op, call, thought, summary, total}]
    layout: str = "grid"  # "force": positions are computed from the graph itself
    compact: bool = False  # many edges: short relation labels, one colour per relation type
    basis: list = field(default_factory=list)  # papers behind aggregated edges: [{paper_id, title, year, venue, url}]

    def node(self, identity, label, kind, column, row, *, focus=False, cluster=None, note=None, ring=None, step=None):
        node = self.nodes.setdefault(identity, {"id": identity, "label": label, "kind": kind, "column": column,
                                                "row": row, "focus": focus, "cluster": cluster, "note": note, "ring": ring,
                                                "step": step, "steps": []})
        if step is not None and step not in node["steps"]:
            node["steps"].append(step)       # an element is drawn once but belongs to every step that used it

    def edge(self, left, right, relation, source, detail, *, step=None, related=False, curve=0, proofs=()):
        self.edges.append({
            "id": f"E{len(self.edges) + 1}", "from": left, "to": right,
            "relation": relation, "label": relation_name(relation), "detail": detail,
            "source_ref": source["source_ref"], "paper_id": source["paper_id"],
            "step": step, "related": related, "curve": curve, "directed": relation != "COAUTHOR_WITH",
            "proofs": list(proofs),
        })


def walk_graph(walk, sources, corpus):
    """Arrows follow the traversal. Inverse labels retain the stored direction."""
    graph = EvidenceGraph(walk["label"])
    names = {"MENTIONS_TASK": "Được nhắc trong", "MENTIONS_METHOD": "Được nhắc trong", "AUTHORED": "Do tác giả viết",
             "CITES": "Được trích dẫn bởi"}
    for step, edge in enumerate(walk["edges"], 1):
        left, right, pid = edge["left"], edge["right"], edge["paper_id"]
        if step > 1 and graph.edges[-1]["to"] != left:
            raise ValueError("Disconnected path")
        relation = edge["relation"]
        proof = edge["proofs"][0]
        if proof["paper_id"] != pid:
            raise ValueError("Wrong edge witness")
        if proof["kind"] in {"semantic","topic"}:
            value = corpus.papers[pid][proof["field"]]
            if (not proof["start"] <= proof["match_start"] < proof["match_end"] <= proof["end"]
                    or value[proof["start"]:proof["end"]] != proof["text"]
                    or value[proof["match_start"]:proof["match_end"]] != proof["match"]):
                raise ValueError("Wrong evidence offset")
        if relation in {"MENTIONS_TASK", "MENTIONS_METHOD"}:
            task = relation == "MENTIONS_TASK"
            node = canonical_id({"kind": "Task" if task else "Method", "name": proof["match"]})
            if (left, right, edge["reverse"]) != ((node, pid, True) if step == 1 else (pid, node, False)):
                raise ValueError("Wrong semantic endpoint")
        if relation == "HAS_TOPIC" and (left != pid or topic_proof(corpus, pid, right) != proof):
            raise ValueError("Wrong topic")
        if relation=="CITES":
            pair = (right,left) if edge["reverse"] else (left,right)
            if pair[0]!=pid or citation_proofs(corpus.citation_events[pair])!=edge["proofs"]:
                raise ValueError("Wrong citation")
        if relation=="AUTHORED" and (pid!=left or authorship_proof(corpus,pid,right)!=proof):
            raise ValueError("Wrong author")
        if relation=="AFFILIATED_WITH" and (left not in corpus.affiliations.get((pid,right),()) or
                authorship_proof(corpus,pid,left,right)!=proof):
            raise ValueError("Wrong affiliation")
        for index,node in enumerate((left,right),step-1):
            kind=kind_of(node)
            if kind=="paper":label=corpus.papers[node]["title"]
            elif kind=="author":label=corpus.names[node]
            elif kind=="org":label=corpus.organizations[node]
            elif kind=="topic":label=node
            else:label=proof["match"]
            graph.node(node,label,kind,.5,index,focus=index in {0,len(walk["edges"])})
        direction="đi ngược chiều cạnh" if edge["reverse"] else "đi theo chiều cạnh"
        graph.edge(left,right,relation,sources[pid],f"{relation} · {direction}.",step=step,proofs=edge["proofs"])
        if edge["reverse"]:
            graph.edges[-1].update(label=names[relation],reverse=True)
    return graph


def evidence_graphs(result, corpus):
    if result.get("agent_graph"):
        return [graph_from_dict(result["agent_graph"])]
    sources = {s["paper_id"]: s for s in result["sources"]}
    if result.get("anchor"):
        sources[result["anchor"]["paper_id"]] = result["anchor"]
    graphs = []
    if result.get("metrics"):
        graph = EvidenceGraph("Thống kê trên các bài có trong kho")
        for i, (label, number) in enumerate(result["metrics"].items()):
            graph.node("metric:"+label, f"{number:,} {label}".replace(",", "."), "metric", i, 0, focus=True)
        graphs.append(graph)
    for walk in result.get("walks", []):
        graphs.append(walk_graph(walk, sources, corpus))
    for row in result.get("task_paths", []):
        pid = row["paper_id"]
        source = sources[pid]
        task, method = row["task"], row["method"]
        abstract = corpus.papers[pid]["abstract"]
        for proof in (task, method):
            if (pid != proof["paper_id"] or abstract[proof["start"]:proof["end"]] != proof["text"]
                    or abstract[proof["match_start"]:proof["match_end"]] != proof["match"]
                    or not proof["start"] <= proof["match_start"] < proof["match_end"] <= proof["end"]):
                raise ValueError("Sai vị trí bằng chứng trong tóm tắt")
        graph = EvidenceGraph(f'{source["source_ref"]} · {method["match"]}')
        graph.node("task",task["match"],"task",.5,0,focus=True)
        graph.node(pid,source["title"],"paper",.5,1)
        graph.node("method",method["match"],"method",.5,2,focus=True)
        graph.edge("task",pid,"TASK_IN_PAPER",source,"Bối cảnh nêu trong tóm tắt.",step=1,proofs=[task])
        graph.edge(pid,"method","MENTIONS_METHOD",source,"Đoạn nêu phương pháp trong cùng bài.",step=2,proofs=[method])
        graphs.append(graph)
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

    extra = routes_graph(result, corpus)
    if extra is not None:
        graphs.append(extra)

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


def routes_graph(result, corpus):
    """All non-co-author routes between two authors in one picture, one row per route."""
    from .chat import evidence_link
    routes = result.get("routes") or []
    if not routes:
        return None
    a, b = result["context"]["authors"]
    graph = EvidenceGraph("Các đường nối khác: cơ quan, chủ đề, trích dẫn")
    graph.width = 1100
    refs = {}

    def source(pid):
        if pid not in refs:
            refs[pid] = f"R{len(refs) + 1}"
            paper = corpus.papers[pid]
            graph.sources.append({"source_ref": refs[pid], "paper_id": pid, "title": paper["title"],
                                  "year": paper["year"], "venue": paper.get("venue"), "url": evidence_link(paper)})
        return next(s for s in graph.sources if s["paper_id"] == pid)

    middle = (len(routes) - 1) * 1.15 / 2
    graph.node(a, corpus.names[a], "author", .03, middle, focus=True)
    graph.node(b, corpus.names[b], "author", .97, middle, focus=True)
    for index, route in enumerate(routes):
        row, chain = index * 1.15, route["chain"]
        ids = []
        for position, node in enumerate(chain):
            identity = node["id"] if node["id"] in (a, b) else f'route{index}:{node["id"]}'
            ids.append(identity)
            graph.node(identity, node["label"], node["kind"], .03 + .94 * position / (len(chain) - 1), row)
        for step, hop in enumerate(route["hops"], 1):
            left, right, pid = ids[hop["from"]], ids[hop["to"]], hop["paper_id"]
            relation = hop["relation"]
            if relation in ("AUTHORED", "AFFILIATED_WITH"):
                author = chain[hop["from"]]["id"]
                org = chain[hop["to"]]["id"] if relation == "AFFILIATED_WITH" else None
                proofs = [authorship_proof(corpus, pid, author, org)]
            elif relation == "HAS_TOPIC":
                proofs = [topic_proof(corpus, pid, chain[hop["to"]]["label"])]
            elif relation == "CITES_PAPER":
                cited = chain[hop["to"]]["id"]
                proofs = citation_proofs(corpus.citation_events[pid, cited])
            else:
                proofs = []
            graph.edge(left, right, relation, source(pid), f'{route["title"]}: {hop["detail"]}', step=step, proofs=proofs)
    return graph


STEP_ROWS = 8        # result rows drawn per step; the exact total is in the step panel and on the set node
BASIS_LIMIT = 60     # papers listed behind one aggregated edge
KIND_VI = {"paper": "bài", "author": "tác giả", "org": "cơ quan", "topic": "chủ đề"}
COMPUTED = {"QUERY", "CONTAINS", "INTERSECT", "UNION", "DIFFERENCE", "WRITES_ABOUT", "RETRIEVED"}


PAPER_EDGES = 30          # papers drawn one by one for a 'papers of X' step; the exact total stays in the step summary


def agent_graph(steps, corpus, refs=None):
    """The agent's whole run as one graph. Each tool call adds to it, tagged with its step:

    - the entities a call starts from (author, topic, organization ...),
    - one *set node* for the call's result ("345 bài", "53 tác giả") fed by those inputs and earlier sets,
    - the top result rows, linked to the set with their counts,
    - or, for path / neighbours / community calls, the real relations with their source papers.
    Aggregated edges list the papers they count, so no total is asserted without its evidence.
    """
    from .chat import evidence_link
    graph = EvidenceGraph("Các bước suy luận trên đồ thị")
    graph.layout, graph.compact, graph.width = "force", True, 1100
    by_paper = {pid: ref for ref, pid in (refs or {}).items()}
    extra, basis_ids, set_of = {}, set(), {}

    def paper_row(pid):
        paper = corpus.papers[pid]
        return {"paper_id": pid, "title": paper["title"], "year": paper["year"], "venue": paper.get("venue"),
                "url": evidence_link(paper)}

    def source(pid):
        ref = by_paper.get(pid)
        if ref is None:
            ref = extra.setdefault(pid, f"R{len(extra) + 1}")
            if not any(s["paper_id"] == pid for s in graph.sources):
                graph.sources.append({"source_ref": ref, **paper_row(pid)})
        return {"source_ref": ref, "paper_id": pid}

    def entity(kind, identity, step, label=None, **extra_args):
        label = label or {"author": corpus.names, "org": corpus.organizations}.get(kind, {}).get(identity) \
            or (corpus.papers[identity]["title"] if kind == "paper" and identity in corpus.papers else None) \
            or (identity.split(":", 1)[1] if kind in ("country", "venue") else identity)
        graph.node(f"{kind}:{identity}", label, kind, 0, 0, step=step, **extra_args)
        return f"{kind}:{identity}"

    drawn = set()

    def mark(frm, to, relation, step):
        for edge in graph.edges:
            if edge["from"] == frm and edge["to"] == to and edge["relation"] == relation:
                edge.setdefault("steps", [edge.get("step")])
                if step not in edge["steps"]:
                    edge["steps"].append(step)
                return

    def computed(frm, to, relation, step, *, label=None, detail="", paper_ids=(), directed=True, curve=0, inferred=False):
        if (frm, to, relation) in drawn:
            mark(frm, to, relation, step)
            return
        drawn.add((frm, to, relation))
        ids = list(dict.fromkeys(paper_ids))[:BASIS_LIMIT]
        basis_ids.update(ids)
        graph.edges.append({"id": f"E{len(graph.edges) + 1}", "from": frm, "to": to, "relation": relation,
                            "label": label or RELATIONS.get(relation, relation), "detail": detail, "step": step,
                            "related": relation in COMPUTED and not inferred, "curve": curve, "directed": directed,
                            "inferred": inferred, "proofs": [],
                            **({"paper_ids": ids} if ids else {})})

    def proofs_for(edge):
        kind, pid, left, right = edge["relation"], edge["paper_id"], edge["from"], edge["to"]
        try:
            if kind == "AUTHORED":
                return [authorship_proof(corpus, pid, left["id"])]
            if kind == "AFFILIATED_WITH":
                return [authorship_proof(corpus, pid, left["id"], right["id"])]
            if kind == "HAS_TOPIC":
                return [topic_proof(corpus, pid, right["label"])]
            if kind in ("CITES", "CITES_PAPER"):
                return citation_proofs(corpus.citation_events[left["id"], right["id"]])
            if left.get("kind") == right.get("kind") == "author":
                return [authorship_proof(corpus, pid, a["id"]) for a in (left, right) if (pid, a["id"]) in corpus.authorship_evidence]
            if left.get("kind") == "org" and right.get("kind") == "author":
                return [authorship_proof(corpus, pid, right["id"], left["id"])]
        except KeyError:
            return []
        return []

    def real_edges(record, step, limit=24):
        """Relations that exist in the data, merged per (pair, relation) so parallel evidence becomes one counted edge."""
        merged = {}
        for edge in record.get("edges") or []:
            key = (edge["from"]["id"], edge["to"]["id"], edge["relation"])
            if key in merged:
                merged[key]["n"] = merged[key].get("n", 1) + edge.get("n", 1)
                merged[key]["paper_ids"] = list(dict.fromkeys([*merged[key].get("paper_ids", []), *edge.get("paper_ids", [])]))[:8]
            else:
                merged[key] = {**edge, "paper_ids": list(edge.get("paper_ids") or ([edge["paper_id"]] if edge.get("paper_id") else []))}
        keep = set(record.get("top_ids") or [])
        ranked = sorted((e for e in merged.values() if not keep or e["from"]["id"] in keep or e["to"]["id"] in keep),
                        key=lambda e: -e.get("n", 1))[:limit]
        for edge in ranked:
            a, b = edge["from"], edge["to"]
            for node in (a, b):
                entity(node["kind"], node["id"], step, node.get("label"), focus=node["id"] in (record.get("anchors") or ()))
            relation = "CITES_PAPER" if edge["relation"] == "CITES" else edge["relation"]
            directed = CATALOG.get(edge["relation"], (0, 0, True))[2]
            meaning = CATALOG.get(edge["relation"], (0, 0, 0, "", ""))[4]
            detail = (f'Bước {step}: {record.get("call", record["op"])}. {RELATIONS.get(relation, relation)}: {meaning}. '
                      + (f'{edge["n"]} bài chung.' if edge.get("n", 1) > 1 else ""))
            papers = [p for p in edge["paper_ids"] if p in corpus.papers]
            key = (f'{a["kind"]}:{a["id"]}', f'{b["kind"]}:{b["id"]}', relation)
            if key in drawn:
                mark(*key, step)
                continue
            drawn.add(key)
            if papers and relation in RELATIONS:
                graph.edge(f'{a["kind"]}:{a["id"]}', f'{b["kind"]}:{b["id"]}', relation, source(papers[0]), detail, step=step,
                           proofs=proofs_for({**edge, "paper_id": papers[0]}))
                graph.edges[-1]["directed"] = directed
                if len(papers) > 1:
                    basis_ids.update(papers)
                    graph.edges[-1]["paper_ids"] = papers[:BASIS_LIMIT]
            else:
                drawn.discard(key)
                computed(f'{a["kind"]}:{a["id"]}', f'{b["kind"]}:{b["id"]}', relation, step, detail=detail, paper_ids=papers, directed=directed)
        return bool(ranked)

    def chain_label(relations):
        """COAUTHOR_WITH x2 for a run of one relation, otherwise the relations joined with a composition sign."""
        counts = [(r, len(list(g))) for r, g in itertools.groupby(relations)]
        return " ∘ ".join(r if k == 1 else f"{r}×{k}" for r, k in counts)

    def inferred_edges(record, step, inputs):
        """The conclusion of a connect/shared step: a dashed edge straight between the two entities the question is about.

        It is not in the data. It stands for the route(s) or the common entities drawn from real edges, which is where
        its evidence lies (the detail lists them; the real edges are on the graph).
        """
        op, args = record["op"], record.get("args", {})
        pair = [args.get("a"), args.get("b")] if op == "connect" else list(args.get("ids") or [])[:2]
        if len(pair) < 2 or not all(pair):
            return
        a, b = (f"{kind_of(i)}:{i}" for i in pair)
        if op == "connect":
            routes = record.get("routes") or []
            if any(len(route["relations"]) <= 1 for route in routes):
                return  # already directly related: the real edge says it, nothing to infer
            groups = {}
            for route in routes:  # one dashed edge per kind of inference, not per route
                groups.setdefault(derived_relation(route["relations"]), []).append(route)
            papers = [e["paper_id"] for e in (record.get("edges") or []) if e.get("paper_id")][:BASIS_LIMIT]
            for index, ((name, meaning), group) in enumerate(groups.items()):
                middles = list(dict.fromkeys(corpus_label(n) for route in group for n in route["nodes"][1:-1]))
                label = name
                if name == "SHARES_COAUTHOR" and middles:
                    label = f"chung đồng tác giả: {', '.join(middles[:3])}" + (f" +{len(middles) - 3}" if len(middles) > 3 else "")
                paths = "; ".join(" → ".join(corpus_label(i) for i in route["nodes"]) for route in group[:5])
                caveat = DERIVED_CAVEAT.get(name, "không nói gì thêm ngoài chuỗi quan hệ thật")
                computed(a, b, name, step, label=label, directed=False, inferred=True,
                         curve=(-1) ** index * 38 * (1 + index // 2), paper_ids=papers if index == 0 else (),
                         detail=f"Suy luận (bước {step}): {meaning}. {len(group)} tuyến qua "
                                f'{chain_label(group[0]["relations"])}: {paths}. '
                                f"Không có nghĩa là: {caveat}. "
                                "Cạnh này không có trong dữ liệu; các cạnh thật tạo nên nó nằm trên đồ thị.")
        elif record.get("total"):
            via = args.get("via")
            name = derived_shared(via)
            computed(a, b, name, step, label=name, directed=False, inferred=True,
                     detail=f'Suy luận (bước {step}): hai nút cùng nối tới các mục chung bằng {via}. {record.get("observation", "")}. '
                            "Cạnh này không có trong dữ liệu; các cạnh thật nằm trên đồ thị.")

    def corpus_label(identity):
        return ({"author": corpus.names, "org": corpus.organizations}.get(kind_of(identity), {}).get(identity)
                or (corpus.papers[identity]["title"] if identity in corpus.papers else None)
                or (identity.split(":", 1)[1] if kind_of(identity) in ("country", "venue") else identity))

    for record in steps:
        n, op, args = record["step"], record["op"], record.get("args", {})
        graph.steps.append({"n": n, "op": op, "call": record.get("call") or op, "thought": record.get("thought", ""),
                            "summary": record.get("observation") or record.get("error") or "",
                            "total": record.get("total"), "error": bool(record.get("error"))})
        if record.get("error") or op in ("finish", "clarify", "refuse"):
            continue
        inputs = []
        for key in ("author_ids", "coauthor_of", "org_ids", "a", "b"):
            for identity in ([args[key]] if isinstance(args.get(key), str) else args.get(key) or []):
                inputs.append(entity(kind_of(identity), identity, n, focus=True))
        if isinstance(args.get("ids"), list):     # "s1" means "the result of step 1", not an entity
            inputs += [entity(kind_of(identity), identity, n, focus=True) for identity in args["ids"] if not re.fullmatch(r"s\d+", identity)]
        topics = [entity("topic", t, n) for t in args.get("topics") or []]
        for name in record.get("refs_used", []):
            if name in set_of:
                inputs.append(set_of[name])
        kind, total, top = record.get("kind"), record.get("total") or 0, record.get("rows") or []

        later_use = any(f"s{n}" in (r.get("refs_used") or ()) for r in steps)
        if op == "papers" and record.get("edges") and kind == "paper" and not later_use:      # "X's papers": one AUTHORED edge per paper, not a set node
            if real_edges(record, n, limit=PAPER_EDGES):
                continue
        if op in ("path", "community", "shared", "expand", "connect", "through_papers") or (op == "neighbors" and not args.get("source_ref")) \
                or (op == "set_op" and kind in KIND_VI and kind != "paper"):
            drew = real_edges(record, n)
            if drew:
                inferred_edges(record, n, inputs)
            if drew:
                continue
            if op == "shared":        # nothing in common: say so on the graph instead of drawing nothing
                graph.node(f"none:{n}", f'Không có {KIND_VI.get(kind, "mục")} chung', "metric", 0, 0, step=n)
                for source_id in inputs:
                    computed(source_id, f"none:{n}", "QUERY", n, label="đã kiểm", detail=f'Bước {n}: {record.get("call")}')
                continue
        if op == "authors":
            anchors = [i for i in inputs if i.startswith("author:")]
            for row in top[:STEP_ROWS]:
                author = entity("author", row["id"], n)
                for anchor in anchors:
                    if corpus.graph.has_edge(anchor.split(":", 1)[1], row["id"]):
                        pid = corpus.graph[anchor.split(":", 1)[1]][row["id"]]["paper_ids"][0]
                        graph.edge(anchor, author, "COAUTHOR_WITH", source(pid), f'Bước {n}: {record["call"]}. Đồng tác giả.',
                                   step=n, proofs=proofs_for({"relation": "COAUTHOR_WITH", "paper_id": pid,
                                                              "from": {"id": anchor.split(":", 1)[1]}, "to": {"id": row["id"]}}))
                for topic in topics:
                    computed(author, topic, "WRITES_ABOUT", n, label=f'×{row["count"]} bài',
                             detail=f'{row["label"]} có {row["count"]} bài thuộc chủ đề này (bước {n}).', paper_ids=row["paper_ids"])
            continue

        # aggregate result: a set node fed by its inputs, then the top rows linked to it
        set_id = f"set:{n}"
        label = f'{total} {KIND_VI.get(kind, "kết quả")}' if kind in KIND_VI else (record.get("value_label") or op)
        graph.node(set_id, label, kind if kind in KIND_VI else "metric", 0, 0, step=n, note=record.get("call"))
        set_of[f"s{n}"] = set_id

        for source_id in inputs + topics:
            computed(source_id, set_id, "QUERY", n, detail=f'Bước {n}: {record.get("call")}',
                     paper_ids=record.get("paper_set") or ())
        if kind in KIND_VI and top and (kind != "paper" or op == "search_text"):   # sample papers are listed on the set's edges
            group = args.get("group_by") if op == "rank" else None
            relation = {"author": "AUTHORED", "org": "AFFILIATED_WITH", "topic": "HAS_TOPIC"}.get(group or kind, "CONTAINS")
            for row in top[:STEP_ROWS]:
                item = entity(kind if op != "rank" else (group if group in KIND_VI else kind), row["id"], n)
                if op == "rank" and group in ("year", "venue"):
                    graph.node(f"value:{n}:{row['id']}", f'{row["label"]}', "metric", 0, 0, step=n)
                    item = f"value:{n}:{row['id']}"
                computed(item, set_id, relation if op == "rank" else "CONTAINS", n, label=f'×{row["count"]}' if row.get("count", 1) != 1 else None,
                         detail=f'{row["label"]}: {row["count"]} (bước {n}).', paper_ids=row.get("paper_ids", ()))
    for edge in graph.edges:      # edges carry the relation's own name (BASED_IN, COAUTHOR_WITH ...), not a translation
        edge["label"] = relation_name(edge["relation"]) if edge["label"] == RELATIONS.get(edge["relation"]) else edge["label"]
    graph.basis = [paper_row(pid) for pid in sorted(basis_ids) if pid in corpus.papers]
    return graph


def graph_from_dict(data):
    """Rebuild an EvidenceGraph that was saved inside a chat session."""
    graph = EvidenceGraph(data["label"])
    graph.nodes = {n["id"]: n for n in data["nodes"]}
    graph.edges, graph.links, graph.sources = data["edges"], data.get("links", []), data.get("sources", [])
    for edge in graph.edges:                     # sessions saved before the rename still carry translated labels
        if edge.get("relation") and edge.get("label") == RELATIONS.get(edge["relation"]):
            edge["label"] = relation_name(edge["relation"])
    graph.steps, graph.layout, graph.compact, graph.width = data.get("steps", []), data.get("layout", "grid"), \
        data.get("compact", False), data.get("width", 0)
    graph.basis = data.get("basis", [])
    return graph


def graph_to_dict(graph):
    return {"label": graph.label, "nodes": list(graph.nodes.values()), "edges": graph.edges, "links": graph.links,
            "sources": graph.sources, "steps": graph.steps, "layout": graph.layout, "compact": graph.compact,
            "width": graph.width, "basis": graph.basis}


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
    if result.get("intent") == "author" and result.get("context", {}).get("authors"):
        who = result["context"]["authors"][0]
        aliases = set(result.get("matched_author_ids", [who]))
        graph = EvidenceGraph(f"Bài của {corpus.names[who]}")
        graph.node(who, corpus.names[who], "author", .5, 0, focus=True)
        for index, source in enumerate(sources):
            pid = source["paper_id"]
            real = aliases & corpus.byline[pid]
            if len(real) != 1:
                raise ValueError("Không xác định được lượt ký tác giả")
            proof = authorship_proof(corpus, pid, real.pop())
            graph.node(pid, source["title"], "paper", index / max(1, len(sources)-1), 1)
            graph.edge(who, pid, "AUTHORED", source, f'Tên trên bài là {proof["text"]}.', step=1, proofs=[proof])
        return graph
    if result.get("intent") == "topic_ranking":
        graph = EvidenceGraph("Chủ đề và bài dẫn chứng")
        for index, row in enumerate(result["rows"]):
            pid, topic = row["sample_paper_id"], row["label"]
            source = next(s for s in result["sources"] if s["paper_id"] == pid)
            column = index / max(1,len(result["rows"])-1)
            tid = corpus.topic_evidence[pid,topic]["topic_id"]
            graph.node(pid, source["title"], "paper", column, 0)
            graph.node(tid, topic, "topic", column, 1, focus=True)
            graph.edge(pid, tid, "HAS_TOPIC", source, f'Một trong {row["n_papers"]} bài có nhãn này.',
                       step=1,proofs=[topic_proof(corpus,pid,topic)])
        return graph
    graph = EvidenceGraph("Bài báo dẫn chứng, tác giả và chủ đề")
    count = len(sources)
    for index, source in enumerate(sources):
        source = {**source, "source_ref": source.get("source_ref") or f"S{index + 1}"}      # clarify results carry no refs yet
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
    """Topic -> leading clusters. Each cluster is ONE circle holding its most active authors on a ring,
    with the real co-authorships between them drawn inside."""
    graph = EvidenceGraph("So sánh các cụm dẫn đầu")
    graph.width = 1300
    standings = comparison["standings"][:3]
    topic = comparison["topic"]
    anchor_label = topic or "Bài viết chung"
    anchor = corpus.topic_evidence[standings[0]["sample_paper_id"], topic]["topic_id"] if topic else "metric:papers"
    graph.node(anchor, anchor_label, "topic" if topic else "metric", .5, 0, focus=True)
    for index, row in enumerate(standings):
        node = f'cluster:{row["rank"]}'
        column = (2 * index + 1) / (2 * len(standings))
        members = row.get("members", ())
        graph.node(node, row["label"], "cluster", column, 2.6, focus=index == 0, cluster=node,
                   note=f'Cộng đồng Louvain có {row.get("n_members", "nhiều")} tác giả; '
                        f'{row["n_papers"]} bài chung được tính. Vòng tròn gồm các tác giả có nhiều bài nhất trong cụm, '
                        "đường nối là các cặp đã đồng tác giả (số trên đường = số bài chung).")
        for position, member in enumerate(members):
            graph.node(f'{node}:{member["id"]}', member["name"], "author", column, 2.6, cluster=node,
                       ring={"index": position, "count": len(members)},
                       note=f'{member["n_papers"]} bài trong số {row["n_papers"]} bài được tính cho cụm này.')
        shown = {m["id"] for m in members}
        graph.links += [{"from": f'{node}:{link["from"]}', "to": f'{node}:{link["to"]}', "weight": link["weight"]}
                        for link in row.get("member_links", ()) if link["from"] in shown and link["to"] in shown]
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
    data = {"nodes": list(graph.nodes.values()), "edges": graph.edges, "links": graph.links, "width": graph.width,
            "steps": graph.steps, "layout": graph.layout, "compact": graph.compact,
            "proof_labels": PROOF_LABELS,
            "papers": {s["source_ref"]: paper(s) for s in [*sources, *graph.sources]},
            "basis": {s["paper_id"]: paper(s) for s in [*basis, *graph.basis]}}
    serialized = json.dumps(data, ensure_ascii=False).replace("<", r"\u003c").replace(">", r"\u003e").replace("&", r"\u0026")
    replacements = {"__GRAPH_JSON__": serialized, "__GRAPH_LABEL__": escape(graph.label)}
    return re.sub(r"__GRAPH_(?:JSON|LABEL)__", lambda match: replacements[match[0]], ASSET.read_text(encoding="utf-8"))
