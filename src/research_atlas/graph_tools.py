"""Typed graph operations that a reasoning agent can call. Pure code, no model.

Every operation returns an `Observation`: a set of typed nodes (`items`), a scalar or table (`value`), and the
`edges` that justify it, each naming the paper that proves it. The agent reads `Observation.brief()`; the
evidence graph is drawn from `Observation.edges`.

Node kinds:   author · paper · org · topic
Relations:    AUTHORED (author->paper)      AFFILIATED_WITH (author->org, per paper)
              HAS_TOPIC (paper->topic)      CITES (paper->paper)      COAUTHOR_WITH (author<->author)
`direction="in"` walks a relation backwards (paper->author for AUTHORED, org->author for AFFILIATED_WITH, ...).
"""
from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass, field
from functools import cached_property

import networkx as nx

from .dense import DenseUnavailable, fuse
from .relation_graph import RELATIONS as ALL_RELATIONS, RelationGraph, kind_of

RELATIONS = {
    "AUTHORED": ("author", "paper"),
    "AFFILIATED_WITH": ("author", "org"),
    "HAS_TOPIC": ("paper", "topic"),
    "CITES": ("paper", "paper"),
    "COAUTHOR_WITH": ("author", "author"),
}
KINDS = ("author", "paper", "org", "topic")
GROUPS = ("author", "org", "topic", "year", "venue", "country")
SET_OPS = ("intersect", "union", "difference")
METRICS = ("small_world", "pagerank", "communities", "k_core")
MAX_EDGES = 400          # evidence edges kept per observation; totals are always exact
BRIEF_ROWS = 8


class ToolError(ValueError):
    """The call is malformed (unknown relation, wrong node kind, missing id). The agent may retry."""


@dataclass
class Observation:
    op: str
    args: dict
    kind: str                                  # node kind of `items`, or "value"
    items: list = field(default_factory=list)  # [{"id", "label", "count", "paper_ids"}]
    total: int = 0                             # exact size before truncation
    value: object = None                       # scalar / table for count, trend, network_metric
    edges: list = field(default_factory=list)  # [{"from": node, "to": node, "relation", "paper_id", "n"}]
    note: str = ""
    members: list = None                       # every id of the set, even when `items` shows only the top rows
    weights: dict = None                       # id -> count for every member
    routes: list = None                        # connect(): [{"relations": [...], "nodes": [ids...]}] one per route

    def ids(self):
        """The rows shown (what the model reads)."""
        return [item["id"] for item in self.items]

    def all_ids(self):
        """The whole set: later operations always work on this, never on a truncated view."""
        return list(self.members) if self.members is not None else self.ids()

    def brief(self, rows=BRIEF_ROWS):
        """Compact text for the model: what was found, the top rows, and the exact total."""
        if self.value is not None and not self.items:
            return f"{self.op}: {self.value}" + (f" ({self.note})" if self.note else "")
        if self.total == 0:
            return f"{self.op} → 0 {self.kind}: KHÔNG CÓ" + (f" ({self.note})" if self.note else "")
        shown = ", ".join(f'{i["label"]}' + (f' ×{i["count"]}' if i.get("count", 1) not in (None, 1) else "")
                          for i in self.items[:rows])
        more = f" … (+{self.total - rows} nữa)" if self.total > rows else ""
        return f"{self.op} → {self.total} {self.kind}: {shown}{more}" + (f" ({self.note})" if self.note else "")


class GraphTools:
    def __init__(self, chat):
        self.chat = chat
        self.data = chat.data

    # ---- indexes built once from the corpus --------------------------------------------------------------------
    @cached_property
    def topic_papers(self):
        index = defaultdict(set)
        for pid, topics in self.data.paper_topics.items():
            for topic in topics:
                index[topic].add(pid)
        return index

    @cached_property
    def countries(self):
        """ISO country code -> organization ids, from the organization records."""
        from .common import read_jsonl
        from .corpus import VIEW
        by_country = defaultdict(set)
        for row in read_jsonl(VIEW / "organizations.jsonl"):
            if row.get("country"):
                by_country[row["country"]].add(row["id"])
        return dict(by_country)

    @cached_property
    def venues(self):
        return sorted({row["venue"] for row in self.data.papers.values() if row.get("venue")})

    @cached_property
    def years(self):
        return sorted({row["year"] for row in self.data.papers.values() if row.get("year")})

    @cached_property
    def communities(self):
        parts = nx.community.louvain_communities(self.data.graph, weight="weight", seed=42)
        parts = sorted(parts, key=lambda c: (-len(c), min(c)))
        member_of = {a: i for i, part in enumerate(parts) for a in part}
        return parts, member_of

    @cached_property
    def graph(self):
        """Every relation in the data (21 types) as one typed graph; built on first use."""
        return RelationGraph(self.chat)

    # ---- labels and nodes --------------------------------------------------------------------------------------
    def label(self, kind, identity):
        if kind == "author":
            return self.data.names.get(identity, identity)
        if kind == "org":
            return self.data.organizations.get(identity, identity)
        if kind == "paper":
            return self.data.papers[identity]["title"] if identity in self.data.papers else identity
        if kind in ("method", "task", "dataset", "country", "venue"):
            return self.graph.label(identity)
        return identity

    def node(self, kind, identity):
        return {"kind": kind, "id": identity, "label": self.label(kind, identity)}

    def _check_kind(self, kind, identities):
        if kind not in ("author", "paper", "org", "topic", "method", "task", "dataset", "country", "venue"):
            raise ToolError("kind phải là một trong author, paper, org, topic, method, task, dataset, country, venue")
        if kind in ("author", "paper", "org", "topic"):
            known = {"author": self.data.names, "org": self.data.organizations, "paper": self.data.papers,
                     "topic": self.topic_papers}[kind]
        else:
            known = self.graph.adjacency
        missing = [i for i in identities if i not in known]
        if missing:
            raise ToolError(f"Không có {kind} với id {missing[:3]}")

    def _allowed(self, within=None, venue=None, year_from=None, year_to=None, topic=None):
        """Paper ids that satisfy the filters (everything when none are given)."""
        papers = set(within) if within is not None else set(self.data.papers)
        if venue:
            papers = {p for p in papers if self.data.papers[p].get("venue") == venue}
        if year_from is not None:
            papers = {p for p in papers if (self.data.papers[p].get("year") or 0) >= year_from}
        if year_to is not None:
            papers = {p for p in papers if (self.data.papers[p].get("year") or 9999) <= year_to}
        if topic:
            papers &= self.topic_papers.get(topic, set())
        return papers

    def _items(self, kind, support, *, top=None, edges=None, op="", args=None, note=""):
        """Observation from {id: set(paper ids or 1)} support; ranked by support size then label."""
        ranked = sorted(support.items(), key=lambda kv: (-len(kv[1]), self.label(kind, kv[0]), kv[0]))
        rows = [{"id": i, "label": self.label(kind, i), "count": len(s), "paper_ids": sorted(p for p in s if isinstance(p, str))[:5]}
                for i, s in (ranked[:top] if top else ranked)]
        return Observation(op, args or {}, kind, rows, len(ranked), edges=(edges or [])[:MAX_EDGES], note=note,
                           members=[i for i, _ in ranked], weights={i: len(s) for i, s in ranked})

    # ---- operations --------------------------------------------------------------------------------------------
    def papers(self, *, author=None, org=None, topic=None, venue=None, year_from=None, year_to=None,
               cites=None, cited_by=None, within=None, top=None):
        """Papers that satisfy ALL given constraints. author/org/topic/cites/cited_by accept ids (topic: names)."""
        args = {k: v for k, v in dict(author=author, org=org, topic=topic, venue=venue, year_from=year_from,
                                      year_to=year_to, cites=cites, cited_by=cited_by).items() if v not in (None, [])}
        papers = self._allowed(within, venue, year_from, year_to)
        edges = []

        def restrict(ids, kind, owners):
            nonlocal papers
            self._check_kind(kind, ids)
            found = set().union(*owners(ids)) if ids else set()
            papers &= found

        if author:
            authors = [author] if isinstance(author, str) else list(author)
            self._check_kind("author", authors)
            for a in authors:                      # every named author must be on the paper
                papers &= self.chat.author_papers[a]
        if org:
            orgs = [org] if isinstance(org, str) else list(org)
            self._check_kind("org", orgs)
            papers &= set().union(*(self.chat.org_papers[o] for o in orgs))
        if topic:
            topics = [topic] if isinstance(topic, str) else list(topic)
            self._check_kind("topic", topics)
            for t in topics:
                papers &= self.topic_papers[t]
        if cites:
            targets = [cites] if isinstance(cites, str) else list(cites)
            self._check_kind("paper", targets)
            papers &= set().union(*(self.data.cited_by[t] for t in targets))
        if cited_by:
            sources = [cited_by] if isinstance(cited_by, str) else list(cited_by)
            self._check_kind("paper", sources)
            papers &= set().union(*(self.data.references[s] for s in sources))
        ordered = sorted(papers, key=lambda p: (-(self.data.papers[p].get("year") or 0), p))
        shown = ordered[:top] if top else ordered
        for p in shown[:MAX_EDGES]:
            for a in (author if isinstance(author, list) else [author] if author else []):
                edges.append({"from": self.node("author", a), "to": self.node("paper", p), "relation": "AUTHORED", "paper_id": p, "n": 1})
            for t in (topic if isinstance(topic, list) else [topic] if topic else []):
                edges.append({"from": self.node("paper", p), "to": self.node("topic", t), "relation": "HAS_TOPIC", "paper_id": p, "n": 1})
        rows = [{"id": p, "label": self.data.papers[p]["title"], "count": 1, "paper_ids": [p]} for p in shown]
        named = [f"{label} {self._name(kind, i)}" for label, kind, given in
                 (("tác giả", "author", author), ("cơ quan", "org", org)) if given
                 for i in ([given] if isinstance(given, str) else given)]
        named += [f"chủ đề {t}" for t in ([topic] if isinstance(topic, str) else topic or [])]
        return Observation("papers", args, "paper", rows, len(ordered), edges=edges[:MAX_EDGES],
                           members=ordered, weights={p: 1 for p in ordered},
                           note=("các bài của " + " và ".join(named)) if named else "")

    def authors(self, *, coauthor_of=None, topics=None, org_ids=None, venue=None, year_from=None, year_to=None, top=None):
        """Authors that satisfy ALL given constraints (the author-side twin of `papers`).

        coauthor_of: co-authors of each listed author (must co-author with every one of them)
        topics: have at least one paper on each listed topic (within the venue/year window)
        org_ids: affiliated with at least one of the listed organizations on some paper in the window
        `count` of each author = their papers inside the window that match the topics (or all their papers).
        """
        args = {k: v for k, v in dict(coauthor_of=coauthor_of, topics=topics, org_ids=org_ids, venue=venue,
                                      year_from=year_from, year_to=year_to).items() if v not in (None, [])}
        window = self._allowed(None, venue, year_from, year_to)
        chat, d = self.chat, self.data
        pools, edges = [], []
        anchors = [coauthor_of] if isinstance(coauthor_of, str) else list(coauthor_of or [])
        self._check_kind("author", anchors)
        for a in anchors:
            pools.append({o for o, e in (d.graph[a].items() if a in d.graph else ()) if set(e["paper_ids"]) & window})
        topic_list = [topics] if isinstance(topics, str) else list(topics or [])
        self._check_kind("topic", topic_list)
        topical = defaultdict(set)
        for t in topic_list:
            on_topic = window & self.topic_papers[t]
            writers = {a for p in on_topic for a in d.byline[p] if (p, a) in d.authorship_evidence}
            pools.append(writers)
            for p in on_topic:
                for a in d.byline[p]:
                    if (p, a) in d.authorship_evidence:
                        topical[a].add(p)
        org_list = [org_ids] if isinstance(org_ids, str) else list(org_ids or [])
        self._check_kind("org", org_list)
        if org_list:
            pools.append({a for o in org_list for p in chat.org_papers[o] & window for a in d.affiliations[p, o]})
        if not pools:
            raise ToolError("authors cần ít nhất một điều kiện: coauthor_of, topics hoặc org_ids")
        found = set.intersection(*pools) - set(anchors)
        support = {a: (topical[a] if topic_list else chat.author_papers[a] & window) for a in found}
        for a, papers in support.items():
            for anchor in anchors:
                if anchor in d.graph and a in d.graph[anchor] and len(edges) < MAX_EDGES:
                    shared = self.chat._newest(set(d.graph[anchor][a]["paper_ids"]) & window)
                    edges.append({"from": self.node("author", anchor), "to": self.node("author", a), "relation": "COAUTHOR_WITH",
                                  "paper_id": shared[0], "n": len(shared)})
            for p in sorted(papers)[:2]:
                for t in topic_list:
                    if len(edges) < MAX_EDGES:
                        edges.append({"from": self.node("author", a), "to": self.node("paper", p), "relation": "AUTHORED", "paper_id": p, "n": 1})
        return self._items("author", support, top=top, edges=edges, op="authors", args=args)

    SHARED_ALIAS = {"org": "AFFILIATED_WITH", "coauthor": "COAUTHOR_WITH", "topic": "TOPIC"}

    def shared(self, ids, via, *, top=None):
        """What two or more nodes have in common along one relation type (`via` = a relation name, or "TOPIC").

        "TOPIC" means the topics of the papers each author wrote. Every other `via` is a relation of the catalogue:
        AFFILIATED_WITH → shared organizations, COAUTHOR_WITH → shared co-authors,
        COLLABORATES_WITH → organizations that both collaborate with, and so on.
        Evidence: the real edge from EVERY anchor to each common node.
        """
        via = self.SHARED_ALIAS.get(via, via)
        if via != "TOPIC" and via not in ALL_RELATIONS:
            raise ToolError(f"via phải là TOPIC hoặc một trong {list(ALL_RELATIONS)}")
        ids = [ids] if isinstance(ids, str) else list(dict.fromkeys(ids or []))
        if len(ids) < 2:
            raise ToolError("shared cần ít nhất hai nút trong ids")
        anchors_kind = {kind_of(i) for i in ids}
        if len(anchors_kind) != 1:
            raise ToolError("các nút trong ids phải cùng loại")
        anchor_kind = anchors_kind.pop()
        self._check_kind(anchor_kind, ids)
        d = self.data
        per, edges = {}, {}
        for a in ids:
            if via == "TOPIC":
                if anchor_kind != "author":
                    raise ToolError("TOPIC chỉ dùng cho tác giả")
                support, sample = defaultdict(set), {}
                for p in self.chat.author_papers[a]:
                    for t in d.paper_topics[p]:
                        support[t].add(p)
                        sample.setdefault(t, p)
                per[a] = support
                edges[a] = defaultdict(list, {t: [{"from": self.node("author", a), "to": self.node("paper", sample[t]), "relation": "AUTHORED",
                                                    "paper_id": sample[t], "paper_ids": [sample[t]], "n": 1},
                                                   {"from": self.node("paper", sample[t]), "to": self.node("topic", t), "relation": "HAS_TOPIC",
                                                    "paper_id": sample[t], "paper_ids": [sample[t]], "n": len(support[t])}] for t in support})
            else:
                support, raw = defaultdict(set), {}
                for relation, other, outward, weight, papers in self.graph.neighbors(a, {via}):
                    support[other].update(papers or (other,))
                    raw[other] = (outward, weight, papers)
                per[a] = support
                edges[a] = {"raw": raw}
        common = set.intersection(*(set(m) for m in per.values())) - set(ids)
        counts = {k: min(len(per[a][k]) for a in ids) for k in common}
        ordered = sorted(common, key=lambda k: (-counts[k], self.graph.label(k) if kind_of(k) != "topic" else k, k))
        shown = ordered[:top] if top else ordered
        kind = kind_of(shown[0]) if shown else (ALL_RELATIONS[via][1] if via != "TOPIC" else "topic")
        rows = [{"id": k, "label": self.graph.label(k) if kind_of(k) != "topic" else k, "count": counts[k],
                 "paper_ids": sorted(per[ids[0]][k])[:5], "kind": kind_of(k)} for k in shown]
        def edge_for(a, k):
            if via == "TOPIC":
                return edges[a][k][:2]
            outward, weight, papers = edges[a]["raw"][k]
            x, y = (a, k) if outward else (k, a)
            return [self._edge(x, y, via, papers, weight)]

        evidence = [e for k in shown[:12] for a in ids for e in edge_for(a, k)]
        names = ", ".join(self.graph.label(a) for a in ids)
        meaning = "chủ đề" if via == "TOPIC" else ALL_RELATIONS[via][3].lower()
        def years(a, k):     # the publication years of the papers behind each link: when the author was seen there
            found = sorted({d.papers[p]["year"] for p in per[a][k] if p in d.papers and d.papers[p].get("year")})
            return f" ({', '.join(map(str, found))})" if found and via in ("AFFILIATED_WITH", "TOPIC") else ""

        detail = "; ".join(f'{rows[i]["label"]} ({", ".join(f"{self.graph.label(a)} {len(per[a][k])} bài{years(a, k)}" for a in ids)})'
                           for i, k in enumerate(shown[:6]))
        note = (f"{names} đều có [{meaning}] với: {detail}" if shown else f"{names} KHÔNG có điểm chung nào theo [{meaning}] (đã kiểm từng nút)")
        return Observation("shared", {"ids": ids, "via": via}, kind, rows, len(ordered), edges=evidence[:MAX_EDGES], note=note,
                           members=ordered, weights=counts)

    @staticmethod
    def _support(obs, identity):
        """Papers that support one result item of a neighbors() observation."""
        return [e["paper_id"] for e in obs.edges if e["to"]["id"] == identity] or [identity]

    def neighbors(self, kind, ids, relation, direction="out", *, within=None, top=None):
        """Walk one relation from a set of nodes. `count` of each result = distinct supporting papers."""
        if relation not in RELATIONS:
            raise ToolError(f"relation phải là một trong {tuple(RELATIONS)}")
        source_kind, target_kind = RELATIONS[relation]
        if direction not in ("out", "in"):
            raise ToolError("direction phải là out hoặc in")
        if direction == "in":
            source_kind, target_kind = target_kind, source_kind
        if kind != source_kind:
            raise ToolError(f"{relation} theo chiều {direction} đi từ {source_kind}, không phải {kind}")
        ids = [ids] if isinstance(ids, str) else list(ids)
        self._check_kind(kind, ids)
        allowed = set(within) if within is not None else None
        support, edges = defaultdict(set), []

        def link(src, dst, paper):
            if allowed is not None and paper not in allowed:
                return
            support[dst].add(paper)
            if len(edges) < MAX_EDGES:
                a, b = (src, dst) if direction == "out" else (dst, src)
                ka, kb = RELATIONS[relation]
                edges.append({"from": self.node(ka, a), "to": self.node(kb, b), "relation": relation, "paper_id": paper, "n": 1})

        d, chat = self.data, self.chat
        for src in ids:
            if relation == "AUTHORED":
                if direction == "out":
                    for p in chat.author_papers[src]:
                        link(src, p, p)
                else:
                    for a in d.byline[src]:
                        if (src, a) in d.authorship_evidence:
                            link(src, a, src)
            elif relation == "AFFILIATED_WITH":
                if direction == "out":
                    for p in chat.author_papers[src]:
                        for o in d.paper_orgs[p]:
                            if src in d.affiliations[p, o] and d.organizations.get(o):
                                link(src, o, p)
                else:
                    for p in chat.org_papers[src]:
                        for a in d.affiliations[p, src]:
                            link(src, a, p)
            elif relation == "HAS_TOPIC":
                if direction == "out":
                    for t in d.paper_topics[src]:
                        link(src, t, src)
                else:
                    for p in self.topic_papers[src]:
                        link(src, p, p)
            elif relation == "CITES":
                for p in (d.references[src] if direction == "out" else d.cited_by[src]):
                    link(src, p, src if direction == "out" else p)
            else:  # COAUTHOR_WITH is symmetric
                if src in d.graph:
                    for other, edge in d.graph[src].items():
                        for p in edge["paper_ids"]:
                            link(src, other, p)
        return self._items(target_kind, support, top=top, edges=edges, op="neighbors",
                           args={"kind": kind, "ids": ids, "relation": relation, "direction": direction})

    def _edge(self, x, y, relation, papers, weight):
        return {"from": self.node(kind_of(x), x), "to": self.node(kind_of(y), y), "relation": relation,
                "paper_id": papers[0] if papers else None, "paper_ids": list(papers[:6]), "n": weight}

    def relation_catalog(self):
        return self.graph.schema()

    def expand(self, ids, relations=None, direction="both", *, top=None):
        """One step along ANY relation types from a node set. `relations` None means all of them.

        Each result's count = distinct papers that support the link; each edge keeps its relation type.
        """
        ids = [ids] if isinstance(ids, str) else list(ids or [])
        if not ids:
            raise ToolError("expand cần ids hoặc source_ref")
        names = [relations] if isinstance(relations, str) else list(relations or [])
        bad = [n for n in names if n not in ALL_RELATIONS]
        if bad:
            raise ToolError(f"Không có quan hệ {bad[:2]}; dùng một trong {list(ALL_RELATIONS)}")
        if direction not in ("out", "in", "both"):
            raise ToolError("direction phải là out, in hoặc both")
        missing = [i for i in ids if i not in self.graph.adjacency]
        if missing:
            raise ToolError(f"Không có nút {missing[:2]}; chỉ dùng id đã cho")
        wanted = set(names) or None
        support, edges, order = defaultdict(set), [], defaultdict(Counter)
        for src in ids:
            for relation, other, outward, weight, papers in self.graph.neighbors(src, wanted, direction):
                support[other].update(papers or (other,))
                order[other][relation] += 1
                if len(edges) < MAX_EDGES * 3:
                    a, b = (src, other) if outward else (other, src)
                    edges.append(self._edge(a, b, relation, papers, weight))
        ranked = sorted(support, key=lambda i: (-len(support[i]), self.graph.label(i), i))
        kinds = Counter(kind_of(i) for i in ranked)
        kind = next(iter(kinds)) if len(kinds) == 1 else ("mixed" if kinds else "author")
        rows = [{"id": i, "label": self.graph.label(i), "count": len(support[i]), "paper_ids": sorted(p for p in support[i] if p.startswith("paper:"))[:5],
                 "kind": kind_of(i), "via": dict(order[i])} for i in ranked[:(top or 60)]]
        kept = {r["id"] for r in rows[:12]}
        edges = [e for e in edges if e["from"]["id"] in kept or e["to"]["id"] in kept][:MAX_EDGES]
        return Observation("expand", {"ids": ids, "relations": names, "direction": direction}, kind, rows, len(ranked), edges=edges,
                           members=ranked, weights={i: len(support[i]) for i in ranked})

    def connect(self, a, b, *, relations=None, max_hops=4, k=3):
        """Shortest routes between two nodes over any relation types, preferring routes of different kinds."""
        for identity in (a, b):
            if identity not in self.graph.adjacency:
                raise ToolError(f"Không có nút {identity}; chỉ dùng id đã cho")
        names = [relations] if isinstance(relations, str) else list(relations or [])
        bad = [n for n in names if n not in ALL_RELATIONS]
        if bad:
            raise ToolError(f"Không có quan hệ {bad[:2]}")
        max_hops = max(1, min(int(max_hops or 4), 5))
        routes = self.graph.connect(a, b, relations=names or None, max_hops=max_hops, k=k)
        widened = ""
        if not routes and (names or max_hops < 4):
            # A narrow search that finds nothing proves nothing: look again over every relation up to 4 steps.
            widened = f"Không có đường chỉ qua {', '.join(names) or 'các quan hệ'} trong {max_hops} bước; tìm rộng hơn (mọi quan hệ, tới 4 bước). "
            names, max_hops = [], 4
            routes = self.graph.connect(a, b, relations=None, max_hops=max_hops, k=k)
        edges, lines, chains = [], [], []
        for steps in routes:
            parts = []
            chains.append({"relations": [s[1] for s in steps], "nodes": [steps[0][0]] + [s[2] for s in steps]})
            for src, relation, dst, outward, weight, papers in steps:
                x, y = (src, dst) if outward else (dst, src)
                edges.append(self._edge(x, y, relation, papers, weight))
                parts.append(f"{self.graph.label(src)} -{ALL_RELATIONS[relation][3]}→ {self.graph.label(dst)}")
            lines.append(f"[{len(steps)} bước] " + " ; ".join(parts))
        note = widened + ("; ".join(lines) if lines else f"KHÔNG có đường nối trong {max_hops} bước qua " + (", ".join(names) or "các quan hệ"))
        return Observation("connect", {"a": a, "b": b, "relations": names, "max_hops": max_hops}, "mixed", [], len(routes),
                           edges=edges[:MAX_EDGES], value=note if routes else None, note=note,
                           members=[], routes=chains)

    THROUGH_TARGETS = ("method", "task", "dataset", "topic", "author", "org")

    def _papers_of(self, identity):
        d, kind = self.data, kind_of(identity)
        if kind == "author":
            return set(self.chat.author_papers[identity])
        if kind == "org":
            return set(self.chat.org_papers[identity])
        if kind == "topic":
            return set(self.topic_papers.get(identity, ()))
        if kind == "paper":
            return {identity}                                   # a result list of papers (search_text / papers) is its own middle step
        return {o for _r, o, *_ in self.graph.neighbors(identity) if kind_of(o) == "paper"}

    def through_papers(self, ids, target, *, top=None):
        """Entities of kind `target` that appear on the PAPERS linked to `ids` (the unnamed middle step of a 2-hop question).

        "With task T, which methods do the papers apply?" is  T <-MENTIONS_TASK- paper -MENTIONS_METHOD-> method.
        Count of a result = how many of those papers it appears on; edges are the real links on both sides.
        """
        if target not in self.THROUGH_TARGETS:
            raise ToolError(f"target phải là một trong {self.THROUGH_TARGETS}")
        ids = [ids] if isinstance(ids, str) else list(dict.fromkeys(ids or []))
        if not ids:
            raise ToolError("through_papers cần ids hoặc source_ref")
        missing = [i for i in ids if i not in self.graph.adjacency and i not in self.topic_papers]
        if missing:
            raise ToolError(f"Không có nút {missing[:2]}; chỉ dùng id đã cho")
        d = self.data
        listed = {i for i in ids if kind_of(i) == "paper"}                   # papers given directly are the middle step themselves
        others = [self._papers_of(i) for i in ids if i not in listed]
        papers = set.intersection(*others) if others else set()
        papers = (papers & listed) if (others and listed) else (papers or listed)
        wanted = {"method": "MENTIONS_METHOD", "task": "MENTIONS_TASK", "dataset": "MENTIONS_DATASET"}
        support, edges = defaultdict(set), []
        for pid in sorted(papers):
            if target == "author":
                found = [(a, "AUTHORED") for a in d.byline[pid] if (pid, a) in d.authorship_evidence]
            elif target == "org":
                found = [(o, "AFFILIATED_WITH") for o in d.paper_orgs[pid] if d.organizations.get(o)]
            elif target == "topic":
                found = [(t_, "HAS_TOPIC") for t_ in d.paper_topics[pid]]
            else:
                found = [(o, r) for r, o, *_ in self.graph.neighbors(pid, {wanted[target]}, "out")]
            for other, relation in found:
                support[other].add(pid)
                if len(edges) < MAX_EDGES:
                    x, y = (other, pid) if relation in ("AUTHORED", "AFFILIATED_WITH") else (pid, other)
                    edges.append(self._edge(x, y, relation, (pid,), 1))
        for pid in sorted(papers)[:40]:                                     # the first half of the route: ids -> papers
            for identity in ids:
                for relation, other, outward, weight, _papers in self.graph.neighbors(identity):
                    if other == pid and len(edges) < MAX_EDGES * 2:
                        x, y = (identity, pid) if outward else (pid, identity)
                        edges.append(self._edge(x, y, relation, (pid,), 1))
                if kind_of(identity) in ("author", "org", "topic") and pid in self._papers_of(identity):
                    relation = {"author": "AUTHORED", "org": "AFFILIATED_WITH", "topic": "HAS_TOPIC"}[kind_of(identity)]
                    x, y = ((identity, pid) if kind_of(identity) != "topic" else (pid, identity))
                    edges.append(self._edge(x, y, relation, (pid,), 1))
        ranked = sorted(support, key=lambda i: (-len(support[i]), self._name(target, i), i))
        rows = [{"id": i, "label": self._name(target, i), "count": len(support[i]), "paper_ids": sorted(support[i])[:5], "kind": target}
                for i in ranked[:(top or 60)]]
        note = (f"qua {len(papers)} bài chung của {', '.join(self.graph.label(i) if i in self.graph.adjacency else i for i in ids)}"
                if papers else f"KHÔNG có bài nào liên kết với {', '.join(ids)}")
        kept = {r["id"] for r in rows[:12]}
        edges = [e for e in edges if e["from"]["id"] in kept or e["to"]["id"] in kept or e["from"]["id"] in ids or e["to"]["id"] in ids][:MAX_EDGES]
        return Observation("through_papers", {"ids": ids, "target": target}, target, rows, len(ranked), edges=edges, note=note,
                           members=ranked, weights={i: len(support[i]) for i in ranked})

    def _name(self, kind, identity):
        return identity if kind == "topic" else self.graph.label(identity)

    def set_op(self, op, a, b):
        """Combine two observations of the same node kind, on their full membership."""
        if op not in SET_OPS:
            raise ToolError(f"op phải là một trong {SET_OPS}")
        if a.kind != b.kind:
            raise ToolError(f"Không thể {op} {a.kind} với {b.kind}")
        left = a.weights if a.weights is not None else {i["id"]: i["count"] for i in a.items}
        right = b.weights if b.weights is not None else {i["id"]: i["count"] for i in b.items}
        keys = {"intersect": left.keys() & right.keys(), "union": left.keys() | right.keys(),
                "difference": left.keys() - right.keys()}[op]
        weights = {k: (min(left[k], right[k]) if op == "intersect" else left.get(k, right.get(k))) for k in keys}
        ordered = sorted(weights, key=lambda k: (-weights[k], self.label(a.kind, k), k))
        rows = [{"id": k, "label": self.label(a.kind, k), "count": weights[k], "paper_ids": []} for k in ordered[:60]]
        return Observation("set_op", {"op": op}, a.kind, rows, len(ordered), edges=(a.edges + b.edges)[:MAX_EDGES],
                           members=ordered, weights=weights)

    def count(self, obs):
        return Observation("count", {}, "value", value=obs.total, total=1, edges=obs.edges,
                           note=f"số {obs.kind} trong kết quả trước")

    def rank(self, obs, group_by, *, top=5, country=None):
        """Group a paper set by author / org / topic / year / venue and rank groups by distinct papers."""
        if obs.kind != "paper":
            raise ToolError("rank chỉ áp dụng cho tập bài báo; dùng neighbors để đi từ nút khác")
        if group_by not in GROUPS:
            raise ToolError(f"group_by phải là một trong {GROUPS}")
        papers = obs.all_ids()
        d, support, edges = self.data, defaultdict(set), []
        kind = {"year": "year"}.get(group_by, group_by)
        for p in papers:
            if group_by == "author":
                keys = [a for a in d.byline[p] if (p, a) in d.authorship_evidence and a in d.graph]
            elif group_by == "org":
                keys = [o for o in d.paper_orgs[p] if d.organizations.get(o) and (not country or o in self.countries.get(country, ()))]
            elif group_by == "topic":
                keys = list(d.paper_topics[p])
            elif group_by == "country":
                keys = sorted({c for o in d.paper_orgs[p] for _r, c, *_ in self.graph.neighbors(o, {"BASED_IN"}, "out")})
            elif group_by == "year":
                keys = [d.papers[p]["year"]]
            else:
                keys = [d.papers[p].get("venue") or "không rõ"]
            for key in keys:
                support[key].add(p)
                if len(edges) < MAX_EDGES and group_by in ("author", "org", "topic"):
                    relation = {"author": "AUTHORED", "org": "AFFILIATED_WITH", "topic": "HAS_TOPIC"}[group_by]
                    node_kind = group_by
                    edges.append({"from": self.node(node_kind, key) if group_by != "topic" else self.node("paper", p),
                                  "to": self.node("paper", p) if group_by != "topic" else self.node("topic", key),
                                  "relation": relation, "paper_id": p, "n": 1})
        label = (lambda k: self.label(group_by, k)) if group_by in (*KINDS, "country") else str
        shown = sorted(support.items(), key=lambda kv: (-len(kv[1]), label(kv[0]), str(kv[0])))[:top]
        rows = [{"id": k, "label": label(k), "count": len(s), "paper_ids": sorted(s)[:5]} for k, s in shown]
        keep = {r["id"] for r in rows}
        edges = [e for e in edges if e["from"]["id"] in keep or e["to"]["id"] in keep]
        return Observation("rank", {"group_by": group_by, "top": top, "country": country}, kind if kind in (*KINDS, "country") else "value",
                           rows, len(support), edges=edges[:MAX_EDGES],
                           value=None, note=f"nhóm theo {group_by}, đếm bài duy nhất trong {len(papers)} bài")

    def path(self, a, b, *, max_hops=4):
        """Co-author path plus every other typed route (organisation, topic, citation) between two authors."""
        from .multihop import author_routes
        self._check_kind("author", [a, b])
        allowed = set(self.data.papers)
        found, checked, limited = self.chat._path(a, b, allowed, max_hops, None)
        edges, items = [], []
        for left, right in zip(found, found[1:]):
            papers = self.chat._newest(set(self.data.graph[left][right]["paper_ids"]))
            edges.append({"from": self.node("author", left), "to": self.node("author", right),
                          "relation": "COAUTHOR_WITH", "paper_id": papers[0], "n": len(papers)})
        items = [{"id": x, "label": self.label("author", x), "count": 1, "paper_ids": []} for x in found]
        routes = author_routes(self.chat, a, b, allowed)
        for index, route in enumerate(routes):
            for hop in route["hops"]:
                frm, to = route["chain"][hop["from"]], route["chain"][hop["to"]]
                edges.append({"from": frm, "to": to, "relation": hop["relation"], "paper_id": hop["paper_id"], "n": 1,
                              "route": route["kind"]})
        note = f"{len(found) - 1} bước đồng tác giả" if found else "không có đường đồng tác giả"
        if routes:
            note += "; đường khác: " + "; ".join(r["text"] for r in routes)
        return Observation("path", {"a": a, "b": b, "max_hops": max_hops}, "author", items, len(items),
                           edges=edges[:MAX_EDGES], note=note, value={"hops": max(len(found) - 1, 0) if found else None,
                                                                      "routes": [r["kind"] for r in routes]})

    def trend(self, *, topic=None, venue=None, top=5):
        """Share of papers per year for one topic, or the topics whose share rose most between the last two years."""
        papers = self._allowed(None, venue)
        by_year = defaultdict(set)
        for p in papers:
            if self.data.papers[p].get("year"):
                by_year[self.data.papers[p]["year"]].add(p)
        years = sorted(y for y, ps in by_year.items() if ps)
        if len(years) < 2:
            raise ToolError("Cần ít nhất hai năm có dữ liệu")
        if topic:
            self._check_kind("topic", [topic])
            rows = [{"year": y, "papers": len(by_year[y] & self.topic_papers[topic]), "total": len(by_year[y]),
                     "share": round(100 * len(by_year[y] & self.topic_papers[topic]) / len(by_year[y]), 2)} for y in years]
            matched = sorted(set().union(*(by_year[y] & self.topic_papers[topic] for y in years)))
            return Observation("trend", {"topic": topic, "venue": venue}, "value", value=rows, total=len(rows),
                               edges=[{"from": self.node("paper", p), "to": self.node("topic", topic), "relation": "HAS_TOPIC",
                                       "paper_id": p, "n": 1} for p in matched[:MAX_EDGES]],
                               note=f"tỷ trọng bài gắn «{topic}» theo năm")
        first, last = years[-2], years[-1]
        rows = []
        for t, tp in self.topic_papers.items():
            a, b = len(by_year[first] & tp), len(by_year[last] & tp)
            rows.append({"topic": t, "from_year": first, "to_year": last, "from_papers": a, "to_papers": b,
                         "delta_pp": round(100 * (b / len(by_year[last]) - a / len(by_year[first])), 2)})
        rows.sort(key=lambda r: (-r["delta_pp"], r["topic"]))
        return Observation("trend", {"venue": venue}, "value", value=rows[:top], total=len(rows),
                           note=f"thay đổi tỷ trọng chủ đề từ {first} sang {last} (điểm phần trăm)")

    def corpus_stats(self):
        """Sizes of the whole collection: papers, authors, organizations, topics, venues, years."""
        d = self.data
        per_venue = Counter(r.get("venue") or "không rõ" for r in d.papers.values())
        value = {"papers": len(d.papers), "authors": len(d.names), "organizations": len(d.organizations),
                 "topics": len(self.topic_papers), "venues": dict(per_venue), "years": [self.years[0], self.years[-1]],
                 "authors_per_paper": round(sum(len(b) for b in d.byline.values()) / len(d.papers), 2),
                 "citations_between_papers": sum(len(v) for v in d.references.values())}
        return Observation("corpus_stats", {}, "value", value=value, total=1, note="thống kê toàn bộ kho bài")

    def network_metric(self, name):
        if name not in METRICS:
            raise ToolError(f"name phải là một trong {METRICS}")
        network = self.chat.network
        if name == "small_world":
            keys = ("nodes", "edges", "components", "lcc_nodes", "aspl", "clustering", "L_random", "C_random", "sigma")
        elif name == "communities":
            keys = ("communities", "communities_3plus", "modularity")
        elif name == "k_core":
            keys = ("max_core",)
        else:
            rows = [{"author": r["name"], "pagerank": r["coauthor_pagerank"]}
                    for r in self.chat.pagerank["top_coauthor_pagerank"][:10]]
            return Observation("network_metric", {"name": name}, "value", value=rows, total=len(rows),
                               note="PageRank trên đồ thị đồng tác giả có trọng số")
        return Observation("network_metric", {"name": name}, "value", value={k: network[k] for k in keys}, total=1)

    def search_text(self, query, *, venue=None, year_from=None, year_to=None, k=8):
        """Hybrid retrieval: BM25 and the vector store each rank the papers, the lists are fused (RRF)."""
        from .common import normalise
        allowed = self._allowed(None, venue, year_from, year_to)
        lexical, _terms = self.chat.bm25_candidates(normalise(query), allowed)
        semantic, note = [], ""
        if self.chat.dense is not None:
            try:
                semantic = self.chat.dense.rank(query, allowed)
            except DenseUnavailable as exc:
                note = f"vector store không dùng được: {exc}"
        else:
            note = f"vector store không dùng được: {self.chat.dense_error or 'chưa bật'}"
        ranked = fuse(lexical, semantic, limit=k) if semantic else lexical[:k]
        rows = [{"id": p, "label": self.data.papers[p]["title"], "count": 1, "paper_ids": [p]} for p in ranked]
        return Observation("search_text", {"query": query, "venue": venue}, "paper", rows, len(rows),
                           note=note or "BM25 + vector (RRF)")

    def community(self, author, *, top=5):
        """The Louvain community an author belongs to: size, leading members and main topics."""
        self._check_kind("author", [author])
        parts, member_of = self.communities
        if author not in member_of:
            raise ToolError("Tác giả không có đồng tác giả nên không thuộc cộng đồng nào")
        members = parts[member_of[author]]
        papers = set().union(*(self.chat.author_papers[m] for m in members))
        topics = Counter(t for p in papers for t in self.data.paper_topics[p])
        strength = dict(self.data.graph.degree(members, weight="weight"))
        lead = sorted(members, key=lambda a: (-strength[a], a))[:top]
        rows = [{"id": a, "label": self.label("author", a), "count": strength[a], "paper_ids": []} for a in lead]
        edges = [{"from": self.node("author", author), "to": self.node("author", a), "relation": "COAUTHOR_WITH",
                  "paper_id": self.chat._newest(set(self.data.graph[author][a]["paper_ids"]))[0], "n": 1}
                 for a in lead if a != author and self.data.graph.has_edge(author, a)]
        return Observation("community", {"author": author}, "author", rows, len(members), edges=edges,
                           value={"size": len(members), "papers": len(papers),
                                  "top_topics": [{"topic": t, "papers": n} for t, n in topics.most_common(top)]},
                           note=f"cộng đồng Louvain {member_of[author] + 1}, {len(members)} tác giả")
