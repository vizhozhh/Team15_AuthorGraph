"""One typed graph over the relations the agent may use (see RELATIONS); EXCLUDED lists what it never uses.

The agent reasons over this graph, so a question can follow any of these relations: authorship, affiliation,
country, venue, topic, citation, collaboration between organisations, what method is used for what task.
Each edge carries the papers that prove it.

Node ids are the ones already used elsewhere (`author:…`, `paper:…`, `org:…`, `semantic:<Kind>:…`; a topic's id is its
name). `RELATIONS` is the single catalogue: kinds at both ends, whether the relation is directed and what it means.
"""
from __future__ import annotations

import gzip
import json
from collections import Counter, defaultdict

from .common import ROOT

SOCIAL = ROOT / "data/social/edges.jsonl.gz"

# relation: (from kind, to kind, directed, short Vietnamese label, meaning shown to the model, origin)
# origin: ghi trong metadata · tính từ metadata · quy tắc từ khóa · máy trích xuất, chưa duyệt
RELATIONS = {
    "AUTHORED": ("author", "paper", True, "Viết bài", "tác giả có tên trên bài", "ghi trong metadata"),
    "AFFILIATED_WITH": ("author", "org", True, "Thuộc cơ quan", "tác giả ghi cơ quan này trên ít nhất một bài", "ghi trong metadata"),
    "HAS_TOPIC": ("paper", "topic", True, "Có chủ đề", "bài được gắn chủ đề (có đoạn văn khớp)", "quy tắc từ khóa"),
    "PUBLISHED_IN": ("paper", "venue", True, "Đăng tại", "bài đăng tại hội nghị này", "ghi trong metadata"),
    "BASED_IN": ("org", "country", True, "Đặt tại", "cơ quan đặt tại quốc gia này (mã ISO, theo ROR)", "ghi trong metadata"),
    "CITES": ("paper", "paper", True, "Trích dẫn", "bài trích dẫn bài khác trong kho", "ghi trong metadata"),
    "COAUTHOR_WITH": ("author", "author", False, "Đồng tác giả", "hai tác giả cùng đứng tên trên một bài", "tính từ metadata"),
    "COLLABORATES_WITH": ("org", "org", False, "Cơ quan hợp tác", "hai cơ quan có tác giả cùng đứng tên một bài", "tính từ metadata"),
    "PART_OF": ("org", "org", True, "Thuộc tổ chức mẹ", "cơ quan con thuộc cơ quan mẹ (theo ROR)", "ghi trong metadata"),
    "MENTIONS_METHOD": ("paper", "method", True, "Nhắc đến phương pháp", "bài nhắc tới phương pháp (ứng viên máy nhận dạng)", "máy trích xuất, chưa duyệt"),
    "MENTIONS_TASK": ("paper", "task", True, "Nhắc đến bài toán", "bài nhắc tới bài toán (ứng viên máy nhận dạng)", "máy trích xuất, chưa duyệt"),
    "MENTIONS_DATASET": ("paper", "dataset", True, "Nhắc đến bộ dữ liệu", "bài nhắc tới bộ dữ liệu (ứng viên máy nhận dạng)", "máy trích xuất, chưa duyệt"),
}
# In the data but not used by the agent, and why. The data files and Neo4j keep them.
EXCLUDED = {
    "FORMER_SAME_ORG": "cùng cơ quan nhưng năm không trùng: không có bằng chứng làm việc cùng nhau (suy ra, inferred_context)",
    "CROSS_ORG_COAUTHOR": "lát cắt của COAUTHOR_WITH theo cơ quan, không thêm thông tin",
    "INTERNATIONAL_COAUTHOR": "lát cắt của COAUTHOR_WITH theo quốc gia, không thêm thông tin",
    "FREQUENT_COAUTHOR": "lát cắt của COAUTHOR_WITH theo số bài, không thêm thông tin",
    "FIRST_WITH_LAST": "suy diễn vai trò (sinh viên và người hướng dẫn) từ thứ tự tên",
    "CO_CITED": "quan hệ gián tiếp qua một bài thứ ba, dễ tạo kết nối giả",
    "SELF_CITES": "tự trích dẫn, không dùng để suy luận quan hệ",
    "COLLEAGUE_OF": "suy ra từ cơ quan (inferred_context); câu hỏi đồng nghiệp trả lời bằng shared(AFFILIATED_WITH): cơ quan chung kèm năm các bài",
    "MUTUAL_CITES": "suy ra từ CITES và AUTHORED, tìm được bằng đường tác giả → bài → trích dẫn → bài ← tác giả",
    "CANDIDATE_USED_FOR": "phương pháp → bài toán, chỉ 161 cạnh ứng viên máy; các quan hệ MENTIONS_* từ bài đã đủ",
    "CANDIDATE_USES_DATASET": "phương pháp → bộ dữ liệu, chỉ 20 cạnh ứng viên máy; các quan hệ MENTIONS_* từ bài đã đủ",
}
# Hubs: a venue or a country is shared by thousands of papers or organisations, so a path through one says nothing
# ("A published in KDD, B published in KDD"). They are step types only when a caller names them.
HUB_RELATIONS = frozenset({"PUBLISHED_IN", "BASED_IN"})
# Conclusions of a reasoning step, never stored in the data: what a chain of real edges says about its two end points.
# The name states the inference ("shares a co-author"), not a data relation, so two authors linked through a third one
# are not shown as co-authors.
DERIVED = {
    ("COAUTHOR_WITH", "COAUTHOR_WITH"): ("SHARES_COAUTHOR", "có chung một đồng tác giả (không phải đồng tác giả trực tiếp)"),
    ("AFFILIATED_WITH", "AFFILIATED_WITH"): ("SAME_ORG", "cùng ghi một cơ quan"),
    ("AFFILIATED_WITH", "COLLABORATES_WITH", "AFFILIATED_WITH"): ("ORGS_COLLABORATE", "cơ quan của hai người hợp tác với nhau"),
    ("AUTHORED", "CITES", "AUTHORED"): ("CITES_WORK_OF", "bài của một người trích dẫn bài của người kia"),
    ("AUTHORED", "HAS_TOPIC", "HAS_TOPIC", "AUTHORED"): ("SAME_TOPIC", "cùng viết về một chủ đề"),
}
SHARED_DERIVED = {"AFFILIATED_WITH": "SAME_ORG", "COAUTHOR_WITH": "SHARES_COAUTHOR", "TOPIC": "SAME_TOPIC",
                  "COLLABORATES_WITH": "SHARES_PARTNER_ORG"}


# What each inference does NOT establish (shown on the dashed edge so it is never read as a stored relation).
DERIVED_CAVEAT = {
    "SHARES_COAUTHOR": "hai người đã viết chung bài hay quen biết nhau trực tiếp; chỉ biết cả hai cùng viết với người ở giữa",
    "SAME_ORG": "hai người làm việc cùng nhau hay cùng thời điểm",
    "ORGS_COLLABORATE": "hai người này hợp tác với nhau",
    "CITES_WORK_OF": "hai người quen biết hay hợp tác",
    "SAME_TOPIC": "hai người hợp tác hay trích dẫn nhau",
}


def derived_relation(relations):
    """(name, meaning) of the inference a chain of relations supports."""
    chain = tuple(relations)
    return DERIVED.get(chain) or DERIVED.get(chain[::-1]) or (f"INDIRECT_{len(chain)}_HOPS", f"nối gián tiếp qua {len(chain)} bước")


def derived_shared(via):
    return SHARED_DERIVED.get(via, f"SHARES_{via}")


KINDS = ("author", "paper", "org", "topic", "method", "task", "dataset", "country", "venue")


def kind_of(identity: str) -> str:
    head = identity.split(":", 1)[0]
    if head in ("author", "paper", "org", "country", "venue"):
        return head
    if identity.startswith("semantic:"):
        return identity.split(":")[1].lower()
    return "topic"


class RelationGraph:
    """adjacency[node] = [(relation, other, outward, weight, paper_ids)]; undirected relations are stored both ways."""

    def __init__(self, chat):
        self.chat = chat
        self.adjacency = defaultdict(list)
        self.counts = Counter()
        self.labels = {}
        self._load_core()
        self._load_social()
        self._load_semantic()

    def _add(self, relation, a, b, weight=1, papers=()):
        directed = RELATIONS[relation][2]
        self.adjacency[a].append((relation, b, True, weight, papers))
        self.adjacency[b].append((relation, a, not directed, weight, papers))
        self.counts[relation] += 1

    def _load_core(self):
        d, chat = self.chat.data, self.chat
        for pid, authors in d.byline.items():
            for a in authors:
                if (pid, a) in d.authorship_evidence:
                    self._add("AUTHORED", a, pid, 1, (pid,))
        from .common import read_jsonl
        from .corpus import VIEW
        for row in read_jsonl(VIEW / "organizations.jsonl"):
            if row.get("country"):
                self.labels[f"country:{row['country']}"] = row["country"]
                self._add("BASED_IN", row["id"], f"country:{row['country']}", 1, ())
        for pid, paper in d.papers.items():
            if paper.get("venue"):
                self.labels[f"venue:{paper['venue']}"] = paper["venue"]
                self._add("PUBLISHED_IN", pid, f"venue:{paper['venue']}", 1, (pid,))
        pairs = defaultdict(list)
        for pid, orgs in d.paper_orgs.items():
            for org in orgs:
                if d.organizations.get(org):
                    for a in d.affiliations[pid, org]:
                        pairs[a, org].append(pid)
        for (a, org), papers in pairs.items():
            self._add("AFFILIATED_WITH", a, org, len(papers), tuple(papers))
        for pid, topics in d.paper_topics.items():
            for t in topics:
                self._add("HAS_TOPIC", pid, t, 1, (pid,))
        for citing, cited in d.references.items():
            for target in cited:
                self._add("CITES", citing, target, 1, (citing,))
        for a, b, data in d.graph.edges(data=True):
            self._add("COAUTHOR_WITH", a, b, data.get("weight", 1), tuple(data["paper_ids"]))

    def _load_social(self):
        if not SOCIAL.exists():
            return
        with gzip.open(SOCIAL, "rt", encoding="utf-8") as stream:
            for line in stream:
                row = json.loads(line)
                if row["kind"] not in RELATIONS:
                    continue
                props, papers = row["props"], tuple(row["props"].get("paper_ids") or ())
                if row["a"] == row["b"]:      # an author citing their own earlier work is a loop, stored once
                    self.adjacency[row["a"]].append((row["kind"], row["a"], True, props.get("weight", 1), papers))
                    self.counts[row["kind"]] += 1
                else:
                    self._add(row["kind"], row["a"], row["b"], props.get("weight", 1), papers)

    def _load_semantic(self):
        from .aliases import canonical_id, canonical_name
        seen = set()
        for row in self.chat.semantic_rows:
            method, target = row["spans"]
            m, t = canonical_id(method), canonical_id(target)
            for identity, span in ((m, method), (t, target)):
                self.labels[identity] = canonical_name(span["kind"], span["name"])
            pid, kind = row["paper_id"], target["kind"].lower()
            for relation, a, b in (("MENTIONS_METHOD", pid, m), (f"MENTIONS_{kind.upper()}", pid, t), (row["relation"], m, t)):
                if relation in RELATIONS and (relation, a, b) not in seen:
                    seen.add((relation, a, b))
                    self._add(relation, a, b, 1, (pid,))

    # ---- queries -----------------------------------------------------------------------------------------------
    def label(self, identity):
        d = self.chat.data
        kind = kind_of(identity)
        if kind in ("country", "venue"):
            return identity.split(":", 1)[1]
        if kind == "author":
            return d.names.get(identity, identity)
        if kind == "org":
            return d.organizations.get(identity, identity)
        if kind == "paper":
            return d.papers[identity]["title"] if identity in d.papers else identity
        return self.labels.get(identity, identity)

    def neighbors(self, identity, relations=None, direction="both"):
        """Edges leaving `identity`: [(relation, other, outward, weight, paper_ids)] restricted by relation and direction."""
        for edge in self.adjacency.get(identity, ()):
            if relations is not None and edge[0] not in relations:
                continue
            if direction == "out" and not edge[2]:
                continue
            if direction == "in" and edge[2] and RELATIONS[edge[0]][2]:
                continue
            yield edge

    def schema(self):
        """The relation catalogue with how many edges of each type are loaded."""
        return [{"relation": r, "from": v[0], "to": v[1], "directed": v[2], "label": v[3], "meaning": v[4],
                 "origin": v[5], "edges": self.counts[r]} for r, v in RELATIONS.items()]

    def connect(self, a, b, *, relations=None, max_hops=4, k=3, cap=60000):
        """Up to k shortest paths between two nodes over the chosen relation types, preferring distinct routes.

        PUBLISHED_IN and BASED_IN (hubs) are not path steps unless named in `relations`.
        Paths are found by growing a ball from each end (meet in the middle) and cut off at `cap` visited nodes.
        """
        allowed = set(relations) if relations else set(RELATIONS) - HUB_RELATIONS
        if a == b:
            return []

        def grow(start, depth):
            parent, layer = {start: None}, [start]
            for _ in range(depth):
                nxt = []
                for node in layer:
                    for relation, other, outward, weight, papers in self.adjacency.get(node, ()):
                        if relation in allowed and other not in parent:
                            parent[other] = (node, relation, outward, weight, papers)
                            nxt.append(other)
                    if len(parent) > cap:
                        return parent
                layer = nxt
                if not layer:
                    break
            return parent

        left_depth = (max_hops + 1) // 2
        right_depth = max_hops - left_depth
        left, right = grow(a, left_depth), grow(b, right_depth)

        def trail(parents, node):
            steps = []
            while parents[node] is not None:
                prev, relation, outward, weight, papers = parents[node]
                steps.append((prev, relation, node, outward, weight, papers))
                node = prev
            return steps[::-1]

        meets = [n for n in left if n in right]
        routes = []
        for meet in meets:
            forward = trail(left, meet)
            backward = [(to, rel, frm, not out if RELATIONS[rel][2] else out, w, p)
                        for frm, rel, to, out, w, p in trail(right, meet)[::-1]]
            steps = forward + backward
            routes.append(steps)
        routes.sort(key=lambda steps: (len(steps), -sum(s[4] for s in steps)))
        chosen, seen = [], set()
        for steps in routes:
            nodes = [s[0] for s in steps] + [steps[-1][2]]
            signature = tuple(s[1] for s in steps)
            if len(set(nodes)) != len(nodes) or signature in seen:
                continue
            seen.add(signature)
            chosen.append(steps)
            if len(chosen) == k:
                break
        return chosen
