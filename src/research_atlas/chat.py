"""Evidence-first chat over the checked V2 application view."""
from collections import Counter, defaultdict, deque
from functools import cached_property, lru_cache
import re
import unicodedata
from urllib.parse import quote

from .verification import authors, identity_index
from . import offline, planner, task_paths
from .lexical import BM25, VI_ALIASES, tokens
from .common import normalise, vn_number
from .aliases import ORG_ALIASES
from .multihop import author_routes, routes_text
from .answering import choose_excerpts, choose_witnesses, compose_reply, format_answer, explain_passage
from .collaboration_profile import answer_collaboration_profile, profile_question
from .corpus import PUBLISHED_SCOPE
from .chunk_index import ChunkIndex
from .entity_index import EntityIndex
from .dense import DenseIndex, DenseUnavailable, fuse
from .group_dialogue import answer_group_followup, followup_kind
from .insights import YEARS, collaboration_groups, publication_cohort
from .network_overview import network_summary
from .pagerank import compute_focus_pagerank
from .search_data import FocusCorpus
from .semantic import load_relations, semantic_answer

PERSON_CODE = re.compile(r"\b(?:\d{4}-\d{4}-\d{4}-\d{3}[\dX]|A\d{6,})\b",re.I)
MAX_HOPS = 4
MAX_NEIGHBOR_CHECKS = 100_000
DOMAIN_ALIASES = {
    **VI_ALIASES,
    "gnn": "graph neural networks", "gnns": "graph neural networks",
    "graph neural network": "graph neural networks",
    "phan tich du lieu lon": "big data analytics",
    "phat hien gian lan": "fraud detection",
    "phan cum": "clustering",
    "khai pha do thi": "graph mining",
    "phat hien cong dong": "community detection",
    "du doan lien ket": "link prediction",
    "hoc sau": "deep learning",
    "he thong goi y": "recommender systems",
    "truy hoi thong tin": "information retrieval",
    "quyen rieng tu vi sai": "differential privacy",
    "bien phan tu ma hoa": "variational autoencoder",
    "do thi khong dong nhat": "heterogeneous graph",
    "chuoi thoi gian": "time series",
    "hoc chung cat": "knowledge distillation",
    "du lieu thua": "sparse data sparsity aware",
    "do thi": "graph",
    "phat hien": "detection",
    "du doan": "prediction",
    "phan loai": "classification",
    "mang xa hoi": "social network",
    "luu luong giao thong": "traffic flow",
    "y te": "healthcare medical",
    "tai chinh": "financial",
}
FIND_WORDS = set("tim giup hay neu xin toi muon liet ke cho minh hoi giai thich the nao ai gi xin can can cu chu de tu khoa tai lieu xuat ban lien quan mot hai cho biet dung nam cach phuong phap ung dung phan tich ket qua trong theo so luong noi bang".split())
HOP_VALUES = {"mot": 1, "hai": 2, "ba": 3, "bon": 4, "nam": 5, "sau": 6}
HOP_REQUEST = re.compile(r"\b(mot|hai|ba|bon|nam|sau|[0-9]+) (?:hops?|canh|buoc|steps?)\b")
PAPER_COUNT = r"\b(?:bao nhieu (?:bai|cong trinh)|so (?:luong )?(?:bai|cong trinh)|dem (?:bai|cong trinh)|may bai)\b"
SHARED_PAPERS = (r"\b(?:viet chung|bai chung|cong trinh chung|cung viet|dong viet|cung dong tac gia|"
                 r"bai (?:bao )?hop tac|bai (?:bao )?cua ca hai|cung dung ten|cung ky ten)\b")
PAIR_REFERENCE = r"\b(?:(?:hai|2) (?:nguoi|tac gia)(?: do| nay)?|ca hai|cap nay|cap do|ho|hai ong|hai ba)\b"
RANK_REQUEST = r"\b(?:top|nhieu\b[^?.!]{0,42}\bnhat|xep hang|noi bat|hang dau|manh nhat|dan dau)\b"
OFF_DOMAIN_TRIVIA = (r"\b(?:world cup|bong da|ty so|thoi tiet|gia vang|chung khoan|xo so|hoa hau|"
                     r"vo dich|tong thong|thu tuong|ca si|dien vien|phim chieu rap|thu do|dan so|nau an|cong thuc nau|du lich)\b")
NETWORK_QUESTION = (r"\b(?:the gioi nho|small world|khoang cach (?:ngan nhat )?trung binh|aspl|he so (?:phan )?cum"
                    r"|thong ke mang|cau truc mang|bao nhieu cong dong|modularity|louvain|k ?-?core|thanh phan lien thong)\b")


def discovery_terms(text):
    """Map descriptions of equation discovery to search vocabulary, independent of papers."""
    math_object = re.search(r"\b(?:cong thuc|phuong trinh|bieu thuc)(?: toan)?\b", text)
    data = re.search(r"\b(?:du lieu|diem do|mau quan sat|so lieu)\b", text)
    regression = re.search(r"\b(?:hoi quy ky hieu|hoi quy bieu tuong|symbolic regression)\b", text)
    discovery = re.search(r"\b(?:tim|suy ra|kham pha|khoi phuc)(?: ra| lai| mot| cac)? (?:cong thuc|phuong trinh|bieu thuc)\b", text)
    competition = re.search(r"\b(?:cuoc thi|giai dau|competition|contest)\b", text)
    fitting = re.search(r"\b(?:khop|xap xi|phu hop voi) (?:voi )?(?:du lieu|diem do|mau quan sat|so lieu)\b", text)
    if not (regression or (math_object and discovery and data and (competition or fitting))):
        return ""
    concepts = ["symbolic regression", "mathematical formula discovery"]
    if re.search(r"\b(?:giai thich|dien giai|minh bach)\b", text):
        concepts.append("interpretable mathematical expressions")
    if competition:
        concepts.append("competition analysis challenge")
    return " ".join(concepts)


def evidence_link(paper):
    arxiv = paper.get("arxiv_id")
    if arxiv and re.fullmatch(r"(?:\d{4}\.\d{4,5}|[a-z.-]+/\d{7})(?:v\d+)?", arxiv):
        return "https://arxiv.org/abs/" + quote(arxiv, safe="/.")
    doi = paper.get("doi")
    if doi and not paper.get("doi_conflict") and re.fullmatch(r"10\.\d{4,9}/\S+", doi):
        return "https://doi.org/" + quote(doi, safe="/:;().-")
    work = (paper.get("work_id") or "").rsplit("/", 1)[-1]
    if re.fullmatch(r"W\d+", work):
        return "https://openalex.org/" + work
    return None


class AliasIndex:
    def __init__(self, identities, *, short_labels=None):
        self.short_labels = short_labels or {}
        self.aliases = defaultdict(set)
        for identity, labels in identities:
            for label in labels:
                words = tuple(normalise(label).split())
                if len(words) >= 2 or (identity, label) in self.short_labels:
                    self.aliases[words].add(identity)
        self.sizes = sorted({len(a) for a in self.aliases}, reverse=True)

    def matches(self, text, *, named_surface=None, original=None):
        words = text.split()
        capitals = None
        if named_surface is not None:
            surface = [(piece, any(c.isupper() for c in token))
                       for token in re.findall(r"[^\W_]+", unicodedata.normalize("NFC", named_surface))
                       for piece in normalise(token).split()]
            if [token for token, _ in surface] != words:
                return []
            capitals = [capital for _, capital in surface]
        matches = []
        start = 0
        while start < len(words):
            for size in self.sizes:
                if start + size > len(words):
                    continue
                key = tuple(words[start:start + size])
                if size == 1 and key in self.aliases and not any(
                        re.search(r"\b"+re.escape(label)+r"\b", original or "")
                        for label in self.short_labels.values() if normalise(label)==key[0]):
                    continue
                if key in self.aliases and (capitals is None or any(capitals[start:start + size])):
                    matches.append(sorted(self.aliases[key]))
                    start += size
                    break
            else:
                start += 1
        return list(dict.fromkeys(tuple(a) for a in matches))


def requested_hops(text):
    match = HOP_REQUEST.search(text)
    if not match:
        return MAX_HOPS, None
    value = match.group(1)
    count = int(value) if value.isdigit() else HOP_VALUES[value]
    return count, count if " dung " in " " + text + " " else None


# "How many papers are in the dataset/graph?" asks for the corpus size, not for a Dataset entity.
CORPUS_TOTAL = (r"(?:co )?(?:bao nhieu|may) bai(?: bao)?(?: (?:trong|tren|co trong) (?:toan bo )?(?:do thi|tap v2|tap du lieu|"
                r"co so du lieu|du lieu|he thong|kho))?")


class FocusChat:
    """Route closed-corpus questions to typed lookups and compact text evidence."""

    def __init__(self, corpus=None, *, dense_search=True, text_rank="hybrid", use_agent=True):
        if text_rank not in {"embedding", "hybrid"}:
            raise ValueError("text_rank phải là embedding hoặc hybrid")
        self.text_rank = text_rank
        self.use_agent = use_agent
        self.agent_error = None
        self.data = corpus or FocusCorpus()
        d = self.data
        self.authors = AliasIndex((identity, [label, *d.author_aliases.get(identity, [])])
                                  for identity, label in d.names.items() if label)
        self.organizations = AliasIndex(
            ((identity, [label, *ORG_ALIASES.get(identity, ())]) for identity, label in d.organizations.items() if label),
            short_labels={(oid, label): label for oid, forms in ORG_ALIASES.items() for label in forms if " " not in label})
        self.titles = AliasIndex((identity, [paper["title"]]) for identity, paper in d.papers.items())
        self.lexical = BM25(d.documents)
        self.dense = self.chunks = None
        self.dense_error = None
        self.dense_requested = dense_search
        if dense_search:
            try:
                self.chunks = ChunkIndex(d.papers)         # the store the chatbot retrieves passages from
            except DenseUnavailable as exc:
                self.dense_error = str(exc)
            try:
                self.dense = DenseIndex(d.papers)          # one vector per paper
            except DenseUnavailable as exc:
                self.dense_error = self.dense_error or str(exc)
        self.paper_ids = defaultdict(set)
        self.author_papers = defaultdict(set)
        self.org_papers = defaultdict(set)
        for (author, _), ids in d.authors_by_year.items():
            self.author_papers[author].update(ids)
        for (org, _), ids in d.orgs_by_year.items():
            self.org_papers[org].update(ids)
        for identity, paper in d.papers.items():
            for alias in (identity, paper.get("arxiv_id"), paper.get("work_id"), paper.get("doi")):
                if alias:
                    self.paper_ids[alias.casefold()].add(identity)
                    self.paper_ids[alias.rsplit("/", 1)[-1].casefold()].add(identity)
        self.topic_names = {normalise(name): name for names in d.paper_topics.values() for name in names}
        self.anchor_ids = re.compile(r"\b(?:\d{4}\.\d{4,5}(?:v\d+)?|[wW]\d{6,})\b|10\.\d{4,9}/[^\s<>\"]+")

    @cached_property
    def semantic_rows(self):
        return load_relations(self.data.papers)

    @cached_property
    def method_names(self):
        from .aliases import canonical_name
        return {normalise(canonical_name("Method", r["spans"][0]["name"])) for r in self.semantic_rows}

    @cached_property
    def task_dictionary(self):
        return task_paths.task_index(self)

    @cached_property
    def task_records(self):
        return {r["paper_id"]:r for r in self.semantic_rows}

    @cached_property
    def review_evidence(self):
        from .reviewed import evidence_index
        return evidence_index(self.semantic_rows)

    def search_entities(self, text, kind, limit=10):
        """Live picker suggestions. Only a selected stable ID can override ambiguity."""
        index = self.data.names if kind == "author" else self.data.organizations
        needle = normalise(text)
        if len(needle) < 2:
            return []
        rows = [(identity, label) for identity, label in index.items() if label and needle in normalise(label)]
        return sorted(rows, key=lambda row: (not normalise(row[1]).startswith(needle), normalise(row[1]), row[0]))[:limit]

    def _paper_mentions(self, question, normalized):
        matches = []
        for match in self.anchor_ids.findall(question):
            value = re.sub(r"v\d+$", "", match.rstrip(".,;?!)]")).casefold()
            matches.append(tuple(sorted(self.paper_ids.get(value, set()))))
        return list(dict.fromkeys(matches)) if matches else self.titles.matches(normalized)

    def _source(self, identity, excerpt=None):
        p = self.data.papers[identity]
        return {"paper_id": identity, "title": p["title"], "year": p["year"], "venue": p.get("venue"),
                "url": evidence_link(p), "excerpt": excerpt, "selection_reason": p.get("selection_reason")}

    def _newest(self, ids):
        return sorted(ids, key=lambda p: (-self.data.papers[p]["year"], p))

    def _filters(self, question, text):
        year_text = re.sub(r"\b(?:cuoc thi|giai dau|competition)(?: hoi quy (?:ky hieu|bieu tuong))?"
                           r" (?:nam )?(?:19\d\d|20\d\d|21\d\d)\b", "", normalise(PERSON_CODE.sub(" ", question)))
        years = [int(v) for v in re.findall(r"\b(?:19\d\d|20\d\d|21\d\d)\b", year_text)] if not self.anchor_ids.search(question) else [
            int(v) for v in re.findall(r"\bnam (20\d\d|19\d\d|21\d\d)\b", text)]
        venue = "IEEE BigData" if re.search(r"\bieee big ?data\b", text) else ("KDD" if re.search(r"\bkdd\b", text) else None)
        start, end = (min(years), max(years)) if years else (None, None)
        if re.search(r"\b(tu nam|ke tu|sau nam)\b", text) and len(years) == 1:
            start, end = years[0] + int("sau nam" in text), None
        if re.search(r"\b(truoc nam|den nam)\b", text) and len(years) == 1:
            start, end = None, years[0] - int("truoc nam" in text)
        return start, end, venue

    def _eligible(self, year_start, year_end, venue):
        return {p for p, row in self.data.papers.items()
                if (year_start is None or year_start <= row["year"])
                and (year_end is None or row["year"] <= year_end)
                and (venue is None or row["venue"] == venue)}

    def _path(self, a, b, allowed, bound, exact):
        graph = self.data.graph
        if a not in graph or b not in graph:
            return [], 0, False
        pending = deque([(a,)])
        visited = {a}
        checked = 0
        while pending:
            path = pending.popleft()
            if len(path) - 1 >= bound:
                continue
            for neighbor in sorted(graph[path[-1]]):
                checked += 1
                if checked > MAX_NEIGHBOR_CHECKS:
                    return [], checked, True
                if neighbor in path or (exact is None and neighbor in visited):
                    continue
                ids = graph[path[-1]][neighbor]["paper_ids"]
                if not any(p in allowed for p in ids):
                    continue
                if neighbor == b:
                    if exact is None or len(path) == exact:
                        return [*path, neighbor], checked, False
                    continue
                visited.add(neighbor)
                pending.append((*path, neighbor))
        return [], checked, False

    def _person_hint(self, author):
        profile = authors()["profiles"][author]
        if profile["review"]:
            return "Cần kiểm tra · " + author[-8:]
        return next(iter(profile["orcid_ids"] or profile["openalex_ids"]), author[-8:])

    def _answer_code(self, result, codes, eligible, text):
        result["intent"] = "author_identifier"
        if len(codes) != 1:
            result["answer"] = "Hãy tra từng mã tác giả để đối chiếu riêng từng danh sách bài."
            return
        code = codes[0]
        topic = self._topic(text)
        records = identity_index()[0].get(code, [])
        profiles = authors()["profiles"]
        groups = defaultdict(set)
        checks = [f"Tìm mã {code} ghi trực tiếp trên từng lượt ký của bài.",
                  "Đối chiếu mã còn lại và tách các hồ sơ chưa đủ căn cứ gộp.",
                  "Áp dụng bộ lọc rồi đếm mỗi bài một lần trong từng hồ sơ."]
        if topic:
            checks.insert(2, f"Giữ các bài có chủ đề {topic}.")
        flagged = False
        for r in records:
            pid = r["paper"]
            if pid not in eligible or (topic and topic not in self.data.paper_topics[pid]):
                continue
            a = r["author"]
            flagged |= profiles[a]["review"] or r["conflict"]
            key = (r["profile_id"], r["orcid"], r["openalex"])
            groups[key].add(pid)
        if not groups:
            result["answer"] = f"Chưa tìm thấy lượt ký mang mã {code} khớp điều kiện trong tập 3.155 bài."
            return
        result["context"] = {"intent": result["intent"], "code": code, "topic": topic}
        if len(groups) > 1:
            labels = {}
            for (profile, oid, aid), ids in groups.items():
                a = profile.split("#")[0]
                other = oid if code == aid else aid
                labels[f"{self.data.names[a]} ({other or 'thiếu mã thứ hai'}, {a[-8:]})"] = ids
            self._aggregate(result, labels, len(labels),
                            f"Mã {code} xuất hiện ở nhiều hồ sơ. Cần kiểm tra từng nhóm trước khi cộng số bài.",
                            checks=checks)
        else:
            (profile, _, _), ids = next(iter(groups.items()))
            name = self.data.names[profile.split("#")[0]]
            summary = f"Có {len(ids)} bài ghi mã {code} với tên {name}."
            if flagged:
                summary += " Hồ sơ còn dấu hiệu mơ hồ. Số liệu chỉ tính các lượt ký khớp mã."
            self._list(result, ids, 6, summary, "", checks=checks)

    def _author_choices(self, groups, limit=12):
        ids = list(dict.fromkeys(i for group in groups for i in group))
        ids.sort(key=lambda i: (
            -(self.data.graph.degree(i) if i in self.data.graph else 0),
            -len(self.author_papers[i]),
            i,
        ))
        return [
            {
                "id": i,
                "label": self.data.names[i],
                "kind": "author",
                "identifier": self._person_hint(i),
                "papers": len(self.author_papers[i]),
                "coauthors": self.data.graph.degree(i) if i in self.data.graph else 0,
            }
            for i in ids[:limit]
        ]

    def _match_one(self, groups, kind):
        if kind == "author" and len(groups) == 1:
            groups = [offline.canonical(groups[0])]
        if len(groups) == 1 and len(groups[0]) == 1:
            return groups[0][0], []
        if kind == "author":
            return None, self._author_choices(groups)
        index = {"organization": self.data.organizations,
                 "paper": {p: r["title"] for p, r in self.data.papers.items()}}[kind]
        options = [{"id": i, "label": index[i], "kind": kind} for i in dict.fromkeys(i for group in groups for i in group)]
        return None, options[:12]

    def bm25_candidates(self, normalized, eligible, limit=32):
        # Replace each matched Vietnamese phrase by its English term; leftover syllables such as
        # "phat", "hien" or "thi" otherwise match Vietnamese author names in the documents.
        residual, english = f" {normalized} ", []
        for alias in sorted(DOMAIN_ALIASES, key=len, reverse=True):
            if f" {alias} " in residual:
                residual = residual.replace(f" {alias} ", "  ")
                english.append(DOMAIN_ALIASES[alias])
        expanded = " ".join([residual, *english])
        terms = set(tokens(f"{expanded} {discovery_terms(normalized)}")) - FIND_WORDS
        ranked = self.lexical.search(" ".join(sorted(terms)))
        return sorted(ranked.keys() & eligible, key=lambda p: (-ranked[p], p))[:limit], terms

    def _text(self, question, normalized, eligible, limit, slm, result):
        """Free-text questions: BM25 and the vector store each rank the papers and the two lists are fused (RRF).

        The vector half never disappears silently: if it cannot run, the answer says so.
        """
        lexical, terms = self.bm25_candidates(normalized, eligible)
        enhancement = discovery_terms(normalized)
        query = f"{question} {enhancement}" if enhancement else question
        if enhancement:
            result["trace"].append(f"Chuẩn hóa mô tả bằng thuật ngữ tìm kiếm {enhancement}.")
        vector = self.chunks or self.dense
        semantic, problem = [], None
        if vector is None:
            problem = self.dense_error or "Chưa bật tìm kiếm bằng embedding."
        else:
            try:
                semantic = vector.rank(query, eligible)
            except DenseUnavailable as exc:
                problem = str(exc)
        if semantic:
            candidates = fuse(lexical, semantic) if self.text_rank == "hybrid" else semantic[:8]
            result["retrieval"] = "hybrid" if self.text_rank == "hybrid" else "embedding"
            unit = "đoạn văn" if self.chunks else "bài"
            result["trace"].append(
                f"Hợp nhất thứ hạng BM25 và vector theo {unit} ({vector.model}, RRF) trong tập bài đã lọc." if self.text_rank == "hybrid"
                else f"Tìm theo nghĩa bằng model embedding {vector.model} trong tập bài đã lọc.")
        else:
            candidates = lexical[:8]
            result["retrieval"] = "bm25_only"
            result["retrieval_notice"] = f"Lưu ý: chưa dùng được vector store nên kết quả chỉ dựa trên BM25. {problem}"
            result["trace"].append(f"Vector store không dùng được ({problem}). Chỉ có kết quả BM25.")
        if not candidates:
            result["answer"] = "Chưa tìm thấy bài có bằng chứng phù hợp trong tập bài đã lọc. Bạn có thể thử tiêu đề, DOI hoặc diễn đạt khác."
            return
        result["status"] = "answered"
        result["sources"] = [self._source(p) for p in candidates[:limit]]
        if semantic and self.chunks:
            # passages were embedded when the index was built; nothing is embedded again here
            for source in result["sources"]:
                passage = self.chunks.passage_for(query, source["paper_id"])
                source["excerpt"] = passage["text"]
                source["excerpt_span"] = {"field": "abstract", "start": passage["start"], "end": passage["end"]}
                source["passage_score"] = round(passage["score"], 3)
            result["trace"].append("Đoạn văn đưa vào ngữ cảnh lấy từ chỉ mục đoạn đã mã hóa sẵn.")
        else:
            choose_excerpts(self.data, result, terms, query, slm, self.dense if semantic else None)

    def vector_calls(self):
        """How many times the vector stores embedded a query or passages (for tests and the evaluation)."""
        return sum(sum(store.calls.values()) for store in (self.chunks, self.dense) if store is not None)

    @cached_property
    def graph_tools(self):
        from .graph_tools import GraphTools
        return GraphTools(self)

    @cached_property
    def entities(self):
        """Vector entity linker, or None when its index has not been built for the embedding model in use."""
        if not self.dense_requested:
            return None
        try:
            return EntityIndex(self)
        except DenseUnavailable as exc:
            self.entity_error = str(exc)
            return None

    def answer(self, question, *, slm=None, selection=None, previous=None):
        """Try bounded Qwen plans before direct lookup and the general-purpose agent."""
        if (self.use_agent and not (selection or {}).get("authors")
                and (slm is None and planner.CITATION.search(normalise(question)) or "qwen" in str(getattr(slm, "model", "")).lower())
                and not PERSON_CODE.search(question)):
            anchor = planner.link(self, question)
            if anchor:
                planned = planner.answer(self, question, anchor, slm)
                if planned is not None:
                    return self._finish(planned, question, None)
                # A failed plan must not trigger a second, unrestricted model call.
                direct = self._answer(question, slm=None, selection=selection, previous=previous)
                if slm is not None:
                    direct["mode"] = "planner_fallback"
                return self._finish(direct, question, None)
        if slm is not None and not hasattr(slm, "steps") and not (selection or {}).get("authors") and (PERSON_CODE.search(question) or offline.immediate(self, question) or task_paths.resolve(self, question, normalise(question))):
            direct = self._answer(question, slm=None, selection=selection, previous=previous)
            if direct["intent"] != "text":
                return self._finish(direct, question, None)
        if slm is not None and self.use_agent and not (selection or {}).get("authors"):
            agent_result = self._answer_with_agent(question.strip(), slm)
            if agent_result is not None:
                return agent_result
        result = self._answer(question, slm=slm, selection=selection, previous=previous)
        if self.agent_error and slm is not None:
            result["trace"].append(f"Vòng lập luận không dùng được ({self.agent_error}); dùng bộ định tuyến luật.")
        return self._finish(result, question, slm)

    def _answer_with_agent(self, question, slm):
        from .agent import Agent, AgentError
        self.agent_error = None
        agent = Agent(self, slm, entities=self.entities)
        try:
            trace = agent.run(question)
            kind, message = trace["outcome"] or (None, "")
            result = self._agent_result(question, trace)
            if kind == "clarify":
                result.pop("_trace", None)
                return self._agent_clarify(result, trace, message)
            if kind == "refuse":
                result.update(status="insufficient_evidence", intent="out_of_domain", answer=message or
                              "Câu hỏi này nằm ngoài phạm vi dữ liệu của hệ thống.")
                result["answer_summary"] = result["answer"]
                result.pop("_trace", None)
                return result
            text, refs, usage = agent.answer(trace)
        except AgentError as exc:
            self.agent_error = str(exc)
            return None
        for source in result["sources"]:
            pid = source["paper_id"]
            source["source_ref"] = next(r for r, p in refs.items() if p == pid)
        from .evidence_graph import agent_graph, graph_to_dict
        result["agent_graph"] = graph_to_dict(agent_graph(trace["steps"], self.data, refs))
        result.pop("_trace", None)
        last = list(trace["store"].values())[-1:]
        if last and last[0].op == "papers" and last[0].kind == "paper" and 0 < len(last[0].all_ids()) <= 80:
            ids = last[0].all_ids()                    # a list question: the code lists every paper; the model's sentence stays on top
            if any(self.data.papers[p]["title"].casefold() not in text.casefold() for p in ids):
                lead = re.split(r"[:\n]", text.strip(), 1)[0].strip()      # keep the model's opening sentence, never its run-on list
                lead = lead if 0 < len(lead) <= 200 else f"Có {len(ids)} bài trong dữ liệu"
                lines = [f'- {self.data.papers[p]["title"]} ({self.data.papers[p].get("year") or "?"})' for p in ids]
                text = f"{lead.rstrip('.')} (danh sách đầy đủ {len(ids)} bài):\n\n" + "\n".join(lines)
        result.update(status="answered", answer=text, answer_summary=text, mode="local_qwen", model_usage=usage, agent=True)
        return result

    def _agent_result(self, question, trace):
        papers = []
        agent_sources = [p["paper_id"] for p in trace["passages"]]
        counts = {}
        for step in trace["steps"]:
            for edge in step.get("edges", ()):
                if edge.get("paper_id"):          # some relations (BASED_IN, PART_OF) are not backed by a paper
                    counts[edge["paper_id"]] = counts.get(edge["paper_id"], 0) + 1
        for pid in agent_sources + sorted(counts, key=lambda p: (-counts[p], p)):
            if pid not in papers and len(papers) < 20:
                papers.append(pid)
        sources = [self._source(pid) for pid in papers]
        for source, passage in zip(sources, trace["passages"]):
            source["excerpt"], source["excerpt_span"] = passage["text"], {"field": "abstract", "start": passage["span"][0], "end": passage["span"][1]}
        trace_lines = [f"Truy xuất: {len(trace['passages'])} đoạn văn ({'vector + BM25' if trace['vector_used'] else 'chỉ BM25'}), "
                       f"{len(trace['candidates'])} thực thể ứng viên."]
        trace_lines += [f"Bước {s['step']}: {s['op']} · {s.get('observation') or s.get('error') or ''}" for s in trace["steps"]]
        result = {"status": "insufficient_evidence", "mode": "deterministic", "intent": "agent", "answer": "", "sources": sources,
                  "path": [], "rows": [], "choices": [], "trace": trace_lines, "scope": PUBLISHED_SCOPE,
                  "paper_count": len(self.data.papers), "retrieval": "hybrid" if trace["vector_used"] else "bm25_only",
                  "agent_trace": [{k: s[k] for k in ("step", "thought", "op", "args", "call", "observation", "error", "total") if k in s}
                                  for s in trace["steps"]]}
        listed = [o for o in trace["store"].values() if o.kind == "paper" and o.op in ("papers", "search_text") and o.all_ids()]
        if listed and len(listed[-1].all_ids()) > len(sources):      # a list question: keep every paper, not just the cited ones
            result["paper_basis"] = [self._source(p) for p in listed[-1].all_ids()[:300]]
        if trace["notice"] and not trace["vector_used"]:
            result["retrieval_notice"] = f"Lưu ý: chưa dùng được vector store nên truy xuất chỉ dựa trên BM25. {trace['notice']}"
        result["_trace"] = trace
        return result

    def _agent_clarify(self, result, trace, message):
        authors = [c for c in trace["candidates"] if c["kind"] == "author"]
        result.update(status="clarify", answer=message or "Có nhiều tác giả khớp tên. Hãy chọn đúng định danh.")
        result["answer_summary"] = result["answer"]
        result["choices"] = [{"kind": "author", "id": c["id"], "label": c["label"], "papers": c["papers"],
                              "coauthors": len(self.data.graph[c["id"]]) if c["id"] in self.data.graph else 0}
                             for c in authors[:8]]
        return result

    def _finish(self, result, question, slm):
        # (kept as a separate step so both paths share the route/notice/compose post-processing)
        extra = routes_text(result.get("routes"), has_path=bool(result.get("path")))
        if result.get("retrieval_notice"):
            extra += "\n\n" + result["retrieval_notice"]
        if extra:
            result["answer"] += extra
            if result.get("answer_summary"):
                result["answer_summary"] += extra
        compose_reply(result, question.strip(), slm)
        return result

    def _empty_result(self):
        return {"status": "insufficient_evidence", "mode": "deterministic", "intent": "text",
                  "answer": "", "sources": [], "path": [], "rows": [], "choices": [],
                  "trace": [], "scope": PUBLISHED_SCOPE, "paper_count": len(self.data.papers)}

    def _answer(self, question, *, slm=None, selection=None, previous=None):
        """Answer Vietnamese questions without using the model to assert graph facts."""
        question = question.strip()
        text = normalise(question)
        result = self._empty_result()
        if not text:
            result["answer"] = "Nhập câu hỏi hoặc tên tác giả, bài báo bạn muốn tra cứu."
            return result
        if text in {"chao", "xin chao", "chao ban", "hello", "hi", "cam on", "cam on ban"}:
            result.update(status="answered", intent="conversation",
                          answer="Chào bạn! Bạn muốn tìm hiểu bài báo, chủ đề hay nhóm nghiên cứu nào?"
                          if "cam on" not in text else "Rất vui được giúp bạn.")
            return result
        if re.search(r"\b(du bao xu huong|du doan xu huong|co quan hien tai|email|so dien thoai|dia chi nha)\b", text):
            result["answer"] = "Tập này hỗ trợ thông tin theo bài và thời điểm công bố. Có thể hỏi về xu hướng đã quan sát hoặc cơ quan ghi trên một bài cụ thể."
            return result
        if (re.search(OFF_DOMAIN_TRIVIA, text) and not self._topic(text)
                and not self.organizations.matches(text, original=question) and not self._paper_mentions(question, text)
                and not re.search(r"\b(?:kdd|ieee big ?data|bai bao|abstract|do thi|tac gia)\b", text)):
            result.update(
                intent="out_of_domain",
                answer="Câu hỏi này nằm ngoài phạm vi tri thức của hệ thống. "
                       "Research Atlas chỉ trả lời dựa trên 3.155 bài báo khoa học thuộc lĩnh vực "
                       "Data Mining, Data Science và Big Data (KDD & IEEE BigData).",
            )
            return result
        if re.search(NETWORK_QUESTION, text):
            self._answer_network(result)
            return result
        if re.search(r"\bpage ?rank\b", text) or (re.search(r"\b(?:anh huong|trung tam|quan trong) nhat\b", text)
                                                    and re.search(r"\b(?:tac gia|nha nghien cuu|ai)\b", text)):
            self._answer_pagerank(result, text)
            return result
        codes = list(dict.fromkeys(v.upper() for v in PERSON_CODE.findall(question)))
        start, end, venue = self._filters(question, text)
        has_year_filter = start is not None or end is not None
        result["filters"] = {"from_year": start, "to_year": end, "venue": venue, "year_type": "year_in_snapshot"}
        if codes:
            self._answer_code(result, codes, self._eligible(start, end, venue), text)
            if result["sources"]:
                format_answer(result)
            return result
        if offline.TASK.search(text) and offline.methods(self, question, text, self._eligible(start, end, venue), result):
            return result
        if not (selection or {}).get("authors") and task_paths.answer(self, question, text, self._eligible(start, end, venue), result):
            return result
        if not (selection or {}).get("authors") and offline.global_answer(self, question, text, result, start, end, venue):
            if result["sources"]:
                format_answer(result)
            return result
        if not re.fullmatch(CORPUS_TOTAL, text) and semantic_answer(
                self, question, text, self._eligible(start, end, venue), result):
            return result
        previous_context = (previous or {}).get("context", {})
        topic = self._topic(text)
        profile = profile_question(text, previous_context)
        whole_graph = bool(re.search(r"\b(?:toan bo|toan) (?:du lieu(?: tren do thi)?|do thi|tap (?:bai|du lieu))\b", text))
        counting = bool(re.search(PAPER_COUNT, text))
        shared = bool(re.search(SHARED_PAPERS, text))
        individually = bool(re.search(r"\b(?:moi nguoi|tung nguoi|rieng tung tac gia)\b", text))
        path_requested = bool(re.search(
            r"\b(?:trung gian|duong di|noi .* voi|bao nhieu hop|bao nhieu buoc|shortest path|multi hop|hai canh|"
            r"ket noi|lien ket voi|qua (?:nhung |cac )?(?:ai|tac gia|nguoi))\b", text)
            or (HOP_REQUEST.search(text) and re.search(r"\b(?:dong tac gia|cong tac|hop tac|duong noi)\b", text)))
        group_detail = not (shared or counting) or path_requested or followup_kind(text) == "count"
        if previous_context.get("intent") == "pair_papers" and followup_kind(text) == "evidence":
            group_detail = False
        if not profile and group_detail and answer_group_followup(self, text, previous, result):
            return result
        continuing_group = (previous_context.get("intent") == "group_ranking"
                            and (re.match(r"^(?:con|the con|vay con)\b", text) or whole_graph)
                            and (venue or has_year_filter or topic or whole_graph)
                            and not re.search(r"\b(?:bai nao|tac gia nao|to chuc nao|ai viet|trich dan)\b", text))
        group_query = re.search(r"\b(?:nhom|(?<!phan )cum)(?: (?:tac gia|nghien cuu|dong tac gia))? nao\b", text)
        rank_groups = (re.search(r"\b(?:nhom|cum)(?: (?:tac gia|nghien cuu|dong tac gia))?\b|\btop [1-8] nhom\b", text)
                       and re.search(RANK_REQUEST, text)
                       and not re.search(r"\b(?:co quan|to chuc|truong|vien)\b|\b(?:tac gia|nha nghien cuu) nao\b|\bbai (?:nao|cua)\b", text))
        if not profile and (continuing_group or group_query or rank_groups) and not ((shared or counting) and re.search(PAIR_REFERENCE, text)):
            if re.search(r"\b(?:trich dan|anh huong|citations?)\b", text):
                result["answer"] = ("Xếp hạng nhóm hiện có số bài viết chung theo chủ đề. "
                                    "Dữ liệu xếp hạng này chưa đo mức ảnh hưởng theo trích dẫn.")
                return result
            if not topic and not continuing_group and re.search(r"\b(?:chu de|linh vuc|ve)\b", text):
                result.update(status="clarify", answer="Bạn muốn xếp hạng nhóm ở chủ đề nào? "
                              "Bạn có thể dùng tên như Deep Learning hoặc Graph Mining.")
                return result
            if continuing_group:
                topic = topic or previous_context.get("topic")
                if not whole_graph:
                    venue = venue or previous_context.get("venue")
                    if not has_year_filter:
                        start, end = previous_context["years"]
            count = re.search(r"\btop ([1-8])\b", text)
            if count:
                limit = int(count[1])
            elif "nhat" in text.split():
                limit = None  # Include co-leaders when the question asks who is first.
            else:
                limit = previous_context.get("limit", 3) if continuing_group else 3
            self._answer_groups(result, topic, venue, start, end, limit)
            if result["sources"]:
                format_answer(result)
            return result
        rank_topics = re.search(r"\b(?:chu de (?:gi|nao)|(?:top [1-8]|xep hang) chu de)\b", text)
        if (rank_topics and not topic and not re.search(r"\b(?:tang|giam|ty trong|tac gia|nhom|cum)\b", text)
                and re.search(r"\b(?:nhieu (?:bai )?nhat|pho bien nhat|top|xep hang)\b", text)):
            count = re.search(r"\btop ([1-8])\b", text)
            self._rank_topics(result, venue, start, end, int(count[1]) if count else 3)
            if result["sources"]:
                format_answer(result)
            return result
        limit = 1 if re.search(r"\bmot bai\b", text) else 4
        asked = re.search(r"\b(?:top |liet ke )([1-8])\b", text)
        if asked:
            limit = int(asked.group(1))
        selection = selection or {}
        # A transliterated name can also be an ordinary Vietnamese phrase, such as “bộ dự”.
        person_cue = counting or shared or profile or re.search(r"\b(tac gia|nha nghien cuu|bai cua|bai do|cong tac|dong tac gia|hop tac|duong di|quan tam)\b", text)
        author_matches = [(i,) for i in selection.get("authors", []) if i in self.data.names] or self.authors.matches(
            text, named_surface=None if person_cue or offline.PUBLICATIONS.search(text) else question)
        org_matches = self.organizations.matches(text, original=question)
        paper_matches = self._paper_mentions(question, text)
        if not (author_matches or org_matches or paper_matches):
            author_matches = offline.fuzzy_author(self, text)
            if author_matches:
                result["fuzzy_author"] = True
        prior_pair = previous_context.get("intent") in {"pair_papers", "author_paper_counts"}
        relative_pair = bool(re.search(PAIR_REFERENCE, text))
        pair_followup = prior_pair and not author_matches and not org_matches and not paper_matches and (
            (re.match(r"^(?:con|the con|vay|thi)\b", text) and (has_year_filter or venue or topic or whole_graph))
            or shared or re.fullmatch(r"(?:nhung )?bai(?: bao)? (?:nao|do|nay)(?: lam can cu)?|liet ke (?:cac |nhung )?bai do", text)
        )
        if not author_matches and (profile or (not org_matches and not paper_matches
                                              and (pair_followup or (relative_pair and (shared or counting))))):
            ids = previous_context.get("authors", [])
            if previous_context.get("intent") == "group_ranking":
                options = previous_context.get("group_options") or (previous or {}).get("rows", [])
                ids = options[0].get("author_ids", []) if len(options) == 1 else []
            author_matches = [(i,) for i in ids]
            if (prior_pair or (profile and previous_context.get("intent") == "collaboration_profile")) and not whole_graph:
                previous_filters = previous["filters"]
                if not has_year_filter:
                    start, end = previous_filters["from_year"], previous_filters["to_year"]
                venue = venue or previous_filters["venue"]
                topic = topic or previous_context.get("topic")
                if profile and not (paper_matches or has_year_filter or re.search(r"\b(?:khac|kdd|ieee big ?data)\b", text)):
                    paper_matches = [(p,) for p in previous_context.get("papers", [])]
            elif re.search(r"\bchu de (?:nay|do|tren)\b", text):
                topic = topic or previous_context.get("topic")
            if pair_followup and previous_context.get("intent") == "author_paper_counts" and not shared:
                individually = True
            result["filters"].update(from_year=start, to_year=end, venue=venue)
        eligible = self._eligible(start, end, venue)
        if profile:
            answer_collaboration_profile(self, result, author_matches, eligible, topic, paper_matches)
            if result["sources"]:
                format_answer(result)
            return result
        if not path_requested and (
                (len(author_matches) == 2 and (shared or counting or individually))
                or pair_followup or (relative_pair and (shared or counting))
                or (not author_matches and shared
                    and not re.search(r"\b(?:nhom|cum|co quan|to chuc)\b", text))):
            self._answer_pair_papers(result, author_matches, eligible, topic, separately=individually)
            if result["sources"]:
                format_answer(result)
            return result
        result["trace"].append("Áp dụng bộ lọc năm và hội nghị được nêu trong câu hỏi.")
        if not eligible:
            result["answer"] = "Chưa có bài nào theo năm và hội nghị đã chọn."
            return result
        if not paper_matches and previous and re.search(r"\b(?:bai|cong trinh) (?:nay|do|tren|vua neu)\b", text):
            anchors = previous_context.get("papers", [])
            if not anchors and previous.get("intent") == "text" and previous.get("sources"):
                anchors = [previous["sources"][0]["paper_id"]]
            paper_matches = [(pid,) for pid in anchors]
        follow_up = re.match(r"^(?:con|the con|vay|thi)\b", text) and bool(has_year_filter or venue)
        if previous and follow_up and not author_matches and not org_matches and not paper_matches:
            context = previous.get("context", {})
            author_matches = [(i,) for i in context.get("authors", [])]
            org_matches = [(i,) for i in context.get("organizations", [])]
            paper_matches = [(i,) for i in context.get("papers", [])]
            if author_matches or org_matches or paper_matches:
                topic = topic or context.get("topic")
                prior_filters = previous.get("filters", {})
                if not has_year_filter:
                    start, end = prior_filters.get("from_year"), prior_filters.get("to_year")
                venue = venue or prior_filters.get("venue")
                result["filters"].update(from_year=start, to_year=end, venue=venue)
                eligible = self._eligible(start, end, venue)
                result["trace"].append("Giữ thực thể đã xác định từ lượt hỏi trước.")
        else:
            context = {}
        route_hint = context.get("intent")
        path_intent = route_hint == "path" or path_requested
        paired_authors = len(author_matches) == 2 and bool(re.search(
            r"\b(dong tac gia|cong tac|hop tac|viet chung|lien he|lien quan|quan he|ket noi|lien ket)\b", text))
        citation_intent = route_hint in {"citers", "references"} or bool(re.search(r"\b(trich dan|dan lai|tai lieu tham khao|nguon tham khao|cites|cited|citation|references)\b", text))
        work_lookup = paper_matches and not author_matches and not org_matches
        topic_query = route_hint == "author_topics" or bool(re.search(r"\b(chu de|quan tam|topic|nghien cuu gi)\b", text))
        if path_intent or paired_authors:
            direct_only = paired_authors and not path_intent and re.search(r"\b(truc tiep|viet chung|dong tac gia)\b", text)
            self._answer_path("dung mot canh" if direct_only else text, eligible, author_matches, result)
        elif (re.search(r"\b(?:bai|cong trinh) nao\b", text) and re.search(r"\b(?:duoc )?trich dan nhieu nhat\b", text)
              and not paper_matches):
            self._rank_cited(eligible, limit, result)
        elif citation_intent or work_lookup:
            self._answer_work(text, eligible, paper_matches, citation_intent, route_hint, limit, result)
        elif author_matches:
            if paper_matches:
                anchor, choices = self._match_one(paper_matches, "paper")
                if not anchor:
                    self._clarify(result, choices, "Cần xác định đúng bài để kiểm quan hệ của tác giả trên byline.")
                    return result
                eligible &= {anchor}
            if selection.get("authors"):
                result["pinned_author"] = True
            self._answer_author(text, eligible, author_matches, topic_query, route_hint, limit, result, topic=topic)
        elif org_matches:
            self._answer_org(eligible, org_matches, limit, result, topic=topic, text=text)
        elif (topic and re.search(r"\b(?:tac gia|nha nghien cuu)\b", text) and re.search(r"\b(?:co quan|to chuc|truong|vien)\b", text)):
            self._topic_author_orgs(result, eligible, topic, limit)
        elif (re.search(r"\b(?:co quan|to chuc|truong|vien) nao\b|\b(?:top [1-8]|xep hang) (?:co quan|to chuc)\b", text)
              and re.search(RANK_REQUEST, text)):
            self._rank_organizations(result, eligible, topic, limit)
        elif re.search(r"\b(xu huong|trending|trend|ty trong|(?:tang|giam|len) (?:nhanh|manh)(?: nhat)?|dang (?:tang|len))\b", text):
            if start is not None and start == end:
                # One named year means "this year versus the year before".
                start = start - 1
                result["filters"].update(from_year=start)
                eligible = self._eligible(start, end, venue)
            self._answer_trend(eligible, limit, result, topic=topic, venue=venue)
        elif counting and re.search(r"\b(?:bai (?:bao )?cua|cua tac gia|tac gia [a-z ]+ co bao nhieu)\b", text):
            result["status"] = "clarify"
            result["answer"] = "Chưa xác định được tác giả. Hãy nhập tên đầy đủ hoặc chọn đúng người trong Cài đặt chatbot."
        elif counting and not topic and re.fullmatch(CORPUS_TOTAL, text):
            result["intent"] = "corpus_count"
            self._list(result, eligible, limit, f"Đồ thị hỏi đáp có {len(eligible):,} bài.".replace(",", "."), "",
                       checks=["Lấy tất cả nút Paper trong tập hỏi đáp đã chốt.", "Đếm mỗi Paper ID một lần."])
        elif counting and not topic and (kw := re.search(
                r"\bbao nhieu (?:bai|cong trinh)(?: bao)? (?:ve|lien quan den|noi ve|nhac den|dung|su dung) (.{3,60})$", text)):
            self._answer_keyword_count(kw.group(1).strip(" ?"), eligible, limit, result)
        elif topic_query or (counting and topic) or re.search(RANK_REQUEST, text):
            author_rank_cue = (
                re.search(r"\b(tac gia|nha nghien cuu|authors)\b", text)
                or (re.search(r"\bai\b", text) and re.search(r"\b(?:viet|cong bo|dong gop)\b", text)
                    and not re.search(r"\b(?:nhom|cum|co quan|to chuc|truong|vien)\b", text))
            )
            if author_rank_cue and re.search(RANK_REQUEST, text):
                self._answer_ranking(eligible, topic, limit, result)
            elif topic:
                result["intent"] = "topic"
                ids = {p for p in eligible if topic in self.data.paper_topics[p]}
                result["trace"].append(f"Lọc HAS_TOPIC theo từ khóa kiểm soát «{topic}».")
                self._list(result, ids, limit, f"Có {len(ids)} bài gắn chủ đề {topic}.",
                           f"Chưa có bài gắn chủ đề {topic} theo điều kiện bạn hỏi.",
                           checks=[f"Chọn bài có cạnh HAS_TOPIC đến {topic}.", "Đếm mỗi Paper ID một lần."])
            else:
                self._text(question, text, eligible, limit, slm, result)
        elif re.search(r"\b(?:thuoc co quan nao|ai cong tac voi|ai la tac gia|quan tam chu de gi)\b", text):
            result["answer"] = "Chưa xác định được tác giả hoặc công trình. Hãy nhập tên đầy đủ, tiêu đề hoặc DOI."
        else:
            self._text(question, text, eligible, limit, slm, result)
        if result["status"] == "answered":
            if result["path"]:
                choose_witnesses(self, result, question, slm)
            elif (result["intent"] == "paper" and not result.get("byline_answer")
                  and result["sources"] and result["sources"][0]["excerpt"]):
                _, terms = self.bm25_candidates(text, eligible)
                choose_excerpts(self.data, result, terms, question, slm, self.dense)
            if result["intent"] == "text" or (result["intent"] == "paper" and not result.get("byline_answer")):
                explain_passage(result, question, slm)
            format_answer(result)
        return result

    def _answer_keyword_count(self, phrase, allowed, limit, result):
        """Exact phrase count in title/abstract when the phrase is not one of the controlled topics."""
        result["intent"] = "keyword_count"
        english = DOMAIN_ALIASES.get(phrase, phrase)
        needle = english.casefold()
        ids = {p for p in allowed
               if needle in f'{self.data.papers[p]["title"]} {self.data.papers[p].get("abstract") or ""}'.casefold()}
        result["context"] = {"intent": "keyword_count", "keyword": english}
        result["trace"].append(f"Đếm bài có cụm «{english}» trong tiêu đề hoặc abstract (khớp nguyên cụm, không phân biệt hoa thường).")
        self._list(result, ids, limit,
                   f"Có {len(ids)} bài có cụm «{english}» trong tiêu đề hoặc abstract. Đây là khớp từ khóa, không phải chủ đề kiểm soát.",
                   f"Không thấy bài nào có cụm «{english}» trong tiêu đề hoặc abstract.",
                   checks=[f"Tìm cụm «{english}» trong tiêu đề và abstract.", "Đếm mỗi Paper ID một lần."])

    def _rank_cited(self, allowed, limit, result):
        result["intent"] = "most_cited"
        counts = Counter({p: len(self.data.cited_by[p] & allowed) for p in allowed if self.data.cited_by[p] & allowed})
        top = [p for p, _ in sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))[:limit]]
        if not top:
            result["answer"] = "Chưa thấy trích dẫn giữa các bài trong lát cắt đã chọn."
            return
        result["status"] = "answered"
        lines = ["Các bài được các bài khác trong tập trích dẫn nhiều nhất (chỉ đếm trích dẫn nội bộ):"]
        lines += [f"- «{self.data.papers[p]['title']}» — {counts[p]} trích dẫn [S{i}]." for i, p in enumerate(top, 1)]
        result["answer"] = "\n\n".join([lines[0], "\n".join(lines[1:])])
        result["sources"] = [self._source(p) for p in top]
        result["trace"].append("Đếm cạnh CITES_PAPER đến từng bài, chỉ giữa hai bài đều nằm trong tập.")

    def _answer_path(self, text, allowed, groups, result):
        result["intent"] = "path"
        if len(groups) != 2 or any(len(g) != 1 for g in groups):
            result["status"] = "clarify"
            result["choices"] = self._author_choices(groups)
            result["answer"] = "Cần hai tác giả có định danh rõ để tìm đường đồng tác giả. Hãy nhập tên đầy đủ hoặc chọn tác giả theo ID."
            return
        a, b = (g[0] for g in groups)
        if a == b:
            result["status"] = "clarify"
            result["answer"] = "Hãy chọn hai tác giả khác nhau."
            return
        bound, exact = requested_hops(text)
        if not 1 <= bound <= MAX_HOPS:
            result["status"] = "clarify"
            result["answer"] = "Chọn từ 1 đến 4 hop trong phiên bản hiện tại."
            return
        result["context"] = {"intent": "path", "authors": [a, b]}
        path, checked, limited = self._path(a, b, allowed, bound, exact)
        result["trace"].append(f"Đi theo COAUTHOR_WITH, kiểm {checked} lượt cạnh và tối đa {bound} hop.")
        # A fixed hop count asks only about co-authorship; otherwise also look for other relation types.
        routes = author_routes(self, a, b, allowed) if exact is None and not limited else []
        if routes:
            result["routes"] = routes
            result["trace"].append("Tìm thêm đường qua AFFILIATED_WITH, HAS_TOPIC và CITES_PAPER giữa hai tác giả.")
        if not path:
            result["answer"] = ("Đã chạm giới hạn truy xuất. Hãy thu hẹp theo năm hoặc venue." if limited else
                                f"Chưa tìm thấy đường đồng tác giả {'đúng' if exact else 'trong'} {bound} hop trong lát cắt đã chọn.")
            if routes:
                result["status"] = "answered"
                result["answer"] = f"{self.data.names[a]} và {self.data.names[b]} không nối được bằng đồng tác giả trong {bound} hop."
                papers = dict.fromkeys(pid for route in routes for pid in route["paper_ids"])
                result["sources"] = [self._source(pid) for pid in list(papers)[:6]]
            return
        result["status"] = "answered"
        result["_witness_options"] = []
        for left, right in zip(path, path[1:]):
            papers = self._newest(set(self.data.graph[left][right]["paper_ids"]) & allowed)
            openable = [pid for pid in papers if evidence_link(self.data.papers[pid])]
            options = (openable or papers)[:3]
            witness = options[0]
            result["_witness_options"].append(options)
            result["path"].append({"source_id": left, "target_id": right, "source": self.data.names[left],
                                   "target": self.data.names[right], "relationship": "COAUTHOR_WITH",
                                   "paper_id": witness, "papers_in_slice": len(papers)})
        result["trace"].append("Chọn một bài có cả hai tác giả cho từng cạnh và giữ đủ nguồn theo đường.")
        names = [self.data.names[a] for a in path]
        if len(names) == 2:
            result["answer"] = f"{names[0]} và {names[1]} là đồng tác giả. Đường nối gồm một cạnh."
        else:
            bridge = names[1:-1]
            intermediates = " và ".join([", ".join(bridge[:-1]), bridge[-1]]) if len(bridge) > 1 else bridge[0]
            result["answer"] = (f"{names[0]} và {names[-1]} nối với nhau qua {intermediates}. "
                                f"Đường nối gồm {len(path) - 1} cạnh đồng tác giả.")

    def _clarify(self, result, choices, message):
        result["status"] = "clarify"
        result["choices"] = choices
        result["answer"] = message

    def _paper_sets(self, result, groups, checks):
        result["paper_sets"] = [{"label": label, "paper_ids": self._newest(ids)} for label, ids in groups]
        result["count_steps"] = checks

    def _answer_pair_papers(self, result, matches, eligible, topic, *, separately):
        result["intent"] = "author_paper_counts" if separately else "pair_papers"
        pair = self._checked_author_pair(result, matches)
        if pair is None:
            return
        a, b = pair
        left, right = self.data.names[a], self.data.names[b]
        if topic:
            eligible = {p for p in eligible if topic in self.data.paper_topics[p]}
        a_papers = self.author_papers[a] & eligible
        b_papers = self.author_papers[b] & eligible
        common = a_papers & b_papers
        result["context"] = {"intent": result["intent"], "authors": [a, b], "topic": topic}
        checks = [f"Định danh {left} và {right} theo hai Author ID.",
                  "Đi theo cạnh Viết bài (AUTHORED) từ mỗi tác giả tới các Paper ID."]
        if topic:
            checks.append(f"Chỉ giữ bài có nhãn {topic} theo cạnh HAS_TOPIC.")
        subject = f" về {topic}" if topic else ""
        filters = result["filters"]
        qualifier = f' ở {filters["venue"]}' if filters["venue"] else ""
        first, last = filters["from_year"], filters["to_year"]
        if first is not None and last is not None:
            qualifier += f" năm {first}" if first == last else f" giai đoạn {first}–{last}"
        elif first is not None:
            qualifier += f" từ năm {first}"
        elif last is not None:
            qualifier += f" đến năm {last}"
        if separately:
            self._paper_sets(result, [(left, a_papers), (right, b_papers)], [
                *checks, "Đếm các Paper ID duy nhất của từng tác giả."])
            result["answer"] = (f"{left} có {len(a_papers)} bài{subject}, {right} có {len(b_papers)} bài{subject}{qualifier}. "
                                f"Có {len(common)} bài mang tên cả hai.")
            ids = a_papers | b_papers
        else:
            self._paper_sets(result, [("Bài có cả hai tác giả", common)], [
                *checks, "Lấy giao của hai danh sách rồi đếm mỗi Paper ID một lần."])
            result["answer"] = (f"{left} và {right} cùng đứng tên trên {len(common)} bài{subject}{qualifier}."
                                if common else f"Trong đồ thị hiện tại, chưa thấy bài{subject} có cả {left} và {right}{qualifier}.")
            ids = common
        result["status"] = "answered"
        result["sources"] = [self._source(pid) for pid in self._newest(ids)[:5]]

    def _checked_author_pair(self, result, matches):
        if len(matches) != 2 or any(len(group) != 1 for group in matches) or matches[0] == matches[1]:
            self._clarify(result, self._author_choices(matches), "Cần xác định hai tác giả khác nhau để kiểm các bài. Hãy nhập hai tên đầy đủ hoặc chọn đúng định danh.")
            return None
        return tuple(group[0] for group in matches)

    def _list(self, result, ids, limit, intro, empty, *, checks=None):
        if not ids:
            result["answer"] = empty
            return
        result["status"] = "answered"
        result["answer"] = intro
        result["sources"] = [self._source(p) for p in self._newest(ids)[:limit]]
        if checks:
            self._paper_sets(result, [("Bài được tính", ids)], checks)

    def _answer_work(self, text, allowed, groups, citing, hint, limit, result):
        incoming = hint != "references" and not bool(re.search(
            r"\b(?:bai nay trich dan|trich dan (?:nhung|gi|bai nao|bao nhieu bai)|tai lieu tham khao|nguon tham khao|references of)\b", text))
        result["intent"] = ("citers" if incoming else "references") if citing else "paper"
        anchor, options = self._match_one(groups, "paper")
        if not anchor:
            self._clarify(result, options, "Cần xác định một bài trong tập. Hãy nhập tiêu đề đầy đủ, arXiv ID hoặc DOI.")
            return
        p = self.data.papers[anchor]
        result["context"] = {"intent": result["intent"], "papers": [anchor]}
        title = p["title"]
        if citing:
            candidates = self.data.cited_by[anchor] if incoming else self.data.references[anchor]
            ids = candidates & allowed
            result["trace"].append(f"Duyệt CITES_PAPER {'đi vào bài gốc' if incoming else 'đi ra từ bài gốc'}, đầu mút đã phân giải.")
            statement = f"Có {len(ids)} bài {'trích dẫn' if incoming else 'được trích dẫn bởi'} «{title}» trong bộ dữ liệu."
            self._list(result, ids, limit, statement, f"Chưa có trích dẫn {'đi vào' if incoming else 'đi ra từ'} «{title}» trong lát cắt hiện tại.",
                       checks=[f"Xác định bài gốc «{title}».",
                               "Lấy các cạnh trích dẫn đi vào bài gốc." if incoming else
                               "Lấy các cạnh trích dẫn đi từ bài gốc tới bài tham khảo.",
                               "Đếm mỗi bài ở đầu mút bên kia một lần."])
            if ids and incoming and re.search(r"\b(?:chu de|linh vuc|topic)\b", text):
                topics = Counter(t for pid in ids for t in self.data.paper_topics[pid])
                if topics:
                    shown = ", ".join(f"{t} ({n} bài)" for t, n in sorted(topics.items(), key=lambda kv: (-kv[1], kv[0]))[:5])
                    result["answer"] += f" Các bài đó thuộc chủ đề: {shown}."
                    result["trace"].append("Đi tiếp Paper → HAS_TOPIC trên các bài trích dẫn.")
            if ids and incoming and re.search(r"\b(?:tac gia|nha nghien cuu)\b", text):
                writers = Counter(a for pid in ids for a in self.data.byline[pid] if (pid, a) in self.data.authorship_evidence)
                if writers:
                    shown = ", ".join(f"{self.data.names[a]} ({n} bài)" for a, n in
                                      sorted(writers.items(), key=lambda kv: (-kv[1], self.data.names[kv[0]]))[:6])
                    result["answer"] += f" Các tác giả có bài trích dẫn nhiều nhất: {shown}."
                    result["trace"].append("Đi tiếp Paper → AUTHORED trên các bài trích dẫn.")
            if ids:
                result["anchor"] = self._source(anchor)
                result["citation_evidence"] = []
                for source in result["sources"]:
                    neighbor = source["paper_id"]
                    pair = (neighbor, anchor) if incoming else (anchor, neighbor)
                    event = self.data.citation_events[pair]
                    result["citation_evidence"].append({"citation_id": event["citation_id"],
                        "citing_paper": pair[0], "cited_paper": pair[1], "methods": event["methods"]})
            return
        self._list(result, {anchor} & allowed, 1, f"«{title}» được ghi nhận trong bộ dữ liệu.", "Bài nằm ngoài lát cắt năm hoặc hội nghị.")
        if result["sources"]:
            result["sources"][0]["excerpt"] = (p["abstract"] or "")[:520]
            if re.search(r"\b(tac gia|ai viet|byline|authors?)\b", text):
                names = sorted({self.data.names[i] for i in self.data.byline[anchor] if self.data.names.get(i)})
                suffix = f" và {len(names) - 8} người khác" if len(names) > 8 else ""
                result["answer"] = f"Tác giả ghi trên bài «{title}» gồm {', '.join(names[:8])}{suffix}."
                result["byline_answer"] = True

    def _answer_org(self, allowed, groups, limit, result, *, topic=None, text=""):
        result["intent"] = "organization"
        org, options = self._match_one(groups, "organization")
        if not org:
            self._clarify(result, options, "Hãy chọn đúng tên cơ quan để lọc bài.")
            return
        result["context"] = {"intent": "organization", "organizations": [org]}
        ids = self.org_papers[org] & allowed
        if topic:
            ids = {p for p in ids if topic in self.data.paper_topics[p]}
            result["context"]["topic"] = topic
        name = self.data.organizations[org]
        if re.search(r"\b(?:hop tac|cong tac|lien ket|dong tac gia|cung viet|cung bai|lam viec voi)\b", text):
            result["intent"] = "organization_partners"
            partners = defaultdict(set)
            for pid in ids:
                for other in self.data.paper_orgs[pid]:
                    if other != org and self.data.organizations.get(other):
                        partners[self.data.organizations[other]].add(pid)
            result["trace"].append("Đi Org → Paper → Org: các cơ quan có tác giả cùng đứng tên trên bài với cơ quan này.")
            if not partners:
                result["answer"] = f"Chưa thấy bài nào có tác giả của {name} cùng đứng tên với cơ quan khác."
                return
            self._aggregate(result, partners, limit, f"Các cơ quan hợp tác nhiều nhất với {name}, tính theo số bài có cả hai bên:",
                            checks=[f"Lấy các bài có tác giả thuộc {name}.", "Đọc các cơ quan khác cùng ghi trên mỗi bài.",
                                    "Đếm mỗi bài một lần cho từng cơ quan đối tác."])
            return
        result["trace"].append("Lấy affiliation từ byline theo bài.")
        subject = f" về {topic}" if topic else ""
        self._list(result, ids, limit, f"Có {len(ids)} bài{subject} ghi nhận {name} là cơ quan của ít nhất một tác giả.",
                   f"Chưa thấy bài{subject} có cơ quan {name} trên danh sách tác giả.",
                   checks=[f"Xác định cơ quan {name}.", "Đọc cơ quan gắn với từng tác giả trên từng bài.",
                           *([f"Giữ bài có nhãn {topic}."] if topic else []), "Đếm mỗi Paper ID một lần."])

    def _answer_author(self, text, allowed, groups, topics, hint, limit, result, *, topic=None):
        affiliation = hint == "author_affiliation" or bool(re.search(r"\b(co quan|affiliation|to chuc nao|noi lam viec|lam viec (?:o|tai)|lam o|o dau|dang cong tac)\b", text))
        collab = hint == "coauthors" or bool(re.search(
            r"\b(cong tac|hop tac|dong tac gia(?: cua)?|coauthors|viet chung voi(?: ai)?|"
            r"lam viec (?:cung|voi)|lam chung voi|dong nghiep|cung (?:nghien cuu|viet bai|lam viec) voi|"
            r"co tac gia voi|collaborat\w*|co[- ]?authors?|cong bo (?:bai )?(?:cung|voi)|viet cung|voi ai)\b", text))
        topics = topics and not topic
        about_partners = affiliation and bool(re.search(r"\b(?:dong tac gia|dong nghiep|nguoi cong tac|cong tac vien|nguoi hop tac)\b", text))
        result["intent"] = "coauthor_organizations" if about_partners else "author_affiliation" if affiliation else ("author_topics" if topics else ("coauthors" if collab else "author"))
        author, options = self._match_one(groups, "author")
        if not author:
            self._clarify(result, options, "Có nhiều tác giả khớp tên. Hãy chọn đúng định danh trước khi xem quan hệ.")
            return
        result["context"] = {"intent": result["intent"], "authors": [author]}
        person = authors()["profiles"][author]
        ids = self.author_papers[author] & allowed
        members = {author}
        if person["status"] == "linked" and not result.get("pinned_author"):
            members = {row["author"] for row in identity_index()[0][person["orcid_ids"][0]]
                       if row["profile_id"] in person["profile_ids"]}
            ids = {p for member in members for p in self.author_papers[member]} & allowed
            result["matched_author_ids"] = sorted(members)
        if topic:
            ids = {p for p in ids if topic in self.data.paper_topics[p]}
            allowed = ids
            result["context"]["topic"] = topic
        name = self.data.names[author]
        if not ids:
            subject = f" về {topic}" if topic else ""
            result["answer"] = f"Chưa thấy bài{subject} của {name} theo điều kiện bạn hỏi."
            return
        if result.get("fuzzy_author"):
            result["trace"].append(f"Khớp gần đúng tên với {name} theo họ, tên và chữ viết tắt.")
        if person["review"] and result["intent"] == "author":
            groups = defaultdict(set)
            for r in identity_index()[1][author]:
                if r["paper"] in ids:
                    groups[f"{r['orcid'] or 'Thiếu ORCID'} / {r['openalex'] or 'thiếu OpenAlex'}"].add(r["paper"])
            self._aggregate(result, groups, len(groups),
                            f"Hồ sơ {name} có {len(ids)} bài. Chưa thể quy tất cả cho cùng một người. "
                            "Các bài được tách theo mã ghi trên từng lượt ký.",
                            checks=["Lấy bài của hồ sơ gốc.", "Nhóm lượt ký theo ORCID và OpenAlex trên bài.",
                                    "Đếm bài duy nhất trong từng nhóm."])
            return
        candidates = defaultdict(set)
        if about_partners:
            partners = set()
            for partner, edge in ((p,e) for m in members.intersection(self.data.graph) for p,e in self.data.graph[m].items()):
                common = set(edge["paper_ids"]) & allowed
                for pid in common:
                    for org in self.data.paper_orgs[pid]:
                        if partner in self.data.affiliations[pid, org] and self.data.organizations.get(org):
                            candidates[self.data.organizations[org]].add(pid)
                            partners.add(partner)
            trace = "Đi Author → COAUTHOR_WITH → Author → AFFILIATED_WITH: cơ quan của từng đồng tác giả trên bài chung."
            intro = f"{len(partners)} đồng tác giả của {name} gắn với các cơ quan sau (đếm theo số bài chung):"
        elif affiliation:
            for pid in ids:
                for org in self.data.paper_orgs[pid]:
                    if members.intersection(self.data.affiliations[pid, org]) and self.data.organizations.get(org):
                        candidates[self.data.organizations[org]].add(pid)
            trace = "Đối chiếu cơ quan gắn với chính tác giả trên từng byline."
            intro = f"Cơ quan được ghi nhận trên các bài của {name} trong lát cắt này."
        elif topics:
            for pid in ids:
                for topic in self.data.paper_topics[pid]:
                    candidates[topic].add(pid)
            trace = "Đếm bài duy nhất theo chuỗi Author → Paper → Topic."
            intro = f"Các từ khóa chủ đề xuất hiện trong bài của {name}. Số bài được tính trong lát cắt hiện tại."
        elif collab:
            for member in members.intersection(self.data.graph):
                for partner, edge in self.data.graph[member].items():
                    common = set(edge["paper_ids"]) & allowed
                    if common:
                        candidates[f"{self.data.names[partner]} · {partner}"].update(common)
            trace = "Đếm bài chung trong lát cắt trên các cạnh đồng tác giả có ID nguồn."
            intro = f"Những cộng tác viên đồng tác giả nhiều nhất với {name} trong lát cắt hiện tại là:"
        else:
            subject = f" về {topic}" if topic else ""
            steps = [f"Xác định tác giả {name}."]
            if len(members)>1:
                steps.append(f"Gộp {len(members)} hồ sơ cùng ORCID {person['orcid_ids'][0]} và OpenAlex {person['openalex_ids'][0]}.")
            if result.get("fuzzy_author"):
                steps.insert(0, result["trace"][-1])
            if re.search(r"\b(?:liet ke|bai (?:bao )?nao|nhung bai|cac bai)\b", text) and not re.search(r"\b(?:top|[0-9]+ bai)\b", text):
                limit = min(len(ids), 15)
            self._list(result, ids, limit, f"{name} có {len(ids)} bài{subject} trong đồ thị.", "",
                       checks=[*steps, "Lấy bài nối với tác giả qua cạnh AUTHORED.",
                               *([f"Giữ bài có nhãn {topic}."] if topic else []), "Đếm mỗi Paper ID một lần."])
            return
        result["trace"].append(trace)
        if person["review"]:
            intro += " Hồ sơ cần đối chiếu định danh trước khi quy kết cho một cá nhân."
        self._aggregate(result, candidates, limit, intro, checks=[trace, "Đếm mỗi Paper ID một lần trong từng mục."])

    def _aggregate(self, result, groups, limit, intro, *, checks=None):
        if not groups:
            result["answer"] = "Có bài phù hợp nhưng chưa có đủ quan hệ hoặc từ khóa đã gắn để trả lời."
            return
        rows = sorted(groups.items(), key=lambda item: (-len(item[1]), item[0]))[:limit]
        result["rows"] = [{"label": name, "n_papers": len(ids), "sample_paper_id": self._newest(ids)[0]} for name, ids in rows]
        result["sources"] = [self._source(p) for p in dict.fromkeys(r["sample_paper_id"] for r in result["rows"])]
        result["answer"] = intro
        result["status"] = "answered"
        if checks:
            self._paper_sets(result, rows, checks)

    def _topic(self, text):
        padded = f" {text} "
        for alias in sorted(DOMAIN_ALIASES, key=len, reverse=True):
            if f" {alias} " in padded:
                translated = normalise(DOMAIN_ALIASES[alias])
                if translated in self.topic_names:
                    return self.topic_names[translated]
        return next((self.topic_names[t] for t in sorted(self.topic_names, key=lambda t: (-len(t), t))
                     if f" {t} " in padded or (t.endswith("s") and len(t) > 6 and f" {t[:-1]} " in padded)), None)

    @lru_cache(maxsize=12)
    def _dashboard_groups(self, venue, first, last):
        annual = publication_cohort(self.data, venue, YEARS)
        # Match the dashboard's two preceding years of collaboration history.
        history = frozenset().union(*(ids for y, ids in annual.items() if first - 2 <= y <= last))
        active = frozenset().union(*(ids for y, ids in annual.items() if first <= y <= last))
        return collaboration_groups(self.data, history, active)

    @lru_cache(maxsize=12)
    def _groups_in_period(self, venue, start, end):
        papers = self._eligible(start, end, venue)
        return collaboration_groups(self.data, papers, papers, min_members=2, min_papers=1)

    def _answer_groups(self, result, topic, venue, start, end, limit):
        result["intent"] = "group_ranking"
        eligible = self._eligible(start, end, venue)
        result["context"] = {"intent": "group_ranking", "topic": topic, "venue": venue, "years": [start, end],
                             "limit": limit, "full_graph": True}
        ranked = []
        for group in self._groups_in_period(venue, start, end):
            papers = {p for p in group.recent_papers if not topic or topic in self.data.paper_topics[p]}
            if papers:
                ranked.append((group, papers))
        if not ranked:
            subject = f" về {topic}" if topic else ""
            result["answer"] = f"Chưa tìm thấy cụm có bài viết chung{subject} theo điều kiện bạn hỏi."
            return
        ranked.sort(key=lambda row: (-len(row[1]), row[0].members))
        leaders = sum(len(papers) == len(ranked[0][1]) for _, papers in ranked)
        shown = limit if limit is not None else min(8, max(3, leaders))
        standings = []
        for index, (group, papers) in enumerate(ranked[:shown], 1):
            # Use two coauthors from a real paper as the display name of the partition.
            pairs = [(a, b, papers.intersection(self.data.graph[a][b]["paper_ids"]))
                     for a, b, _ in group.recent_edges]
            a, b, common = max(pairs, key=lambda row: (len(row[2]), group.author_papers[row[0]]
                                                  + group.author_papers[row[1]], row[0], row[1]))
            witness = self._newest(common)[0]
            # The most active members inside this cluster's counted papers, and the real co-authorships among them.
            counted = {m: len(self.author_papers[m] & papers) for m in group.members}
            ranked_members = sorted((m for m in counted if counted[m]), key=lambda m: (-counted[m], self.data.names[m]))
            top = list(dict.fromkeys([a, b, *ranked_members]))[:6]  # the two names in the label always appear
            links = [{"from": u, "to": v, "weight": len(papers & set(self.data.graph[u][v]["paper_ids"]))}
                     for i, u in enumerate(top) for v in top[i + 1:]
                     if self.data.graph.has_edge(u, v) and papers & set(self.data.graph[u][v]["paper_ids"])]
            standings.append({"rank": index, "label": f"{self.data.names[a]} và {self.data.names[b]}",
                              "n_papers": len(papers), "sample_paper_id": witness, "author_ids": [a, b],
                              "topic": topic, "paper_ids": self._newest(papers),
                              "members": [{"id": m, "name": self.data.names[m], "n_papers": counted.get(m, 0)} for m in top],
                              "member_links": links, "n_members": len(group.members)})
        result["rows"] = standings if limit is not None else standings[:leaders]
        result["sources"] = [self._source(p) for p in dict.fromkeys(r["sample_paper_id"] for r in result["rows"])]
        result["rank_comparison"] = {
            "standings": standings, "eligible_papers": len(eligible), "matching_groups": len(ranked),
            "leaders": leaders, "topic": topic,
        }
        result["status"] = "answered"
        subject = f" về {topic}" if topic else ""
        if leaders == 1:
            lead = standings[0]
            result["answer"] = f'Cụm (đại diện: {lead["label"]}) đứng đầu với {lead["n_papers"]} bài viết chung trong cụm{subject}.'
        else:
            result["answer"] = f"Có {leaders} cụm đồng hạng nhất, mỗi cụm có {standings[0]['n_papers']} bài viết chung{subject}."
        result["single_leader"] = leaders == 1
        result["trace"].append("Phân cụm Louvain trên toàn bộ quan hệ đồng tác giả từ các bài đủ điều kiện. "
                               "Mỗi bài được tính một lần trong một cụm nếu có cặp đồng tác giả nội bộ và khớp chủ đề.")

    def _answer_ranking(self, allowed, topic, limit, result):
        result["intent"] = "author_ranking"
        if topic:
            allowed = {p for p in allowed if topic in self.data.paper_topics[p]}
        groups = {}
        for author in self.data.graph:
            matching = self.author_papers[author] & allowed
            if matching:
                groups[f"{self.data.names[author]} · {author}"] = matching
        result["trace"].append("Đếm bài duy nhất của tác giả có ID nguồn trong lát cắt đang chọn.")
        base = f" trong chủ đề «{topic}»" if topic else ""
        self._aggregate(result, groups, limit, f"Tác giả có nhiều bài nhất{base}.",
                        checks=["Lấy các bài gắn với từng tác giả theo AUTHORED.",
                                *([f"Giữ bài có nhãn {topic}."] if topic else []),
                                "Đếm mỗi Paper ID một lần cho từng tác giả rồi xếp giảm dần."])

    def _topic_author_orgs(self, result, allowed, topic, limit):
        """Topic -> its most active authors -> the organizations they were affiliated with on those papers."""
        result["intent"] = "topic_author_organizations"
        papers = {p for p in allowed if topic in self.data.paper_topics[p]}
        counts = Counter({a: len(self.author_papers[a] & papers) for a in self.data.graph if self.author_papers[a] & papers})
        leaders = [a for a, _ in sorted(counts.items(), key=lambda kv: (-kv[1], self.data.names[kv[0]]))[:8]]
        orgs = defaultdict(set)
        for author in leaders:
            for pid in self.author_papers[author] & papers:
                for org in self.data.paper_orgs[pid]:
                    if author in self.data.affiliations[pid, org] and self.data.organizations.get(org):
                        orgs[self.data.organizations[org]].add(pid)
        result["trace"].append(f"Đi Topic «{topic}» → Paper → Author (8 người nhiều bài nhất) → AFFILIATED_WITH → Org.")
        if not orgs:
            result["answer"] = f"Chưa thấy cơ quan gắn với các tác giả hàng đầu về {topic}."
            return
        names = ", ".join(self.data.names[a] for a in leaders[:3])
        self._aggregate(result, orgs, limit, f"8 tác giả có nhiều bài nhất về {topic} (đứng đầu: {names}) thuộc các cơ quan sau:",
                        checks=[f"Lấy các bài gắn chủ đề {topic}.", "Chọn 8 tác giả có nhiều bài nhất.",
                                "Đọc cơ quan ghi cùng từng tác giả trên các bài đó.", "Đếm mỗi bài một lần cho từng cơ quan."])

    def _rank_organizations(self, result, allowed, topic, limit):
        result["intent"] = "organization_ranking"
        if topic:
            allowed = {p for p in allowed if topic in self.data.paper_topics[p]}
        organizations = {f"{self.data.organizations[org]} · {org}": ids & allowed
                         for org, ids in self.org_papers.items() if self.data.organizations.get(org) and ids & allowed}
        subject = f" về {topic}" if topic else ""
        self._aggregate(result, organizations, limit, f"Các cơ quan xuất hiện trên nhiều bài{subject} nhất.",
                        checks=["Đọc cơ quan ghi cùng từng tác giả trên bài.",
                                *([f"Giữ bài có nhãn {topic}."] if topic else []),
                                "Đếm mỗi bài một lần cho mỗi cơ quan, rồi xếp số bài giảm dần."])

    def _rank_topics(self, result, venue, start, end, limit):
        result["intent"] = "topic_ranking"
        cohort = self._eligible(start, end, venue)
        by_topic = defaultdict(set)
        for pid in cohort:
            for topic in self.data.paper_topics[pid]:
                by_topic[topic].add(pid)
        if not by_topic:
            result["answer"] = "Chưa có bài gắn nhãn chủ đề ở hội nghị và kỳ đã chọn."
            return
        ranked = sorted(by_topic, key=lambda t: (-len(by_topic[t]), t))[:limit]
        count = f"{len(cohort):,}".replace(",", ".")
        result["answer"] = (f"Trong {count} bài đủ điều kiện của đồ thị, "
                            "các chủ đề sau có nhiều bài nhất. Một bài có thể gắn nhiều chủ đề.")
        result["status"] = "answered"
        sources = {}
        for topic in ranked:
            pid = min(by_topic[topic], key=lambda p: (
                p in sources, self.data.topic_evidence[p, topic]["field"] != "title",
                -self.data.papers[p]["year"], p))
            proof = self.data.topic_evidence[pid, topic]
            field = "Tiêu đề" if proof["field"] == "title" else "Tóm tắt"
            sources.setdefault(pid, self._source(pid))
            sources[pid]["excerpt"] = " ".join(filter(None, (sources[pid]["excerpt"], f'{field} có cụm “{proof["quote"]}”.')))
            result["rows"].append({"label": topic, "n_papers": len(by_topic[topic]), "sample_paper_id": pid})
        result["sources"] = list(sources.values())
        self._paper_sets(result, [(topic, by_topic[topic]) for topic in ranked],
                         ["Lấy các cạnh HAS_TOPIC của những bài đủ điều kiện.",
                          "Đếm Paper ID duy nhất cho mỗi chủ đề rồi xếp số bài giảm dần."])

    def _answer_trend(self, allowed, limit, result, *, topic=None, venue=None):
        result["intent"] = "trend"
        if topic:
            start = result.get("filters", {}).get("from_year")
            end = result.get("filters", {}).get("to_year")
            if venue and venue in {"KDD", "IEEE BigData"}:
                cohort = publication_cohort(self.data, venue, YEARS)
                years = sorted(y for y in cohort if (start is None or y >= start) and (end is None or y <= end) and cohort[y])
                year_sets = {y: cohort[y] for y in years}
                basis_note = "thống kê theo năm xuất bản chính thức đồng bộ với trang Xu hướng"
                sort_year_key = "publication_year"
            else:
                years = sorted({self.data.papers[p]["year"] for p in allowed if 2020 <= self.data.papers[p]["year"] <= 2025})
                year_sets = {y: {p for p in allowed if self.data.papers[p]["year"] == y} for y in years}
                basis_note = "thống kê theo năm bản ghi trên toàn đồ thị 3.155 bài"
                sort_year_key = "year"
            if not years:
                result["answer"] = f"Chưa có dữ liệu giai đoạn 2020–2025 cho chủ đề {topic} theo bộ lọc đã chọn."
                return
            annual = []
            topic_ids = set()
            for year in years:
                year_papers = year_sets[year]
                matched = {p for p in year_papers if topic in self.data.paper_topics[p]}
                topic_ids.update(matched)
                share = (len(matched) / len(year_papers)) if year_papers else 0.0
                annual.append((year, len(matched), len(year_papers), share))
            if not topic_ids:
                result["answer"] = f"Chưa thấy bài báo gắn chủ đề {topic} trong lát cắt đã chọn."
                return
            first_y, first_c, first_t, first_s = annual[0]
            last_y, last_c, last_t, last_s = annual[-1]
            peak_y, peak_c, peak_t, peak_s = max(annual, key=lambda r: (r[3], r[1], r[0]))
            scope = f" tại {venue}" if venue else " trên toàn bộ đồ thị"
            delta_total = 100 * (last_s - first_s)
            direction = "tăng" if delta_total >= 0 else "giảm"
            lines = [
                f"Chủ đề **{topic}**{scope} {direction} **{abs(delta_total):.2f}".replace(".", ",")
                + f" điểm phần trăm** từ {first_y} ({first_c}/{first_t} bài, {vn_number(100 * first_s, 1)}%) "
                + f"đến {last_y} ({last_c}/{last_t} bài, {vn_number(100 * last_s, 1)}%), đạt đỉnh vào năm {peak_y} ({vn_number(100 * peak_s, 1)}%)."
            ]
            if len(annual) >= 2:
                prev_y, prev_c, prev_t, prev_s = annual[-2]
                yoy = 100 * (last_s - prev_s)
                lines.append(
                    f"Riêng giai đoạn {prev_y} → {last_y}, tỷ trọng biến động "
                    + f"{yoy:+.2f}".replace(".", ",")
                    + f" đpt ({prev_c}/{prev_t} → {last_c}/{last_t} bài, {basis_note})."
                )
            source_ids = sorted(topic_ids, key=lambda p: (-(self.data.papers[p].get(sort_year_key) or 0), p))[:3]
            refs = " ".join(f"[S{i}]" for i in range(1, len(source_ids) + 1))
            lines.append(f"Các bài tiêu biểu gần nhất: {refs}.")
            result["composed_trend"] = True
            result["status"] = "answered"
            result["answer"] = " ".join(lines)
            result["sources"] = [self._source(p) for p in source_ids]
            result["trace"].append(f"Đếm Paper → Topic «{topic}» từng năm 2020–2025 ({basis_note}).")
            result["table"] = {
                "title": f"Biến động chủ đề {topic}{scope}",
                "rows": [
                    {
                        "Năm": y,
                        "Bài gắn chủ đề": c,
                        "Tổng số bài": t,
                        "Tỷ trọng": f"{vn_number(100 * s, 2)}%",
                    }
                    for y, c, t, s in annual
                ],
            }
            return
        years = sorted({self.data.papers[p]["year"] for p in allowed if 2020 <= self.data.papers[p]["year"] <= 2025})
        if len(years) < 2 or years[-1] - years[-2] != 1:
            result["answer"] = "Cần hai năm đầy đủ liền nhau trong 2020–2025 để so sánh tỷ trọng chủ đề của tập."
            return
        first, second = years[-2:]
        samples = [{p for p in allowed if self.data.papers[p]["year"] == year} for year in (first, second)]
        counts = [Counter(t for p in ids for t in self.data.paper_topics[p]) for ids in samples]
        scores = []
        for topic, recent in counts[1].items():
            if recent < 3:
                continue
            earlier = counts[0][topic]
            delta = recent / len(samples[1]) - earlier / len(samples[0])
            if delta > 0:
                scores.append((delta, topic, earlier, recent))
        scores.sort(key=lambda row: (-row[0], row[1]))
        if not scores:
            result["answer"] = "Chưa có từ khóa nào tăng tỷ trọng với ít nhất 3 bài trong năm sau ở lát cắt này."
            return
        source_ids = []
        for delta, topic, earlier, recent in scores[:limit]:
            pid = self._newest(p for p in samples[1] if topic in self.data.paper_topics[p])[0]
            source_ids.append(pid)
            result["rows"].append({"label": topic, str(first): f"{earlier}/{len(samples[0])}",
                                   str(second): f"{recent}/{len(samples[1])}", "delta_pp": round(100 * delta, 2),
                                   "sample_paper_id": pid})
        result["sources"] = [self._source(p) for p in dict.fromkeys(source_ids)]
        result["trace"].append(f"Đếm Paper → Topic theo {first} và {second}, chia theo số bài của từng năm.")
        result["status"] = "answered"
        result["answer"] = f"Các từ khóa tăng tỷ trọng từ {first} đến {second} trong lát cắt đang lọc. Độ phủ thu thập giữa các năm có thể khác nhau."

    @cached_property
    def network(self):
        return network_summary(self.data)

    @cached_property
    def pagerank(self):
        return compute_focus_pagerank(self.data, top_k=10)

    def _answer_network(self, result):
        s = self.network
        result.update(status="answered", intent="network_stats")
        result["trace"].append("Đọc chỉ số thế giới nhỏ đã tính trên phép chiếu đồng tác giả và chạy Louvain, k-core trên cùng đồ thị.")
        result["answer"] = (
            f"Có. Mạng đồng tác giả gồm {vn_number(s['nodes'])} tác giả và {vn_number(s['edges'])} cạnh, chia thành "
            f"{vn_number(s['components'])} thành phần liên thông nên khoảng cách trung bình trên toàn mạng không hữu hạn. "
            f"Trên thành phần lớn nhất ({vn_number(s['lcc_nodes'])} tác giả, {vn_number(100 * s['lcc_fraction'], 1)}%), "
            f"khoảng cách ngắn nhất trung bình L = {vn_number(s['aspl'], 2)} và hệ số cụm C = {vn_number(s['clustering'], 3)}."
            f"\n\n- {s['random_graphs']} đồ thị ngẫu nhiên giữ nguyên bậc: L = {vn_number(s['L_random'], 2)}, C = {vn_number(s['C_random'], 4)}."
            f"\n- σ = (C/C_rand) / (L/L_rand) ≈ {vn_number(s['sigma'], 1)} > 1: cụm dày hơn nhiều mà đường đi chỉ dài hơn "
            f"{vn_number(s['aspl'] / s['L_random'], 2)} lần, đặc trưng của mạng thế giới nhỏ."
            f"\n- Louvain tìm {vn_number(s['communities'])} cộng đồng (modularity {vn_number(s['modularity'], 3)}), "
            f"{vn_number(s['communities_3plus'])} cộng đồng có từ 3 tác giả."
        )

    def _answer_pagerank(self, result, text):
        pr = self.pagerank
        citation = bool(re.search(r"\b(?:trich dan|citation|cited)\b", text))
        rows = pr["top_citation_pagerank" if citation else "top_coauthor_pagerank"][:5]
        key = "citation_pagerank" if citation else "coauthor_pagerank"
        result.update(status="answered", intent="pagerank")
        graph = pr["citation_author_graph" if citation else "coauthor_graph"]
        kind = "trích dẫn giữa tác giả, có hướng" if citation else "đồng tác giả có trọng số"
        result["trace"].append(f"Chạy PageRank α = {pr['alpha']} trên đồ thị {kind}.")
        lines = []
        for index, row in enumerate(rows, 1):
            detail = (f"nhận {row['citation_in_weight']} lượt trích dẫn tác giả" if citation
                      else f"{row['coauthor_degree']} đồng tác giả")
            lines.append(f"- {index}. {row['name']} · PageRank {vn_number(row[key], 6)} · {detail}")
        other = "đồng tác giả" if citation else "trích dẫn"
        result["answer"] = (f"PageRank trên đồ thị {kind} gồm {vn_number(graph['nodes'])} tác giả, {vn_number(graph['edges'])} cạnh "
                            f"(α = {vn_number(pr['alpha'], 2)}). Các tác giả ảnh hưởng nhất:\n\n" + "\n".join(lines)
                            + f"\n\nHỏi thêm “PageRank {other}” để xem phép chiếu còn lại.")
        result["table"] = {"title": f"Top {len(rows)} PageRank ({kind})", "rows": [
            {"Hạng": index, "Tác giả": row["name"], "PageRank": vn_number(row[key], 5),
             ("Trích dẫn nhận" if citation else "Bậc đồng tác giả"): row["citation_in_weight" if citation else "coauthor_degree"],
             "Số bài": row["papers_in_focus3155"]}
            for index, row in enumerate(rows, 1)]}
