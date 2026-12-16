"""GraphRAG agent: retrieve first, then reason with graph tools, then answer from what was retrieved.

Every question goes through the same three phases:
  1. Retrieval   embed the question, take the top passages from the vector store (fused with BM25) and link the
                 entities it mentions (vector + exact names).
  2. Reasoning   the model repeats  thought -> one graph-tool call -> observation  until it has enough
                 (or must ask which person is meant, or refuses an out-of-scope question).
  3. Answer      the model reasons over the passages and the tool observations and answers; every figure, name and
                 [S#] reference is checked against that evidence, otherwise the agent returns nothing and the caller
                 falls back to the rule-based router.
"""
from __future__ import annotations

import json
import re

from .answering import _clean, _name_is_grounded, _numbers, _safe, capitalised_names
from .embedder import DenseUnavailable
from .graph_tools import GROUPS, METRICS, SET_OPS, GraphTools, Observation, ToolError
from .relation_graph import RELATIONS, kind_of
from .slm import SLMError

MAX_STEPS = 6
STEP_ROWS = 8
PASSAGES = 8
SOURCE_CAP = 20          # papers the answer may cite with [S#]; the full list is always in the 'Bài báo' tab
PASSAGE_CHARS = 420
ANSWER_PASSAGE_CHARS = 1800      # the answer step reads whole chunks; only the planning steps get the short preview
SCORE_NOTE = " (×n = số bài khớp)"

def _arr(): return {"type": "array", "items": {"type": "string"}}
def _opt(kind, **extra): return {"type": [kind, "null"], **extra}
def _enum(values, nullable=False): return {"type": ["string", "null"] if nullable else "string", "enum": [*values, *([None] if nullable else [])]}


OP_ARGS = {   # each operation only offers the arguments it understands, so a small model has little room to drift
    "papers": {"author_ids": _opt("array", items={"type": "string"}), "org_ids": _opt("array", items={"type": "string"}),
               "topics": _opt("array", items={"type": "string"}), "venue": _opt("string"), "year_from": _opt("integer"),
               "year_to": _opt("integer"), "within": _opt("string"), "top": _opt("integer")},
    "authors": {"coauthor_of": _opt("array", items={"type": "string"}), "topics": _opt("array", items={"type": "string"}),
                "org_ids": _opt("array", items={"type": "string"}), "venue": _opt("string"), "year_from": _opt("integer"),
                "year_to": _opt("integer"), "top": _opt("integer")},
    "expand": {"ids": _opt("array", items={"type": "string"}), "source_ref": _opt("string"),
               "relations": _opt("array", items=_enum(tuple(RELATIONS))), "direction": _enum(("out", "in", "both")),
               "top": _opt("integer")},
    "through_papers": {"ids": _opt("array", items={"type": "string"}), "source_ref": _opt("string"),
                       "target": _enum(("method", "task", "dataset", "topic", "author", "org")), "top": _opt("integer")},
    "connect": {"a": {"type": "string"}, "b": {"type": "string"}, "relations": _opt("array", items=_enum(tuple(RELATIONS))),
                "max_hops": _opt("integer")},
    "set_op": {"set_op": _enum(SET_OPS), "left": {"type": "string"}, "right": {"type": "string"}},
    "shared": {"ids": _arr(), "via": _enum((*RELATIONS, "TOPIC"))},
    "count": {"source_ref": {"type": "string"}},
    "rank": {"source_ref": {"type": "string"}, "group_by": _enum(GROUPS), "top": _opt("integer"), "country": _opt("string")},
    "trend": {"topics": _opt("array", items={"type": "string"}), "venue": _opt("string")},
    "network_metric": {"metric": _enum(METRICS)},
    "search_text": {"query": {"type": "string"}},
    "community": {"ids": _arr()},
    "corpus_stats": {},
    "clarify": {"message": {"type": "string"}},
    "refuse": {"message": {"type": "string"}},
    "finish": {},
}
OPS = tuple(OP_ARGS)


def _step_variant(op, fields):
    return {"type": "object", "additionalProperties": False, "required": ["thought", "op", "args"],
            "properties": {"thought": {"type": "string"}, "op": {"type": "string", "enum": [op]},
                           "args": {"type": "object", "additionalProperties": False, "required": list(fields), "properties": fields}}}


STEP_SCHEMA = {"type": "object", "additionalProperties": False, "required": ["step"],
               "properties": {"step": {"anyOf": [_step_variant(op, fields) for op, fields in OP_ARGS.items()]}}}

ANSWER_SCHEMA = {
    "type": "object",
    "properties": {"vietnamese": {"type": "string"}},
    "required": ["vietnamese"], "additionalProperties": False,
}

SYSTEM_TEMPLATE = """Bạn là trợ lý nghiên cứu cho một đồ thị tri thức gồm 3.155 bài báo khoa học (tác giả, bài báo, cơ quan, chủ đề). \
Mỗi lượt bạn xuất MỘT JSON {thought, op, args}. thought: MỘT câu ngắn (tối đa 25 từ) về điều cần làm tiếp theo và vì sao.
Bạn nhận: câu hỏi, các đoạn văn đã truy xuất (passages, mã S1..), các thực thể có thể được nhắc tới (entities, có id), và lịch sử các bước trước.
Công cụ (op) và đối số (đối số không dùng để null):
- authors: tìm TÁC GIẢ thỏa MỌI điều kiện: coauthor_of (đồng tác giả của từng người trong danh sách), topics (đã viết về chủ đề), org_ids, venue, year_from, year_to, top.
- papers: tìm bài thỏa MỌI điều kiện: author_ids, org_ids, topics, venue, year_from, year_to, within (ref kết quả trước), top.
- expand: đi MỘT bước theo bất kỳ loại quan hệ nào từ ids (hoặc source_ref): relations (danh sách tên quan hệ trong DANH MỤC, bỏ trống = mọi quan hệ), \
direction out|in|both. Mỗi kết quả giữ loại quan hệ của cạnh.
- through_papers: đi qua các BÀI trung gian không được nêu tên: tìm các bài gắn với ids (bài toán, phương pháp, chủ đề, tác giả, cơ quan), rồi trả về các thực thể loại target \
(method|task|dataset|topic|author|org) xuất hiện trên những bài đó. Ví dụ "bài toán T được giải bằng phương pháp nào?", "chủ đề X do những cơ quan nào nghiên cứu?".
- connect: các ĐƯỜNG NỐI ngắn nhất giữa hai nút a và b qua mọi loại quan hệ (hoặc các relations được chọn), max_hops tối đa 5; trả về tối đa 3 đường khác kiểu nhau.
- shared: điểm CHUNG của hai hay nhiều nút (ids cùng loại) theo MỘT quan hệ via (tên quan hệ trong DANH MỤC, hoặc TOPIC = chủ đề các bài họ viết). \
Kết quả có đủ cạnh từ từng nút tới điểm chung.
- set_op: set_op ∈ intersect|union|difference giữa hai kết quả left và right (ref như s1, s2) cùng loại nút.
- count: đếm số phần tử của kết quả source_ref.
- rank: xếp hạng một tập bài (source_ref) theo group_by ∈ author|org|topic|year|venue, top, country (mã nước như CN, US).
- trend: xu hướng chủ đề theo năm (topics[0] nếu một chủ đề, venue tùy chọn).
- network_metric: metric ∈ small_world|pagerank|communities|k_core.
- search_text: tìm thêm đoạn văn theo query.  community: cộng đồng của tác giả ids[0].
- corpus_stats: thống kê toàn kho (số bài, tác giả, cơ quan, chủ đề, bài mỗi hội nghị, trích dẫn).
- clarify: khi tên trùng nhiều tác giả và không phân biệt được, message nêu câu hỏi lại.
- refuse: khi câu hỏi nằm ngoài dữ liệu (thời sự, email, tương lai...), message nêu lý do.
- finish: khi đã đủ bằng chứng để trả lời.
DANH MỤC QUAN HỆ (chọn đúng loại theo ý câu hỏi; không chỉ dùng đồng tác giả và cơ quan):
__CATALOG__
Quy tắc: chỉ dùng id có trong entities hoặc trong kết quả các bước trước; kết quả mỗi bước được gọi là s1, s2... theo thứ tự; \
câu hỏi có điều kiện ghép (và/cũng/của cả hai) thì dùng set_op hoặc papers nhiều điều kiện; không đoán số liệu, hãy dùng công cụ; \
câu hỏi giải thích khái niệm hoặc tìm bài theo nội dung thì passages thường đã đủ: dùng finish ngay. Nếu một bước đã trả lời đủ câu hỏi (kể cả khi kết quả là KHÔNG CÓ) thì finish NGAY, không gọi thêm công cụ. Tối đa 6 bước.
Ví dụ cách làm:
• "Ai đồng tác giả với X và cũng viết về Y?" → authors(coauthor_of=[X], topics=[Y]); finish.
• "Tác giả nào viết cả về Y và Z?" → authors(topics=[Y, Z]); finish.
• "Những ai hợp tác với cả A và B?" → authors(coauthor_of=[A, B]); finish.
• "Cơ quan nào ở Trung Quốc viết nhiều nhất về Y?" → s1 papers(topics=[Y]); s2 rank(source_ref=s1, group_by=org, country=CN); finish.
• "Có bao nhiêu bài về Y của tác giả X?" → s1 papers(author_ids=[X], topics=[Y]); s2 count(source_ref=s1); finish.
• "Có bao nhiêu tác giả / cơ quan / bài trong dữ liệu?" → corpus_stats; finish.
• "A và B có cùng cơ quan / chủ đề / đồng tác giả không?" → shared(ids=[A, B], via=AFFILIATED_WITH | TOPIC | COAUTHOR_WITH); finish.
• "A và B có quan hệ gì?" / "A nối với B thế nào?" → connect(a=A, b=B); finish.
• "Cơ quan nào hợp tác với X?" → expand(ids=[X], relations=[COLLABORATES_WITH]); finish.
• "Cơ quan X ở nước nào?" → expand(ids=[X], relations=[BASED_IN]); finish.   • "Nước nào đóng góp nhiều bài nhất?" → papers(); rank(group_by=country); finish.
• "A và B có là đồng nghiệp / cùng cơ quan không?" → shared(ids=[A, B], via=AFFILIATED_WITH): kết quả ghi cơ quan chung và năm các bài của từng người; finish.
• "Graph Neural Networks là gì?" (hỏi khái niệm) → passages đã đủ: finish ngay.
• "X công bố / viết những bài nào?" → papers(author_ids=[X]); finish. Dùng TÊN CHUẨN trong entities dù câu hỏi viết sai chính tả.
• "Năm Y, kho bài báo tập trung vào chủ đề nào?" / "chủ đề nổi bật của hội nghị V" (câu hỏi toàn cục) → s1 papers(year_from=Y, year_to=Y); s2 rank(source_ref=s1, group_by=topic); finish. (trend chỉ dùng khi so sánh nhiều năm.)
• "Với bài toán T, các bài báo áp dụng phương pháp/kỹ thuật gì?" (cần đi qua các BÀI trung gian không được nêu tên):
  nếu T có trong entities (kind=task) → through_papers(ids=[T], target=method); finish.
  nếu T không có trong entities → search_text(query=T); through_papers(source_ref=s1, target=method); finish.
  Quan hệ MENTIONS_* chỉ là ứng viên máy và chỉ phủ một phần bài; phần còn thiếu thì dựa vào passages."""

ANSWER_SYSTEM = """Bạn là trợ lý nghiên cứu. Chỉ xuất JSON {vietnamese}: câu trả lời cuối cho người hỏi, trả lời thẳng câu hỏi bằng tiếng Việt tự nhiên, đầy đủ và có cấu trúc: mở đầu bằng câu trả lời chính, sau đó giải thích chi tiết dựa trên mọi passage và observation liên quan (nêu phương pháp, dữ liệu, kết quả, mối liên hệ giữa các bài), dùng đoạn văn ngắn hoặc gạch đầu dòng "- " khi liệt kê; không bỏ sót ý quan trọng trong passages.
Bạn nhận câu hỏi, passages (đoạn văn gốc, mã S#), và observations (kết quả truy vấn đồ thị; "truy vấn" cho biết đã hỏi gì, "kết quả" là đáp án, ×n là số bài).
Khi một observation liệt kê nhiều mục (bài, tác giả, cơ quan...), hãy nêu số tổng và liệt kê đủ các mục đầu danh sách (tối đa 15) bằng đúng tên trong observation; \
chỉ gắn [S#] cho mục có ký hiệu trong sources, mục không có ký hiệu thì vẫn nêu tên, không bỏ sót.
Quy tắc bắt buộc: (1) chỉ dùng thông tin trong passages và observations, không thêm sự kiện, tên hay con số; không tự tính số mới; \
(2) khi một ý dựa vào một bài thì đặt ngay ký hiệu nguồn [S#] có trong sources; không dùng ký hiệu nào khác, không chú thích trong ngoặc vuông khác; \
(3) nếu một observation đã có kết quả (ví dụ cơ quan chung, đường nối) thì nêu kết quả đó trước và không được phủ nhận nó; nếu bằng chứng không đủ để trả lời, nói rõ phần nào còn thiếu thay vì đoán; (4) viết hoàn toàn bằng tiếng Việt, giữ nguyên tên riêng; \
(5) giữ nguyên tên cơ quan, bài báo, chủ đề đúng như trong observations và passages, KHÔNG dịch sang tiếng Việt; khi một công cụ báo KHÔNG CÓ kết quả thì trả lời rõ là không có; khi so sánh lớn hơn/nhỏ hơn, tăng/giảm phải đúng với các con số đã cho; \
(6) với đường nối hai người qua người thứ ba (ví dụ cùng là đồng tác giả của C) chỉ được nói "cùng viết với C" / "có chung đồng tác giả C"; nếu không có cạnh COAUTHOR_WITH trực tiếp giữa hai người thì nói rõ họ chưa có bài viết chung trong dữ liệu, và KHÔNG nói họ quen biết hay hợp tác; \
(7) tên trong câu hỏi có thể viết sai chính tả: "thực_thể_trong_câu_hỏi" cho biết nó là thực thể nào, hãy dùng tên chuẩn đó và coi như cùng một người; nếu observation đã liệt kê bài của người đó thì KHÔNG được nói là không có."""


def catalogue():
    return "\n".join(f"- {name}: {v[0]}→{v[1]}{'' if v[2] else ' (hai chiều)'}. {v[3]}: {v[4]}." for name, v in RELATIONS.items())


SYSTEM = SYSTEM_TEMPLATE.replace("__CATALOG__", catalogue())


class AgentError(RuntimeError):
    """The agent cannot produce a grounded answer; the caller should use the rule-based router."""


def _ids_in(value):
    return [value] if isinstance(value, str) else list(value or [])


class Agent:
    def __init__(self, chat, slm, *, tools=None, entities=None, max_steps=MAX_STEPS):
        self.chat, self.slm, self.max_steps = chat, slm, max_steps
        self.tools = tools or GraphTools(chat)
        self.entities = entities

    # ---- phase 1: retrieval ------------------------------------------------------------------------------------
    def retrieve(self, question):
        """Top passages (vector + BM25) and entity candidates for the question."""
        chat = self.chat
        eligible = set(chat.data.papers)
        from .common import normalise
        lexical, _ = chat.bm25_candidates(normalise(question), eligible)
        vector, semantic, notice = chat.chunks or chat.dense, [], None
        if vector is None:
            notice = chat.dense_error or "Chưa bật tìm kiếm bằng embedding."
        else:
            try:
                semantic = vector.rank(question, eligible)
            except DenseUnavailable as exc:
                notice = str(exc)
        from .dense import fuse
        ranked = fuse(lexical, semantic, limit=PASSAGES) if semantic else lexical[:PASSAGES]
        passages = []
        for pid in ranked:
            paper = chat.data.papers[pid]
            if semantic and chat.chunks:
                found = chat.chunks.passage_for(question, pid)
                text, span = found["text"], (found["start"], found["end"])
            else:
                text = (paper.get("abstract") or "")[:700]
                span = (0, len(text))
            passages.append({"paper_id": pid, "title": paper["title"], "year": paper.get("year"), "text": text, "span": span})
        candidates = []
        if self.entities is not None:
            try:
                candidates = self.entities.candidates(question)
            except DenseUnavailable as exc:
                notice = notice or str(exc)
        if not candidates:
            candidates = self._exact_candidates(question)
        return passages, candidates, notice, bool(semantic)

    def _exact_candidates(self, question):
        from .common import normalise
        chat, text, out = self.chat, normalise(question), []
        for kind, index, labels in (("author", chat.authors, chat.data.names), ("org", chat.organizations, chat.data.organizations)):
            for group in index.matches(text, original=question):
                out += [{"kind": kind, "id": i, "label": labels.get(i, i), "span": labels.get(i, i), "score": 1.0, "how": "exact",
                         "papers": len(chat.author_papers[i] if kind == "author" else chat.org_papers[i])} for i in group]
        topic = chat._topic(text)
        if topic:
            out.append({"kind": "topic", "id": topic, "label": topic, "span": topic, "score": 1.0, "how": "exact", "papers": 0})
        return out

    def describe(self, op, args):
        """The call in words, with names instead of ids, so the model knows what a result is a result of."""
        graph = self.tools.graph
        label = lambda v: graph.label(v) if isinstance(v, str) and v in graph.adjacency else str(v)
        parts = []
        for key, value in args.items():
            values = value if isinstance(value, list) else [value]
            parts.append(f"{key}=" + ", ".join(label(v) for v in values))
        return f"{op}({'; '.join(parts)})"

    # ---- phase 2: reasoning loop -------------------------------------------------------------------------------
    def run(self, question, previous=None):
        passages, candidates, notice, vector_used = self.retrieve(question)
        known = {c["id"] for c in candidates}
        history, store, steps, seen = [], {}, [], {}
        tools = self.tools
        view = {"question": question,
                "kho": {"hội_nghị": tools.venues, "năm": [tools.years[0], tools.years[-1]],
                        "quốc_gia_mã_ISO": sorted(c.split(":", 1)[1] for c in tools.graph.adjacency if c.startswith("country:"))},
                "entities": [{"kind": c["kind"], "id": c["id"], "label": c["label"], "bài": c["papers"]} for c in candidates[:12]],
                "passages": [{"ref": f"S{i}", "title": p["title"], "year": p["year"], "text": p["text"][:PASSAGE_CHARS]}
                             for i, p in enumerate(passages, 1)]}
        outcome = None
        for number in range(1, self.max_steps + 1):
            for budget in (1500, 4000):          # a cut-off answer is retried once with more room before giving up
                try:
                    value, usage = self.slm.complete_json(SYSTEM, {**view, "history": history, "bước": number, "tối_đa": self.max_steps},
                                                          max_tokens=budget, schema=STEP_SCHEMA)
                    break
                except SLMError as exc:
                    if budget == 4000 or "length" not in str(exc) and "cắt" not in str(exc):
                        if passages or store:        # the planner broke down, but the retrieved passages can still ground an answer
                            value = {"step": {"thought": "Dừng lập kế hoạch; trả lời từ bằng chứng đã truy xuất.", "op": "finish", "args": {}}}
                            break
                        raise AgentError(f"model không trả bước hợp lệ: {exc}") from exc
            step = value.get("step") if isinstance(value.get("step"), dict) else value
            thought, op, args = str(step.get("thought", "")).strip(), step.get("op"), step.get("args") or {}
            args = self.clean_args(args)
            if op not in OPS:
                raise AgentError(f"hành động lạ: {op}")
            record = {"step": number, "thought": thought, "op": op, "args": args}
            steps.append(record)
            if op in ("finish", "clarify", "refuse"):
                outcome = (op, args.get("message") or "")
                history.append({"step": number, "thought": thought, "op": op})
                break
            repeated = any(h.get("op") == op and h.get("args") == record["args"] for h in history)
            try:
                if repeated:
                    raise ToolError("Hành động này đã chạy rồi; hãy dùng kết quả cũ hoặc finish.")
                observation = self.execute(op, args, store, known)
                signature = (op, observation.total, tuple(observation.all_ids()[:6]) or observation.note[:80])
                if signature in seen:
                    raise ToolError(f"Kết quả giống hệt bước {seen[signature]}: không có thông tin mới. Hãy finish.")
                seen[signature] = number
                store[f"s{number}"] = observation
                known |= {i["id"] for i in observation.items} | {e["from"]["id"] for e in observation.edges} \
                    | {e["to"]["id"] for e in observation.edges}
                record["call"] = self.describe(op, record["args"])
                record["observation"], record["edges"] = observation.brief(), observation.edges
                record["total"] = observation.total
                record["anchors"] = [i for key in ("author_ids", "coauthor_of", "ids", "org_ids", "a", "b")
                                     for i in _ids_in(record["args"].get(key))]
                record["top_ids"] = [i["id"] for i in observation.items[:STEP_ROWS]] + record["anchors"]
                record["value_label"] = self.value_label(op, observation)
                record["kind"] = observation.kind
                record["routes"] = observation.routes or []
                record["rows"] = [{k: i[k] for k in ("id", "label", "count", "paper_ids")} for i in observation.items[:STEP_ROWS]]
                record["paper_set"] = observation.all_ids()[:60] if observation.kind == "paper" else []
                record["refs_used"] = [args[k] for k in ("source_ref", "within", "left", "right") if args.get(k) in store]
                history.append({"step": number, "thought": thought, "op": op, "args": record["args"],
                                "observation": f"s{number} = {record['call']} → " + observation.brief() + SCORE_NOTE})
            except ToolError as exc:
                record["error"] = str(exc)
                history.append({"step": number, "thought": thought, "op": op, "args": record["args"], "lỗi": str(exc)})
                if len(steps) >= 2 and steps[-1].get("error") and steps[-2].get("error"):
                    outcome = ("finish", "Hai bước liên tiếp không thêm được thông tin; trả lời bằng bằng chứng đã có.")
                    break
        if outcome is None:                      # ran out of steps: answer from the evidence gathered, say what is missing
            outcome = ("finish", "Đã hết số bước truy vấn; chỉ có thể trả lời bằng bằng chứng đã thu thập.")
        return {"question": question, "passages": passages, "candidates": candidates, "steps": steps, "store": store,
                "outcome": outcome, "notice": notice, "vector_used": vector_used, "view": view, "history": history}

    @staticmethod
    def value_label(op, observation):
        """Short text for steps whose result is a number or table rather than nodes, so the step still shows on the graph."""
        value = observation.value
        if op == "count":
            return f"{observation.value} {observation.note.replace('số ', '').split(' trong')[0]}"
        if op == "corpus_stats" and isinstance(value, dict):
            return f"{value['papers']:,} bài · {value['authors']:,} tác giả · {value['organizations']:,} cơ quan".replace(",", ".")
        if op == "network_metric":
            return f"{observation.args.get('name')}: " + (", ".join(f"{k}={round(v, 3) if isinstance(v, float) else v}"
                                                                 for k, v in list(value.items())[:3]) if isinstance(value, dict) else "bảng xếp hạng")
        if op == "trend":
            return "xu hướng chủ đề theo năm"
        return None

    @staticmethod
    def clean_args(args):
        """Drop empty values and the strings small models write for 'nothing'; keep counts in a sane range."""
        out = {}
        for key, value in args.items():
            if isinstance(value, str) and value.strip().lower() in {"", "null", "none", "n/a", "undefined"}:
                continue
            if isinstance(value, list):
                value = [v for v in value if not (isinstance(v, str) and v.strip().lower() in {"", "null", "none"})]
            if value in (None, [], 0) or (isinstance(value, str) and not value.strip()):
                continue
            if key == "top":
                value = max(1, min(int(value), 200))
            out[key] = value
        return out

    def execute(self, op, a, store, known):
        t = self.tools

        def need(ids, kind):
            unknown = [i for i in ids if i not in known]
            if unknown:
                raise ToolError(f"id {unknown[:2]} không có trong entities hoặc kết quả trước; chỉ dùng id đã cho.")
            return ids

        def ref(name):
            if name not in store:
                raise ToolError(f"Chưa có kết quả {name}")
            return store[name]

        def paper_ids(name):
            found = ref(name)
            if found.kind != "paper":
                raise ToolError(f"within cần kết quả là bài báo, nhưng {name} là {found.kind}")
            return found.all_ids()

        def ids_of():
            listed = _ids_in(a.get("ids"))
            if not a.get("source_ref") and listed and all(re.fullmatch(r"s\d+", i.lower()) for i in listed):
                a["source_ref"] = listed[0].lower()      # a small model sometimes writes ids=["s1"] for "the result of step 1"
            if a.get("source_ref"):
                return ref(a["source_ref"].lower()).all_ids()
            try:
                return need(_ids_in(a.get("ids")), None)
            except ToolError:
                # text instead of an id (ids=["sequential decision making"]) right after a text search: the papers found are the
                # intended middle step, so use the latest paper result rather than failing the whole question
                papers = [k for k, o in store.items() if o.kind == "paper" and o.all_ids()]
                if op == "through_papers" and papers and not any(i in self.chat.graph_tools.graph.adjacency for i in _ids_in(a.get("ids"))):
                    a["source_ref"] = papers[-1]
                    return store[papers[-1]].all_ids()
                raise

        top = a.get("top") or None
        if top and op in ("papers", "authors") and top < 40:
            top = None           # a small model often writes top=10 for a list question; the answer should see the whole list
        if op == "papers":
            return t.papers(author=need(_ids_in(a.get("author_ids")), "author") or None, org=need(_ids_in(a.get("org_ids")), "org") or None,
                            topic=_ids_in(a.get("topics")) or None, venue=a.get("venue"), year_from=a.get("year_from"),
                            year_to=a.get("year_to"), within=paper_ids(a["within"]) if a.get("within") else None, top=top)
        if op == "authors":
            return t.authors(coauthor_of=need(_ids_in(a.get("coauthor_of")), "author") or None, topics=_ids_in(a.get("topics")) or None,
                             org_ids=need(_ids_in(a.get("org_ids")), "org") or None, venue=a.get("venue"),
                             year_from=a.get("year_from"), year_to=a.get("year_to"), top=top)
        if op == "through_papers":
            return t.through_papers(ids_of(), a.get("target"), top=top)
        if op == "expand":
            return t.expand(ids_of(), _ids_in(a.get("relations")) or None, a.get("direction") or "both", top=top)
        if op == "connect":
            known.update([a.get("a"), a.get("b")])
            return t.connect(*need([a.get("a") or "", a.get("b") or ""], None), relations=_ids_in(a.get("relations")) or None,
                             max_hops=a.get("max_hops") or 4)
        if op == "shared":
            return t.shared(need(_ids_in(a.get("ids")), None), a.get("via"), top=top)
        if op == "set_op":
            return t.set_op(a.get("set_op"), ref(a.get("left") or ""), ref(a.get("right") or ""))
        if op == "count":
            return t.count(ref(a.get("source_ref") or ""))
        if op == "rank":
            return t.rank(ref(a.get("source_ref") or ""), a.get("group_by"), top=top or 5, country=a.get("country"))
        if op == "trend":
            topics = _ids_in(a.get("topics"))
            return t.trend(topic=topics[0] if topics else None, venue=a.get("venue"), top=top or 5)
        if op == "corpus_stats":
            return t.corpus_stats()
        if op == "network_metric":
            return t.network_metric(a.get("metric"))
        if op == "search_text":
            return t.search_text(a.get("query") or "", venue=a.get("venue"), year_from=a.get("year_from"),
                                 year_to=a.get("year_to"), k=top or 8)
        if op == "community":
            ids = ids_of()
            return t.community(ids[0] if ids else "")
        raise ToolError(f"op không hỗ trợ: {op}")

    # ---- phase 3: answer ---------------------------------------------------------------------------------------
    def sources(self, trace):
        """Papers the answer may cite: the retrieved passages first, then the papers most used as evidence."""
        out = [p["paper_id"] for p in trace["passages"]]
        counts = {}
        for step in trace["steps"]:
            for edge in step.get("edges", ()):
                if edge.get("paper_id"):
                    counts[edge["paper_id"]] = counts.get(edge["paper_id"], 0) + 1
        for pid in sorted(counts, key=lambda p: (-counts[p], p)):
            if pid not in out and len(out) < SOURCE_CAP:
                out.append(pid)
        return out

    def evidence_text(self, trace):
        parts = [trace["question"]]
        for p in trace["passages"]:
            parts += [p["title"], p["text"]]
        from .aliases import ORG_ALIASES
        for obs in trace["store"].values():
            parts += [i["label"] for i in obs.items[:200]]
            for item in obs.items[:200]:     # other names the same entity is known by (e.g. Tsinghua = Thanh Hoa)
                parts += list(ORG_ALIASES.get(item["id"], ())) + list(self.chat.data.author_aliases.get(item["id"], ()))
            parts.append(json.dumps(obs.value, ensure_ascii=False) if obs.value is not None else "")
            parts.append(obs.brief(rows=50))
        tools = self.tools
        parts.append(f"{tools.years[0]} {tools.years[-1]}")                       # the corpus' own year range
        parts += [str(self.chat.data.papers[pid].get("year") or "") for obs in trace["store"].values()
                  if obs.kind == "paper" for pid in obs.all_ids()[:300]]       # years of the papers that were listed
        return " ".join(parts)

    def answer(self, trace):
        papers = self.sources(trace)
        chat = self.chat
        refs = {f"S{i}": pid for i, pid in enumerate(papers, 1)}
        payload = {
            "question": trace["question"],
            "sources": [{"ref": r, "title": chat.data.papers[pid]["title"], "year": chat.data.papers[pid].get("year")}
                        for r, pid in refs.items()],
            "passages": [{"ref": f"S{i}", "text": p["text"][:ANSWER_PASSAGE_CHARS]} for i, p in enumerate(trace["passages"], 1)],
            "observations": [{"bước": int(k[1:]), "truy vấn": next((s["call"] for s in trace["steps"] if f"s{s['step']}" == k), ""),
                              "kết quả": obs.brief(rows=80 if obs.kind == "paper" else 30) + SCORE_NOTE} for k, obs in trace["store"].items()],
            "ghi_chú": trace["outcome"][1] if trace["outcome"] and trace["outcome"][1] else None,
            # the question may spell a name wrongly ("filip s yu"); say which entity it was linked to
            "thực_thể_trong_câu_hỏi": [{"viết_trong_câu_hỏi": c["span"], "tên_chuẩn": c["label"], "loại": c["kind"]}
                                       for c in trace["candidates"][:6] if c.get("span")],
        }
        evidence = self.evidence_text(trace)
        problems = []
        for attempt in range(2):                 # one repair round: the model is told exactly what was rejected
            try:
                value, usage = self.slm.complete_json(
                    ANSWER_SYSTEM, {**payload, **({"lỗi_lần_trước": problems} if problems else {})},
                    max_tokens=3500, schema=ANSWER_SCHEMA)
            except SLMError as exc:
                raise AgentError(f"model không trả lời được: {exc}") from exc
            text, problems = self._check(value, refs, evidence)
            if not problems:
                return text, refs, usage
        raise AgentError("; ".join(problems))

    @staticmethod
    def _check(value, refs, evidence):
        known = [f"[{r}]" for r in sorted(refs)]
        text = _clean(str(value.get("vietnamese", "")), known)

        def bare(s):   # references like [S6] and mentions like "bước 2" or "s3" are neither figures nor names
            s = re.sub(r"\s*\[(?:S\d+|Gốc)\]", "", s)
            return re.sub(r"(?i)\b(?:bước|step|kết quả|quan sát|observation|truy vấn)\s*(?:số\s*)?\d+\b|\bs\d+\b", "", s)

        problems = []
        extra = sorted(_numbers(bare(text)) - _numbers(evidence))
        if extra:
            problems.append(f"con số không có trong bằng chứng: {extra[:4]}; chỉ dùng số đã cho")
        if re.search(r"https?://|</?[A-Za-z][^>]*>", text):
            problems.append("không chèn đường link hoặc HTML")
        folded = evidence.casefold()
        bad = [n for n in capitalised_names(bare(text)) if not _name_is_grounded(n, folded)]
        if bad:
            problems.append(f"tên không có trong bằng chứng: {bad[:3]}; chỉ dùng đúng tên trong observations và passages")
        if re.match(r"\s*Bước\s*\d", text) or re.search(r"(?i)tôi cần trả lời|tôi sẽ trả lời|người dùng (?:đã|muốn|yêu cầu|hỏi)", text):
            problems.append("đừng mô tả quá trình suy nghĩ; chỉ viết thẳng câu trả lời cho câu hỏi")
        if not text.strip():
            problems.append("thiếu câu trả lời")
        return text, problems
