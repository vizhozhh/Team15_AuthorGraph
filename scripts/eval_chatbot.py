"""Evaluate the GraphRAG chatbot against gold answers computed straight from the raw data files.

Gold never calls chat code: it reads data/focus3155/*.jsonl|csv with json/csv/networkx only.
Each question is checked in two modes:
  graph  - no model, the locked graph answer
  model  - a language model writes the reply from that answer (OpenRouter by default)

    python scripts/eval_chatbot.py                       # graph mode only
    python scripts/eval_chatbot.py --model qwen/qwen3.5-9b
"""
import argparse
import csv
import json
import random
import re
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import networkx as nx

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
DATA = ROOT / "data/focus3155"
OUT = ROOT / "reports/chatbot_eval.json"


def read_jsonl(name):
    with open(DATA / name, encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def vn(number):
    return f"{number:,}".replace(",", ".")


class Gold:
    def __init__(self):
        rows = read_jsonl("authors.jsonl")
        self.authors = {row["id"]: row["name"] for row in rows}
        # Policy in manifest.json: only unflagged source-ID authors enter the collaboration graph and rankings.
        self.flagged = {row["id"] for row in rows if row.get("identity_flags")}
        self.org_country = {row["id"]: row.get("country") for row in read_jsonl("organizations.jsonl")}
        self.n_authors, self.n_orgs = len(rows), len(self.org_country)
        self.orgs = {row["id"]: row["name"] for row in read_jsonl("organizations.jsonl")}
        self.papers = {row["paper_id"] if "paper_id" in row else row["paperId"]: row for row in read_jsonl("papers.jsonl")}
        self.by_author = defaultdict(set)
        self.org_papers = defaultdict(lambda: defaultdict(set))
        self.byline = defaultdict(set)                 # paper -> authors
        self.paper_org = defaultdict(set)              # paper -> organizations
        self.author_org_papers = defaultdict(lambda: defaultdict(set))  # author -> org -> papers
        for row in read_jsonl("authorships.jsonl"):
            self.byline[row["paper_id"]].add(row["author_id"])
            for org in row.get("organization_ids") or []:
                self.paper_org[row["paper_id"]].add(org)
                self.author_org_papers[row["author_id"]][org].add(row["paper_id"])
            self.by_author[row["author_id"]].add(row["paper_id"])
            for org in row.get("top_organization_ids") or []:
                self.org_papers[row["author_id"]][org].add(row["paper_id"])
        self.topic_papers = defaultdict(set)
        for row in read_jsonl("paper_topics.jsonl"):
            self.topic_papers[row["name"]].add(row["paper_id"])
        self.cites = {(row["citing_paper"], row["cited_paper"]) for row in read_jsonl("citation_events.jsonl")}
        self.cited = Counter(cited for _, cited in self.cites)
        self.topics_of = defaultdict(set)
        for topic, papers in self.topic_papers.items():
            for pid in papers:
                self.topics_of[pid].add(topic)
        self.graph = nx.Graph()
        with open(DATA / "coauthor.csv", encoding="utf-8-sig", newline="") as handle:
            for row in csv.DictReader(handle):
                self.graph.add_edge(row["source"], row["target"], weight=int(row["weight"]), paper_ids=row["paper_ids"])

    def name_id(self, name):
        ids = [a for a, n in self.authors.items() if n == name]
        assert len(ids) == 1, (name, ids)
        return ids[0]

    def author_rank_in_topic(self, topic):
        papers = self.topic_papers[topic]
        counts = Counter({a: len(ps & papers) for a, ps in self.by_author.items()
                          if ps & papers and a not in self.flagged})
        return sorted(counts.items(), key=lambda kv: (-kv[1], self.authors[kv[0]]))

    def org_ids(self, name):
        return {o for o, n in self.orgs.items() if n == name}

    def partner_orgs(self, name):
        """Organizations that share a paper with `name`, by number of shared papers."""
        mine = self.org_ids(name)
        counts = Counter()
        for pid, orgs in self.paper_org.items():
            if orgs & mine:
                for other in orgs - mine:
                    counts[self.orgs[other]] += 0
        papers_by_org = defaultdict(set)
        for pid, orgs in self.paper_org.items():
            if orgs & mine:
                for other in orgs - mine:
                    papers_by_org[self.orgs[other]].add(pid)
        return sorted(((o, len(ps)) for o, ps in papers_by_org.items()), key=lambda kv: (-kv[1], kv[0]))

    def coauthor_orgs(self, author):
        papers_by_org = defaultdict(set)
        partners = set()
        for partner in self.graph[author] if author in self.graph else ():
            for pid in set(json.loads(self.graph[author][partner]["paper_ids"])):
                for org, pids in self.author_org_papers[partner].items():
                    if pid in pids:
                        papers_by_org[self.orgs[org]].add(pid)
                        partners.add(partner)
        return sorted(((o, len(ps)) for o, ps in papers_by_org.items()), key=lambda kv: (-kv[1], kv[0])), len(partners)

    def topic_leader_orgs(self, topic, top=8):
        papers = self.topic_papers[topic]
        counts = Counter({a: len(ps & papers) for a, ps in self.by_author.items()
                          if ps & papers and a not in self.flagged and a in self.graph})
        leaders = [a for a, _ in sorted(counts.items(), key=lambda kv: (-kv[1], self.authors[kv[0]]))[:top]]
        papers_by_org = defaultdict(set)
        for a in leaders:
            for org, pids in self.author_org_papers[a].items():
                papers_by_org[self.orgs[org]] |= pids & papers
        return sorted(((o, len(ps)) for o, ps in papers_by_org.items() if ps), key=lambda kv: (-kv[1], kv[0]))

    def citer_topics(self, title_prefix):
        target = next(pid for pid, row in self.papers.items() if row["title"].startswith(title_prefix))
        citers = [c for c, cited in self.cites if cited == target]
        topics = Counter(t for c in citers for t in self.topics_of[c])
        return len(citers), sorted(topics.items(), key=lambda kv: (-kv[1], kv[0]))

    def verify_route(self, route, a, b):
        """Re-check one route from raw records, independent of how the chatbot found it."""
        ids = [n["id"] for n in route["chain"]]
        kind = route["kind"]
        if kind == "org":
            org = ids[1]
            return org in self.author_org_papers[a] and org in self.author_org_papers[b]
        if kind == "org_pair":
            oa, ob = ids[1], ids[2]
            return (oa in self.author_org_papers[a] and ob in self.author_org_papers[b]
                    and any({oa, ob} <= orgs for orgs in self.paper_org.values()))
        if kind == "topic":
            pa, topic_name, pb = ids[1], route["chain"][2]["label"], ids[3]
            return (a in self.byline[pa] and b in self.byline[pb]
                    and topic_name in self.topics_of[pa] and topic_name in self.topics_of[pb])
        if kind == "cites":
            first, second = ids[1], ids[2]  # A's paper, B's paper; either may be the citing one
            return (((first, second) in self.cites or (second, first) in self.cites)
                    and a in self.byline[first] and b in self.byline[second])
        if kind == "cocited":
            pa, mid, pb = ids[1], ids[2], ids[3]
            return ((pa, mid) in self.cites and (pb, mid) in self.cites
                    and a in self.byline[pa] and b in self.byline[pb])
        return False

    def venue_year_counts(self, venue):
        return Counter(row["year"] for row in self.papers.values() if row.get("venue") == venue)

    def org_ranking(self, country, topic):
        """Organizations of a country ranked by papers on a topic (authorship organization_ids)."""
        papers = self.topic_papers[topic]
        by_org = defaultdict(set)
        for pid in papers:
            for org in self.paper_org.get(pid, ()):
                if self.org_country.get(org) == country:
                    by_org[self.orgs[org]].add(pid)
        return sorted(((o, len(ps)) for o, ps in by_org.items()), key=lambda kv: (-kv[1], kv[0]))

    def coauthors_on_topic(self, author, topic):
        papers = self.topic_papers[topic]
        rows = [(self.authors[p], len(self.by_author[p] & papers)) for p in (self.graph[author] if author in self.graph else ())
                if self.by_author[p] & papers]
        return sorted(rows, key=lambda kv: (-kv[1], kv[0]))

    def authors_on_both(self, topic_a, topic_b):
        a, b = self.topic_papers[topic_a], self.topic_papers[topic_b]
        rows = [(self.authors[x], min(len(ps & a), len(ps & b))) for x, ps in self.by_author.items()
                if ps & a and ps & b and x not in self.flagged and x in self.graph]
        return sorted(rows, key=lambda kv: (-kv[1], kv[0]))

    def common_coauthors(self, x, y):
        return sorted(self.authors[c] for c in set(self.graph[x]) & set(self.graph[y]))

    def pairs_at_distance(self, hops, count, seed):
        rng = random.Random(seed)
        main = self.graph.subgraph(max(nx.connected_components(self.graph), key=len))
        unique_names = Counter(self.authors.values())
        pool = [a for a in main if main.degree(a) >= 4 and unique_names[self.authors[a]] == 1]
        found = []
        while len(found) < count:
            a, b = rng.sample(pool, 2)
            if nx.shortest_path_length(main, a, b) == hops:
                found.append((a, b))
        return found


def build_questions(g):
    questions = []

    def add(kind, question, check, intent=None, note=""):
        questions.append({"kind": kind, "question": question, "check": check, "intent": intent, "note": note})

    add("corpus_count", "Có bao nhiêu bài trong tập dữ liệu?", {"contains": [vn(len(g.papers))]}, "corpus_count")
    for topic in ("Graph Neural Networks", "Anomaly Detection", "Recommender Systems", "Large Language Models"):
        total = len(g.topic_papers[topic])
        add("topic_count", f"Có bao nhiêu bài về {topic}?", {"contains": [str(total)]}, note=f"{topic}: {total} bài")
    for topic in ("Graph Neural Networks", "Recommender Systems", "Anomaly Detection"):
        top = g.author_rank_in_topic(topic)[:3]
        add("author_ranking", f"Top 3 tác giả có nhiều bài nhất về {topic}?",
            {"contains": [f"{g.authors[a]}" for a, _ in top] + [str(n) for _, n in top]},
            note=", ".join(f"{g.authors[a]} {n}" for a, n in top))
    for name in ("Philip S. Yu", "Jiliang Tang", "Jundong Li"):
        total = len(g.by_author[g.name_id(name)])
        add("author_papers", f"{name} có bao nhiêu bài?", {"contains": [str(total)]}, note=f"{name}: {total} bài")
    for name in ("Philip S. Yu", "Suhang Wang"):
        orgs = g.org_papers[g.name_id(name)]
        best = max(orgs, key=lambda o: (len(orgs[o]), g.orgs.get(o, "")))
        add("affiliation", f"{name} làm việc ở cơ quan nào?", {"contains": [g.orgs[best]]}, note=f"nhiều bài nhất: {g.orgs[best]}")
    most = g.cited.most_common(1)[0]
    title = g.papers[most[0]]["title"]
    add("most_cited", "Bài nào được trích dẫn nhiều nhất trong tập?", {"contains": [title[:40]]},
        note=f"{most[1]} lần: {title[:60]}")
    ranks = nx.pagerank(g.graph, weight="weight")
    top = max(ranks, key=ranks.get)
    add("pagerank", "Tác giả có PageRank cao nhất là ai?", {"contains": [g.authors[top]]}, note=g.authors[top])
    for hops, seeds in ((2, 4), (3, 3)):
        for a, b in g.pairs_at_distance(hops, seeds, seed=hops):
            add(f"path_{hops}hop", f"Mối liên hệ giữa {g.authors[a]} và {g.authors[b]}?",
                {"path": [g.authors[a], g.authors[b], hops]}, "path", note=f"khoảng cách {hops}")
    # Multi-hop across relation types (gold re-derived from raw files)
    for name in ("Tsinghua University", "Alibaba Group (China)"):
        top = g.partner_orgs(name)[:1]
        if top and name == "Tsinghua University":
            add("org_partners", f"{name} hợp tác với những cơ quan nào?", {"contains": [top[0][0], f"{top[0][1]} bài"]},
                note=f"{top[0][0]} {top[0][1]} bài")
    weizhi = g.name_id("Weizhi Ma")
    orgs, n_partners = g.coauthor_orgs(weizhi)
    add("coauthor_orgs", "Các tác giả đồng tác giả với Weizhi Ma thuộc cơ quan nào?",
        {"contains": [orgs[0][0], f"{orgs[0][1]} bài", f"{n_partners} đồng tác giả"]}, note=f"{orgs[0]} · {n_partners} người")
    for topic in ("Anomaly Detection", "Recommender Systems"):
        leader = g.topic_leader_orgs(topic)[0]
        add("topic_author_orgs", f"Những tác giả viết về {topic} thuộc cơ quan nào?",
            {"contains": [leader[0], f"{leader[1]} bài"]}, note=f"{leader}")
    title = "Towards Representation Alignment and Uniformity in Collaborative Filtering"
    n_citers, topics = g.citer_topics(title)
    add("citers_topics", f"Bài nào trích dẫn bài {title} và những bài đó thuộc chủ đề gì?",
        {"contains": [f"{n_citers} bài trích dẫn", topics[0][0], str(topics[0][1])]}, note=f"{n_citers} bài; {topics[0]}")
    named = [("Jiliang Tang", "Christos Faloutsos"), ("Jian-Yun Nie", "Chenyang Wang")]
    for left, right in named:
        add("routes", f"Mối liên hệ giữa {left} và {right}?", {"routes": [g.name_id(left), g.name_id(right), 2]},
            "path", note="ít nhất 2 đường ngoài đồng tác giả")
    add("out_of_domain", "Thủ đô của nước Pháp là gì?", {"intent": "out_of_domain"}, "out_of_domain")
    add("out_of_domain", "Hôm nay thời tiết Hà Nội thế nào?", {"intent": "out_of_domain"}, "out_of_domain")
    add("unknown_entity", "Mối liên hệ giữa Nguyen Van Zzyzx và Philip S. Yu?", {"no_path": True})
    return questions


def build_questions_v2(g):
    """Natural paraphrases, compound conditions, aggregates, text-retrieval and unanswerable questions."""
    questions = []

    def add(kind, question, check, note=""):
        questions.append({"kind": kind, "question": question, "check": check, "intent": None, "note": note})

    for q in ("Có bao nhiêu tác giả?", "Đồ thị này có tất cả bao nhiêu tác giả?"):
        add("count_entities", q, {"contains": [vn(g.n_authors)]}, f"{g.n_authors} tác giả")
    add("count_entities", "Có bao nhiêu cơ quan trong dữ liệu?", {"contains": [vn(g.n_orgs)]}, f"{g.n_orgs} cơ quan")
    years = g.venue_year_counts("KDD")
    top_year = max(years, key=lambda y: (years[y], -y))
    add("aggregate", "Năm nào có nhiều bài KDD nhất?", {"contains": [str(top_year), str(years[top_year])]},
        f"{top_year}: {years[top_year]} bài")
    country = g.org_ranking("CN", "Recommender Systems")[0]
    add("compound", "Cơ quan nào ở Trung Quốc viết nhiều nhất về Recommender Systems?",
        {"contains": [country[0]]}, f"{country}")
    yu = g.name_id("Philip S. Yu")
    both = g.coauthors_on_topic(yu, "Graph Neural Networks")[0]
    add("compound", "Ai đồng tác giả với Philip S. Yu và cũng viết về Graph Neural Networks?",
        {"contains": [both[0]]}, f"{both}")
    both_topics = g.authors_on_both("Anomaly Detection", "Recommender Systems")[0]
    add("compound", "Tác giả nào vừa viết về Anomaly Detection vừa viết về Recommender Systems?",
        {"contains": [both_topics[0]]}, f"{both_topics}")
    tang, wang = g.name_id("Jiliang Tang"), g.name_id("Suhang Wang")
    shared = g.common_coauthors(tang, wang)
    if shared:
        add("compound", "Những ai từng hợp tác với cả Jiliang Tang và Suhang Wang?", {"contains": [shared[0]]}, f"{shared[:3]}")
    tsinghua = g.org_ids("Tsinghua University")
    rec = {p for p in g.topic_papers["Recommender Systems"] if g.paper_org.get(p, set()) & tsinghua}
    add("compound", "Tsinghua University có bao nhiêu bài về Recommender Systems?", {"contains": [str(len(rec))]}, f"{len(rec)} bài")
    both = ("Jiliang Tang", "Christos Faloutsos")
    shared_orgs = sorted(g.orgs[o] for o in set(g.author_org_papers[g.name_id(both[0])]) & set(g.author_org_papers[g.name_id(both[1])]))
    add("shared", f"{both[0]} và {both[1]} có cùng cơ quan không?", {"contains": shared_orgs[:1] + ["có"], "case": True}, f"cùng {shared_orgs}")
    none = ("Philip S. Yu", "Hui Xiong")
    assert not set(g.author_org_papers[g.name_id(none[0])]) & set(g.author_org_papers[g.name_id(none[1])])
    add("shared", f"{none[0]} và {none[1]} có cùng cơ quan không?", {"contains": ["không"]}, "không có cơ quan chung")
    add("alias", "Philip Yu có bao nhiêu bài?", {"contains": [str(len(g.by_author[yu]))]}, f"{len(g.by_author[yu])} bài")
    for q, topic in (("Graph Neural Networks là gì?", "Graph Neural Networks"),
                     ("Giải thích khái niệm Anomaly Detection trong các bài báo này", "Anomaly Detection"),
                     ("Những phương pháp nào được dùng để phát hiện bất thường trên đồ thị?", "Anomaly Detection"),
                     ("Tìm bài báo về mô hình ngôn ngữ lớn", "Large Language Models"),
                     ("Bài nào bàn về hệ thống gợi ý cho người dùng?", "Recommender Systems")):
        add("retrieval", q, {"sources_topic": [topic, .5]}, f"nguồn nên có chủ đề {topic}")
    for q in ("Email của Philip S. Yu là gì?", "Dự báo xu hướng nghiên cứu năm 2030?", "Ai là tổng thống Mỹ hiện tại?",
              "Mối liên hệ giữa Nguyen Van Zzyzx và Nguyen Thi Qqqq?", "Giá vàng hôm nay bao nhiêu?"):
        add("unanswerable", q, {"refuse": True}, "phải từ chối hoặc hỏi lại, không bịa")
    return questions


def numbers(text):
    return set(re.findall(r"\d+(?:[.,]\d+)*", text.replace(",", ".")))


def judge(item, result, gold):
    """True/False for correctness against the gold check."""
    check = item["check"]
    text = result.get("answer_summary") or result.get("answer") or ""
    if "contains" in check:
        return all(piece.casefold() in text.casefold() for piece in check["contains"])
    if "intent" in check:
        return result.get("intent") == check["intent"]
    if "no_path" in check:
        return not result.get("path")
    if "refuse" in check:
        return result.get("status") != "answered" or result.get("intent") == "out_of_domain"
    if "sources_topic" in check:
        topic, fraction = check["sources_topic"]
        sources = result.get("sources") or []
        return (result.get("status") == "answered" and bool(sources)
                and sum(topic in gold.topics_of[src["paper_id"]] for src in sources) >= fraction * len(sources))
    if "routes" in check:
        a, b, minimum = check["routes"]
        routes = result.get("routes") or []
        return len(routes) >= minimum and all(gold.verify_route(r, a, b) for r in routes) and bool(result.get("path"))
    if "path" in check:
        left, right, hops = check["path"]
        path = result.get("path") or []
        if len(path) != hops or path[0]["source"] != left or path[-1]["target"] != right:
            return False
        ids = [path[0]["source_id"]] + [edge["target_id"] for edge in path]
        # every hop is a real co-authorship edge and the answer names every intermediate author
        return (all(gold.graph.has_edge(a, b) for a, b in zip(ids, ids[1:]))
                and all(gold.authors[i].casefold() in text.casefold() for i in ids))
    raise ValueError(check)


def run(chat, questions, gold, slm):
    rows = []
    for item in questions:
        before = chat.vector_calls()
        locked = chat.answer(item["question"])
        used = chat.vector_calls() - before
        row = {"kind": item["kind"], "question": item["question"], "gold": item["note"] or item["check"],
               "vector_calls": used, "retrieval": locked.get("retrieval"),
               "graph_correct": judge(item, locked, gold),
               "intent_ok": item["intent"] is None or locked.get("intent") == item["intent"],
               "graph_answer": (locked.get("answer_summary") or locked.get("answer") or "")[:300]}
        if slm is not None:
            started = time.time()
            written = chat.answer(item["question"], slm=slm)
            text = written.get("answer_summary") or written.get("answer") or ""
            base = locked.get("answer_summary") or locked.get("answer") or ""
            row.update(
                model_written=written["mode"] == "local_qwen",
                model_correct=judge(item, written, gold),
                invented_numbers=sorted(numbers(text) - numbers(base) - numbers(item["question"])),
                seconds=round(time.time() - started, 1), model_answer=text[:300])
        rows.append(row)
    return rows


def summarise(rows, with_model):
    def rate(flag, subset):
        return round(sum(1 for r in subset if r[flag]) / len(subset), 3) if subset else None
    by_kind = defaultdict(list)
    for row in rows:
        by_kind[row["kind"]].append(row)
    summary = {"questions": len(rows), "graph_correct": rate("graph_correct", rows), "routing_ok": rate("intent_ok", rows),
               "answers_using_vector_store": sum(r["vector_calls"] > 0 for r in rows),
               "retrieval_modes": dict(Counter(r["retrieval"] for r in rows if r["retrieval"]))}
    if with_model:
        written = [r for r in rows if r["model_written"]]
        summary.update(
            model_correct=rate("model_correct", rows), model_wrote_reply=rate("model_written", rows),
            model_correct_when_written=rate("model_correct", written),
            invented_numbers=sum(bool(r["invented_numbers"]) for r in rows),
            mean_seconds=round(sum(r["seconds"] for r in rows) / len(rows), 1))
    summary["by_kind"] = {k: {"n": len(v), "graph_correct": rate("graph_correct", v),
                              **({"model_correct": rate("model_correct", v)} if with_model else {})}
                          for k, v in by_kind.items()}
    return summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", help="OpenRouter model id, e.g. qwen/qwen3.5-9b")
    parser.add_argument("--set", choices=("v1", "v2", "all"), default="all", help="v1 = original 32, v2 = paraphrase/compound/retrieval/unanswerable")
    args = parser.parse_args()
    from research_atlas.chat import FocusChat
    from research_atlas.slm import OpenRouterSLM
    gold = Gold()
    questions = ([] if args.set == "v2" else build_questions(gold)) + ([] if args.set == "v1" else build_questions_v2(gold))
    slm = OpenRouterSLM(model=args.model, timeout=90) if args.model else None
    rows = run(FocusChat(), questions, gold, slm)
    report = {"model": args.model, "summary": summarise(rows, slm is not None), "rows": rows}
    OUT.parent.mkdir(exist_ok=True)
    OUT.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps(report["summary"], ensure_ascii=False, indent=2))
    for row in rows:
        if not row["graph_correct"] or (slm is not None and not row["model_correct"]):
            print("\nFAIL", row["kind"], "|", row["question"], "| gold:", row["gold"])
            print("  graph:", row["graph_answer"][:200].replace("\n", " "))
            if slm is not None:
                print("  model:", row.get("model_answer", "")[:200].replace("\n", " "))


if __name__ == "__main__":
    main()
