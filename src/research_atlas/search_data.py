"""Shared indexes over the checked 3,155-paper application view."""
from collections import defaultdict

from .common import read_jsonl
from .corpus import VIEW, coauthor_graph, load_artifacts


class FocusCorpus:
    def __init__(self):
        load_artifacts()
        self.papers = {p["paperId"]: p for p in read_jsonl(VIEW / "papers.jsonl")}
        authors = read_jsonl(VIEW / "authors.jsonl")
        self.names = {a["id"]: a["name"] for a in authors}
        self.author_aliases = {a["id"]: a.get("nameVariants") or [] for a in authors}
        self.organizations = {o["id"]: o["name"] for o in read_jsonl(VIEW / "organizations.jsonl")}
        self.byline = defaultdict(set)
        self.authorship_evidence = {}
        self.paper_orgs = defaultdict(set)
        self.affiliations = defaultdict(set)
        self.authors_by_year = defaultdict(set)
        self.orgs_by_year = defaultdict(set)
        self.paper_topics = defaultdict(set)
        self.topic_evidence = {}
        self.topics_by_venue_year = defaultdict(set)
        self.cited_by = defaultdict(set)
        self.references = defaultdict(set)
        self.citation_events = {}
        self.graph = coauthor_graph()
        for row in read_jsonl(VIEW / "authorships.jsonl"):
            paper, author = row["paper_id"], row["author_id"]
            year = self.papers[paper]["year"]
            self.byline[paper].add(author)
            self.authorship_evidence[paper, author] = {k: row[k] for k in ("authorship_id", "source_field", "raw_name")}
            self.authors_by_year[author, year].add(paper)
            for org in row["organization_ids"]:
                self.paper_orgs[paper].add(org)
                self.affiliations[paper, org].add(author)
                self.orgs_by_year[org, year].add(paper)
        for row in read_jsonl(VIEW / "paper_topics.jsonl"):
            paper = row["paper_id"]
            topic = row["name"]
            self.paper_topics[paper].add(topic)
            self.topic_evidence.setdefault((paper, topic), row)
            meta = self.papers[paper]
            self.topics_by_venue_year[topic, meta["venue"], meta["year"]].add(paper)
        for row in read_jsonl(VIEW / "citation_events.jsonl"):
            source, target = row["citing_paper"], row["cited_paper"]
            self.references[source].add(target)
            self.cited_by[target].add(source)
            self.citation_events[source, target] = row
        self.documents = {}
        for identity, paper in self.papers.items():
            fields = [paper.get(f) or "" for f in ("title", "abstract", "doi", "arxiv_id", "venue")]
            fields += sorted(self.names[a] for a in self.byline[identity] if self.names.get(a))
            fields += sorted(self.organizations[o] for o in self.paper_orgs[identity] if self.organizations.get(o))
            fields += sorted(self.paper_topics[identity])
            self.documents[identity] = " ".join(fields)

