"""Research trends and evidence-backed collaboration communities in BTL-V2."""
from collections import Counter, defaultdict
from dataclasses import dataclass

import networkx as nx

VENUES = ("KDD", "IEEE BigData")
YEARS = tuple(range(2020, 2026))
PERIOD_ENDS = YEARS[3:]


@dataclass(frozen=True)
class TopicTrend:
    name: str
    baseline_count: int
    recent_count: int
    baseline_share: float
    recent_share: float

    @property
    def change_pp(self):
        return 100 * (self.recent_share - self.baseline_share)


@dataclass(frozen=True)
class Community:
    members: tuple[str, ...]
    recent_papers: frozenset[str]
    author_papers: dict[str, int]
    organizations: dict[str, int]
    topic_counts: dict[str, int]
    recent_edges: tuple[tuple[str, str, int], ...]


@dataclass(frozen=True)
class ResearchView:
    papers_by_year: dict[int, frozenset[str]]
    baseline_years: tuple[int, ...]
    recent_years: tuple[int, ...]
    baseline_papers: frozenset[str]
    recent_papers: frozenset[str]
    topic_papers: dict[str, frozenset[str]]
    trends: tuple[TopicTrend, ...]
    groups: tuple[Community, ...]

    def rank_groups(self, topic=None):
        if topic is None:
            return self.groups
        matching = [group for group in self.groups if group.topic_counts.get(topic)]
        return sorted(matching, key=lambda group: -group.topic_counts[topic])


def collaboration_groups(corpus, period_papers, recent_papers, *, min_members=3, min_papers=2):
    graph = nx.Graph()
    edges = sorted((min(a, b), max(a, b), data["paper_ids"])
                   for a, b, data in corpus.graph.edges(data=True))
    for a, b, candidates in edges:
        papers = period_papers.intersection(candidates)
        if papers:
            graph.add_edge(a, b, weight=len(papers), recent=papers & recent_papers)
    if not graph.number_of_edges():
        return ()

    communities = nx.community.louvain_communities(graph, weight="weight", seed=42)
    groups = []
    for members in communities:
        if len(members) < min_members:
            continue
        evidence_by_author = defaultdict(set)
        recent_edges = []
        for a, b, data in graph.subgraph(sorted(members)).edges(data=True):
            papers = data["recent"]
            if papers:
                recent_edges.append((min(a, b), max(a, b), len(papers)))
                evidence_by_author[a].update(papers)
                evidence_by_author[b].update(papers)
        papers = frozenset().union(*evidence_by_author.values())
        if len(papers) < min_papers:
            continue
        author_papers = {a: len(evidence_by_author[a]) for a in sorted(members)}
        ordered = tuple(sorted(members, key=lambda a: (-author_papers[a], -graph.degree(a, weight="weight"), a)))
        organizations = Counter()
        topics = Counter()
        for paper in sorted(papers):
            topics.update(corpus.paper_topics.get(paper, ()))
            organizations.update(org for org in corpus.paper_orgs.get(paper, ())
                                 if members.intersection(corpus.affiliations[paper, org]))
        groups.append(Community(ordered, papers, author_papers, dict(organizations), dict(topics), tuple(sorted(recent_edges))))
    return tuple(sorted(groups, key=lambda group: (-len(group.recent_papers), -len(group.members), group.members)))


def publication_cohort(corpus, venue, years):
    if venue not in VENUES:
        raise ValueError("Hội nghị chưa được hỗ trợ")
    annual = {year: set() for year in years}
    for paper_id, paper in corpus.papers.items():
        year = paper.get("publication_year")
        if paper.get("venue") == venue and year in annual and not paper.get("doi_conflict"):
            annual[year].add(paper_id)
    return {year: frozenset(papers) for year, papers in annual.items()}


def build_view(corpus, venue, end_year):
    if end_year not in PERIOD_ENDS:
        raise ValueError("Giai đoạn phân tích chưa được hỗ trợ")
    annual = publication_cohort(corpus, venue, YEARS)
    baseline_years = (end_year - 3, end_year - 2)
    recent_years = (end_year - 1, end_year)
    baseline = frozenset().union(*(annual[year] for year in baseline_years))
    recent = frozenset().union(*(annual[year] for year in recent_years))
    topic_papers = defaultdict(set)
    for papers in annual.values():
        for paper in sorted(papers):
            for topic in corpus.paper_topics.get(paper, ()):
                topic_papers[topic].add(paper)

    trends = []
    if baseline and recent:
        for name, papers in topic_papers.items():
            before, after = len(baseline & papers), len(recent & papers)
            if before or after:
                trends.append(TopicTrend(name, before, after, before / len(baseline), after / len(recent)))
    trends.sort(key=lambda row: (-row.change_pp, -row.recent_count, row.name))
    return ResearchView(
        annual, baseline_years, recent_years, baseline, recent,
        {name: frozenset(papers) for name, papers in topic_papers.items()}, tuple(trends),
        collaboration_groups(corpus, baseline | recent, recent),
    )


def trend_significance(view, family_size=21):
    """Two-sided Fisher tests on disjoint paper cohorts, BH before display filters."""
    from scipy.stats import fisher_exact, false_discovery_control
    n, m = len(view.baseline_papers), len(view.recent_papers)
    if not n or not m:
        return {}
    if view.baseline_papers & view.recent_papers or family_size < len(view.trends):
        raise ValueError("Invalid trend comparison")
    ps = []
    for row in view.trends:
        a, b = row.baseline_count, row.recent_count
        ps.append(float(fisher_exact([[a, n-a], [b, m-b]], alternative="two-sided").pvalue))
    # Absent topics have no hits in either period. Their two-sided p is one.
    qs = false_discovery_control(ps + [1.] * (family_size-len(ps)), method="bh")
    return {r.name: (p, float(q)) for r, p, q in zip(view.trends, ps, qs)}
