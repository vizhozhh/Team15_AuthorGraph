"""Forecast venue topic shares from collaborations and dated citation events."""
from collections import defaultdict
from dataclasses import dataclass
from statistics import mean

import numpy as np

from .forecast import HOLDOUT_YEAR, MIN_SUPPORT, SHORTLIST_SIZE, VALIDATION_YEARS, TopicForecast, annual_topics, mae_pp, predict
from .insights import YEARS

FEATURES = ("previous_change", "coauthor_share_excess", "citation_share_excess")
METHODS = {
    "time": ("previous_change",),
    "coauthors": FEATURES[:2],
    "citations": FEATURES[::2],
    "both": FEATURES,
}
METHOD_LABELS = {
    "naive": "Giữ nguyên tỷ trọng",
    "time": "Ridge theo tỷ trọng",
    "coauthors": "Ridge + đồng tác giả",
    "citations": "Ridge + trích dẫn",
    "both": "Ridge + đồng tác giả và trích dẫn",
}
CITATION_PRIOR = 10
RIDGE_PENALTY = 0.5


@dataclass(frozen=True)
class YearSignals:
    features: dict[str, tuple[float, float, float]]
    coauthors_by_paper: dict[str, frozenset[str]]
    citations: tuple[tuple[str, str], ...]


@dataclass(frozen=True)
class GraphModel:
    method: str
    intercept: float
    coefficients: tuple[float, ...]

    def predict(self, year, previous, signals):
        rows = []
        for topic, features in signals.features.items():
            adjustment = self.intercept + sum(coef * value for coef, value in zip(self.coefficients, features))
            share = year.share(topic)
            support = len(year.topics.get(topic, ())) + len(previous.topics.get(topic, ()))
            rows.append(TopicForecast(topic, share, min(1.0, max(0.0, share + adjustment)), support))
        return tuple(sorted(rows, key=lambda row: (-row.growth_pp, -row.support, row.topic)))


@dataclass(frozen=True)
class GraphForecastCheck:
    model: GraphModel
    scores_by_year: dict[int, dict[str, float]]
    predicted: tuple[TopicForecast, ...]
    baseline_mae: float
    graph_mae: float
    time_mae: float
    correctly_rising: int

    @property
    def passed(self):
        return self.graph_mae < self.baseline_mae


def annual_signals(corpus, history):
    """Each year's graph uses only witnesses published by the end of that year."""
    paper_year = {pid: year for year, obs in history.items() for pid in obs.papers}
    eligible_citers = defaultdict(list)
    for pid, paper in corpus.papers.items():
        year = paper.get("publication_year")
        if year in history and not paper.get("doi_conflict"):
            eligible_citers[year].append(pid)

    coauthors = defaultdict(set)
    for left, right, edge in corpus.graph.edges(data=True):
        for pid in edge["paper_ids"]:
            if pid in paper_year:
                coauthors[pid].update((left, right))

    signals = {}
    known_topics = set()
    for year, current in sorted(history.items()):
        known_topics.update(current.topics)
        team_by_paper = {pid: frozenset(coauthors[pid]) for pid in sorted(current.papers) if pid in coauthors}
        active = frozenset().union(*team_by_paper.values())
        previous = history.get(year - 1, current)
        cited_cohort = [obs for past, obs in history.items() if year - 2 <= past <= year]
        target_total = sum(len(obs.papers) for obs in cited_cohort)
        events = []
        citing_topic = defaultdict(set)
        for source in sorted(eligible_citers[year]):
            for target in sorted(corpus.references.get(source, ())):
                target_year = paper_year.get(target)
                if target_year is None or not year - 2 <= target_year <= year or source == target:
                    continue
                if corpus.byline[source] & corpus.byline[target]:
                    continue
                events.append((source, target))
                for topic in corpus.paper_topics.get(target, ()):
                    citing_topic[topic].add(source)
        total_citers = len({source for source, _ in events})

        features = {}
        for topic in sorted(known_topics):
            share = current.share(topic)
            topical = current.topics.get(topic, ())
            authors = frozenset().union(*(team_by_paper.get(pid, ()) for pid in topical))
            coauthor_excess = len(authors) / len(active) - share if active else 0.0
            expected_share = sum(len(obs.topics.get(topic, ())) for obs in cited_cohort) / target_total
            citation_excess = (len(citing_topic[topic]) - total_citers * expected_share) / (total_citers + CITATION_PRIOR)
            features[topic] = (share - previous.share(topic), coauthor_excess, citation_excess)
        signals[year] = YearSignals(features, team_by_paper, tuple(events))
    return signals


def fit_graph(history, signals, method):
    columns = [FEATURES.index(feature) for feature in METHODS[method]]
    features, changes = [], []
    for year in sorted(history):
        if year + 1 not in history:
            continue
        for topic, values in signals[year].features.items():
            features.append([values[index] for index in columns])
            changes.append(history[year + 1].share(topic) - history[year].share(topic))
    matrix = np.asarray(features)
    center = matrix.mean(axis=0)
    scale = matrix.std(axis=0)
    scale[scale == 0] = 1
    normalized = (matrix - center) / scale
    gram = normalized.T @ normalized + (RIDGE_PENALTY * len(changes)) * np.eye(len(columns))
    raw = np.linalg.solve(gram, normalized.T @ (np.asarray(changes) - mean(changes))) / scale
    weights = np.zeros(len(FEATURES))
    weights[columns] = raw
    return GraphModel(method, float(mean(changes) - center @ raw), tuple(map(float, weights)))


def forecast_at_end(history, signals, method):
    cutoff = max(history)
    model = fit_graph(history, signals, method)
    return model, model.predict(history[cutoff], history[cutoff - 1], signals[cutoff])


def rising_topics(rows):
    return tuple(row for row in rows if row.growth_pp > 0 and row.support >= MIN_SUPPORT)[:SHORTLIST_SIZE]


def evaluate_graph_forecast(history, signals, actual):
    scores = {}
    for year in VALIDATION_YEARS:
        before = {past: obs for past, obs in history.items() if past < year}
        scores[year] = {method: mae_pp(forecast_at_end(before, signals, method)[1], history[year]) for method in METHODS}
        scores[year]["naive"] = mae_pp(predict(before, "naive"), history[year])
    choice = min((method for method in METHODS if method != "time"),
                 key=lambda method: mean(scores[year][method] for year in VALIDATION_YEARS))
    model, predicted = forecast_at_end(history, signals, choice)
    baseline = mae_pp(predict(history, "naive"), actual)
    time_mae = mae_pp(forecast_at_end(history, signals, "time")[1], actual)
    correct = sum(actual.share(row.topic) > row.last_share for row in rising_topics(predicted))
    return GraphForecastCheck(model, scores, predicted, baseline, mae_pp(predicted, actual), time_mae, correct)


def graph_forecast_for_venue(corpus, venue):
    history = annual_topics(corpus, venue, range(YEARS[0], HOLDOUT_YEAR))
    signals = annual_signals(corpus, history)
    actual = annual_topics(corpus, venue, (HOLDOUT_YEAR,))[HOLDOUT_YEAR]
    return history, actual, signals, evaluate_graph_forecast(history, signals, actual)
