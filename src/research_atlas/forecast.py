"""One-year-ahead forecasts of annual topic shares in the V2 publication sample."""
from collections import defaultdict
from dataclasses import dataclass
from statistics import mean

from .insights import YEARS, collaboration_groups, publication_cohort

HOLDOUT_YEAR = 2025
VALIDATION_YEARS = (2023, 2024)
MIN_SUPPORT = 5
MIN_GROWTH_PP = 0.5
SHORTLIST_SIZE = 3
METHOD_LABELS = {
    "naive": "Giữ nguyên năm trước",
    "mean_two": "Trung bình hai năm gần nhất",
    "damped": "Xu thế ba năm giảm biên độ",
    "linear": "Hồi quy tuyến tính ba năm",
}


@dataclass(frozen=True)
class AnnualTopics:
    papers: frozenset[str]
    topics: dict[str, frozenset[str]]

    def share(self, topic):
        return len(self.topics.get(topic, ())) / len(self.papers)


@dataclass(frozen=True)
class TopicForecast:
    topic: str
    last_share: float
    predicted_share: float
    support: int

    @property
    def growth_pp(self):
        return 100 * (self.predicted_share - self.last_share)


@dataclass(frozen=True)
class ForecastCheck:
    method: str
    scores_by_year: dict[int, dict[str, float]]
    predicted: tuple[TopicForecast, ...]
    mae: float
    baseline_mae: float
    challenger: str
    challenger_mae: float
    shortlist: tuple[TopicForecast, ...]
    correctly_rising: int

    @property
    def passed(self):
        return (self.mae < self.baseline_mae and len(self.shortlist) >= 2
                and self.correctly_rising * 2 > len(self.shortlist))


def annual_topics(corpus, venue, years):
    history = {}
    for year, papers in publication_cohort(corpus, venue, years).items():
        if not papers:
            raise ValueError(f"Thiếu dữ liệu xuất bản {venue} năm {year}")
        topics = defaultdict(set)
        for paper in papers:
            for name in corpus.paper_topics.get(paper, ()):
                topics[name].add(paper)
        history[year] = AnnualTopics(papers, {name: frozenset(ids) for name, ids in topics.items()})
    return history


def predict(history, method):
    """Use only the supplied history. The caller withholds all later years."""
    years = sorted(history)
    if len(years) < 3 or years[-1] - years[-3] != 2:
        raise ValueError("Cần ít nhất ba năm xuất bản liên tiếp để dự báo.")
    first, previous, last = (history[year] for year in years[-3:])
    topics = sorted({topic for year in years for topic in history[year].topics})
    predictions = []
    for topic in topics:
        a, b, c = (year.share(topic) for year in (first, previous, last))
        slope = (c - a) / 2
        if method == "naive":
            prediction = c
        elif method == "mean_two":
            prediction = (b + c) / 2
        elif method == "damped":
            prediction = c + slope / 2
        elif method == "linear":
            prediction = mean((a, b, c)) + 2 * slope
        else:
            raise ValueError(f"Mô hình chưa được hỗ trợ ({method})")
        support = len(previous.topics.get(topic, ())) + len(last.topics.get(topic, ()))
        predictions.append(TopicForecast(topic, c, min(1.0, max(0.0, prediction)), support))
    return tuple(sorted(predictions, key=lambda row: (-row.growth_pp, -row.support, row.topic)))


def shortlist(predictions):
    return tuple(row for row in predictions if row.support >= MIN_SUPPORT and row.growth_pp >= MIN_GROWTH_PP)[:SHORTLIST_SIZE]


def mae_pp(predictions, actual):
    if not predictions:
        raise ValueError("Chưa có chủ đề trong dữ liệu trước kỳ dự báo.")
    return 100 * mean(abs(row.predicted_share - actual.share(row.topic)) for row in predictions)


def check_forecast(training, actual):
    scores = {}
    for target in VALIDATION_YEARS:
        before = {year: values for year, values in training.items() if year < target}
        scores[target] = {method: mae_pp(predict(before, method), training[target]) for method in METHOD_LABELS}
    validation_mean = {name: mean(scores[target][name] for target in VALIDATION_YEARS) for name in METHOD_LABELS}
    method = min(validation_mean, key=validation_mean.get)
    challenger = min((name for name in validation_mean if name != "naive"), key=validation_mean.get)
    predicted = predict(training, method)
    candidates = shortlist(predicted)
    return ForecastCheck(method, scores, predicted, mae_pp(predicted, actual),
                         mae_pp(predict(training, "naive"), actual), challenger,
                         mae_pp(predict(training, challenger), actual), candidates,
                         sum(actual.share(row.topic) > row.last_share for row in candidates))


def forecast_for_venue(corpus, venue):
    training = annual_topics(corpus, venue, range(YEARS[0], HOLDOUT_YEAR))
    actual = annual_topics(corpus, venue, (HOLDOUT_YEAR,))[HOLDOUT_YEAR]
    return training, actual, check_forecast(training, actual)


def prospect_groups(corpus, history):
    """Use the same weighted projection as the dashboard, ending at the forecast cutoff."""
    recent_years = sorted(history)[-4:]
    cohort = frozenset().union(*(history[year].papers for year in recent_years))
    recent = frozenset().union(*(history[year].papers for year in recent_years[-2:]))
    return collaboration_groups(corpus, cohort, recent)
