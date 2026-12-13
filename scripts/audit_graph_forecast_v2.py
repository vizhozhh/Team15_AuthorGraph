"""Reproduce the graph forecast and verify that every feature respects its cutoff."""
from collections import defaultdict
from copy import copy
from dataclasses import asdict
from math import isclose
from pathlib import Path
from statistics import mean
import sys

from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src")]

from research_atlas.corpus import VIEW
from research_atlas.forecast import HOLDOUT_YEAR
from research_atlas.graph_forecast import (
    annual_signals, evaluate_graph_forecast, forecast_at_end, graph_forecast_for_venue, rising_topics,
)
from research_atlas.insights import VENUES
from research_atlas.search_data import FocusCorpus
from research_atlas.common import read_jsonl, sha256, write_json


def verify_signal_counts(corpus, history, signals, ledger):
    witness_authors = defaultdict(set)
    for left, right, data in corpus.graph.edges(data=True):
        for pid in data["paper_ids"]:
            assert {left, right} <= corpus.byline[pid]
            witness_authors[pid].update((left, right))
    counts = {}
    for year, snapshot in sorted(signals.items()):
        current = history[year]
        recent = {pid for past, obs in history.items() if year - 2 <= past <= year for pid in obs.papers}
        eligible = set()
        for row in ledger:
            source, target = row["citing_paper"], row["cited_paper"]
            paper = corpus.papers[source]
            if (row["target_resolved"] and row["proofs"] and target in recent and source != target
                    and paper["publication_year"] == year and not paper["doi_conflict"]
                    and not (corpus.byline[source] & corpus.byline[target])):
                eligible.add((source, target))
        assert set(snapshot.citations) == eligible
        witnessed = {pid: witness_authors[pid] for pid in current.papers if pid in witness_authors}
        assert snapshot.coauthors_by_paper == witnessed
        total_authors = len(set().union(*witnessed.values()))
        total_citers = len({source for source, _ in eligible})
        prior = history.get(year - 1, current)
        assert set(snapshot.features) == {t for past, obs in history.items() if past <= year for t in obs.topics}
        for topic, features in snapshot.features.items():
            topical_papers = current.topics.get(topic, ())
            topical_authors = set().union(*(witnessed.get(pid, ()) for pid in topical_papers))
            baseline = len(topical_papers) / len(current.papers)
            expected = sum(topic in corpus.paper_topics[pid] for pid in recent) / len(recent)
            cites = {source for source, target in eligible if topic in corpus.paper_topics[target]}
            assert isclose(features[0], baseline - len(prior.topics.get(topic, ())) / len(prior.papers))
            assert isclose(features[1], len(topical_authors) / total_authors - baseline if total_authors else 0)
            assert isclose(features[2], (len(cites) - total_citers * expected) / (total_citers + 10))
        counts[year] = {"papers": len(current.papers), "collaboration_papers": len(witnessed),
                        "coauthors": total_authors, "citation_events": len(eligible), "citing_papers": total_citers}
    return counts


def verify_future_edges(corpus, history, actual, signals, result):
    cutoff = max(history)
    early = min(history[cutoff].papers)
    late = min(actual.papers)
    contaminated = copy(corpus)
    contaminated.references = corpus.references.copy()
    contaminated.references[late] = corpus.references[late] | {early}
    contaminated.references[early] = corpus.references[early] | {late}
    contaminated.graph = corpus.graph.copy()
    contaminated.graph.add_edge("test:future:left", "test:future:right", paper_ids=[late])
    modified = annual_signals(contaminated, history)
    assert modified == signals
    different_actual = type(actual)(actual.papers, {"Test-only topic": actual.papers})
    updated = evaluate_graph_forecast(history, modified, different_actual)
    assert updated.model == result.model and updated.predicted == result.predicted
    assert updated.scores_by_year == result.scores_by_year and updated.graph_mae != result.graph_mae


def audit_venue(corpus, venue, ledger):
    history, actual, signals, result = graph_forecast_for_venue(corpus, venue)
    counts = verify_signal_counts(corpus, history, signals, ledger)
    verify_future_edges(corpus, history, actual, signals, result)
    calibration = {method: mean(scores[method] for scores in result.scores_by_year.values())
                   for method in ("coauthors", "citations", "both")}
    assert result.model.method == min(calibration, key=calibration.get)
    forecasts = [asdict(row) | {"actual_share": actual.share(row.topic), "actual_articles": len(actual.topics.get(row.topic, ()))}
                 for row in result.predicted]
    assert isclose(result.graph_mae, mean(abs(row["actual_share"] - row["predicted_share"]) for row in forecasts) * 100)
    assert isclose(result.baseline_mae, mean(abs(row["actual_share"] - row["last_share"]) for row in forecasts) * 100)
    prospects = ()
    if result.passed:
        recent = history | {HOLDOUT_YEAR: actual}
        future_signals = annual_signals(corpus, recent)
        assert {year: future_signals[year] for year in history} == signals
        _, predicted = forecast_at_end(recent, future_signals, result.model.method)
        prospects = rising_topics(predicted)
    return {"venue": venue, "counts_at_forecast_origins": counts, "holdout_papers": len(actual.papers),
            "model": asdict(result.model), "validation_mae_pp": result.scores_by_year,
            "graph_holdout_mae_pp": result.graph_mae, "baseline_holdout_mae_pp": result.baseline_mae,
            "time_only_holdout_mae_pp": result.time_mae, "gate_passed": result.passed,
            "rising_2025": [row.topic for row in rising_topics(result.predicted)], "correctly_rising_2025": result.correctly_rising,
            "forecasts_2025": forecasts, "outlook_2026": [asdict(row) | {"growth_pp": row.growth_pp} for row in prospects]}


def audit_dashboard(results):
    app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=25).run()
    app.radio(key="v2_page").set_value("Dự báo").run()
    assert app.radio(key="v2_forecast_method").value == "Tín hiệu đồ thị"
    for result in results:
        app.selectbox(key="v2_venue").select(result["venue"]).run()
        assert not app.exception and not app.warning
        assert len(app.get("vega_lite_chart")) == 1
        headings = {el.value for el in app.subheader}
        if result["outlook_2026"]:
            assert "Chủ đề tiềm năng 2026" in headings
            assert list(app.dataframe[0].value["Chủ đề"]) == [row["topic"] for row in result["outlook_2026"]]
            evidence = next(tab for tab in app.tabs if tab.label == "Nhóm & bài đến 2025")
            assert len(evidence.dataframe) > 1
            assert all(frame.value["Nguồn"].str.startswith("https://").all() for frame in evidence.dataframe)
        else:
            assert "Chủ đề tiềm năng 2026" not in headings
            assert app.info[0].value.startswith("Mô hình đồ thị chưa vượt mốc")
        evidence = next(tab for tab in app.tabs if tab.label == "Nhóm & bài đến 2024")
        assert all(set(frame.value["Năm"]) <= {2023, 2024} for frame in evidence.dataframe)
        actual = next(tab for tab in app.tabs if tab.label.startswith(f"Bài đối chiếu {HOLDOUT_YEAR}"))
        assert set(actual.dataframe[0].value["Năm"]) == {2025}
        for tab in app.tabs:
            if tab.label.startswith("Trích dẫn") and tab.dataframe:
                frame = tab.dataframe[0].value
                assert frame["Mã sự kiện"].str.startswith("citation:").all()
                assert frame["Nguồn bài dẫn"].str.startswith("https://").all()
                assert frame["Nguồn bài đích"].str.startswith("https://").all()


def main():
    corpus = FocusCorpus()
    ledger = read_jsonl(VIEW / "citation_events.jsonl")
    results = [audit_venue(corpus, venue, ledger) for venue in VENUES]
    audit_dashboard(results)
    output = ROOT / "reports/audit_forecast_graph_backtest.json"
    write_json(output, {"status": "passed", "holdout_year": HOLDOUT_YEAR,
                        "manifest_sha256": sha256(VIEW / "manifest.json"), "future_edge_checks": "passed",
                        "dashboard": "passed", "results": results})
    for row in results:
        print(row["venue"], row["model"]["method"], row["graph_holdout_mae_pp"], row["gate_passed"])
    print(output)


if __name__ == "__main__":
    main()
