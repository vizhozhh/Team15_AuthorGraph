"""Check forecast dates, held-out errors, publication evidence and dashboard gating."""
from collections import Counter, defaultdict
from dataclasses import asdict
from math import isclose
from pathlib import Path
from statistics import mean
import sys

from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src")]

from research_atlas.corpus import VIEW
from research_atlas.forecast import AnnualTopics, HOLDOUT_YEAR, check_forecast, forecast_for_venue, predict, prospect_groups, shortlist
from research_atlas.insights import VENUES
from research_atlas.search_data import FocusCorpus
from research_atlas.common import read_jsonl, sha256, write_json


def verify_history_cutoff():
    def make_year(year, a, b):
        ids = [f"{year}:{i}" for i in range(100)]
        return AnnualTopics(frozenset(ids), {"A": frozenset(ids[:a]), "B": frozenset(ids[:b])})

    history = {year: make_year(year, 2 + 3 * i, 1 + 2 * i) for i, year in enumerate(range(2020, 2025))}
    actual = make_year(2025, 17, 11)
    results = check_forecast(history, actual)
    assert results.method == "linear" and results.passed and results.correctly_rising == 2
    projected = shortlist(predict(history | {2025: actual}, results.method))
    assert isclose(projected[0].predicted_share, 0.20) and isclose(projected[1].predicted_share, 0.13)

    changed_actual = make_year(2025, 0, 0)
    changed_actual.topics["Test-only topic"] = changed_actual.papers
    revised = check_forecast(history, changed_actual)
    assert revised.method == results.method and revised.predicted == results.predicted
    assert revised.scores_by_year == results.scores_by_year and revised.shortlist == results.shortlist
    assert revised.mae > results.mae and not revised.passed


def verify_dataset(corpus, venue, papers, tags):
    training, actual, result = forecast_for_venue(corpus, venue)
    expected = defaultdict(set)
    for pid, paper in papers.items():
        year = paper["publication_year"]
        if paper["venue"] == venue and year is not None and 2020 <= year <= HOLDOUT_YEAR and not paper["doi_conflict"]:
            expected[year].add(pid)
    assert set(training) == set(range(2020, HOLDOUT_YEAR))
    for year, values in (training | {HOLDOUT_YEAR: actual}).items():
        assert values.papers == expected[year]
        topic_ids = defaultdict(set)
        for pid in expected[year]:
            for topic in tags[pid]:
                topic_ids[topic].add(pid)
        assert values.topics == topic_ids
    known_topics = {topic for year in range(2020, HOLDOUT_YEAR) for pid in expected[year] for topic in tags[pid]}
    assert {row.topic for row in result.predicted} == known_topics

    cutoff = HOLDOUT_YEAR - 1
    errors, baseline_errors, rows = [], [], []
    for row in result.predicted:
        past = sum(row.topic in tags[pid] for pid in expected[cutoff])
        observed = sum(row.topic in tags[pid] for pid in expected[HOLDOUT_YEAR])
        actual_share = observed / len(expected[HOLDOUT_YEAR])
        baseline_share = past / len(expected[cutoff])
        baseline_errors.append(abs(actual_share - baseline_share))
        errors.append(abs(actual_share - row.predicted_share))
        assert isclose(row.last_share, baseline_share) and 0 <= row.predicted_share <= 1
        rows.append(asdict(row) | {"articles_2024": past, "articles_2025": observed, "actual_2025": actual_share})
    assert isclose(result.mae, 100 * mean(errors))
    assert isclose(result.baseline_mae, 100 * mean(baseline_errors))

    recent = expected[cutoff - 1] | expected[cutoff]
    groups = prospect_groups(corpus, training)
    proofs = 0
    for group in groups:
        assert group.recent_papers <= recent
        assert group.topic_counts == Counter(topic for pid in group.recent_papers for topic in tags[pid])
        group_members = set(group.members)
        for pid in group.recent_papers:
            participants = corpus.byline[pid] & group_members
            assert any(other in participants and pid in edge["paper_ids"]
                       for author in participants for other, edge in corpus.graph[author].items())
            proofs += 1
    prospects = shortlist(predict(training | {HOLDOUT_YEAR: actual}, result.method)) if result.passed else ()
    return {"venue": venue, "papers_by_year": {year: len(ids) for year, ids in sorted(expected.items())},
            "method": result.method, "validation_mae_pp": result.scores_by_year, "holdout_mae_pp": result.mae,
            "baseline_holdout_mae_pp": result.baseline_mae, "challenger": result.challenger,
            "challenger_holdout_mae_pp": result.challenger_mae, "forecasts": rows,
            "shortlist_2025": [row.topic for row in result.shortlist], "correctly_rising_2025": result.correctly_rising,
            "gate_passed": result.passed, "prospects_2026": [asdict(row) for row in prospects],
            "training_groups_checked": len(groups), "training_group_paper_checks": proofs}


def verify_ui(results):
    app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=25).run()
    assert not app.exception and app.radio(key="v2_page").value == "Xu hướng"
    app.radio(key="v2_page").set_value("Dự báo").run()
    app.radio(key="v2_forecast_method").set_value("Theo tỷ trọng").run()
    for data in results:
        app.selectbox(key="v2_venue").select(data["venue"]).run()
        assert not app.exception and len(app.get("vega_lite_chart")) == 1
        app.selectbox(key=f'v2_fc_topic_{data["venue"]}').select("Large Language Models").run()
        assert not app.exception
        if not data["gate_passed"]:
            assert app.info[0].value.startswith("Chưa đủ căn cứ công bố chủ đề tiềm năng")
        historical = next(tab for tab in app.tabs if tab.label.startswith("Nhóm & bài 2023–2024"))
        held_out = next(tab for tab in app.tabs if tab.label.startswith(f"Bài đối chiếu {HOLDOUT_YEAR}"))
        assert len(historical.dataframe) > 1
        for frame in historical.dataframe:
            assert set(frame.value["Năm"]) <= {2023, 2024} and frame.value["Nguồn"].str.startswith("https://").all()
        assert set(held_out.dataframe[0].value["Năm"]) == {HOLDOUT_YEAR}
        assert held_out.dataframe[0].value["Nguồn"].str.startswith("https://").all()
    app.radio(key="v2_page").set_value("Xu hướng").run()
    assert not app.exception and len(app.get("vega_lite_chart")) >= 2


def main():
    verify_history_cutoff()
    corpus = FocusCorpus()
    papers = {row["paperId"]: row for row in read_jsonl(VIEW / "papers.jsonl")}
    tags = defaultdict(set)
    for row in read_jsonl(VIEW / "paper_topics.jsonl"):
        tags[row["paper_id"]].add(row["name"])
    results = [verify_dataset(corpus, venue, papers, tags) for venue in VENUES]
    verify_ui(results)
    output = ROOT / "reports/audit_forecast_backtest.json"
    write_json(output, {"status": "passed", "holdout_year": HOLDOUT_YEAR,
                        "manifest_sha256": sha256(VIEW / "manifest.json"),
                        "synthetic_cutoff_and_gate": "passed", "ui_and_evidence": "passed", "results": results})
    for row in results:
        print(f'{row["venue"]} · MAE {row["holdout_mae_pp"]:.3f} đpt · '
              f'{len(row["forecasts"])} chủ đề · triển vọng đạt cổng {row["gate_passed"]}')
    print(output)


if __name__ == "__main__":
    main()
