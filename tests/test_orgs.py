import importlib
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
orgs_mod = importlib.import_module("08_resolve_orgs")
edges = importlib.import_module("11_build_edges")

REGISTRY = {
    "lab": {"name": "MIT CSAIL", "types": ["facility"], "country": "US", "parents": ["mit"], "labels": []},
    "mit": {"name": "MIT", "types": ["education"], "country": "US", "parents": [], "labels": []},
    "berkeley": {"name": "UC Berkeley", "types": ["education"], "country": "US", "parents": ["ucsystem"], "labels": []},
    "ucsystem": {"name": "UC System", "types": ["education"], "country": "US", "parents": [], "labels": []},
    "agency": {"name": "National Lab", "types": ["facility"], "country": "US", "parents": ["gov"], "labels": []},
    "gov": {"name": "Ministry", "types": ["government"], "country": "US", "parents": [], "labels": []},
}


def test_lab_rolls_up_to_its_university():
    assert orgs_mod.ancestry("lab", REGISTRY) == ["lab", "mit"]


def test_university_is_not_merged_into_its_system():
    assert orgs_mod.top_level("berkeley", REGISTRY) == "berkeley"


def test_government_parent_is_not_a_top_level_org():
    assert orgs_mod.top_level("agency", REGISTRY) == "agency"


def test_organization_rows_include_parents():
    rows = {r["ror"]: r for r in orgs_mod.organization_rows(["lab"], REGISTRY, {}, {})}
    assert set(rows) == {"lab", "mit"}
    assert rows["lab"]["part_of"] == "mit" and rows["mit"]["part_of"] is None


def mention(mid, paper, position, author):
    return {"mention_id": mid, "arxiv_id": paper, "position": position, "year": 2022, "author_id": author}


def org(mid, paper, ror, top, country="US"):
    return {"mention_id": mid, "arxiv_id": paper, "year": 2022, "ror": ror, "org_name": ror,
            "top_ror": top, "top_name": top, "country": country, "source": "openalex"}


def test_collaboration_needs_different_top_level_orgs():
    mentions = pd.DataFrame([mention("p1#0", "p1", 0, "a"), mention("p1#1", "p1", 1, "b"), mention("p1#2", "p1", 2, "c")])
    orgs = pd.DataFrame([org("p1#0", "p1", "lab", "mit"), org("p1#1", "p1", "mit", "mit"), org("p1#2", "p1", "stanford", "stanford")])
    tables = edges.collaboration_edges(mentions, orgs)
    collab = tables["COLLABORATES_WITH"]
    assert len(collab) == 1
    assert set(collab.iloc[0][["source", "target"]]) == {"mit", "stanford"}
    assert collab.iloc[0]["weight"] == 1  # one paper, even though two authors link the same two orgs


def test_affiliation_counts_papers_per_author_and_org():
    mentions = pd.DataFrame([mention("p1#0", "p1", 0, "a"), mention("p2#0", "p2", 0, "a")])
    orgs = pd.DataFrame([org("p1#0", "p1", "mit", "mit"), org("p2#0", "p2", "mit", "mit")])
    table = edges.affiliation_edges(mentions, orgs)
    assert len(table) == 1 and table.iloc[0]["weight"] == 2


def test_overlapping_years_are_colleagues_and_separate_years_are_former():
    def row(mid, paper, author, year):
        return {**mention(mid, paper, 0, author), "year": year}, {**org(mid, paper, "mit", "mit"), "year": year}
    data = [row("p1#0", "p1", "a", 2018), row("p2#0", "p2", "a", 2020), row("p3#0", "p3", "b", 2019), row("p4#0", "p4", "c", 2024)]
    colleagues, former = edges.same_org_edges(pd.DataFrame([d[0] for d in data]), pd.DataFrame([d[1] for d in data]))
    assert len(colleagues) == 1
    assert set(colleagues.iloc[0][["source", "target"]]) == {"a", "b"} and colleagues.iloc[0]["overlapYears"] == 1
    gaps = {tuple(sorted((r.source, r.target))): r.gapYears for r in former.itertuples()}
    assert gaps == {("a", "c"): 4, ("b", "c"): 5}


def test_one_shared_year_is_an_overlap_and_next_year_is_not():
    def table(y1, y2):
        ms = [{**mention("p1#0", "p1", 0, "a"), "year": y1}, {**mention("p2#0", "p2", 0, "b"), "year": y2}]
        os = [{**org("p1#0", "p1", "mit", "mit"), "year": y1}, {**org("p2#0", "p2", "mit", "mit"), "year": y2}]
        return edges.same_org_edges(pd.DataFrame(ms), pd.DataFrame(os))
    assert len(table(2020, 2020)[0]) == 1
    colleagues, former = table(2020, 2021)
    assert len(colleagues) == 0 and former.iloc[0]["gapYears"] == 1


def test_latest_affiliation_is_marked():
    ms = [{**mention("p1#0", "p1", 0, "a"), "year": 2018}, {**mention("p2#0", "p2", 0, "a"), "year": 2022}]
    os = [{**org("p1#0", "p1", "mit", "mit"), "year": 2018}, {**org("p2#0", "p2", "cmu", "cmu"), "year": 2022}]
    table = edges.affiliation_edges(pd.DataFrame(ms), pd.DataFrame(os)).set_index("target")
    assert bool(table.loc["cmu", "isLatest"]) and not bool(table.loc["mit", "isLatest"])


def test_co_cited_needs_different_works_and_enough_papers():
    both = [("w1", ["x"]), ("w2", ["y"])]
    table = edges.co_cited_edges({"p1": both, "p2": both, "p3": [("w1", ["x", "z"])], "p4": [("w1", ["x", "z"])]})
    assert len(table) == 1
    row = table.iloc[0]
    assert (row["source"], row["target"], row["weight"]) == ("x", "y", 2) and row["evidence"] == "p1;p2"


def test_author_keywords_are_collected_across_papers():
    mentions = pd.DataFrame([{"arxiv_id": "p1", "author_id": "a"}, {"arxiv_id": "p2", "author_id": "a"}])
    keywords = pd.DataFrame([{"arxiv_id": "p1", "keyword": "x"}, {"arxiv_id": "p2", "keyword": "x"}, {"arxiv_id": "p2", "keyword": "y"}])
    assert edges.keywords_of_authors(mentions, keywords) == {"a": "x;y"}
