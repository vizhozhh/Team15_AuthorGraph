import importlib
import sys
from collections import namedtuple
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
import eval_identity
import export_dataset
import validate_dataset
import verify_venue

Mention = namedtuple("Mention", "mention_id arxiv_id name email orcid oa_id observed_orcids institutions raw_orcid assigned_orcid")


def mention(mid, paper, name, raw=None, assigned=None, oa=None, email=None):
    return Mention(mid, paper, name, email, assigned, oa, None, "[]", raw, assigned)


def test_name_alone_is_scored_as_a_false_merge():
    mentions = [mention("a", "p1", "Fei Wang", raw="1"), mention("b", "p2", "Fei Wang", raw="2")]
    r = eval_identity.pair_scores(mentions, lambda m: m.name)
    assert r["fp"] == 1 and r["tp"] == 0 and r["precision"] == 0


def test_correct_identity_scores_full_marks_and_same_paper_pairs_are_skipped():
    mentions = [mention("a", "p1", "Fei Wang", raw="1", oa="A"), mention("b", "p2", "Fei Wang", raw="1", oa="A"),
                mention("c", "p2", "Fei Wang", raw="2", oa="B")]
    r = eval_identity.pair_scores(mentions, lambda m: m.oa_id)
    assert r["precision"] == 1 and r["recall"] == 1 and r["tp"] == 1


def test_orcid_checksum():
    assert validate_dataset.orcid_checksum_ok("0000-0002-1825-0097")
    assert validate_dataset.orcid_checksum_ok("0000-0001-5109-3700")
    assert validate_dataset.orcid_checksum_ok("0000-0002-1694-233X")
    assert not validate_dataset.orcid_checksum_ok("0000-0002-1825-0098")


def good_paper(aid="p1", author="x"):
    return {"arxiv_id": aid, "title": "Data mining at scale", "abstract": "We study data mining.", "year": 2020,
            "tier": "B_title", "doi": "10.1145/123", "venue_confirmed": "not_applicable",
            "authors": [{"author_id": author, "name": "Jane Doe", "orcid": "0000-0002-1825-0097", "email": "jd@x.edu"}],
            "references": [], "ref_authors": []}


def run_check(papers, authors, authorships):
    validate_dataset.TARGET = len(papers)
    return validate_dataset.check(papers, authors, authorships, [], [])[0]


def author_row(aid="x", orcids="0000-0002-1825-0097", flags=""):
    return {"author_id": aid, "emails": "jd@x.edu", "orcids": orcids, "flags": flags}


def test_clean_paper_passes_validation():
    assert not run_check([good_paper()], [author_row()], [{"author_id": "x"}])


def test_validation_catches_off_topic_paper_and_bad_identifiers():
    bad = good_paper()
    bad["title"], bad["abstract"] = "Image segmentation", "We segment images."
    bad["authors"][0]["orcid"] = "123"
    bad["authors"][0]["email"] = "info@x.edu"
    errors = run_check([bad], [author_row()], [{"author_id": "x"}])
    assert "không có cụm từ chủ đề, cũng không có venue" in errors
    assert "ORCID sai định dạng" in errors
    assert "email vai trò (info@, contact@...)" in errors


def test_validation_catches_duplicates_and_unknown_authors():
    errors = run_check([good_paper(), good_paper(author="missing")], [author_row()], [{"author_id": "x"}, {"author_id": "missing"}])
    assert "arxiv_id trùng" in errors
    assert "tác giả không có author_id hợp lệ" in errors


def test_two_orcids_without_flag_is_an_error():
    errors = run_check([good_paper()], [author_row(orcids="1;2")], [{"author_id": "x"}])
    assert "có nhiều ORCID nhưng không có cờ multi_orcid" in errors


def test_cited_author_links_by_orcid_and_checks_the_name():
    mentions = pd.DataFrame([{"author_id": "x", "name": "Jane Doe", "orcid": "1", "assigned_orcid": None, "oa_id": "A"}])
    lookup = export_dataset.AuthorLookup(mentions)
    assert lookup.find("J. Doe", "1", None) == "x"
    assert lookup.find("Jane Doe", None, "A") == "x"
    assert lookup.find("Mark Lee", None, "A") is None  # OpenAlex can mix people up
    assert lookup.find("Jane Doe", None, None) is None  # a name alone proves nothing


def test_venue_title_match_allows_cut_titles_only_at_a_colon():
    assert verify_venue.same_title("GCC: Graph Contrastive Coding", "GCC")
    assert verify_venue.same_title("Graph Contrastive Coding", "Graph contrastive coding.")
    assert not verify_venue.same_title("Graph Contrastive Coding", "Graph")


def kind_of(*names, comment=None):
    return verify_venue.venue_kind(list(names), {"comment": comment})[0]


def test_venue_kind_recognises_the_main_conferences():
    for name in ("KDD '20: The 26th ACM SIGKDD Conference", "2021 IEEE International Conference on Big Data (BigData)",
                 "IEEE International Conference on Big Data", "Machine Learning and Knowledge Discovery in Databases",
                 "Advances in Knowledge Discovery and Data Mining", "2016 IEEE 16th International Conference on Data Mining (ICDM)",
                 "Proceedings of the 2025 SIAM International Conference on Data Mining (SDM)",
                 "Data Science: Foundations and Applications"):
        assert kind_of(name) == "conference", name


def test_venue_kind_rejects_other_meetings_with_similar_names():
    for name in ("Neural Information Processing Systems", "Data Mining and Big Data", "arXiv (Cornell University)",
                 "IEEE International Conference on Big Data Security on Cloud, IEEE International Conference on HPC",
                 "2019 IEEE International Conference on Big Data and Smart Computing (BigComp)",
                 "IEEE Transactions on Big Data", "6th International Conference on Data Mining"):
        assert kind_of(name) is None, name


def test_workshop_record_outranks_its_parent_conference():
    assert kind_of("2025 IEEE International Conference on Data Mining Workshops (ICDMW)") == "workshop"
    assert kind_of("ICDMW") == "workshop"
    assert kind_of("Joint European Conference on Machine Learning", "ECML PKDD 2018 Workshops") == "workshop"


def test_data_mining_journals_and_the_ecml_journal_track():
    assert kind_of("ACM SIGKDD Explorations Newsletter") == "dm_journal"
    assert kind_of("Data Mining and Knowledge Discovery") == "dm_journal"
    assert kind_of("ACM Transactions on Knowledge Discovery from Data") == "dm_journal"
    assert kind_of("Machine Learning", comment="ECML-PKDD 2023 Journal Track") == "dm_journal"
    assert kind_of("Machine Learning", comment="Extension of an ICDM paper") is None


def test_records_written_one_by_one_read_back_as_a_json_array(tmp_path):
    import json
    from common import iter_records
    records = [{"arxiv_id": "1", "authors": [{"name": "A"}], "note": "}"}, {"arxiv_id": "2", "authors": []}]
    path = tmp_path / "x.json"
    with path.open("w", encoding="utf-8") as f:
        f.write("[\n")
        for i, record in enumerate(records):
            export_dataset.write_record(f, record, i == 0)
        f.write("\n]\n")
    assert list(iter_records(path)) == records
    assert json.loads(path.read_text(encoding="utf-8")) == records
