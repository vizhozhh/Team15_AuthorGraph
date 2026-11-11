import importlib
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
select = importlib.import_module("02_select_5000")


def paper(title="T", abstract="A", comment=None, journal_ref=None, categories=("cs.LG",)):
    return {"title": title, "abstract": abstract, "comment": comment,
            "journal_ref": journal_ref, "categories": list(categories)}


def test_accepted_at_kdd_is_venue():
    assert select.classify(paper(comment="Accepted at KDD 2023"))[0] == "A_venue"
    assert select.classify(paper(journal_ref="Proceedings of SIGKDD 2021"))[0] == "A_venue"
    assert select.classify(paper(comment="IEEE BigData 2022, 10 pages"))[0] == "A_venue"


def test_submitted_is_not_accepted():
    assert select.classify(paper(comment="Submitted to KDD 2023"))[0] is None
    assert select.classify(paper(comment="under review at IEEE BigData"))[0] is None


def test_submitted_and_accepted_counts():
    assert select.classify(paper(comment="Submitted and accepted to IEEE Big Data 2022 Conference"))[0] == "A_venue"
    assert select.classify(paper(comment="An earlier version was submitted to KDD 2026"))[0] is None


def test_kdd_cup_acceptance_is_not_venue():
    assert select.classify(paper(comment="Accepted to KDD Cup 2026"))[0] is None


def test_published_elsewhere_clause_still_counts():
    assert select.classify(paper(comment="Submitted to ICML; accepted at KDD 2023"))[0] == "A_venue"


def test_kdd_dataset_is_not_venue():
    assert select.classify(paper(comment="Evaluated on NSL-KDD"))[0] is None
    assert select.classify(paper(comment="Uses the KDD Cup 99 data"))[0] is None
    assert select.classify(paper(comment="KDD99 experiments"))[0] is None


def test_data_mining_conferences():
    assert select.classify(paper(comment="Accepted at ICDM 2021"))[0] == "A_dm_venue"
    assert select.classify(paper(comment="ECML PKDD 2022"))[0] == "A_dm_venue"
    assert select.classify(paper(comment="Accepted by the Pacific-Asia Conference on Knowledge "
                                         "Discovery and Data Mining"))[0] == "A_dm_venue"
    assert select.classify(paper(comment="SIAM International Conference on Data Mining (SDM)"))[0] == "A_dm_venue"
    assert select.classify(paper(comment="Submitted to ICDM"))[0] is None


def test_kdd_outranks_other_venues():
    assert select.classify(paper(comment="ICDM 2020; extended version of KDD 2021"))[0] == "A_venue"


def test_workshop_forms_that_leaked_into_main_tiers():
    assert select.classify(paper(comment="Accepted by MLHat @ KDD '21"))[0] == "A_workshop"
    assert select.classify(paper(journal_ref="DLP-KDD 2022"))[0] == "A_workshop"
    assert select.classify(paper(comment="accepted by the CAS workshop",
                                 journal_ref="2019 IEEE International Conference on Big Data"))[0] == "A_workshop"


def test_colocated_symposium_is_not_the_main_conference():
    comment = "accepted for the Symposium on Visualization in Data Science (VDS) at ACM KDD 2022"
    assert select.classify(paper(comment=comment))[0] == "A_workshop"


def test_other_big_data_conferences_are_not_ieee_bigdata():
    other = "International Conference on Big Data and Analytics for Security"
    assert select.classify(paper(comment=other))[0] is None
    assert select.classify(paper(comment="5th International Conference on Big Data Analytics"))[0] is None
    assert select.classify(paper(comment="International Conference on Big Data, IoT and Machine Learning"))[0] is None
    assert select.classify(paper(comment="accepted in the 2nd INNS Conference on Big Data 2016"))[0] is None
    assert select.classify(paper(comment="IEEE Big Data Congress 2019"))[0] is None
    assert select.classify(paper(journal_ref="2021 IEEE International Conference on Big Data (Big Data)"))[0] == "A_venue"
    assert select.classify(paper(journal_ref="2021 IEEE International Conference on Big Data, pages 1-9"))[0] == "A_venue"
    assert select.classify(paper(comment="Accepted at IEEE BigData 2023"))[0] == "A_venue"
    assert select.classify(paper(comment="International Conference on Big Data (BigData) 2022"))[0] == "A_venue"


def test_workshop_tier():
    assert select.classify(paper(comment="KDD 2022 Workshop on Mining"))[0] == "A_workshop"


def test_workshops_named_by_acronym_or_side_event():
    for comment in ("MLG 2020 at the ACM SIGKDD Conference on Knowledge Discovery and Data Mining (KDD) 2020",
                    "Paper presented at KDD-IWKG 2020", "ACM KDD 2018 Deep Learning Day",
                    "accepted by the 12th Mining and Learning from Time Series (KDD MILETS 2026)",
                    "KDD 2026 SciSoc Agents & LLMs (Oral)", "Accepted to KDD 2026 TSMO",
                    "accepted in D2AI at IEEE ICDM 2026", "IEEE ICDM DMBIH 2026", "Accepted by SDM at ICDM",
                    "Accepted at BIOKDD 2026, held in conjunction with ACM SIGKDD 2026",
                    "Presented at the KDD 2026 Undergraduate Consortium",
                    "SHIELD-AI co-located in European Conference on Machine Learning and Principles and Practice "
                    "of Knowledge Discovery"):
        assert select.classify(paper(comment=comment))[0] == "A_workshop", comment
    assert select.classify(paper(journal_ref="KDD: BigScholar 2018"))[0] == "A_workshop"


def test_main_conference_wording_is_not_taken_for_a_workshop():
    for comment in ("Accepted at KDD 2023", "KDD 2026 Applied Data Science Track", "Accepted to KDD 2023 ADS",
                    "ACM SIGKDD 2022", "Accepted by ACM KDD 2024, Research Track", "Published at IEEE KDD",
                    "In Proceedings of the 32nd ACM-SIGKDD Conference on Knowledge Discovery and Data Mining (KDD 2026)",
                    "To appear at ACM SIGKDD KDD'15", "Accepted by KDD 2026 AI4Science Track", "KDD 2026 AI4S",
                    "12 pages, KDD AI for Science", "accepted by KDD 2026 DB track", "Accepted to KDD 2022 (Health Day)",
                    "KDD 2022 Health Day", "Accepted by KDD 2025 Tutorial Track", "Survey for a tutorial at ACM KDD'24"):
        assert select.classify(paper(comment=comment))[0] == "A_venue", comment
    assert select.classify(paper(comment="Accepted by KDD 2024", journal_ref="KDD 2024"))[0] == "A_venue"
    assert select.classify(paper(comment="SIGKDD", journal_ref="SIGKDD 2019"))[0] == "A_venue"
    assert select.classify(paper(comment="Accepted at ICDM 2021"))[0] == "A_dm_venue"
    assert select.classify(paper(comment="Accepted to ICDM 2026 Applied Research Track"))[0] == "A_dm_venue"
    assert select.classify(paper(comment="Accepted to ICDM2015", journal_ref="ICDM (2015) pp. 369 - 378"))[0] == "A_dm_venue"


def test_claims_about_another_version_or_competition_do_not_count():
    assert select.classify(paper(comment="An earlier version of this work was accepted at ICDM 2025"))[0] is None
    assert select.classify(paper(comment="Full paper in preparation for KDD 2027"))[0] is None
    assert select.classify(paper(comment="Portions of this work were presented at the SIAM International Conference on Data Mining"))[0] is None
    assert select.classify(paper(comment="Competition paper for the IEEE Big Data Cup 2026"))[0] is None


def old_paper(title="T", year="2023", categories=("cs.LG",)):
    return {"title": title, "published": f"{year}-05-01", "categories": list(categories)}


def test_evidence_keeps_or_moves_a_venue_claim():
    assert select.apply_evidence(old_paper(), "A_venue", None) == "A_venue"
    assert select.apply_evidence(old_paper(), "A_venue", "conference") == "A_venue"
    assert select.apply_evidence(old_paper(), "A_venue", "dm_journal") == "A_dm_journal"
    assert select.apply_evidence(old_paper(), "A_dm_venue", "workshop") == "A_workshop"
    assert select.apply_evidence(old_paper(), "A_venue", "other") == "C_elsewhere"
    assert select.apply_evidence(old_paper(), "A_venue", "none") == "A_unconfirmed"


def test_no_record_says_nothing_about_a_recent_paper():
    assert select.apply_evidence(old_paper(year="2026"), "A_dm_venue", "none") == "A_dm_venue"
    assert select.apply_evidence(old_paper(year="2026"), "A_dm_venue", "other") == "C_elsewhere"


def test_moved_paper_with_topic_title_falls_back_to_b_title():
    topic = old_paper(title="Big Data pipelines")
    assert select.apply_evidence(topic, "A_venue", "none") == "B_title"
    assert select.apply_evidence(topic, "A_venue", "other") == "B_title"
    assert select.apply_evidence(topic, "A_venue", "workshop") == "A_workshop"
    assert select.apply_evidence(old_paper(title="Big Data pipelines", categories=("cs.CV",)), "A_venue", "none") == "A_unconfirmed"


def test_evidence_does_not_touch_other_tiers():
    assert select.apply_evidence(old_paper(), "A_workshop", "conference") == "A_workshop"
    assert select.apply_evidence(old_paper(), "B_title", "other") == "B_title"


def test_keyword_tiers_need_allowed_category():
    assert select.classify(paper(title="Big Data pipelines"))[0] == "B_title"
    assert select.classify(paper(abstract="data mining and more data-mining"))[0] == "B_abstract"
    assert select.classify(paper(abstract="in the era of big data"))[0] is None
    assert select.classify(paper(title="Big Data pipelines", categories=("cs.CV",)))[0] == "B_title_other"
    assert select.classify(paper(abstract="data mining and more data-mining", categories=("cs.CV",)))[0] is None


def test_weak_venue_without_topic_phrase_ranks_after_every_keyword_paper():
    row = lambda aid, tier, mentions: {"arxiv_id": aid, "tier": tier, "mentions": mentions}
    papers = [row("1", "A_workshop", 0), row("2", "A_unconfirmed", 0), row("3", "B_abstract", 2),
              row("4", "A_workshop", 1), row("5", "A_unconfirmed", 1), row("6", "B_title", 1), row("7", "A_venue", 0)]
    order = [p["arxiv_id"] for p in sorted(papers, key=select.rank_key)]
    assert order[:4] == ["7", "6", "5", "4"] and order[4] == "3" and set(order[5:]) == {"1", "2"}


def test_rank_is_deterministic_and_tier_ordered():
    a = {"arxiv_id": "1", "tier": "B_title", "mentions": 9}
    b = {"arxiv_id": "2", "tier": "A_venue", "mentions": 0}
    assert sorted([a, b], key=select.rank_key)[0]["arxiv_id"] == "2"
    assert select.rank_key(a) == select.rank_key(dict(a))
