import importlib
import json
import sys
from collections import namedtuple
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
resolve_mod = importlib.import_module("07_resolve_authors")

M = namedtuple("M", "mention_id arxiv_id name email orcid oa_id observed_orcids institutions")


def mention(mid, paper, name, email=None, orcid=None, oa_id=None, observed=None, orgs=()):
    return M(mid, paper, name, email, orcid, oa_id, observed,
             json.dumps([{"ror": r} for r in orgs]))


def clusters_for(mentions):
    return resolve_mod.resolve(mentions)[0]


def same(c, a, b):
    return c.find(a) == c.find(b)


def test_same_orcid_merges_across_emails_and_organisations():
    """A person who moved institutions: new email, same ORCID."""
    c = clusters_for([mention("a", "p1", "Wei Wang", email="w@old.edu", orcid="1", orgs=["old"]),
                      mention("b", "p2", "W. Wang", email="w@new.edu", orcid="1", orgs=["new"])])
    assert same(c, "a", "b")


def test_no_orcid_same_email_merges():
    c = clusters_for([mention("a", "p1", "Jane Doe", email="j@x.edu"), mention("b", "p2", "J. Doe", email="j@x.edu")])
    assert same(c, "a", "b")


def test_email_attaches_mention_without_orcid_to_person_with_orcid():
    c = clusters_for([mention("a", "p1", "Jane Doe", email="j@x.edu", orcid="1"), mention("b", "p2", "Jane Doe", email="j@x.edu")])
    assert same(c, "a", "b")


def test_shared_email_with_conflicting_names_does_not_merge():
    c = clusters_for([mention("a", "p1", "Wei Wang", email="lab@x.edu"), mention("b", "p2", "Jane Doe", email="lab@x.edu")])
    assert not same(c, "a", "b")
    assert c.rejected["name_email:name_conflict"] == 1


def test_two_people_on_one_paper_never_merge():
    c = clusters_for([mention("a", "p1", "Wei Wang", email="w@x.edu"), mention("b", "p1", "W. Wang", email="w@x.edu")])
    assert not same(c, "a", "b")


def test_same_name_without_any_identifier_stays_apart():
    c = clusters_for([mention("a", "p1", "Fei Wang"), mention("b", "p2", "Fei Wang")])
    assert not same(c, "a", "b")


def test_two_orcids_with_same_email_merge_and_are_flagged():
    c = clusters_for([mention("a", "p1", "Jane Doe", email="j@x.edu", orcid="1"), mention("b", "p2", "Jane Doe", email="j@x.edu", orcid="2")])
    assert same(c, "a", "b")
    assert c.find("a") in c.multi_orcid


def test_two_orcids_listed_by_openalex_with_shared_organisation_merge():
    c = clusters_for([mention("a", "p1", "Jane Doe", orcid="1", oa_id="A", observed="1;2", orgs=["mit"]),
                      mention("b", "p2", "Jane Doe", orcid="2", oa_id="A", observed="1;2", orgs=["mit"])])
    assert same(c, "a", "b")


def test_many_orcids_in_one_openalex_record_without_evidence_stay_apart():
    """The "Ying Ding" case: OpenAlex lists several ORCIDs, nothing else links them."""
    c = clusters_for([mention("a", "p1", "Ying Ding", orcid="1", oa_id="A", observed="1;2", orgs=["texas"]),
                      mention("b", "p2", "Ying Ding", orcid="2", oa_id="A", observed="1;2", orgs=["shanghai"])])
    assert not same(c, "a", "b")
    assert c.find("a") in c.review and c.find("b") in c.review


def test_no_orcid_openalex_merges_only_compatible_names():
    c = clusters_for([mention("a", "p1", "Jane Doe", oa_id="A"), mention("b", "p2", "J. Doe", oa_id="A"),
                      mention("c", "p3", "Mark Lee", oa_id="A")])
    assert same(c, "a", "b")
    assert not same(c, "a", "c")


def test_moved_person_without_orcid_needs_a_link_to_join_two_emails():
    linked = clusters_for([mention("a", "p1", "Jane Doe", email="j@old.edu", oa_id="A", orgs=["old"]),
                           mention("b", "p2", "Jane Doe", email="j@new.edu", oa_id="A", orgs=["old", "new"])])
    assert same(linked, "a", "b")
    unlinked = clusters_for([mention("a", "p1", "Jane Doe", email="j@old.edu", oa_id="A", orgs=["old"]),
                             mention("b", "p2", "Jane Doe", email="j@new.edu", oa_id="A", orgs=["new"])])
    assert not same(unlinked, "a", "b")
    assert unlinked.find("a") in unlinked.review


def test_identity_key_prefers_orcid_then_email():
    assert resolve_mod.identity_of([mention("a", "p1", "Jane Doe", email="j@x.edu", orcid="1")]) == ("orcid:1", "orcid")
    assert resolve_mod.identity_of([mention("a", "p1", "Jane Doe", email="j@x.edu")]) == ("email:jane doe|j@x.edu", "name_email")
    assert resolve_mod.identity_of([mention("a", "p1", "Jane Doe", oa_id="A")]) == ("openalex:A", "name_openalex")
    assert resolve_mod.identity_of([mention("a", "p1", "Jane Doe")]) == ("unresolved:a", "unresolved")


def test_openalex_record_needs_matching_title_and_shared_name_word():
    build = importlib.import_module("06_build_mentions")
    paper = {"title": "PTE: Predictive Text Embedding", "authors": [{"name": "Sein Minn"}]}
    record = lambda title, name: {"title": title, "authorships": [{"author": {"display_name": name}}]}
    assert build.openalex_accepted(paper, record("PTE", "Minn Sein"))
    assert not build.openalex_accepted(paper, record("PTE", "Chiara Leuzzi"))
    assert not build.openalex_accepted(paper, record("Something Else Entirely", "Minn Sein"))
