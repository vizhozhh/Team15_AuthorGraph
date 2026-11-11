import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
from emails import align, extract_emails, is_role_account
from names import block_key, compatible, is_initial_only, tokens


def test_vietnamese_and_cjk_names_survive():
    assert tokens("Đặng Văn Đức") == ["dang", "van", "duc"]
    assert tokens("王伟")  # must not become empty


def test_surname_comma_order():
    assert tokens("Wang, Wei") == ["wei", "wang"]


def test_compatible_initials_but_not_conflicting_names():
    assert compatible("W. Wang", "Wei Wang")
    assert compatible("W. Wang", "Wenjie Wang")
    assert not compatible("Wei Wang", "Wenjie Wang")
    assert not compatible("Wei Wang", "Wei Zhang")


def test_compatible_word_order_only_for_same_tokens():
    assert compatible("Nguyen Van An", "An Van Nguyen")
    assert not compatible("Nguyen Van An", "Nguyen Van Binh")


def test_block_and_initial_only():
    assert block_key("Wei Wang") == block_key("W. Wang") == "wang|w"
    assert is_initial_only("W. Wang")
    assert not is_initial_only("Wei Wang")


def test_group_email_expansion():
    assert extract_emails("{alice, bob}@mit.edu") == {"alice@mit.edu", "bob@mit.edu"}
    assert extract_emails("(a.b|c.d)@x.ac.uk") == {"a.b@x.ac.uk", "c.d@x.ac.uk"}


def test_plain_email_and_trailing_dot():
    assert extract_emails("mail: Jane.Doe@Example.org.") == {"jane.doe@example.org"}


def test_role_accounts_are_not_assigned():
    assert is_role_account("info@x.org")
    assert align({"info@x.org"}, ["Info Person"]) == {}


def test_align_matches_each_author():
    names = ["Jane Doe", "Bob Smith"]
    assert align({"jdoe@x.edu", "bob.smith@x.edu"}, names) == {"jdoe@x.edu": 0, "bob.smith@x.edu": 1}


def test_align_refuses_ambiguous_same_surname():
    assert align({"wang@x.edu"}, ["Wei Wang", "Li Wang"]) == {}


def test_align_ignores_unrelated_email():
    assert align({"zzz123@x.edu"}, ["Jane Doe"]) == {}


def test_dropped_given_name_needs_evidence():
    from names import compatible_with_evidence
    assert not compatible("Luna Dong", "Xin Luna Dong")
    assert compatible_with_evidence("Luna Dong", "Xin Luna Dong")
    assert not compatible_with_evidence("Wei Wang", "Wenjie Wang")


def test_align_drops_broken_addresses():
    assert align({"jdoe@", "jdoe@x.", "jdoe@x.edu"}, ["Jane Doe"]) == {"jdoe@x.edu": 0}
