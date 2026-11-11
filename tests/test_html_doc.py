import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
import emails
import html_doc


def page(authors="", body="", bib=""):
    return f"""<html><body><article class="ltx_document">
    <h1 class="ltx_title ltx_title_document">A Title</h1>
    <div class="ltx_authors">{authors}</div>{body}
    <ul class="ltx_biblist">{bib}</ul></article></body></html>"""


def creator(inner):
    return f'<span class="ltx_creator ltx_role_author">{inner}</span>'


def test_acm_style_block_gives_name_affiliation_email_orcid():
    a = creator('<span class="ltx_personname">Jane Doe (✉)</span><span class="ltx_author_notes">'
                '<span class="ltx_contact ltx_role_orcid"><a href="https://orcid.org/0000-0003-3990-662X">x</a></span>'
                '<span class="ltx_contact ltx_role_affiliation"><span class="ltx_contact_name">Affiliation: </span>Aalto University</span>'
                '<span class="ltx_contact ltx_role_email"><span class="ltx_contact_name">Email: </span>'
                '<a href="mailto:"><span>jdoe@aalto.fi</span></a></span></span>')
    doc = html_doc.parse_html(page(a))
    author = doc["authors"][0]
    assert author["name"] == "Jane Doe"
    assert author["emails"] == ["jdoe@aalto.fi"]
    assert author["orcids"] == ["0000-0003-3990-662X"]
    assert author["affiliations"][0]["raw"] == "Aalto University"
    assert "jdoe@aalto.fi" in doc["front_emails"]


def test_name_stops_at_the_line_break_of_a_plain_article():
    a = creator('<span class="ltx_personname">Conrad M Albrecht<br class="ltx_break">IBM Research<br>cma@ibm.com</span>')
    author = html_doc.parse_html(page(a))["authors"][0]
    assert author["name"] == "Conrad M Albrecht"
    assert author["emails"] == ["cma@ibm.com"]


def test_grouped_address_in_a_mailto_link_is_expanded():
    a = creator('<span class="ltx_personname">A B</span><a href="mailto:{ab,cd}@x.edu">list</a>')
    assert html_doc.parse_html(page(a))["authors"][0]["emails"] == ["ab@x.edu", "cd@x.edu"]


def test_elements_do_not_glue_addresses_to_their_neighbours():
    a = ('<table><tr><td>Texas<br>kai@utdallas.edu</td><td>Xintao Wu<br>xintao@uark.edu</td></tr></table>'
         '<sup>2</sup>haoc@cs.edu<sup>1</sup>')
    found = html_doc.parse_html(page(a))["front_emails"]
    assert set(found) == {"kai@utdallas.edu", "xintao@uark.edu", "haoc@cs.edu"}


def test_page_with_glued_authors_gives_no_emails():
    a = creator('<span class="ltx_personname">Kai JiangTexas, USkai.jiang@utdallas.eduXintao WuArkansas, USxintaowu@uark.edu</span>')
    doc = html_doc.parse_html(page(a))
    assert doc["glued_emails"] is True
    assert doc["front_emails"] == [] and doc["authors"][0]["emails"] == []


def test_mark_stuck_to_an_address_is_removed_and_digits_inside_stay():
    doc = html_doc.parse_html(page('2haoc@cs.edu and 21210240043@m.fudan.edu.cn and a1b@x.edu'))
    assert set(doc["front_emails"]) == {"haoc@cs.edu", "21210240043@m.fudan.edu.cn", "a1b@x.edu"}
    assert doc["glued_emails"] is False


def test_math_does_not_leak_into_the_text():
    a = creator('<span class="ltx_personname">Jane Doe<math><mi>x</mi></math></span>')
    assert html_doc.parse_html(page(a))["authors"][0]["name"] == "Jane Doe"


def test_references_skip_empty_items_and_keep_links():
    bib = ('<li class="ltx_bibitem"><span class="ltx_tag ltx_tag_bibitem">(1)</span><span class="ltx_bibblock"> </span></li>'
           '<li class="ltx_bibitem"><span class="ltx_tag ltx_tag_bibitem">[2]</span>'
           '<span class="ltx_bibblock">A. Author. A long enough title of the work.</span>'
           '<span class="ltx_bibblock">External Links: <a href="https://doi.org/10.1145/1234.5678">x</a>, '
           '<a href="https://arxiv.org/abs/2301.00001">y</a></span></li>')
    refs = html_doc.parse_html(page(bib=bib))["references"]
    assert len(refs) == 1
    assert refs[0]["raw"].startswith("A. Author.") and "External Links" not in refs[0]["raw"]
    assert refs[0]["doi"] == "10.1145/1234.5678" and refs[0]["arxiv"] == "2301.00001"


def test_placeholder_addresses_are_not_emails():
    assert emails.is_role_account("firstname.lastname@telefonica.com")
    assert emails.is_role_account("first.last@x.edu")
    assert emails.is_role_account("name@x.edu")
    assert not emails.is_role_account("jname@x.edu")


def block(name, *mails):
    return {"name": name, "emails": list(mails)}


NAMES = ["Conrad M Albrecht", "Chris Fisher", "Ann Lee"]


def test_block_gives_an_email_the_name_cannot_explain():
    assert emails.from_author_blocks([block("Conrad M Albrecht", "cmalbrec@ibm.com")], NAMES, {}) == {0: "cmalbrec@ibm.com"}


def test_block_needs_exactly_one_address_and_one_person():
    assert not emails.from_author_blocks([block("Conrad M Albrecht", "a@x.edu", "b@x.edu")], NAMES, {})
    assert not emails.from_author_blocks([block("Somebody Else", "a@x.edu")], NAMES, {})
    assert not emails.from_author_blocks([block(None, "a@x.edu")], NAMES, {})


def test_address_repeated_across_blocks_is_shared_and_skipped():
    blocks = [block("Conrad M Albrecht", "lab@x.edu"), block("Chris Fisher", "lab@x.edu")]
    assert not emails.from_author_blocks(blocks, NAMES, {})


def test_name_fit_wins_over_the_block():
    assert not emails.from_author_blocks([block("Conrad M Albrecht", "z@x.edu")], NAMES, {0: "conrad@x.edu"})
    assert not emails.from_author_blocks([block("Chris Fisher", "conrad@x.edu")], NAMES, {0: "conrad@x.edu"})
