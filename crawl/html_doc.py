"""Read an ar5iv HTML page (LaTeXML output).

Unlike a PDF, the page keeps the LaTeX structure: each author has a block holding that person's name,
affiliation, email and sometimes ORCID. References come as raw text, and parse_citations (GROBID, local,
consolidation off) splits them, so both sources give the same fields.
"""
import gzip
import re

import requests
from lxml import etree, html

from emails import extract_emails
from tei import NS, parse_reference

GROBID_CITATIONS = "http://localhost:8070/api/processCitationList"
FRONT_CHARS = 8000  # about the first two pages, the same range the PDF regex reads
ORCID_RE = re.compile(r"\d{4}-\d{4}-\d{4}-\d{3}[\dX]", re.I)
DOI_RE = re.compile(r"doi\.org/(10\.\d{4,9}/[^\s\"'<>]+)", re.I)
ARXIV_RE = re.compile(r"arxiv\.org/(?:abs|pdf)/(\d{4}\.\d{4,5}|[a-z\-]+(?:\.[A-Z]{2})?/\d{7})", re.I)
# Marks LaTeXML adds to a reference, or authors add to a name
BIB_NOISE_RE = re.compile(r"\b(?:External Links|Cited by|Link|Document|ISBN|ISSN|Google Scholar)\s*:.*$", re.S)
NAME_MARKS_RE = re.compile(r"[✉*†‡§¶∗⋆#\d()]+")
# The next author's name right after an address ("kai@utdallas.eduXintao Wu"): some templates lose every break
# between authors, and then neither end of an address can be trusted, so the page gives no emails
GLUED_RE = re.compile(r"@[A-Za-z0-9\-.]+\.[a-z]{2,}[A-Z][a-z]")
# An affiliation mark stuck to an address: "2haoc@cs.edu"
MARK_BEFORE_MAIL_RE = re.compile(r"(?<![\w.\-])\d(?=[A-Za-z][\w.\-]*@)")


def emails_in(text):
    return extract_emails(MARK_BEFORE_MAIL_RE.sub(" ", text))


def by_class(node, name):
    return node.xpath(f".//*[contains(concat(' ', normalize-space(@class), ' '), ' {name} ')]")


def flat(node):
    return " ".join(node.text_content().split())


def prepared(root):
    """Drop MathML, which repeats each formula several times, and keep words apart.

    text_content() joins elements with nothing between them, which glued "Texas<br>kai@x.edu<td>xintao" into
    the false address "texaskai@x.eduxintao", and a superscript mark onto the address after it.
    """
    for tag in ("math", "svg", "script", "style"):
        for node in root.xpath(f"//*[local-name()='{tag}']"):
            if node.getparent() is not None:
                node.tail = " " + (node.tail or "")
                node.drop_tree()
    for node in root.iter("br", "td", "th", "tr", "div", "p", "li", "sup", "sub", "hr"):
        node.tail = " " + (node.tail or "")
        if node.tag not in ("br", "hr"):
            node.text = " " + (node.text or "")
    return root


def person_name(creator):
    """The name is the text before the first line break, as authors often put their affiliation after it."""
    found = by_class(creator, "ltx_personname")
    if not found:
        return None
    person = found[0]
    parts = [person.text or ""]
    for child in person:
        if child.tag == "br":
            break
        if "ltx_note" in (child.get("class") or "") or "ltx_contact" in (child.get("class") or ""):
            continue
        parts.append(child.text_content())
        if child.tail:
            parts.append(child.tail)
    name = " ".join(NAME_MARKS_RE.sub(" ", " ".join(parts)).split()).strip(" ,;")
    return name or None


def parse_author(creator):
    emails = emails_in(flat(creator))
    for link in creator.xpath(".//a[starts-with(@href, 'mailto:')]"):
        emails |= extract_emails(link.get("href")[len("mailto:"):])
    orcids = set()
    for link in creator.xpath(".//a[contains(@href, 'orcid.org')]"):
        orcids |= {m.upper() for m in ORCID_RE.findall(link.get("href"))}
    affiliations = [{"raw": " ".join(flat(a).removeprefix("Affiliation:").split()), "orgs": [], "country": None}
                    for a in by_class(creator, "ltx_role_affiliation")]
    return {"name": person_name(creator), "emails": sorted(emails), "orcids": sorted(orcids),
            "affiliations": [a for a in affiliations if a["raw"]]}


def raw_reference(item):
    """(text, doi, arxiv id) of one bibliography item. An empty item is the first entry of many ACM papers."""
    tag = by_class(item, "ltx_tag_bibitem")
    blocks = by_class(item, "ltx_bibblock")
    text = " ".join(flat(b) for b in blocks) if blocks else flat(item)
    if not blocks and tag:
        text = text.removeprefix(flat(tag[0])).strip()
    text = BIB_NOISE_RE.sub("", text).strip()
    links = " ".join(a.get("href") or "" for a in item.xpath(".//a"))
    doi = DOI_RE.search(links)
    arxiv = ARXIV_RE.search(links)
    return text, doi.group(1).rstrip(".,;").lower() if doi else None, arxiv.group(1) if arxiv else None


def parse_html(raw):
    """Return {'title', 'authors', 'references': [{'raw', 'doi', 'arxiv'}], 'front_emails'} for one page."""
    root = prepared(html.fromstring(raw))
    articles = root.xpath("//article") or [root]
    article = articles[0]
    title = by_class(article, "ltx_title_document")
    authors = [parse_author(c) for c in by_class(article, "ltx_creator")]
    # Some templates keep a whole line of authors in a single block
    front = flat(article)[:FRONT_CHARS]
    block = by_class(article, "ltx_authors")
    notes = by_class(article, "ltx_note_content")[:8]
    emails = emails_in(front)
    for node in block + notes:
        emails |= emails_in(flat(node))
    for link in article.xpath(".//a[starts-with(@href, 'mailto:')]"):
        emails |= extract_emails(link.get("href")[len("mailto:"):])
    glued = bool(GLUED_RE.search(front) or any(GLUED_RE.search(flat(node)) for node in block))
    if glued:
        emails = set()
        for author in authors:
            author["emails"] = []
    refs = []
    for item in by_class(article, "ltx_bibitem"):
        text, doi, arxiv = raw_reference(item)
        if len(text) >= 15:
            refs.append({"raw": text, "doi": doi, "arxiv": arxiv})
    return {"title": flat(title[0]) if title else None, "authors": authors, "references": refs,
            "front_emails": sorted(emails), "glued_emails": glued}


def read_gz(path):
    return parse_html(gzip.decompress(path.read_bytes()))


def parse_citations(refs, timeout=300):
    """Split raw reference strings with GROBID. Links found in the HTML win over what it reads from text."""
    if not refs:
        return []
    r = requests.post(GROBID_CITATIONS, data={"citations": [x["raw"] for x in refs], "consolidateCitations": "0",
                                              "includeRawCitations": "1"},
                      headers={"Accept": "application/xml"}, timeout=timeout)
    r.raise_for_status()
    root = etree.fromstring(f"<r xmlns='{NS['t']}'>{r.text}</r>".encode(), etree.XMLParser(recover=True, huge_tree=True))
    parsed = [parse_reference(b) for b in root.findall(".//t:biblStruct", NS)]
    if len(parsed) != len(refs):  # alignment by position is the only link back to the HTML item
        raise ValueError(f"GROBID returned {len(parsed)} of {len(refs)} references")
    for out, ref in zip(parsed, refs):
        out["raw"] = out["raw"] or ref["raw"]
        out["doi"] = ref["doi"] or out["doi"]
        out["arxiv"] = ref["arxiv"] or out["arxiv"]
    return parsed
