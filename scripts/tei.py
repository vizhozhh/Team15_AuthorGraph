"""Read one reference from the TEI that GROBID returns."""
import re

from lxml import etree

NS = {"t": "http://www.tei-c.org/ns/1.0"}
ARXIV_ID_RE = re.compile(r"(\d{4}\.\d{4,5}|[a-z\-]+(?:\.[A-Z]{2})?/\d{7})", re.I)


def _text(node):
    return " ".join("".join(node.itertext()).split()) if node is not None else None


def person_name(pers):
    if pers is None:
        return None
    parts = [_text(f) for f in pers.findall("t:forename", NS)] + [_text(pers.find("t:surname", NS))]
    name = " ".join(p for p in parts if p)
    return name or None



def parse_reference(bibl):
    analytic, monogr = bibl.find("t:analytic", NS), bibl.find("t:monogr", NS)
    title = _text(analytic.find("t:title", NS)) if analytic is not None else None
    title = title or (_text(monogr.find("t:title", NS)) if monogr is not None else None)
    source = analytic if analytic is not None and analytic.findall("t:author", NS) else monogr
    authors = []
    if source is not None:
        authors = [n for n in (person_name(a.find("t:persName", NS)) for a in source.findall("t:author", NS)) if n]
    date = bibl.find(".//t:imprint/t:date[@type='published']", NS)
    year = None
    if date is not None and date.get("when"):
        m = re.match(r"\d{4}", date.get("when"))
        year = int(m.group()) if m else None
    doi = _text(bibl.find(".//t:idno[@type='DOI']", NS))
    arxiv = _text(bibl.find(".//t:idno[@type='arXiv']", NS))
    raw = _text(bibl.find("t:note[@type='raw_reference']", NS))
    if arxiv:
        m = ARXIV_ID_RE.search(arxiv)
        arxiv = m.group(1) if m else None
    return {"title": title, "authors": authors, "year": year, "doi": doi.lower() if doi else None,
            "arxiv": arxiv, "raw": raw}
