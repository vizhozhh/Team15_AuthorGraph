"""A paper's full text, from its ar5iv page: the single source of emails, LaTeX ORCIDs and fallback references.

A paper without an ar5iv page has no full text.
"""
import json

from common import DATA

HTML_PARSED = DATA / "html_parsed"
EMPTY = {"authors": [], "references": [], "front_emails": []}


def load_fulltext(arxiv_id):
    """Returns the fields below, empty when the paper has no page."""
    path = HTML_PARSED / (arxiv_id.replace("/", "_") + ".json")
    page = json.loads(path.read_text(encoding="utf-8")) if path.exists() else EMPTY
    emails = set(page["front_emails"]) | {e for a in page["authors"] for e in a["emails"] if e}
    return {"has_html": path.exists(), "authors": page["authors"], "emails": emails, "references": page["references"]}
