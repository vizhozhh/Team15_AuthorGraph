"""Email extraction from paper text and alignment to the paper's author list.

The arXiv/OpenAlex author list is the reference; the PDF is only evidence. An email is assigned
only when the assignment is unique: if two authors fit equally well, it stays unassigned.
"""
import re
from collections import Counter

import numpy as np
from scipy.optimize import linear_sum_assignment

from names import compatible, tokens

EMAIL_RE = re.compile(r"[A-Za-z0-9._%+\-]+@[A-Za-z0-9\-]+(?:\.[A-Za-z0-9\-]+)+")
GROUP_RE = re.compile(
    r"[\{\(\[]\s*([A-Za-z0-9._\-]+(?:\s*[,;|]\s*[A-Za-z0-9._\-]+)+)\s*[\}\)\]]\s*@\s*"
    r"([A-Za-z0-9\-]+(?:\.[A-Za-z0-9\-]+)+)")
ROLE_ACCOUNTS = {"info", "contact", "admin", "office", "support", "help", "team", "research", "secretary",
                 "dept", "department", "hello", "enquiries", "inquiries", "webmaster", "editor", "noreply"}
# Template text, never a real address: "firstname.lastname@telefonica.com"
PLACEHOLDER_RE = re.compile(r"^(?:first(?:name)?|last(?:name)?|given(?:name)?|sur(?:name)?|name|email|e-?mail|user(?:name)?"
                            r"|author|xxx+|yourname|someone)(?:[._\-](?:first(?:name)?|last(?:name)?|sur(?:name)?|name))?$", re.I)
MIN_SCORE = 0.5
MIN_MARGIN = 0.1


def extract_emails(text):
    """All emails in a text, with grouped forms like {a,b}@x.edu expanded."""
    found = set()
    for group, domain in GROUP_RE.findall(text):
        for user in re.split(r"\s*[,;|]\s*", group):
            found.add(f"{user.strip()}@{domain}".lower())
    # remove grouped forms first so "b}@x.edu" is not read as a plain address
    for m in EMAIL_RE.findall(GROUP_RE.sub(" ", text)):
        found.add(m.lower().rstrip("."))
    return found


def is_role_account(email):
    local = email.split("@")[0].lower()
    return local in ROLE_ACCOUNTS or bool(PLACEHOLDER_RE.match(local))


def usable(email):
    """GROBID and LaTeX can hand back broken addresses ("name@", "name@host."), so the shape is checked here too."""
    return bool(EMAIL_RE.fullmatch(email)) and not is_role_account(email)


def score(email, name):
    """How well an email's local part fits a person name, from 0 to 1."""
    local = re.sub(r"[^a-z]", "", email.split("@")[0].lower())
    t = tokens(name)
    if len(local) < 2 or not t:
        return 0.0
    last, first = t[-1], t[0]
    initials = "".join(x[0] for x in t)
    if local in (first + last, last + first, "".join(t)):
        return 1.0
    if local in (first[0] + last, last + first[0], first + last[0], last + first):
        return 0.9
    if local == last or (local == first and len(first) >= 3):
        return 0.8
    if local == initials and len(local) >= 2:
        return 0.7
    if len(last) >= 3 and last in local:
        return 0.65
    if len(first) >= 3 and first in local:
        return 0.55
    return 0.0


def align(emails, names):
    """Assign emails to author indices. Returns {email: author index}, unambiguous pairs only."""
    emails = sorted(e for e in emails if usable(e))
    if not emails or not names:
        return {}
    matrix = np.array([[score(e, n) for n in names] for e in emails])
    result = {}
    for row, col in zip(*linear_sum_assignment(-matrix)):
        best = matrix[row, col]
        if best < MIN_SCORE:
            continue
        others = np.delete(matrix[row], col)
        if others.size and best - others.max() < MIN_MARGIN:
            continue  # another author fits almost as well
        competitors = np.delete(matrix[:, col], row)
        if competitors.size and best - competitors.max() < MIN_MARGIN:
            continue  # another email fits this author almost as well
        result[emails[row]] = int(col)
    return result


def from_author_blocks(blocks, names, taken):
    """Emails the name cannot explain ("cmalbrec@" for Conrad Albrecht), from the author's own LaTeX block.

    Accepted only when the block has one person and one address, and no other block repeats that address, so
    a shared lab address stays out. taken is {author index: email} already assigned by align, which wins.
    Returns {author index: email}.
    """
    counts = Counter(e for b in blocks for e in b.get("emails", []))
    used = set(taken.values())
    result = {}
    for block in blocks:
        mails = [e for e in block.get("emails", []) if usable(e)]
        if not block.get("name") or len(mails) != 1 or counts[mails[0]] > 1 or mails[0] in used:
            continue
        fits = [i for i, name in enumerate(names) if compatible(name, block["name"])]
        if len(fits) == 1 and fits[0] not in taken and fits[0] not in result:
            result[fits[0]] = mails[0]
    return result
