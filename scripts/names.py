"""Person-name normalisation and compatibility.

Transliterates instead of stripping accents, so Vietnamese and CJK names survive:
"Đặng Văn Đức" -> "dang van duc", "王伟" -> "wang wei".
"""
import re

from unidecode import unidecode

SUFFIXES = {"jr", "sr", "ii", "iii", "iv"}


def tokens(name):
    """Lower-case ASCII tokens, without suffixes. Handles "Surname, Given" order."""
    text = unidecode(name or "")
    if "," in text:
        last, _, first = text.partition(",")
        text = f"{first} {last}"
    parts = re.findall(r"[a-z]+", text.lower().replace("'", "").replace("-", " "))
    return [t for t in parts if t not in SUFFIXES]


def block_key(name):
    """Blocking key: surname + first initial. Mentions are only compared inside a block."""
    t = tokens(name)
    if not t:
        return None
    return f"{t[-1]}|{t[0][0]}"


def is_initial_only(name):
    """True when every given name is a single letter ("W. Wang")."""
    t = tokens(name)
    return len(t) < 2 or all(len(x) == 1 for x in t[:-1])


def _given_compatible(a, b):
    """Given-name lists agree: full names equal, or one side is that name's initial."""
    for x, y in zip(a, b):
        if len(x) == 1 or len(y) == 1:
            if x[0] != y[0]:
                return False
        elif x != y:
            return False
    return True


def compatible(name_a, name_b):
    """Could these two strings name the same person?

    "W. Wang" fits "Wei Wang" and "Wenjie Wang", but "Wei Wang" does not fit "Wenjie Wang".
    Word order may differ when both names use the same full tokens ("Nguyen Van An" / "An Van Nguyen").
    """
    a, b = tokens(name_a), tokens(name_b)
    if not a or not b:
        return False
    if sorted(a) == sorted(b):
        return True
    if a[-1] != b[-1]:
        return False
    return _given_compatible(a[:-1], b[:-1])


def compatible_with_evidence(name_a, name_b):
    """Looser check, only for pairs that already share an email or an ORCID.

    Also accepts a dropped given name, so "Luna Dong" fits "Xin Luna Dong". Too risky on its own:
    "Wei Wang" and "Li Wei Wang" can be different people.
    """
    if compatible(name_a, name_b):
        return True
    a, b = set(tokens(name_a)), set(tokens(name_b))
    return len(a & b) >= 2 and (a <= b or b <= a)
