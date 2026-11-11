"""Check venue claims with sources independent of the arXiv comment field.

A tier A paper is selected because its arXiv comment or journal_ref names a venue. This checks the
claim against OpenAlex first, then the Crossref API (public pool: 1 request per second, cached,
resumable). DBLP was the first choice, but its API now sits behind an anti-bot wall.

A record counts only if its title fits ours and it shares a word of an author's name. Its venue name
gives one of these kinds, and 02_select_5000.py acts on them:
  conference  the main conference (KDD, IEEE BigData, ICDM, SDM, ECML-PKDD, PAKDD)
  dm_journal  a data mining journal, including the ECML-PKDD journal track
  workshop    a workshop of one of those conferences
  other       a venue outside the topic
  none        no record names a venue

Output: data/raw/crossref_venue.jsonl, data/venue_evidence.csv, data/venue_confirmed.csv,
        results/venue_check.md
"""
import csv
import json
import re
import sys
import time
from collections import Counter

import requests
from rapidfuzz import fuzz
from unidecode import unidecode

from common import DATA, RAW, RESULTS, read_jsonl, write_text_atomic
from names import tokens

CROSSREF = "https://api.crossref.org/works"
CACHE = RAW / "crossref_venue.jsonl"
HEADERS = {"User-Agent": "author-graph-study/1.0"}
DELAY = 1.1
TITLE_MIN = 92
CHECKED_TIERS = {"A_venue", "A_dm_venue"}
# Exact on purpose: "IEEE Conference on Big Data Security on Cloud", "Data Mining and Big Data", "Industrial
# Conference on Data Mining" and "6th International Conference on Data Mining" are other meetings
CONFERENCE_RE = re.compile(
    r"knowledge discovery (and|&|&amp;) data mining|sigkdd (international )?conference|\bkdd\b(?! ?cup)"
    r"|\bieee\b[^;]*\bconference on big ?data( \(big ?data\))?\s*$|^ieee big ?data$"
    r"|\b(ieee|siam)\b[^;]*\bconference on data mining\b|^(\d{4} )?international conference on data mining( \(icdm\))?\s*$"
    r"|\bicdm\b|\bpkdd\b|\bpakdd\b|\becml\b|\bsdm\b|pacific[- ]asia conference"
    r"|principles and practice of knowledge discovery|knowledge discovery in databases"
    r"|european conference on machine learning"
    # The PAKDD proceedings carry this title since 2025
    r"|^data science: foundations and applications", re.I)
DM_JOURNAL_RE = re.compile(
    r"^data mining and knowledge discovery$|transactions on knowledge discovery from data|sigkdd explorations", re.I)
WORKSHOP_RE = re.compile(r"\bworkshops?\b|\bicdmw\b", re.I)
ECML_RE = re.compile(r"\becml\b|\bpkdd\b", re.I)


def venue_kind(names, paper):
    """(kind, name) for venue names of one source. A workshop wins: its Crossref record can also carry
    the name of the parent conference. kind None means no name was recognised."""
    names = [n for n in names if n]
    for test, kind in ((WORKSHOP_RE, "workshop"), (CONFERENCE_RE, "conference"), (DM_JOURNAL_RE, "dm_journal")):
        hit = next((n for n in names if test.search(n)), None)
        if hit:
            return kind, hit
    # "Machine Learning" is too generic alone, but it is the ECML-PKDD journal track when the paper says so
    if any(n.strip().lower() == "machine learning" for n in names) and ECML_RE.search(
            f"{paper.get('comment') or ''} {paper.get('journal_ref') or ''}"):
        return "dm_journal", "Machine Learning"
    return None, ""


def norm(text):
    return " ".join(re.findall(r"[a-z0-9]+", unidecode(text or "").lower()))


def same_title(ours, theirs):
    """Equal titles, or theirs is ours cut at the colon ("GCC" for "GCC: Graph Contrastive...")."""
    a, b = norm(ours), norm(theirs)
    if not a or not b:
        return False
    return fuzz.ratio(a, b) >= TITLE_MIN or (len(b) >= 3 and a.startswith(b + " ") and ":" in ours[:len(theirs) + 2])


def shares_author(paper, names):
    words = lambda items: {t for n in items if n for t in tokens(n) if len(t) >= 3}
    return bool(words(a["name"] for a in paper["authors"]) & words(names))


def openalex_names(work):
    return [(loc.get("source") or {}).get("display_name") for loc in (work or {}).get("locations") or []]


def crossref_lookup(paper):
    """Return venue names of Crossref records that are this paper. (venues, request succeeded)"""
    params = {"query.bibliographic": paper["title"][:300], "rows": 5,
              "select": "title,container-title,event,type,DOI,author"}
    for attempt in range(8):
        try:
            r = requests.get(CROSSREF, params=params, headers=HEADERS, timeout=60)
            if r.status_code == 200:
                venues = []
                for item in r.json()["message"]["items"]:
                    title = (item.get("title") or [""])[0]
                    names = [f"{a.get('given', '')} {a.get('family', '')}" for a in item.get("author") or []]
                    if same_title(paper["title"], title) and shares_author(paper, names):
                        event = item.get("event") or {}
                        venues += [v for v in [*(item.get("container-title") or []), event.get("name"), event.get("acronym")] if v]
                return list(dict.fromkeys(venues)), True
            wait = int(r.headers.get("Retry-After", 30 * (attempt + 1)))
            print(f"  status {r.status_code}, waiting {wait}s", file=sys.stderr, flush=True)
            time.sleep(wait)
        except (requests.RequestException, ValueError) as ex:
            print(f"  {type(ex).__name__}", file=sys.stderr, flush=True)
            time.sleep(15 * (attempt + 1))
    return [], False


def main():
    with (DATA / "selected_5000.csv").open(encoding="utf-8-sig") as f:
        selected = {r["arxiv_id"] for r in csv.DictReader(f)}
    pool = read_jsonl(DATA / "pool.jsonl")
    works = {r["arxiv_id"]: r["work"] for r in read_jsonl(RAW / "openalex_works.jsonl")}
    cache = {r["arxiv_id"]: r for r in read_jsonl(CACHE)} if CACHE.exists() else {}

    # Every claimed main venue, selected or not: a paper moved out by this check must stay out on the next run
    checked = [p for p in pool if p["claim_tier"] in CHECKED_TIERS or
               (p["arxiv_id"] in selected and p["claim_tier"].startswith("A_"))]
    todo = [p for p in checked if not venue_kind(openalex_names(works.get(p["arxiv_id"])), p)[0]
            and p["arxiv_id"] not in cache]
    print(f"{len(todo)} papers to check on Crossref", flush=True)
    with CACHE.open("a", encoding="utf-8") as log:
        for i, p in enumerate(todo, 1):
            venues, ok = crossref_lookup(p)
            if ok:
                row = {"arxiv_id": p["arxiv_id"], "venues": venues}
                cache[p["arxiv_id"]] = row
                log.write(json.dumps(row, ensure_ascii=False) + "\n")
                log.flush()
            if i % 100 == 0:
                print(f"{i}/{len(todo)}", flush=True)
            time.sleep(DELAY)

    evidence = {}
    for p in checked:
        aid = p["arxiv_id"]
        kind, name = venue_kind(openalex_names(works.get(aid)), p)
        source = "openalex" if kind else "no"
        if not kind:
            venues = (cache.get(aid) or {}).get("venues", [])
            kind, name = venue_kind(venues, p)
            if kind:
                source = "crossref"
            elif venues:
                kind, name = "other", "; ".join(venues[:3])
            else:
                kind = "none"
        evidence[aid] = {"arxiv_id": aid, "claim_tier": p["claim_tier"], "venue_kind": kind, "source": source,
                         "venue_name": name}
    with (DATA / "venue_evidence.csv").open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=["arxiv_id", "claim_tier", "venue_kind", "source", "venue_name"])
        w.writeheader()
        w.writerows(evidence.values())

    rows = []
    for p in pool:
        if p["arxiv_id"] not in selected:
            continue
        e = evidence.get(p["arxiv_id"], {})
        kind = e.get("venue_kind", "")
        fits = {"A_venue": "conference", "A_dm_venue": "conference", "A_dm_journal": "dm_journal",
                "A_workshop": "workshop"}.get(p["tier"])
        confirmed = "not_applicable" if not fits else e["source"] if kind == fits else "no"
        rows.append({"arxiv_id": p["arxiv_id"], "tier": p["tier"], "year": p["published"][:4],
                     "venue_confirmed": confirmed, "venue_kind": kind, "detail": e.get("venue_name", "")})
    with (DATA / "venue_confirmed.csv").open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    kinds = Counter((e["claim_tier"], e["venue_kind"]) for e in evidence.values())
    final = Counter((r["tier"], r["venue_confirmed"]) for r in rows)
    missing = Counter(r["year"] for r in rows if r["venue_confirmed"] == "no")
    names = ["conference", "dm_journal", "workshop", "other", "none"]
    lines = ["# Xác nhận venue bằng nguồn độc lập", "",
             "Mọi bài có comment arXiv nêu venue, so với bản ghi của OpenAlex và Crossref:", "",
             "| Theo comment | " + " | ".join(names) + " |", "|---|---|---|---|---|---|",
             *[f"| {t} | " + " | ".join(str(kinds[(t, k)]) for k in names) + " |"
               for t in sorted({t for t, _ in kinds})], "",
             "Trong bộ 5000 bài:", "",
             "| Tier | OpenAlex | Crossref | Chưa xác nhận |", "|---|---|---|---|",
             *[f"| {t} | {final[(t, 'openalex')]} | {final[(t, 'crossref')]} | {final[(t, 'no')]} |"
               for t in sorted({t for t, c in final if c != "not_applicable"})], "",
             f"- Chưa xác nhận theo năm: {dict(sorted(missing.items()))}", ""]
    write_text_atomic(RESULTS / "venue_check.md", "\n".join(lines))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
