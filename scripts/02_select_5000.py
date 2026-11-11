"""Phase 1b: filter candidates to the topic and select exactly 5000 papers.

Topic definition (fixed before labelling): the paper's main content or contribution is about
data mining / knowledge discovery / big data analytics / data science, or it was accepted at
KDD / IEEE BigData or another core data mining conference.

Tiers, in priority order:
  A_venue        accepted or published at KDD / IEEE BigData main conference
  A_dm_venue     same at ICDM, SDM, ECML-PKDD or PAKDD
  A_dm_journal   a data mining journal says it published the paper (DMKD, TKDD, SIGKDD Explorations...)
  B_title        topic phrase in the title + category allowlist
  B_title_other  topic phrase in the title, category outside the allowlist
  A_unconfirmed claims a venue, but no record of it exists although the paper is old enough to have one
  A_workshop     a workshop of any of those conferences (often off topic: placed after B_title)
  B_abstract     topic phrase at least twice in the abstract + category allowlist
  C_elsewhere    a record shows it was published at a venue outside the topic

The arXiv comment is only the authors' claim. data/venue_evidence.csv (from verify_venue.py) holds what
OpenAlex and Crossref recorded, and overrides that claim. Without the file every claim is taken as is, so
the order is: this script, verify_venue.py, this script again, 03_enrich_openalex.py, verify_venue.py.

Every selected paper must have an ar5iv page, the single source of full text: a paper that html_status.jsonl
records as having none leaves the pool, and the next in rank takes its place. So 04b_fetch_html.py and this
script alternate until all 5000 have a page.

Output: data/pool.jsonl, data/selected_5000.csv, results/phase_1.md
"""
import csv
import hashlib
import re
import sys
from collections import Counter

from common import DATA, RAW, RESULTS, read_jsonl, write_jsonl, write_text_atomic

TARGET = 5000
SEED = 20261031
ALLOWED_CATEGORIES = {"cs.DB", "cs.LG", "cs.IR", "cs.SI", "cs.DC", "cs.AI", "stat.ML"}
TIER_ORDER = ["A_venue", "A_dm_venue", "A_dm_journal", "B_title", "B_title_other", "A_unconfirmed", "A_workshop",
              "B_abstract", "C_elsewhere"]
HTML_STATUS = RAW / "html_status.jsonl"
EVIDENCE = DATA / "venue_evidence.csv"
CHECKED_TIERS = {"A_venue", "A_dm_venue"}
WEAK_VENUE_TIERS = {"A_unconfirmed", "A_workshop"}
# Proceedings of 2026 conferences are still appearing, so no record proves nothing for these papers
RECENT_YEAR = "2026"

TOPIC_RE = re.compile(r"\b(?:data[- ]mining|knowledge[- ]discovery|big[- ]data|data[- ]science)\b", re.I)
VENUE_RE = re.compile(
    r"\b(?:SIG)?KDD\b|\bKnowledge Discovery (?:and|&) Data Mining\b"
    # IEEE BigData only. Many other meetings are called "International Conference on Big Data, IoT and
    # Machine Learning" or "IEEE Big Data Congress", and those are not the venue named by the topic.
    r"|\bIEEE\s*Big\s*Data\b(?!\s*(?:Congress|Service|Security))"
    r"|\bIEEE\b[^;.]{0,40}\bConference on Big\s*Data\b(?!\s*(?:and|&|analytics|computing|mining|engineering"
    r"|management|science|technolog|intelligence|cloud|for\b|in\b|,\s*(?:iot|cloud|analytics|artificial|machine|small)))"
    r"|\bConference on Big\s*Data\s*\((?:IEEE\s*)?Big\s*Data\)", re.I)
# KDD as a dataset or a competition, not as the conference
NOT_VENUE_RE = re.compile(r"\bNSL[- ]?KDD\w*|\bKDD[- ]?Cup\w*(?:[- ]?\d{2,4})?|\bKDD[- ']?99\b|\bKDDCUP\w*"
                          r"|\b(?:IEEE )?Big ?Data Cup\b", re.I)
NOT_ACCEPTED_RE = re.compile(r"\bsubmitted\b|\bsubmission\b|\bunder review\b|\brejected\b|\bin review\b", re.I)
ACCEPTED_RE = re.compile(r"\baccepted\b|\bto appear\b|\bpublished\b|\bappears? in\b", re.I)
# Says something about another version or a future one, so "accepted" in it does not count for this paper
OTHER_VERSION_RE = re.compile(r"\b(?:earlier|previous) version\b|\bin preparation\b|\bportions of this work\b", re.I)
# Checked before VENUE_RE: PAKDD's full name also contains "Knowledge Discovery and Data Mining"
DM_VENUE_RE = re.compile(
    r"\bICDM\b|\bPAKDD\b|\bPacific[- ]Asia Conference\b|\bECML[- ]?PKDD\b|\bPKDD\b"
    r"|\bPrinciples and Practice of Knowledge Discovery\b"
    r"|\b(?:International|SIAM) Conference on Data Mining\b|\bSDM ?'?\d{2,4}\b", re.I)
# Also co-located symposiums, and the "Name@KDD" and "DLP-KDD" forms, which never say "workshop"
WORKSHOP_RE = re.compile(
    r"\bworkshops?\b|\bwksp\b|\bwshp\b|\bsymposium\b|\bDLP[- ]KDD\b"
    r"|\bco-?located\b|\bin conjunction with\b|\bconsortium\b"
    r"|[\w\-]+ ?@ ?(?:ACM )?(?:IEEE )?(?:SIG)?(?:KDD|ICDM|ECML|PKDD|PAKDD|SDM|BigData)\b", re.I)
# Case matters here: an acronym next to the conference is how workshops are written ("KDD MILETS 2026",
# "KDD 2026 SciSoc", "ICDM 2023:CXAI", "MLG 2020 at the ACM SIGKDD", "D2AI at IEEE ICDM", "Deep Learning Day").
# Not a workshop: main tracks ("KDD 2026 AI4Science", "KDD DB track", "KDD 2022 Health Day" is in the proceedings)
WORKSHOP_ACRONYM_RE = re.compile(
    r"(?<!Health )\bDay\b"
    r"|\b(?:(?:SIG)?KDD|ICDM|PAKDD|SDM)(?: ?'?\d{2,4})?[- :]+"
    r"(?!(?:ADS|ACM|IEEE|KDD|SIGKDD|PKDD|ICDM|PAKDD|SDM|ECML|SIAM|AI|DB|RT|DOI|LNCS)\b|AI4)"
    r"[A-Z][A-Za-z0-9]*[A-Z][A-Za-z0-9]*\b(?! [Tt]rack)"
    r"|\b[A-Z][A-Z0-9\-]{2,}(?: ?'?\d{2,4})?,?(?: at| with| as part of)(?: the)?(?: \d{4})?(?: ACM| IEEE)?"
    r" (?:SIG)?(?:KDD|ICDM|PAKDD|ECML|SDM)\b")
SEGMENT_RE = re.compile(r"[;\n]|(?<=[a-z0-9)])\.\s+")


def venue_status(comment, journal_ref):
    """Return 'main', 'dm', 'workshop' or None from the free-text arXiv comment and journal_ref."""
    found = set()
    for text, is_published in ((journal_ref, True), (comment, False)):
        for segment in SEGMENT_RE.split(text or ""):
            cleaned = NOT_VENUE_RE.sub(" ", segment)
            is_dm = DM_VENUE_RE.search(cleaned)
            if not is_dm and not VENUE_RE.search(cleaned):
                continue
            if not is_published and NOT_ACCEPTED_RE.search(cleaned) and not ACCEPTED_RE.search(cleaned):
                continue
            if OTHER_VERSION_RE.search(cleaned):
                continue
            found.add("dm" if is_dm else "main")
    # The whole text decides: "2021 IEEE Conference on Big Data" in journal_ref plus "accepted by the
    # CAS workshop" in the comment is a workshop paper, though each part alone looks different
    whole = f"{comment or ''} || {journal_ref or ''}"
    if found and (WORKSHOP_RE.search(whole) or WORKSHOP_ACRONYM_RE.search(whole)):
        return "workshop"
    for status in ("main", "dm"):
        if status in found:
            return status
    return None


def classify(paper):
    """Return (tier or None, number of topic phrases in title + abstract)."""
    title, abstract = paper["title"] or "", paper["abstract"] or ""
    in_title = len(TOPIC_RE.findall(title))
    in_abstract = len(TOPIC_RE.findall(abstract))
    mentions = in_title + in_abstract
    status = venue_status(paper.get("comment"), paper.get("journal_ref"))
    if status == "main":
        return "A_venue", mentions
    if status == "dm":
        return "A_dm_venue", mentions
    if status == "workshop":
        return "A_workshop", mentions
    if ALLOWED_CATEGORIES & set(paper["categories"]):
        if in_title:
            return "B_title", mentions
        if in_abstract >= 2:
            return "B_abstract", mentions
    elif in_title:
        return "B_title_other", mentions
    return None, mentions


def apply_evidence(paper, tier, kind):
    """Correct a venue tier with what OpenAlex and Crossref recorded. kind None means not checked."""
    if tier not in CHECKED_TIERS or kind in (None, "conference"):
        return tier
    if kind == "dm_journal":
        return "A_dm_journal"
    if kind == "workshop":
        return "A_workshop"
    if kind == "none" and paper["published"][:4] >= RECENT_YEAR:
        return tier
    if ALLOWED_CATEGORIES & set(paper["categories"]) and TOPIC_RE.search(paper["title"] or ""):
        return "B_title"
    return "A_unconfirmed" if kind == "none" else "C_elsewhere"


def load_evidence():
    if not EVIDENCE.exists():
        return {}
    with EVIDENCE.open(encoding="utf-8-sig") as f:
        return {row["arxiv_id"]: row["venue_kind"] for row in csv.DictReader(f)}


def rank_key(paper):
    tie = hashlib.sha256(f"{SEED}:{paper['arxiv_id']}".encode()).hexdigest()
    group = TIER_ORDER.index(paper["tier"])
    # An unconfirmed venue or a workshop alone says little: without a topic phrase these papers come last
    if paper["tier"] in WEAK_VENUE_TIERS and not paper["mentions"]:
        group = len(TIER_ORDER)
    return group, -paper["mentions"], tie


def write_csv(path, rows):
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["rank", "arxiv_id", "tier", "mentions", "year", "primary_category", "title"])
        for p in rows:
            w.writerow([p["rank"], p["arxiv_id"], p["tier"], p["mentions"], p["published"][:4],
                        p["primary_category"], p["title"]])
    tmp.replace(path)


def main():
    candidates = read_jsonl(DATA / "candidates.jsonl")
    evidence = load_evidence()
    no_page = {r["arxiv_id"] for r in read_jsonl(HTML_STATUS) if r["status"] == "no_html"} if HTML_STATUS.exists() else set()
    pool, rejected = [], 0
    for p in candidates:
        p["claim_tier"], p["mentions"] = classify(p)
        p["tier"] = apply_evidence(p, p["claim_tier"], evidence.get(p["arxiv_id"]))
        if p["tier"] and p["authors"] and p["arxiv_id"] not in no_page:
            pool.append(p)
        else:
            rejected += 1
    pool.sort(key=rank_key)
    for i, p in enumerate(pool, 1):
        p["rank"] = i
    write_jsonl(DATA / "pool.jsonl", pool)

    tiers = Counter(p["tier"] for p in pool)
    if len(pool) < TARGET:
        print(f"STOP: pool has only {len(pool)} papers, fewer than {TARGET}. Tiers: {dict(tiers)}")
        sys.exit(1)

    selected, reserve = pool[:TARGET], pool[TARGET:]
    write_csv(DATA / "selected_5000.csv", selected)

    sel_tiers = Counter(p["tier"] for p in selected)
    years = Counter(p["published"][:4] for p in selected)
    moved = Counter((p["claim_tier"], p["tier"]) for p in pool if p["claim_tier"] != p["tier"])
    lines = [
        "# Phase 1: thu thập và chọn 5000 bài", "",
        f"- Ứng viên từ arXiv API: {len(candidates)}",
        f"- Bị loại khi lọc chủ đề hoặc vì không có trang ar5iv: {rejected} (không có trang: {len(no_page)})",
        f"- Pool sau lọc: {len(pool)}",
        f"- Được chọn: {len(selected)}; hàng đợi dự phòng: {len(reserve)}",
        f"- Seed tie-break: {SEED}",
        "- Thêm tier A_dm_venue (ICDM, SDM, ECML-PKDD, PAKDD) vì soát sơ bộ cho thấy B_abstract khoảng một nửa "
        "chỉ nhắc cụm từ ở câu mở đầu, khó đạt 90% (đánh giá chỉnh luật, chưa phải nhãn chính thức)", "",
        "| Tier | Trong pool | Được chọn |", "|---|---|---|",
        *[f"| {t} | {tiers[t]} | {sel_tiers[t]} |" for t in TIER_ORDER], "",
        "| Năm | Số bài được chọn |", "|---|---|",
        *[f"| {y} | {years[y]} |" for y in sorted(years)], "",
        "Đổi tier theo bản ghi của OpenAlex và Crossref (`data/venue_evidence.csv`):", "",
        "| Tier theo comment arXiv | Tier sau kiểm tra | Số bài |", "|---|---|---|",
        *[f"| {a} | {b} | {n} |" for (a, b), n in moved.most_common()], "",
    ]
    write_text_atomic(RESULTS / "phase_1.md", "\n".join(lines))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
