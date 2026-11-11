"""Check the exported dataset. Blocking errors make the script exit non-zero; warnings are reported.

Output: results/dataset_validation.md
"""
import csv
import re
import sys
from collections import Counter, defaultdict

from common import DATA, RESULTS, iter_records, write_text_atomic
from emails import EMAIL_RE, is_role_account
from names import compatible_with_evidence

OUT = DATA / "dataset"
ORCID_RE = re.compile(r"^\d{4}-\d{4}-\d{4}-\d{3}[\dX]$")
DOI_RE = re.compile(r"^10\.\d{4,9}/\S+$")
TOPIC_RE = re.compile(r"\b(?:data[- ]mining|knowledge[- ]discovery|big[- ]data|data[- ]science)\b", re.I)
VENUE_TIERS = {"A_venue", "A_dm_venue", "A_dm_journal", "A_workshop"}
TARGET = 5000


def orcid_checksum_ok(orcid):
    """ISO 7064 11,2 check digit used by ORCID."""
    digits = orcid.replace("-", "")
    total = 0
    for ch in digits[:-1]:
        total = (total + int(ch)) * 2
    check = (12 - total % 11) % 11
    return digits[-1] == ("X" if check == 10 else str(check))


def read(name):
    with (OUT / name).open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def stream(name):
    with (OUT / name).open(encoding="utf-8-sig") as f:
        yield from csv.DictReader(f)


def check(papers, authors_csv, authorships_csv, references_csv, ref_authors_csv):
    """Return (errors, warnings), each a Counter of problem -> count, plus example strings.

    papers, references_csv and ref_authors_csv may be generators: each is read once, as they do not fit in memory.
    """
    errors, warnings, examples = Counter(), Counter(), defaultdict(list)

    def problem(bag, name, example=None):
        bag[name] += 1
        if example and len(examples[name]) < 5:
            examples[name].append(str(example))

    ids = Counter()
    n_authors = n_references = n_ref_authors = 0
    known_authors = {a["author_id"] for a in authors_csv}
    person_names = defaultdict(set)
    for p in papers:
        aid = p["arxiv_id"]
        ids[aid] += 1
        n_authors += len(p["authors"])
        n_references += len(p["references"])
        n_ref_authors += len(p["ref_authors"])
        if not (p["title"] or "").strip():
            problem(errors, "thiếu tiêu đề", aid)
        if not (p["abstract"] or "").strip():
            problem(errors, "thiếu abstract", aid)
        if not p["authors"]:
            problem(errors, "không có tác giả", aid)
        if not 2015 <= p["year"] <= 2026:
            problem(errors, "năm ngoài 2015–2026", aid)
        on_topic = TOPIC_RE.search(p["title"] or "") or TOPIC_RE.search(p["abstract"] or "")
        if not on_topic and p["tier"] not in VENUE_TIERS:
            problem(errors, "không có cụm từ chủ đề, cũng không có venue", aid)
        if p["doi"] and not DOI_RE.match(p["doi"]):
            problem(warnings, "DOI sai định dạng", p["doi"])
        if p["tier"] in VENUE_TIERS and p.get("venue_confirmed") == "no":
            problem(warnings, "venue chưa được nguồn độc lập xác nhận")
        seen_in_paper = set()
        for a in p["authors"]:
            if not a["author_id"] or a["author_id"] not in known_authors:
                problem(errors, "tác giả không có author_id hợp lệ", aid)
            if a["author_id"] in seen_in_paper:
                problem(errors, "hai lượt của một bài cùng author_id", aid)
            seen_in_paper.add(a["author_id"])
            person_names[a["author_id"]].add(a["name"])
            if a["orcid"]:
                if not ORCID_RE.match(a["orcid"]):
                    problem(errors, "ORCID sai định dạng", a["orcid"])
                elif not orcid_checksum_ok(a["orcid"]):
                    problem(warnings, "ORCID sai số kiểm tra", a["orcid"])
            if a["email"]:
                if not EMAIL_RE.fullmatch(a["email"]):
                    problem(errors, "email sai định dạng")
                elif is_role_account(a["email"]):
                    problem(errors, "email vai trò (info@, contact@...)")

    if sum(ids.values()) != TARGET:
        problem(errors, f"số bài khác {TARGET}", sum(ids.values()))
    for aid, n in ids.items():
        if n > 1:
            problem(errors, "arxiv_id trùng", aid)

    for author, names in person_names.items():
        names = sorted(names)
        for i, x in enumerate(names):
            for y in names[i + 1:]:
                if not compatible_with_evidence(x, y):
                    problem(errors, "tên không tương thích trong một author_id", f"{x} / {y}")

    email_owner = defaultdict(set)
    for a in authors_csv:
        for email in filter(None, a["emails"].split(";")):
            email_owner[email].add(a["author_id"])
    shared = sum(1 for owners in email_owner.values() if len(owners) > 1)
    if shared:
        problem(warnings, f"email thuộc nhiều tác giả (email chung, hoặc đã từ chối gộp): {shared} email")

    multi = [a for a in authors_csv if len(list(filter(None, a["orcids"].split(";")))) > 1]
    unflagged = [a for a in multi if "multi_orcid" not in a["flags"]]
    if unflagged:
        problem(errors, "có nhiều ORCID nhưng không có cờ multi_orcid", unflagged[0]["author_id"])

    def expect(name, real, expected):
        if real != expected:
            problem(errors, f"số dòng {name} ({real}) khác JSON ({expected})")

    expect("authorships.csv", len(authorships_csv), n_authors)
    expect("references.csv", sum(1 for _ in references_csv), n_references)
    used = {r["author_id"] for r in authorships_csv}
    if used - known_authors:
        problem(errors, "authorships.csv có author_id không có trong authors.csv", next(iter(used - known_authors)))
    if known_authors - used:
        problem(errors, "authors.csv có author_id không dùng ở bài nào")
    missing_ref_author, rows = set(), 0
    for r in ref_authors_csv:
        rows += 1
        if r["author_id"] and r["author_id"] not in known_authors:
            missing_ref_author.add(r["author_id"])
    expect("ref_authors.csv", rows, n_ref_authors)
    if missing_ref_author:
        problem(errors, "ref_authors.csv có author_id không có trong authors.csv", next(iter(missing_ref_author)))
    return errors, warnings, examples


def main():
    errors, warnings, examples = check(iter_records(OUT / "papers_5000.json"), read("authors.csv"), read("authorships.csv"),
                                       stream("references.csv"), stream("ref_authors.csv"))
    lines = ["# Kiểm tra bộ dữ liệu", "",
             f"- **Lỗi chặn: {sum(errors.values())}**", f"- Cảnh báo: {sum(warnings.values())}", ""]
    for title, bag in (("Lỗi chặn", errors), ("Cảnh báo", warnings)):
        lines += [f"## {title}", ""]
        lines += [f"- {k}: {v}" + (f" (ví dụ: {', '.join(examples[k])})" if examples[k] else "") for k, v in bag.most_common()] or ["- Không có"]
        lines.append("")
    write_text_atomic(RESULTS / "dataset_validation.md", "\n".join(lines))
    print("\n".join(lines))
    if errors:
        sys.exit(1)


if __name__ == "__main__":
    main()
