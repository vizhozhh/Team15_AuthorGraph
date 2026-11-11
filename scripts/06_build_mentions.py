"""Phase 4: build the mention table, one row per author slot of each of the 5000 selected papers.

arXiv is the reference for title, abstract, authors and year. Full text is optional (ar5iv HTML, see
fulltext.py): without it, the email stays empty. OpenAlex and full-text records are attached by name, never by
position, because sources disagree on order and count.

An ORCID the authors wrote in their LaTeX source (tex_orcid) ranks with the one printed in the paper's metadata
(raw_orcid), above the one OpenAlex assigned. It also comes from outside OpenAlex, so eval_identity.py uses it
as an answer key.

An OpenAlex record is used only if its title fits the arXiv title (OpenAlex sometimes cuts titles at
the colon, so "PTE" fits "PTE: Predictive Text Embedding...") and at least one word of an author's
name is shared; word order varies ("Sein Minn" / "Minn Sein"). Otherwise it is dropped and the paper
is flagged `openalex_rejected`.

Output: data/papers.parquet, data/mentions.parquet,
        data/eval_items/email_alignment.jsonl, results/phase_4.md
"""
import csv
import json
import re

import numpy as np
import pandas as pd
from rapidfuzz import fuzz
from scipy.optimize import linear_sum_assignment
from unidecode import unidecode

from common import DATA, RAW, RESULTS, read_jsonl, write_jsonl, write_text_atomic
from emails import align, from_author_blocks
from fulltext import load_fulltext
from names import compatible, tokens
from validate_dataset import orcid_checksum_ok

MIN_NAME_SCORE = 0.8
MIN_TITLE_PARTIAL = 90
ORCID_RE = re.compile(r"\d{4}-\d{4}-\d{4}-\d{3}[\dX]", re.I)
# The examples in ORCID's documentation, which LaTeX templates copy
EXAMPLE_ORCIDS = {"0000-0002-1825-0097", "0000-0001-5109-3700", "0000-0002-1694-233X"}


def short_id(url):
    return url.rsplit("/", 1)[-1] if url else None


def clean_orcid(text):
    m = ORCID_RE.search(text or "")
    return m.group().upper() if m else None


def role(position, n):
    if n == 1:
        return "sole_author"
    return "first_author" if position == 0 else "last_author" if position == n - 1 else "coauthor"


def name_score(a, b):
    if compatible(a, b):
        return 1.0
    return fuzz.token_sort_ratio(" ".join(tokens(a)), " ".join(tokens(b))) / 100


def match_names(reference, others):
    """Assign items of `others` to reference names. Returns {reference index: other index}."""
    if not reference or not others:
        return {}
    matrix = np.array([[name_score(r, o) if o else 0.0 for o in others] for r in reference])
    pairs = linear_sum_assignment(-matrix)
    return {int(r): int(o) for r, o in zip(*pairs) if matrix[r, o] >= MIN_NAME_SCORE}


def authorship_name(authorship):
    return (authorship.get("author") or {}).get("display_name") or authorship.get("raw_author_name")


def openalex_accepted(paper, work):
    """Is this OpenAlex record really the arXiv paper?"""
    if not work:
        return False
    a = unidecode(paper["title"] or "").lower()
    b = unidecode(work.get("title") or "").lower()
    if not b or fuzz.partial_ratio(a, b) < MIN_TITLE_PARTIAL:
        return False
    words = lambda names: {t for n in names if n for t in tokens(n) if len(t) >= 3}
    ours = words(x["name"] for x in paper["authors"])
    theirs = words(map(authorship_name, work.get("authorships") or []))
    return bool(ours & theirs)


def openalex_fields(authorship):
    author = authorship.get("author") or {}
    raw = clean_orcid(authorship.get("raw_orcid"))
    assigned = clean_orcid(author.get("orcid"))
    return {
        "oa_id": short_id(author.get("id")),
        "orcid": raw or assigned,
        "orcid_source": "raw" if raw else "openalex" if assigned else None,
        "raw_orcid": raw,
        "assigned_orcid": assigned,
        "observed_orcids": ";".join(sorted(filter(None, map(clean_orcid, author.get("observed_orcids") or [])))),
        "oa_name": author.get("display_name"),
        "is_corresponding": bool(authorship.get("is_corresponding")),
        "institutions": [{"ror": short_id(i.get("ror")), "name": i.get("display_name"),
                          "country": i.get("country_code"), "type": i.get("type")}
                         for i in authorship.get("institutions") or [] if i.get("ror")],
        "oa_raw_affiliations": authorship.get("raw_affiliation_strings") or [],
    }


def tex_orcid_of(block, name):
    """The ORCID in an author's LaTeX block, when the block is clearly this person's and the number is valid."""
    orcids = block.get("orcids") or []
    if len(orcids) != 1 or not block.get("name") or not compatible(name, block["name"]):
        return None
    orcid = orcids[0].upper()
    return orcid if orcid not in EXAMPLE_ORCIDS and orcid_checksum_ok(orcid) else None


def build_paper(paper, work, text):
    names = [a["name"] for a in paper["authors"]]
    authorships = (work or {}).get("authorships") or []
    oa_map = match_names(names, [authorship_name(a) for a in authorships])
    text_map = match_names(names, [a["name"] for a in text["authors"]])
    assigned = {i: e for e, i in align(text["emails"], names).items()}
    by_block = from_author_blocks(text["authors"], names, assigned)

    rows = []
    for i, name in enumerate(names):
        oa = openalex_fields(authorships[oa_map[i]]) if i in oa_map else {}
        block = text["authors"][text_map[i]] if i in text_map else {}
        raw, tex = oa.get("raw_orcid"), tex_orcid_of(block, name)
        email = assigned.get(i) or by_block.get(i)
        rows.append({
            "mention_id": f"{paper['arxiv_id']}#{i}",
            "arxiv_id": paper["arxiv_id"],
            "position": i,
            "n_authors": len(names),
            "role": role(i, len(names)),
            "year": int(paper["published"][:4]),
            "name": name,
            "email": email,
            "email_method": None if not email else "name_fit" if i in assigned else "author_block",
            "oa_id": oa.get("oa_id"),
            "orcid": raw or tex or oa.get("assigned_orcid"),
            "orcid_source": "raw" if raw else "tex" if tex else oa.get("orcid_source"),
            "raw_orcid": raw,
            "tex_orcid": tex,
            "assigned_orcid": oa.get("assigned_orcid"),
            "observed_orcids": oa.get("observed_orcids") or None,
            "oa_name": oa.get("oa_name"),
            "is_corresponding": oa.get("is_corresponding", False),
            "institutions": json.dumps(oa.get("institutions", []), ensure_ascii=False),
            "raw_affiliations": json.dumps(
                list(dict.fromkeys(oa.get("oa_raw_affiliations", [])
                                   + [x["raw"] for x in block.get("affiliations", []) if x["raw"]]
                                   + [x for x in paper["authors"][i]["affiliations"] if x])), ensure_ascii=False),
        })
    return rows, {**assigned, **by_block}


def main():
    with (DATA / "selected_5000.csv").open(encoding="utf-8-sig") as f:
        selected = {r["arxiv_id"] for r in csv.DictReader(f)}
    final = sorted((p for p in read_jsonl(DATA / "pool.jsonl") if p["arxiv_id"] in selected), key=lambda p: p["rank"])
    works = {r["arxiv_id"]: r["work"] for r in read_jsonl(RAW / "openalex_works.jsonl")}

    mentions, papers, eval_items = [], [], []
    rejected = []
    for n, p in enumerate(final, 1):
        aid = p["arxiv_id"]
        work = works.get(aid)
        accepted = openalex_accepted(p, work)
        if work and not accepted:
            rejected.append({"arxiv_id": aid, "arxiv_title": p["title"], "openalex_title": work.get("title")})
        text = load_fulltext(aid)
        rows, assigned = build_paper(p, work if accepted else None, text)
        mentions += rows
        names = [a["name"] for a in p["authors"]]
        for i, email in assigned.items():
            eval_items.append({"id": f"{aid}|{email}", "url": f"https://arxiv.org/pdf/{aid}",
                               "assigned_author": names[i], "all_authors": "; ".join(names), "email": email,
                               "question": "Email này đúng là của tác giả được gán? (1 = đúng, 0 = sai)"})
        papers.append({"arxiv_id": aid, "rank": p["rank"], "tier": p["tier"], "mentions_of_topic": p["mentions"],
                       "year": int(p["published"][:4]), "published": p["published"][:10], "title": p["title"],
                       "abstract": p["abstract"], "primary_category": p["primary_category"],
                       "categories": " ".join(p["categories"]), "comment": p.get("comment"),
                       "journal_ref": p.get("journal_ref"), "doi": p.get("doi"), "url": p["url"],
                       "n_authors": len(names), "has_openalex": accepted,
                       "openalex_rejected": bool(work and not accepted),
                       "has_html": text["has_html"], "openalex_id": short_id((work or {}).get("id")) if accepted else None})
        if n % 500 == 0:
            print(f"{n}/{len(final)}", flush=True)

    m = pd.DataFrame(mentions)
    papers_df = pd.DataFrame(papers)
    m.to_parquet(DATA / "mentions.parquet", index=False)
    papers_df.to_parquet(DATA / "papers.parquet", index=False)
    write_jsonl(DATA / "eval_items" / "email_alignment.jsonl", eval_items)
    write_jsonl(DATA / "eval_items" / "openalex_rejected.jsonl", rejected)

    rate = lambda col: m[col].notna().mean()
    lines = [
        "# Phase 4: bảng tác giả theo từng bài", "",
        f"- Bài: {len(final)}; có HTML: {papers_df['has_html'].sum()}; có OpenAlex được chấp nhận: {papers_df['has_openalex'].sum()}",
        f"- OpenAlex bị bác vì tiêu đề hoặc tác giả không khớp: {len(rejected)} (xem `data/eval_items/openalex_rejected.jsonl`)",
        f"- Lượt tác giả: {len(m)}",
        f"- Có ORCID: {rate('orcid'):.1%} (ghi trên bài: {rate('raw_orcid'):.1%}; ghi trong LaTeX: {rate('tex_orcid'):.1%})",
        f"- Có email đã ghép: {rate('email'):.1%} (theo tên: {(m['email_method'] == 'name_fit').mean():.1%}; "
        f"theo khối tác giả: {(m['email_method'] == 'author_block').mean():.1%})",
        f"- Có ID OpenAlex: {rate('oa_id'):.1%}",
        f"- Có cơ quan ROR từ OpenAlex: {(m['institutions'] != '[]').mean():.1%}",
        f"- Có chuỗi cơ quan gốc: {(m['raw_affiliations'] != '[]').mean():.1%}", "",
    ]
    write_text_atomic(RESULTS / "phase_4.md", "\n".join(lines))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
