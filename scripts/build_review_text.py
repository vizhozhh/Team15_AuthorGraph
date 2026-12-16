"""Index checked full-text locations and exact contexts. Never promote a mention into a relation."""

from collections import Counter
from hashlib import sha256 as digest
import json
from pathlib import Path
import re, sys
from lxml import html
from pypdf import PdfReader

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from research_atlas.common import ROOT, normalise, read_jsonl, sha256, write_json
from research_atlas.aliases import variants
from fetch_review_alternates import ARXIV, PDF

CACHE = ROOT / "release-assets/review_cache"
OUT = ROOT / "data/reviewed"
DATA = ROOT / "data/focus3155"
CONTACT = re.compile(r"[\w.+-]+@[\w.-]+\.[a-zA-Z]{2,}")


def clean(text):
    return " ".join(text.split())


def parse(path):
    if path.suffix == ".pdf":
        doc = PdfReader(path)
        pages = [clean(re.sub(r"(?<=\w)-\s*\n(?=\w)", "", p.extract_text() or "")) for p in doc.pages]
        blocks = []
        for i, text in enumerate(pages, 1):
            if re.match(r"^references\b", text, re.I):
                break
            text = re.split(r"\bREFERENCES\s+\[?1", text)[0]
            if i > 1 and text:
                blocks.append((f"page={i}", f"Trang {i}", text))
        return pages[0], blocks, ""
    dom = html.fromstring(path.read_bytes(), parser=html.HTMLParser(encoding="utf-8", no_network=True))
    body = dom.xpath("//article")[0]
    head = clean((dom.findtext(".//title") or "") + " " + body.text_content()[:6000])
    keywords = body.xpath('.//*[contains(concat(" ",normalize-space(@class)," ")," ltx_keywords ")]')
    kw = clean(keywords[0].text_content()) if keywords else ""
    for node in body.xpath(
        './/script|.//style|.//nav|.//table|.//figure|.//*[contains(@class,"ltx_bibliography") or contains(@class,"ltx_abstract") or contains(@class,"ltx_note")]'
    ):
        node.drop_tree()
    blocks = []
    for p in body.xpath(".//section//p[@id]"):
        sec = next(p.iterancestors("section"))
        title = clean(" ".join(h.text_content() for h in sec.xpath("./h1|./h2|./h3|./h4|./h5|./h6")))
        if re.search(r"references|bibliography|acknowledg|related work", title, re.I):
            continue
        text = clean(p.text_content())
        if len(text) > 22:
            blocks.append(
                (
                    p.get("id"),
                    title if 0 < len(title) < 140 and not CONTACT.search(title) else sec.get("id", ""),
                    text,
                )
            )
    return head, blocks, kw


def matcher(span):
    terms = sorted(variants(span["kind"], span["name"]), key=len, reverse=True)
    return re.compile(
        r"(?<!\w)(?:"
        + "|".join(re.escape(t) if len(t) <= 3 else "(?i:" + re.escape(t) + ")" for t in terms)
        + r")(?!\w)"
    )


def locate(blocks, pair):
    method, target = map(matcher, pair["spans"])
    found = []
    for anchor, title, text in blocks:
        for sentence in re.finditer(r".+?(?:[.!?](?=\s+|$)|$)", text):
            line = sentence.group()
            if len(line) > 1300 or CONTACT.search(line):
                continue
            for m in method.finditer(line):
                for t in target.finditer(line):
                    if max(m.start(), t.start()) < min(m.end(), t.end()):
                        continue
                    words = list(re.finditer(r"\S+", line))
                    start = min(m.start(), t.start())
                    end = max(m.end(), t.end())
                    left = next(i for i, w in enumerate(words) if w.end() > start)
                    right = next(i for i, w in enumerate(words) if w.end() >= end)
                    if right - left >= 25:
                        continue
                    lo = min(max(0, len(words) - 25), max(0, left - (24 - right + left) // 2))
                    hi = min(len(words), lo + 25)
                    a = sentence.start() + words[lo].start()
                    b = sentence.start() + words[hi - 1].end()
                    quote = text[a:b]
                    if normalise(quote) in normalise(pair["quote"]):
                        continue
                    if m.group() not in quote or t.group() not in quote:
                        raise ValueError("Excerpt mismatch")
                    score = (
                        bool(re.search(r"experiment|evaluat|result|approach|method", title, re.I)),
                        bool(
                            re.search(r"\b(we|our|apply|using|propose|used|train|test|evaluate)\b", quote, re.I)
                        ),
                        len(words) <= 25,
                        -(right - left),
                    )
                    found.append(
                        (
                            score,
                            dict(
                                anchor=anchor,
                                section=title,
                                quote=quote,
                                start=a,
                                end=b,
                                method=m.group(),
                                target=t.group(),
                                block_sha256=digest(text.encode()).hexdigest(),
                            ),
                        )
                    )
    return max(found, key=lambda r: r[0])[1] if found else None


def build():
    from collections import defaultdict

    byline = defaultdict(list)
    for r in read_jsonl(DATA / "authorships.jsonl"):
        byline[r["paper_id"]].append(r)
    papers = {p["paperId"]: p for p in read_jsonl(DATA / "papers.jsonl")}
    pairs = {r["paper_id"]: r for r in read_jsonl(ROOT / "data/semantic/relations.jsonl")}
    votes = json.loads((OUT / "semantic_votes.json").read_text())["votes"]
    oa = json.loads((CACHE / "oa_locations.json").read_text())
    crosswalk = {
        k: v["url"].rsplit("/", 1)[1] for k, v in oa.items() if v["url"].startswith("https://arxiv.org/pdf/")
    }
    crosswalk.update({"paper:openalex:" + k: v for k, v in ARXIV.items()})
    folder = ROOT / "release-assets/fulltext_blocks"
    folder.mkdir(parents=True, exist_ok=True)
    result = {}
    failed = {}
    for pid, pair in pairs.items():
        code = crosswalk.get(pid, pid.split(":")[-1])
        f = CACHE / (code + ".meta.json")
        if not f.exists():
            failed[pid] = "no_open_copy"
            continue
        meta = json.loads(f.read_text())
        if meta["status"] != "fetched":
            failed[pid] = "download_failed"
            continue
        fmt = meta["format"]
        path = CACHE / (code + "." + fmt)
        url = meta["final_url"]
        if (
            sha256(path) != meta["sha256"]
            or code != meta["paper_id"]
            or url != PDF.get(code, f"https://arxiv.org/{fmt}/{code}")
        ):
            raise ValueError("Wrong document")
        head, blocks, raw = parse(path)
        if not blocks:
            raise ValueError("Empty body " + code)
        title = normalise(papers[pid]["title"])
        compact = lambda t: normalise(t).replace(" ", "")
        match = "title"
        if compact(title) not in compact(head):
            authors = [a["raw_name"] for a in byline[pid] if compact(a["raw_name"]) in compact(head)]
            overlap = set(title.split()) & set(normalise(head).split())
            if not pid.startswith("paper:arxiv:") or not authors or len(overlap) < 4:
                failed[pid] = "title_review"
                print("check", pid, title, len(authors), len(overlap))
                continue
            match = "arxiv_id_author_title_terms"
        item = dict(url=url, format=fmt, sha256=meta["sha256"], match=match, blocks=len(blocks))
        local = folder / (code + ".json")
        write_json(local, blocks)
        item["blocks_sha256"] = sha256(local)
        item["chars"] = sum(len(b[2]) for b in blocks)
        kw = re.sub(r"^\s*(?:key\s*words?|index terms)\s*[:—–-]?\s*", "", raw, flags=re.I)
        if len(kw) > 550 or CONTACT.search(kw):
            kw = raw = ""
        item["keyword_block"] = raw
        item["keywords"] = [k.strip().rstrip(".") for k in re.split("[,;•]", kw) if k.strip()]
        excerpt = locate(blocks, pair)
        if excerpt:
            excerpt["link"] = url + "#" + excerpt["anchor"]
            item["context"] = excerpt
        result[pid] = item
    previous = json.loads((OUT / "html_pilot.json").read_text())
    entries = {e["paper_id"]: e for e in previous["entries"]}
    for pid, item in result.items():
        if item["format"] == "html":
            entries[pid] = dict(
                paper_id=pid,
                url=item["url"],
                html_sha256=item["sha256"],
                blocks_sha256=item["blocks_sha256"],
                chars=item["chars"],
                keyword_block=item["keyword_block"],
                keywords=item["keywords"],
            )
    entries = list(entries.values())
    info = dict(
        focus_sha256=sha256(DATA / "manifest.json"),
        papers=len(entries),
        papers_with_keywords=sum(bool(r["keywords"]) for r in entries),
        keywords=sum(len(r["keywords"]) for r in entries),
        entries=entries,
    )
    stats = dict(
        reviewed=len(pairs),
        documents=len(result),
        formats=Counter(i["format"] for i in result.values()),
        matches=Counter(i["match"] for i in result.values()),
        missing=failed,
        by_verdict=Counter(votes[k]["ai_status"] for k in result),
        same_sentence=Counter(votes[k]["ai_status"] for k, r in result.items() if r.get("context")),
        html_total=len(entries),
        papers_with_keywords=info["papers_with_keywords"],
        keywords=info["keywords"],
    )
    print(stats)
    write_json(
        OUT / "contexts.json",
        dict(
            focus_sha256=info["focus_sha256"],
            relations_sha256=sha256(ROOT / "data/semantic/relations.jsonl"),
            documents=result,
        ),
    )
    write_json(ROOT / "reports/fulltext_review.json", stats)
    write_json(ROOT / "data/social/html_index.json", info)


if __name__ == "__main__":
    build()
