"""Phase 6b: the keywords authors wrote in their own paper, from its ar5iv page.

LaTeX templates mark them (class ltx_keywords). Other papers only have a "Keywords: a, b, c" line in the text,
which is accepted when it reads as a list. A paper with neither has no author keywords: nothing is guessed.

Normalised so that the same term matches across papers: lower case, no "(GNN)" part, no hyphen, last word
singular, common abbreviations written out.

Output: data/author_keywords.parquet, results/phase_6_author_keywords.md
"""
import csv
import gzip
import re
from collections import Counter
from concurrent.futures import ProcessPoolExecutor

import pandas as pd
from lxml import html

from common import DATA, RESULTS, write_text_atomic

HTML_DIR = DATA / "html"
FRONT_CHARS = 12000
MAX_WORDS = 6
MIN_ITEMS_IN_TEXT = 2
HEAD_RE = re.compile(r"^(?:additional\s+)?(?:key\s?-?\s?words?(?:\s+and\s+phrases)?|index\s+terms?)\s*[:.—–\-]*\s*", re.I)
LINE_RE = re.compile(r"(?:^|[.\s])(?:key\s?-?\s?words?(?:\s+and\s+phrases)?|index\s+terms?)\s*[:.—–\-]+\s*(.{3,400})", re.I)
BARE_LINE_RE = re.compile(r"(?:^|[.\s])(?:Key\s?-?\s?words?|KEYWORDS|Index\s+Terms)\s+(.{3,400})")
# Where the keyword list ends in running text
END_RE = re.compile(r"\s+(?:\d{1,2}|I)\.?\s+Introduction\b|\s+Introduction\b|\s+INTRODUCTION\b|\s*††|\s+\d{4} AMS\b|\s+AMS\b|\s+ACM Reference\b"
                    r"|\s+CCS Concepts\b|\s+Abstract\b|\s+1\s+[A-Z]|\s+I\s+[A-Z]")
SPLIT_RE = re.compile(r"\s*[;,·•|∙⋅]\s*|\s+[–—-]\s+|\s+and\s+(?=[A-Z])")
# "Global optimization Bayesian optimization Acquisition function": the template lost the separators.
# Splitting works only in that sentence case: "Machine Learning Deep Learning" cannot be split, so it is dropped
CAPITAL_RUN_RE = re.compile(r"\s+(?=[A-Z][a-z])")
MIN_WORDS_PER_CAPITAL_RUN = 1.5
ALIASES = {"llm": "large language model", "gnn": "graph neural network", "nlp": "natural language processing",
           "ml": "machine learning", "dl": "deep learning", "ai": "artificial intelligence", "rl": "reinforcement learning",
           "gan": "generative adversarial network", "cnn": "convolutional neural network", "rnn": "recurrent neural network",
           "gcn": "graph convolutional network", "kg": "knowledge graph", "xai": "explainable ai"}
BAD_START_RE = re.compile(r"^(?:such|and|or|are|is|in|of|to|that|for|the|this|we|from|with|by|as|were|was|which)\b", re.I)
KEEP_S = ("analytics", "graphics", "statistics", "physics", "robotics", "genomics", "dynamics", "semantics", "ethics",
          "economics", "mathematics", "linguistics", "informatics", "metrics", "forensics", "kinetics", "logistics",
          "bayes", "lens", "news", "series", "species", "analysis", "embeddings")


def singular(word):
    if word in KEEP_S and word != "embeddings":
        return word
    if word.endswith("ies") and len(word) > 4:
        return word[:-3] + "y"
    if word.endswith(("sses", "shes", "ches", "xes")):
        return word[:-2]
    if word.endswith("s") and not word.endswith(("ss", "us", "is")) and len(word) > 3:
        return word[:-1]
    return word


def normalise(term):
    term = re.sub(r"\([^)]*\)", " ", term)
    term = re.sub(r"[\s‐–-]+", " ", term).strip(" .:;,").lower()
    if not term:
        return None
    words = term.split(" ")
    words[-1] = singular(words[-1])
    joined = " ".join(words)
    return ALIASES.get(joined, joined)


def usable(term):
    return bool(term) and 2 <= len(term) <= 60 and len(term.split()) <= MAX_WORDS and re.search(r"[a-z]{2}", term) \
        and not BAD_START_RE.match(term) and not re.search(r"\[\d|https?:|@|\d{4}", term)


def split_terms(text):
    text = text.strip(" .;:,")
    parts = SPLIT_RE.split(text)
    if len(parts) == 1 and len(text.split()) > 4:
        parts = CAPITAL_RUN_RE.split(text)
        if len(text.split()) / len(parts) < MIN_WORDS_PER_CAPITAL_RUN:
            return []
    return parts


def terms_of(text):
    """Normalised keywords of a list, keeping order and dropping repeats."""
    return list(dict.fromkeys(t for t in (normalise(p) for p in split_terms(text)) if usable(t)))


def from_running_text(front):
    """A "Keywords: a, b, c" line inside the text, or nothing when it does not read as a list."""
    match = LINE_RE.search(front) or BARE_LINE_RE.search(front)
    if not match:
        return []
    text = END_RE.split(match.group(1))[0]
    sentence = re.split(r"\.\s+[A-Z][a-z]+\s+[a-z]", text)[0]  # "... UNION. Note that these" is prose
    parts = split_terms(sentence)
    terms = terms_of(sentence)
    if len(terms) < MIN_ITEMS_IN_TEXT or len(terms) < len(parts) * 0.8:
        return []
    return terms


def keywords_of_page(raw):
    """Return (keywords, how they were found)."""
    root = html.fromstring(raw)
    for node in root.xpath("//*[local-name()='math' or local-name()='svg']"):
        if node.getparent() is not None:
            node.tail = " " + (node.tail or "")
            node.drop_tree()
    marked = root.xpath("//*[contains(concat(' ', normalize-space(@class), ' '), ' ltx_keywords ')]")
    if marked:
        text = HEAD_RE.sub("", " ".join(marked[0].text_content().split()))
        terms = terms_of(END_RE.split(text)[0])
        if terms:
            return terms, "marked"
    articles = root.xpath("//article")
    front = " ".join((articles[0] if articles else root).text_content().split())[:FRONT_CHARS]
    terms = from_running_text(front)
    return terms, "text" if terms else None


def process(arxiv_id):
    path = HTML_DIR / (arxiv_id.replace("/", "_") + ".html.gz")
    terms, how = keywords_of_page(gzip.decompress(path.read_bytes()))
    return arxiv_id, terms, how


def main():
    with (DATA / "selected_5000.csv").open(encoding="utf-8-sig") as f:
        ids = [r["arxiv_id"] for r in csv.DictReader(f)]
    with ProcessPoolExecutor(6) as pool:
        results = list(pool.map(process, ids, chunksize=50))
    rows = [{"arxiv_id": a, "keyword": k, "how": how} for a, terms, how in results for k in terms]
    table = pd.DataFrame(rows)
    table.to_parquet(DATA / "author_keywords.parquet", index=False)
    counts = table["keyword"].value_counts()
    how = Counter(h for _, _, h in results)
    lines = [
        "# Phase 6: từ khoá tác giả ghi trong bài", "",
        f"- Bài có từ khoá: {table['arxiv_id'].nunique()}/{len(ids)} (mục được đánh dấu: {how['marked']}; dòng trong văn bản: {how['text']}; không có: {how[None]})",
        f"- Tổng lượt: {len(table)}; từ khoá khác nhau: {len(counts)}; xuất hiện ≥ 2 bài: {(counts >= 2).sum()}; ≥ 10 bài: {(counts >= 10).sum()}", "",
        "Phổ biến nhất:", "", *[f"- {k}: {v}" for k, v in counts.head(40).items()], "",
    ]
    write_text_atomic(RESULTS / "phase_6_author_keywords.md", "\n".join(lines))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
