"""NLP step: extract keywords from titles and abstracts, for every paper, including those whose authors wrote none.

The graph uses the keywords authors wrote (09b_author_keywords.py), which read better. This output stays separate,
in data/paper_keywords.parquet, and does not change any node or edge.

Candidates are noun phrases from spaCy, lemmatised. A phrase enters the vocabulary when it appears
in at least 5 papers and at most 30% of them, and is not a generic word. Each paper then keeps the
vocabulary phrases closest to its text by sentence-embedding cosine (the KeyBERT method), so a
keyword always occurs in the paper's own title or abstract.

Output: data/keywords_vocab.csv, data/paper_keywords.parquet, results/phase_6_keywords.md
"""
import re
from collections import Counter

import numpy as np
import pandas as pd
import spacy
from sentence_transformers import SentenceTransformer

from common import DATA, RESULTS, write_text_atomic

MODEL = "all-MiniLM-L6-v2"
MIN_DF = 5
MAX_DF_SHARE = 0.30
TOP_N = 5
MIN_SCORE = 0.25
# Words that occur in any abstract and describe no research topic
GENERIC = set("""
paper study work approach method methods technique result results problem problems model models system systems
data dataset datasets information analysis performance experiment experiments framework algorithm algorithms
application applications task tasks feature features use user users time number set way ability challenge challenges
accuracy effectiveness efficiency state art solution solutions research researcher researchers article survey review
process issue issues field area areas domain domains case example examples order term terms type types value values
goal aim contribution contributions evaluation comparison improvement impact importance need needs
""".split())
LEAD_DROP = {"the", "a", "an", "this", "that", "these", "those", "our", "their", "its", "such", "many", "various",
             "several", "different", "new", "novel", "existing", "other", "each", "most", "more", "some", "first",
             "large", "recent", "real", "proposed", "same", "good", "high", "low"}


def phrase_of(chunk):
    """Normalised lemma phrase of a noun chunk, or None if it is not a usable term."""
    words = [t.lemma_.lower() for t in chunk if not t.is_punct and not t.like_num]
    while words and words[0] in LEAD_DROP:
        words = words[1:]
    if not 1 <= len(words) <= 4:
        return None
    if not all(re.fullmatch(r"[a-z][a-z\-]+", w) for w in words):
        return None
    if all(w in GENERIC or w in LEAD_DROP for w in words):
        return None
    return " ".join(words)


def main():
    papers = pd.read_parquet(DATA / "papers.parquet")
    texts = (papers["title"].fillna("") + ". " + papers["abstract"].fillna("")).tolist()
    nlp = spacy.load("en_core_web_sm", disable=["ner"])
    doc_phrases = []
    for i, doc in enumerate(nlp.pipe(texts, batch_size=64)):
        doc_phrases.append({p for p in (phrase_of(c) for c in doc.noun_chunks) if p})
        if (i + 1) % 1000 == 0:
            print(f"noun phrases {i + 1}/{len(texts)}", flush=True)

    df = Counter(p for phrases in doc_phrases for p in phrases)
    max_df = MAX_DF_SHARE * len(texts)
    vocab = sorted(p for p, c in df.items() if MIN_DF <= c <= max_df)
    position = {p: i for i, p in enumerate(vocab)}
    print(f"{len(vocab)} phrases in the vocabulary", flush=True)

    model = SentenceTransformer(MODEL)
    doc_vectors = model.encode(texts, batch_size=64, normalize_embeddings=True, show_progress_bar=False)
    term_vectors = model.encode(vocab, batch_size=256, normalize_embeddings=True, show_progress_bar=False)

    rows = []
    for aid, phrases, vector in zip(papers["arxiv_id"], doc_phrases, doc_vectors):
        candidates = [p for p in phrases if p in position]
        if not candidates:
            continue
        scores = term_vectors[[position[p] for p in candidates]] @ vector
        for j in np.argsort(-scores)[:TOP_N]:
            if scores[j] >= MIN_SCORE:
                rows.append({"arxiv_id": aid, "keyword": candidates[j], "score": round(float(scores[j]), 4)})
    table = pd.DataFrame(rows)
    table.to_parquet(DATA / "paper_keywords.parquet", index=False)
    used = table["keyword"].value_counts()
    pd.DataFrame({"keyword": used.index, "n_papers": used.values, "df_noun_phrase": [df[k] for k in used.index]}) \
        .to_csv(DATA / "keywords_vocab.csv", index=False, encoding="utf-8-sig")

    lines = [
        "# Phase 6: từ khoá", "",
        f"- Mô hình: {MODEL}; top {TOP_N} cụm mỗi bài, cosine ≥ {MIN_SCORE}",
        f"- Từ vựng sau lọc tần suất: {len(vocab)}; thực dùng: {table['keyword'].nunique()}",
        f"- Bài có từ khoá: {table['arxiv_id'].nunique()}/{len(papers)}; trung bình {len(table) / max(1, table['arxiv_id'].nunique()):.1f} từ khoá/bài", "",
        "Từ khoá phổ biến nhất:", "",
        *[f"- {k}: {v}" for k, v in used.head(30).items()], "",
    ]
    write_text_atomic(RESULTS / "phase_6_keywords.md", "\n".join(lines))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
