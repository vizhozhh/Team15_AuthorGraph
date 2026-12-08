"""Display-only text cleanup for the Streamlit UI (never mutates graph data or audit outputs)."""
from __future__ import annotations

import re

_NUM = r"\d+(?:[.,]\d+)?"
# "55.69(1.37)55.69_{(1.37)}" or "60.64¯(0.12)\underline{60.64}_{(0.12)}" -> "55.69(1.37)" / "60.64(0.12)"
# A duplicate is only collapsed when an explicit LaTeX marker (\cmd{...} or _{...}) is present,
# so plain identifiers such as arXiv IDs (2407.10112) are never altered.
_DUP_LATEX_RE = re.compile(
    rf"(?<![\d.])(?P<v>{_NUM})¯?(?P<sd>\({_NUM}\))?\s*"
    rf"(?:\\[A-Za-z]+\{{(?P=v)\}}(?:_\{{\(?{_NUM}\)?\}})?|(?P=v)_\{{\(?{_NUM}\)?\}})"
)
# "0.6071\mathbf{0.6071}" -> "0.6071"
_CMD_DUP_RE = re.compile(rf"(?<![\d.])(?P<v>{_NUM})\s*\\[A-Za-z]+\{{(?P=v)\}}")
_CMD_WRAP_RE = re.compile(r"\\(?:underline|overline|mathbf|textbf|bm|boldsymbol|mathit|textit)\{([^{}]*)\}")
_SUBSCRIPT_RE = re.compile(r"_\{([^{}]*)\}")

COLUMN_LABELS = {
    "name": "Tên",
    "author_id": "Mã tác giả",
    "community_id": "Cộng đồng",
    "coauthor_pagerank": "PageRank đồng tác giả",
    "citation_pagerank": "PageRank trích dẫn",
    "scoped_papers": "Bài trong lát cắt",
    "papers": "Số bài",
    "paper_count": "Số bài",
    "size": "Số tác giả",
    "core_number": "k-core",
    "max_core": "k-core lớn nhất",
    "organization": "Tổ chức",
    "country": "Quốc gia",
    "coauthored_papers": "Bài đồng tác giả",
    "top_topics": "Chủ đề chính",
    "nucleus": "Hạt nhân",
    "score": "Điểm",
    "rank": "Hạng",
    "n_papers": "Số bài",
    "method": "Mô hình",
    "dataset": "Dataset",
    "paper_id": "Bài báo",
    "best_metric": "Metric tốt nhất",
    "best_value": "Giá trị tốt nhất",
    "cell": "Ô HTML",
    "event_count": "Số sự kiện",
}


def clean_value_text(value) -> str:
    """Remove duplicated LaTeX annotations that LaTeXML leaves next to rendered table values."""
    text = str(value if value is not None else "")
    if "\\" not in text and "_{" not in text and "¯" not in text:
        return text
    text = _DUP_LATEX_RE.sub(lambda m: m.group("v") + (m.group("sd") or ""), text)
    text = _CMD_DUP_RE.sub(lambda m: m.group("v"), text)
    text = _CMD_WRAP_RE.sub(r"\1", text)
    text = _SUBSCRIPT_RE.sub(r"\1", text)
    return text.replace("¯", "").strip()


def humanize_column(name: str) -> str:
    return COLUMN_LABELS.get(name, name)


def clean_rows(rows: list[dict]) -> list[dict]:
    """Clean string cells and rename known analytic columns for display."""
    cleaned = []
    for row in rows:
        out = {}
        for key, val in row.items():
            out[humanize_column(key)] = clean_value_text(val) if isinstance(val, str) else val
        cleaned.append(out)
    return cleaned
