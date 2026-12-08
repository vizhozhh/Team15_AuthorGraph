"""Experiment section/table HTML parser and Method-Dataset event extractor (Branch B)."""
from __future__ import annotations

import hashlib
import re
from html.parser import HTMLParser

PARSER_VERSION = "exp-evidence-v10"
EXP_SECTION_RE = re.compile(
    r"\b(?:setup|experiment\w*|evaluation|results?|ablation\w*|dataset\w*|empirical|benchmark\w*)\b",
    re.I,
)
SKIP_SECTION_RE = re.compile(r"\b(?:references|bibliography|acknowledg|appendix)\b", re.I)
METRIC_TOKEN_RE = re.compile(
    r"^(?:recall|ndcg|mrr|hr|map|hit|hits|precision|f1|auc|gauc|auuc|qini|pcoc|ece|logloss|rmse|mae|mse|acc|accuracy|bleu|rouge|metric|metrics)(?:[@_ -]?\d+)?$"
    r"|^[<>≤≥=]?\s*[-+]?\d+(?:\.\d+)?%?$",
    re.I,
)
STOP_METHOD_RE = re.compile(
    r"^(?:the|this|that|these|those|our|ours|we|it|they|for|(?-i:in|In|on|On|at|At|by|By)|with|from|where|when|while|since|after|before|during|using|given|across|between|"
    r"furthermore|however|therefore|moreover|additionally|finally|"
    r"overall|summary|table|figure|section|total|average|mean|std|parameter|parameters|hyperparameter|alpha|beta|gamma|"
    r"training|testing|validation|baseline|baselines|method|methods|model|models|dataset|datasets)$",
    re.I,
)

COMMON_DATASETS = (
    "MS-COCO", "MS-MARCO", "MS MARCO", "BEIR", "MovieLens", "ImageNet", "MNIST", "Cora", "CiteSeer",
    "PubMed", "SQuAD", "GLUE", "WikiText-103", "Amazon-Elec", "Amazon-Book", "Amazon-CDs", "Amazon-CD", "Amazon-Beauty",
    "Amazon-Toys", "Amazon-Sports", "Amazon", "Yelp2020", "Yelp2018", "Yelp", "CiteULike", "Pinterest",
    "LastFM", "Gowalla", "Tmall", "Taobao", "KuaiRec", "KuaiRand", "Douban", "Book-Crossing", "Netflix",
    "CIFAR-10", "CIFAR-100", "OGBN-Arxiv", "AliExpress", "Avazu", "Coat", "Criteo", "Frappe", "iPinYou", "Lazada", "IJCAI",
    "Steam", "Foursquare", "ML-1M", "ML-100K", "ML-10M", "ML-20M", "Retailrocket", "MIND", "Adressa",
    "Epinions", "Ciao", "Scientific", "Instruments", "Office", "Online Retail", "Yahoo! R3",
)

_METRIC_LABEL_RE = re.compile(
    r"\b((?:Recall|NDCG|NG|HR|MRR|Precision|Hit|Hits|MAP|F1(?:-score)?|GAUC|AUC|AUUC|QINI|PCOC|ECE|LogLoss|RMSE|MAE|MSE|ACC|Accuracy|BLEU|ROUGE|[RHNP]@\d+)(?:@\d+)?)\b",
    re.I,
)
_PHASE_LABEL_RE = re.compile(
    r"\b(cold[- ]?start(?:\s+phase)?|warm[- ]?(?:up|ed[- ]?up)(?:\s+phase)?(?:\s+[abc])?|zero[- ]?shot|fine[- ]?tun(?:e|ing))\b",
    re.I,
)
CONFIG_TABLE_RE = re.compile(
    r"#\s*(?:users?|items?|inters?\.?|interactions?|fields?|training|actions?|features?|news|impressions?|positive|negative|prompts?|samples?|urls?|days?|train|valid|test|book)\b"
    r"|\b(?:codebook|dataset\s+statistics|statistics\s+of\s+(?:the\s+)?(?:experimental\s+)?(?:data|datasets?)|hyperparameters?|parameter\s+settings?|configuration)\b",
    re.I,
)
CONFIG_ROW_RE = re.compile(
    r"^(?:#|num(?:ber)?\s+of\s+|(?:batch\s*size|learning\s*rate|lr|dropout|epochs?|embedding\s*(?:size|dim)|hidden\s*(?:size|dim)|optimizer|adam(?:\s*[ττ]|tau)?|"
    r"weight\s*decay|regularization|density|sparsity|temperature|top[- ]?k|window\s*size|num(?:ber)?\s*(?:of\s*)?(?:layers|heads)|layers?|para\.?|"
    r"fields?|training|actions?|features?|training\s*time|test\s*time|inference\s*time|τ|tau|λ|lambda)\b)",
    re.I,
)
ABLATION_OR_ATTACK_ROW_RE = re.compile(
    r"(?:^|\s)w/o(?:\w*/o)?(?:\s|$)|^(?:no\s+(?:attack|defense)\b|without\s+|improv\.?(?:\s*[a-z])?$|architecture$|original$|\+{2,}$|⊙|Δ)|et\s+al\.",
    re.I,
)


def _extract_metric_from_text(text: str) -> str | None:
    m = _METRIC_LABEL_RE.search(text or "")
    if not m:
        return None
    tok = m.group(1)
    if tok.lower().startswith("f1"):
        return "F1"
    if tok.lower() == "auc":
        return "AUC"
    return tok


def _extract_phase_from_text(text: str) -> str | None:
    m = _PHASE_LABEL_RE.search(text or "")
    if not m:
        return None
    raw = m.group(1).lower()
    if "cold" in raw:
        return "Cold-Start"
    if "warm" in raw:
        m_sub = re.search(r"\b([abc])$", raw)
        return f"Warm-Up {m_sub.group(1).upper()}" if m_sub else "Warm-Up"
    if "zero" in raw:
        return "Zero-Shot"
    if "fine" in raw:
        return "Fine-Tune"
    return None


def _normalize_cell_number(val: str) -> float | None:
    m = re.search(r"[-+]?\d+(?:\.\d+)?", (val or "").replace(",", ""))
    if not m:
        return None
    try:
        return float(m.group(0))
    except ValueError:
        return None


class _ArxivHTMLParser(HTMLParser):
    """Lightweight HTML parser extracting target sections, paragraphs, and tables (HTML & LaTeXML span.ltx_tabular)."""

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.section_stack: list[str] = ["Document"]
        self._in_heading = False
        self._heading_buf: list[str] = []
        self._in_p = False
        self._p_buf: list[str] = []
        self.paragraphs: list[dict] = []

        self._in_figure = False
        self._in_figcaption = False
        self._fig_caption_buf: list[str] = []
        self._fig_tables: list[int] = []
        self._fig_dom_id: str | None = None

        self._in_table = False
        self._html_table_depth = 0
        self._in_span_table = False
        self._span_tag_stack: list[str] = []
        self._table_dom_id: str | None = None
        self._in_caption = False
        self._caption_buf: list[str] = []
        self._in_thead = False
        self._in_tr = False
        self._tr_dom_id: str | None = None
        self._in_cell = False
        self._cell_dom_id: str | None = None
        self._cell_is_header = False
        self._cell_rowspan = 1
        self._cell_colspan = 1
        self._cell_buf: list[str] = []
        self._current_row: list[dict] = []
        self._table_rows: list[list[dict]] = []
        self._table_row_dom_ids: list[str | None] = []
        self.tables: list[dict] = []

    def _reset_table_state(self, dom_id: str | None) -> None:
        self._table_dom_id = dom_id
        self._caption_buf = []
        self._table_rows = []
        self._table_row_dom_ids = []
        self._in_thead = False
        self._in_tr = False
        self._in_cell = False

    def _finish_cell(self) -> None:
        self._in_cell = False
        txt = re.sub(r"[\s\u200b]+", " ", "".join(self._cell_buf)).strip()
        self._current_row.append({
            "text": txt,
            "dom_id": self._cell_dom_id,
            "is_header": self._cell_is_header,
            "rowspan": self._cell_rowspan,
            "colspan": self._cell_colspan,
        })

    def _finish_row(self) -> None:
        self._in_tr = False
        if self._current_row:
            self._table_rows.append(self._current_row)
            self._table_row_dom_ids.append(self._tr_dom_id)

    def _finish_table(self) -> None:
        caption = re.sub(r"\s+", " ", "".join(self._caption_buf)).strip()
        self.tables.append({
            "section_path": " > ".join(self.section_stack),
            "caption": caption,
            "dom_id": self._fig_dom_id if (self._in_figure and self._fig_dom_id) else self._table_dom_id,
            "raw_rows": self._table_rows,
            "row_dom_ids": self._table_row_dom_ids,
        })
        if self._in_figure:
            self._fig_tables.append(len(self.tables) - 1)

    @staticmethod
    def _parse_span_counts(attr_dict: dict, cls_text: str) -> tuple[int, int]:
        def _parse_one(attr_name: str, css_prefix: str) -> int:
            raw = attr_dict.get(attr_name)
            if raw:
                try:
                    return max(1, int(raw))
                except ValueError:
                    pass
            m = re.search(rf"\b{css_prefix}_(\d+)\b", cls_text)
            return max(1, int(m.group(1))) if m else 1
        return _parse_one("rowspan", "ltx_rowspan"), _parse_one("colspan", "ltx_colspan")

    def handle_starttag(self, tag, attrs):
        attr_dict = dict(attrs)
        cls_text = attr_dict.get("class") or ""
        cls_tokens = set(cls_text.split())
        if tag in ("h1", "h2", "h3", "h4"):
            self._in_heading = True
            self._heading_buf = []
        elif tag == "p" and not self._in_table and not self._in_span_table:
            self._in_p = True
            self._p_buf = []
        elif tag == "figure":
            self._in_figure = True
            self._fig_caption_buf = []
            self._fig_tables = []
            self._fig_dom_id = attr_dict.get("id")
        elif self._in_figure and tag == "figcaption":
            self._in_figcaption = True
        elif tag == "table":
            if self._in_table:
                self._html_table_depth += 1
            elif not self._in_span_table:
                self._in_table = True
                self._html_table_depth = 1
                self._reset_table_state(attr_dict.get("id"))
        elif tag == "span":
            if not self._in_table and not self._in_span_table and "ltx_tabular" in cls_tokens:
                self._in_span_table = True
                self._in_p = False
                self._p_buf = []
                self._reset_table_state(attr_dict.get("id"))
                self._span_tag_stack = ["table"]
            elif self._in_span_table:
                if "ltx_thead" in cls_tokens and not self._in_cell:
                    self._in_thead = True
                    self._span_tag_stack.append("thead")
                elif "ltx_tr" in cls_tokens and not self._in_cell:
                    self._in_tr = True
                    self._tr_dom_id = attr_dict.get("id")
                    self._current_row = []
                    self._span_tag_stack.append("tr")
                elif self._in_tr and not self._in_cell and ("ltx_td" in cls_tokens or "ltx_th" in cls_tokens):
                    self._in_cell = True
                    self._cell_dom_id = attr_dict.get("id")
                    self._cell_is_header = ("ltx_th" in cls_tokens) or self._in_thead
                    self._cell_rowspan, self._cell_colspan = self._parse_span_counts(attr_dict, cls_text)
                    self._cell_buf = []
                    self._span_tag_stack.append("cell")
                else:
                    self._span_tag_stack.append("inner")
        elif self._in_table and self._html_table_depth == 1 and tag == "caption":
            self._in_caption = True
        elif self._in_table and self._html_table_depth == 1 and tag == "thead":
            self._in_thead = True
        elif self._in_table and self._html_table_depth == 1 and tag == "tr":
            self._in_tr = True
            self._tr_dom_id = attr_dict.get("id")
            self._current_row = []
        elif self._in_table and self._html_table_depth == 1 and self._in_tr and tag in ("th", "td"):
            self._in_cell = True
            self._cell_dom_id = attr_dict.get("id")
            self._cell_is_header = (tag == "th") or self._in_thead
            self._cell_rowspan, self._cell_colspan = self._parse_span_counts(attr_dict, cls_text)
            self._cell_buf = []

    def handle_endtag(self, tag):
        if tag in ("h1", "h2", "h3", "h4") and self._in_heading:
            self._in_heading = False
            title = re.sub(r"\s+", " ", "".join(self._heading_buf)).strip()
            if title:
                self.section_stack = [title]
        elif tag == "p" and self._in_p:
            self._in_p = False
            txt = re.sub(r"\s+", " ", "".join(self._p_buf)).strip()
            if txt:
                self.paragraphs.append({"section_path": " > ".join(self.section_stack), "text": txt})
        elif tag == "span" and self._in_span_table and self._span_tag_stack:
            role = self._span_tag_stack.pop()
            if role == "cell" and self._in_cell:
                self._finish_cell()
            elif role == "tr" and self._in_tr:
                self._finish_row()
            elif role == "thead":
                self._in_thead = False
            elif role == "table":
                self._in_span_table = False
                self._finish_table()
        elif self._in_table and self._html_table_depth == 1 and tag == "caption":
            self._in_caption = False
        elif self._in_table and self._html_table_depth == 1 and tag == "thead":
            self._in_thead = False
        elif self._in_table and self._html_table_depth == 1 and tag in ("th", "td") and self._in_cell:
            self._finish_cell()
        elif self._in_table and self._html_table_depth == 1 and tag == "tr" and self._in_tr:
            self._finish_row()
        elif tag == "table" and self._in_table:
            self._html_table_depth -= 1
            if self._html_table_depth == 0:
                self._in_table = False
                self._finish_table()
        elif self._in_figure and tag == "figcaption":
            self._in_figcaption = False
        elif tag == "figure" and self._in_figure:
            self._in_figure = False
            fig_cap = re.sub(r"\s+", " ", "".join(self._fig_caption_buf)).strip()
            if fig_cap:
                for tidx in self._fig_tables:
                    if not self.tables[tidx]["caption"]:
                        self.tables[tidx]["caption"] = fig_cap
            self._fig_tables = []

    def handle_data(self, data):
        if self._in_heading:
            self._heading_buf.append(data)
        elif self._in_p:
            self._p_buf.append(data)
        elif self._in_figcaption:
            self._fig_caption_buf.append(data)
        elif self._in_caption:
            self._caption_buf.append(data)
        elif self._in_cell:
            self._cell_buf.append(data)


def _expand_table_grid_with_dom(raw_rows: list[list[dict]]) -> tuple[list[list[str]], int, list[list[str | None]]]:
    """Expand rowspan/colspan into a dense 2D grid and return (grid, header_row_count, cell_dom_grid)."""
    grid: list[list[str | None]] = []
    dom_grid: list[list[str | None]] = []
    header_rows = 0
    for r_idx, row in enumerate(raw_rows):
        while len(grid) <= r_idx:
            grid.append([])
            dom_grid.append([])
        if all(c["is_header"] for c in row) and header_rows == r_idx:
            header_rows += 1
        c_idx = 0
        for cell in row:
            while c_idx < len(grid[r_idx]) and grid[r_idx][c_idx] is not None:
                c_idx += 1
            for dr in range(cell["rowspan"]):
                while len(grid) <= r_idx + dr:
                    grid.append([])
                    dom_grid.append([])
                row_target = grid[r_idx + dr]
                dom_target = dom_grid[r_idx + dr]
                while len(row_target) < c_idx + cell["colspan"]:
                    row_target.append(None)
                    dom_target.append(None)
                for dc in range(cell["colspan"]):
                    row_target[c_idx + dc] = cell["text"]
                    dom_target[c_idx + dc] = cell.get("dom_id")
            c_idx += cell["colspan"]
    max_cols = max((len(r) for r in grid), default=0)
    norm_grid = [[(r[c] if c < len(r) and r[c] is not None else "") for c in range(max_cols)] for r in grid]
    norm_dom = [[(r[c] if c < len(r) else None) for c in range(max_cols)] for r in dom_grid]
    if header_rows == 0 and norm_grid:
        header_rows = 1
    return norm_grid, header_rows, norm_dom


def _expand_table_grid(raw_rows: list[list[dict]]) -> tuple[list[list[str]], int]:
    """Expand rowspan/colspan into a dense 2D grid and return (grid, header_row_count)."""
    norm_grid, header_rows, _ = _expand_table_grid_with_dom(raw_rows)
    return norm_grid, header_rows


def parse_html_experiment_blocks(html_text: str, paper_id: str, source_uri: str, source_sha256: str, arxiv_version: str) -> list[dict]:
    parser = _ArxivHTMLParser()
    parser.feed(html_text)
    blocks = []
    for i, p in enumerate(parser.paragraphs, 1):
        sec = p["section_path"]
        if SKIP_SECTION_RE.search(sec):
            continue
        if EXP_SECTION_RE.search(sec) or EXP_SECTION_RE.search(p["text"][:160]):
            blocks.append({
                "paper_id": paper_id,
                "arxiv_version": arxiv_version,
                "block_type": "paragraph",
                "block_id": f"{paper_id}:p{i}",
                "section_path": sec,
                "text": p["text"],
                "source_uri": source_uri,
                "source_sha256": source_sha256,
                "parser_version": PARSER_VERSION,
            })
    for t_idx, tbl in enumerate(parser.tables, 1):
        grid, h_rows, dom_grid = _expand_table_grid_with_dom(tbl["raw_rows"])
        if not grid or len(grid) <= h_rows:
            continue
        raw_row_dom_ids = tbl.get("row_dom_ids") or []
        header_paths = [
            " / ".join(dict.fromkeys(grid[hr][col] for hr in range(h_rows) if grid[hr][col]))
            for col in range(len(grid[0]))
        ]
        blocks.append({
            "paper_id": paper_id,
            "arxiv_version": arxiv_version,
            "block_type": "table",
            "block_id": f"{paper_id}:t{t_idx}",
            "table_id": f"T{t_idx}",
            "dom_id": tbl.get("dom_id"),
            "section_path": tbl["section_path"],
            "caption": tbl["caption"],
            "header_paths": header_paths,
            "data_rows": [
                {
                    "row_id": f"r{ri}",
                    "row_dom_id": raw_row_dom_ids[h_rows + ri - 1] if (h_rows + ri - 1) < len(raw_row_dom_ids) else None,
                    "cells": row,
                    "cell_dom_ids": dom_grid[h_rows + ri - 1] if (h_rows + ri - 1) < len(dom_grid) else [None] * len(row),
                }
                for ri, row in enumerate(grid[h_rows:], 1)
            ],
            "ambiguous": not any(header_paths),
            "source_uri": source_uri,
            "source_sha256": source_sha256,
            "parser_version": PARSER_VERSION,
        })
    return blocks


def _find_datasets(
    text: str,
    extra_datasets: tuple[str, ...] = (),
    dataset_aliases: dict[str, str] | None = None,
) -> list[tuple[str, int, int]]:
    found = []
    seen = set()
    common_low = {d.lower() for d in COMMON_DATASETS}
    for ds in COMMON_DATASETS:
        for m in re.finditer(rf"\b{re.escape(ds)}\b", text, re.I):
            key = (ds.lower(), m.start())
            if key not in seen:
                seen.add(key)
                found.append((m.group(0), m.start(), m.end()))
    for ds in extra_datasets:
        if not ds or ds.lower() in common_low:
            continue
        flags = 0 if ((len(ds) <= 3 and ds.isupper()) or ds.lower() == "industrial") else re.I
        for m in re.finditer(rf"(?<![A-Za-z0-9_-]){re.escape(ds)}(?![A-Za-z0-9_-])", text, flags):
            key = (ds.lower(), m.start())
            if key not in seen:
                seen.add(key)
                found.append((m.group(0), m.start(), m.end()))
    if dataset_aliases:
        for alias_key, canonical_ds in dataset_aliases.items():
            for m in re.finditer(rf"(?<![A-Za-z0-9_-]){re.escape(alias_key)}\.?(?![A-Za-z0-9_-])", text, re.I):
                key = (canonical_ds.lower(), m.start())
                if key not in seen:
                    seen.add(key)
                    found.append((canonical_ds, m.start(), m.end()))
    for m in re.finditer(r"\b([A-Z][A-Za-z0-9_+-]{1,20}(?:\s+[A-Z0-9][A-Za-z0-9_+-]{0,12}){0,2})\s+(?:dataset|datasets|benchmark)\b", text):
        ds_name = m.group(1).strip()
        if ds_name.lower() not in {"the", "this", "our", "each", "both", "all"}:
            found.append((ds_name, m.start(1), m.end(1)))
    return sorted(found, key=lambda x: x[1])


def _discover_paper_dataset_aliases(blocks: list[dict]) -> dict[str, str]:
    """Infer explicit same-paper Public/Industrial table aliases defined in Datasets setup paragraphs."""
    aliases: dict[str, str] = {}
    for blk in blocks:
        if blk.get("block_type") != "paragraph":
            continue
        txt = (blk.get("text") or "").strip()
        m_pub = re.match(r"^Public\s+Dataset\s*[.:]\s*(.{1,240})", txt, re.I)
        if m_pub and "public" not in aliases:
            hits = _find_datasets(m_pub.group(1))
            if hits:
                aliases["public"] = hits[0][0]
        m_ind = re.match(r"^Industrial\s+Dataset\s*[.:]\s*(.{1,280})", txt, re.I)
        if m_ind and "industrial" not in aliases:
            intro = m_ind.group(1)
            hits = _find_datasets(intro)
            if hits:
                aliases["industrial"] = hits[0][0]
            else:
                m_plat = re.search(
                    r"(?:logs|traffic|data|interactions?)\s+(?:of|from)\s+(?:the\s+)?([A-Z][A-Za-z0-9]+(?:\s+[A-Z][A-Za-z0-9]+){0,2})\s+platform\b",
                    intro,
                )
                if m_plat:
                    aliases["industrial"] = m_plat.group(1).strip()
    return aliases


def _discover_paper_datasets(blocks: list[dict]) -> tuple[str, ...]:
    """Discover dataset identifiers declared inside the paper's own Dataset Statistics tables."""
    discovered: list[str] = []
    seen: set[str] = set()
    for blk in blocks:
        if blk.get("block_type") != "table" or blk.get("ambiguous"):
            continue
        headers = blk.get("header_paths") or []
        if len(headers) < 2:
            continue
        hdr0 = (headers[0] or "").strip()
        cap = (blk.get("caption") or "").strip()
        all_hp = " ".join(headers)
        if re.search(r"\b(?:methods?|models?|baselines?|metrics?|settings?)\b", hdr0, re.I):
            continue
        if any(_extract_metric_from_text(h) or _find_datasets(h) for h in headers[1:]):
            continue
        has_stat_signal = bool(CONFIG_TABLE_RE.search(cap + " " + all_hp)) or bool(
            re.search(r"#\s*\w+|\|v\||\|e\||sparsity|avg\.?\s*(?:seq\.?\s*)?length", all_hp, re.I)
        )
        is_ds_stat_col0 = has_stat_signal and (
            bool(re.search(r"\bdatasets?\b", hdr0, re.I))
            or (not hdr0 and bool(re.search(r"\bdatasets?\b", cap, re.I)))
        )
        if not is_ds_stat_col0:
            continue
        for r_obj in blk.get("data_rows") or []:
            cells = r_obj.get("cells") or []
            if len(cells) < 2:
                continue
            cand = (cells[0] or "").strip()
            if not (2 <= len(cand) <= 28) or len(cand.split()) > 3 or not re.search(r"[A-Za-z]", cand):
                continue
            if any(ch in cand for ch in ("\\", "=", "%", "{", "}", "<", ">")):
                continue
            if _find_datasets(cand):
                continue
            if (
                CONFIG_ROW_RE.match(cand)
                or STOP_METHOD_RE.match(cand)
                or METRIC_TOKEN_RE.match(cand)
                or ABLATION_OR_ATTACK_ROW_RE.search(cand)
            ):
                continue
            if cand.lower() not in seen:
                seen.add(cand.lower())
                discovered.append(cand)
    return tuple(discovered)


def extract_experiment_events(blocks: list[dict], paper_id: str, arxiv_version: str, proposed_method: str | None = None) -> tuple[list[dict], list[dict]]:
    """Extract grounded experiment events and explicit rejection records from blocks."""
    events = []
    reviews = []
    seen_event_keys = set()
    paper_datasets = _discover_paper_datasets(blocks)
    dataset_aliases = _discover_paper_dataset_aliases(blocks)

    # Prefer table blocks first so exact DOM/cell coordinates take priority over prose duplicates
    ordered_blocks = [b for b in blocks if b.get("block_type") == "table"] + [b for b in blocks if b.get("block_type") != "table"]
    for blk in ordered_blocks:
        if blk["block_type"] == "paragraph":
            text = blk["text"]
            # Split into sentences/clauses
            for c_idx, m_clause in enumerate(re.finditer(r"[^.;]+(?:[.;]|$)", text)):
                clause = m_clause.group(0)
                c_offset = m_clause.start()
                if not clause.strip():
                    continue
                c_low = clause.lower()
                is_prior = bool(re.search(r"\b(?:survey|literature review|previous work|prior work|et al\.|cited from|reported in)\b", c_low))
                is_neg = bool(re.search(r"\b(?:not|never|without|fail to|future work|plan to)\b", c_low))
                ds_hits = _find_datasets(clause)
                if not ds_hits:
                    continue

                # Check sub-clauses for 2 methods x 2 datasets
                sub_parts = re.split(r"(?:,\s+(?:while|whereas)\s+)", clause, flags=re.I)
                sub_offset = 0
                for sub in sub_parts:
                    sub_low = sub.lower()
                    sub_ds = _find_datasets(sub)
                    # Find method mention in sub-clause
                    m_meth = re.search(r"\b([A-Z][A-Za-z0-9-]{2,20}(?:Net|BERT|GPT|GNN|VAE|GAN|Former|Rec)?)\b", sub)
                    meth_name = m_meth.group(1) if m_meth else proposed_method
                    if re.search(r"\bours\b|\bour (?:model|method|approach|framework)\b", sub_low) and proposed_method:
                        meth_name = proposed_method

                    for ds_name, ds_s, ds_e in sub_ds:
                        if ds_name == meth_name:
                            meth_name = proposed_method
                        # Reject missing, 1-char, stopword, transition, or dataset-suffixed tokens as methods
                        is_bad_meth = bool(
                            not meth_name
                            or len(meth_name.strip()) < 2
                            or STOP_METHOD_RE.match(meth_name.strip())
                            or METRIC_TOKEN_RE.match(meth_name.strip())
                            or CONFIG_ROW_RE.match(meth_name.strip())
                            or (ds_name.lower() in meth_name.lower() and "-" in meth_name)
                        )
                        # Determine assertion & attribution
                        trained_m = re.search(r"\btrained on\s+([^,.;]+?)\s+and\s+(?:evaluated|tested|validated)\s+on\b", sub_low)
                        if is_bad_meth:
                            assertion, attribution, status, reason = "mentions_dataset", "unclear", "rejected", "invalid_or_stopword_method"
                        elif trained_m and ds_name.lower() in trained_m.group(1):
                            assertion, attribution, status, reason = "trained_on", "current_paper", "rejected", "trained_on_only"
                        elif is_neg:
                            assertion, attribution, status, reason = "mentions_dataset", "current_paper", "rejected", "negated_or_future"
                        elif is_prior:
                            assertion, attribution, status, reason = "evaluated_on", "prior_work", "rejected", "prior_work_or_survey"
                        elif re.search(r"\b(?:evaluat\w*|test\w*|benchmark\w*|validat\w*|experiment\w*|results?\s+on|performance\s+on)\b", sub_low):
                            assertion, attribution, status, reason = "evaluated_on", "current_paper", "accepted", None
                        else:
                            assertion, attribution, status, reason = "mentions_dataset", "unclear", "rejected", "descriptive_mention_only"

                        ev_key = (paper_id, (meth_name or "").lower(), ds_name.lower(), assertion, status)
                        ev_id = hashlib.sha256(f"{paper_id}|{arxiv_version}|{meth_name}|{ds_name}|{blk['block_id']}".encode()).hexdigest()[:16]
                        q_start = c_offset + sub_offset
                        q_end = q_start + len(sub)
                        rec = {
                            "event_id": ev_id,
                            "paper_id": paper_id,
                            "arxiv_version": arxiv_version,
                            "method_id": meth_name,
                            "dataset_id": ds_name,
                            "dataset_split": "Dev" if "dev" in sub_low else None,
                            "method_role": "proposed" if meth_name and proposed_method and meth_name == proposed_method else "unspecified",
                            "assertion": assertion,
                            "attribution": attribution,
                            "ledger_status": "verified" if status == "accepted" else "candidate",
                            "status": status,
                            "evidence": [{
                                "source_uri": blk["source_uri"],
                                "source_sha256": blk["source_sha256"],
                                "parser_version": blk["parser_version"],
                                "block_id": blk["block_id"],
                                "quote": sub.strip(),
                                "start": text.find(sub.strip(), max(0, q_start - 2)),
                                "end": text.find(sub.strip(), max(0, q_start - 2)) + len(sub.strip()),
                                "role": "attribution",
                            }],
                        }
                        if status == "accepted" and ev_key not in seen_event_keys:
                            seen_event_keys.add(ev_key)
                            events.append(rec)
                        elif status == "rejected":
                            reviews.append({**rec, "rejection_reason": reason})
                    sub_offset += len(sub)

        elif blk["block_type"] == "table":
            if blk.get("ambiguous"):
                reviews.append({"paper_id": paper_id, "block_id": blk["block_id"], "status": "rejected", "rejection_reason": "ambiguous_table_header"})
                continue
            cap_low = (blk.get("caption") or "").lower()
            all_hp_txt = " ".join(blk.get("header_paths") or [])
            if CONFIG_TABLE_RE.search(all_hp_txt + " " + cap_low):
                reviews.append({"paper_id": paper_id, "block_id": blk["block_id"], "status": "rejected", "rejection_reason": "hyperparameter_or_stat_table_not_eval"})
                continue
            is_survey_tbl = bool(re.search(r"\b(?:survey|comparison of prior|reported in|existing works)\b", cap_low))
            # Check result columns (>=1) for dataset names; col 0 may hold an initial section dataset
            header_ds = []
            for col_idx, hp in enumerate(blk["header_paths"]):
                if col_idx == 0:
                    continue
                hits = _find_datasets(hp, paper_datasets, dataset_aliases=dataset_aliases)
                if hits:
                    header_ds.append((col_idx, hits[0][0], hp))
            cap_ds = _find_datasets(blk.get("caption") or "", paper_datasets, dataset_aliases=dataset_aliases)
            hdr0_ds = _find_datasets(blk["header_paths"][0], paper_datasets, dataset_aliases=dataset_aliases) if blk.get("header_paths") else []
            # Detect method-in-columns layout: col 0 is Dataset/Metric, col >= 1 headers are methods (no datasets in col >= 1 headers)
            hdr0_low = (blk["header_paths"][0] if blk.get("header_paths") else "").lower()
            hdr1_low = (blk["header_paths"][1] if len(blk.get("header_paths") or []) > 1 else "").lower()
            is_method_in_cols = (
                not header_ds
                and len(blk.get("header_paths") or []) >= 2
                and bool(re.search(r"\b(?:datasets?|metrics?|benchmarks?|settings?)\b", hdr0_low))
                and not bool(re.search(r"\b(?:methods?|models?|baselines?|backbones?|approaches?|recommenders?)\b", hdr0_low))
                and not bool(re.search(r"\b(?:methods?|models?|baselines?|backbones?|approaches?|recommenders?)\b", hdr1_low))
                and any(
                    hp and not METRIC_TOKEN_RE.match(hp.split(" / ")[-1].strip()) and not STOP_METHOD_RE.match(hp.split(" / ")[-1].strip())
                    for hp in blk["header_paths"][1:]
                )
            )
            col0_vals_tbl = [(r.get("cells") or [""])[0].strip() for r in (blk.get("data_rows") or []) if len(r.get("cells") or []) >= 2]
            col1_vals_tbl = [(r.get("cells") or ["", ""])[1].strip() for r in (blk.get("data_rows") or []) if len(r.get("cells") or []) >= 2]
            default_meth_col = 1 if (
                not is_method_in_cols
                and len(blk.get("header_paths") or []) >= 3
                and bool(re.search(r"\b(?:methods?|models?|baselines?|backbones?|approaches?|recommenders?)\b", hdr1_low))
                and (
                    not bool(re.search(r"\b(?:methods?|models?|baselines?|backbones?|approaches?|recommenders?)\b", hdr0_low))
                    or (bool(re.search(r"\b(?:models?|backbones?|base|datasets?)\b", hdr0_low)) and len(set(col0_vals_tbl)) < len(set(col1_vals_tbl)))
                )
            ) else 0
            has_col0_dataset_col = (default_meth_col == 1 and bool(re.search(r"\bdatasets?\b", hdr0_low)))
            if not header_ds and not cap_ds and not hdr0_ds and not is_method_in_cols and not has_col0_dataset_col:
                continue
            active_section_dataset = hdr0_ds[0][0] if hdr0_ds else None
            active_col_headers = list(blk["header_paths"] or [])
            for r_obj in blk["data_rows"]:
                cells = r_obj["cells"]
                cell_dom_ids = r_obj.get("cell_dom_ids") or [None] * len(cells)
                if not cells:
                    continue
                if is_method_in_cols:
                    row_head = (cells[0] or "").strip()
                    ds_in_row = _find_datasets(row_head, paper_datasets, dataset_aliases=dataset_aliases)
                    if ds_in_row:
                        active_section_dataset = ds_in_row[0][0]
                    elif row_head and not METRIC_TOKEN_RE.match(row_head) and not STOP_METHOD_RE.match(row_head) and not re.search(r"\d", row_head) and len(row_head) >= 3:
                        active_section_dataset = row_head
                    ds_target = (ds_in_row[0][0] if ds_in_row else None) or active_section_dataset or (cap_ds[0][0] if cap_ds else None)
                    row_metric = _extract_metric_from_text(row_head) or (
                        _extract_metric_from_text(cells[1].strip()) if len(cells) > 1 and _extract_metric_from_text(cells[1].strip()) else None
                    )
                    if not ds_target:
                        continue
                    for col_idx in range(1, len(cells)):
                        val = (cells[col_idx] or "").strip()
                        if not re.search(r"\d", val):
                            continue
                        hp = blk["header_paths"][col_idx] if col_idx < len(blk["header_paths"]) else ""
                        if re.search(r"\b(?:settings?|metrics?|datasets?)\b", hp, re.I):
                            continue
                        hp_parts = [p.strip() for p in hp.split(" / ") if p.strip()]
                        meth_cand = next(
                            (p for p in reversed(hp_parts) if not METRIC_TOKEN_RE.match(p) and not STOP_METHOD_RE.match(p)),
                            "",
                        )
                        if not meth_cand or len(meth_cand) < 2 or re.search(r"^(?:improv\.?|ours|delta|\\Delta)", meth_cand, re.I) or CONFIG_ROW_RE.match(meth_cand) or ABLATION_OR_ATTACK_ROW_RE.search(meth_cand):
                            continue
                        metric = _extract_metric_from_text(hp) or row_metric
                        phase = _extract_phase_from_text(hp) or _extract_phase_from_text(blk.get("caption") or "")
                        status = "rejected" if is_survey_tbl else "accepted"
                        attribution = "prior_work" if is_survey_tbl else "current_paper"
                        ev_id = hashlib.sha256(f"{paper_id}|{arxiv_version}|{meth_cand}|{ds_target}|{metric or ''}|{phase or ''}|{blk['table_id']}|{r_obj['row_id']}|c{col_idx}".encode()).hexdigest()[:16]
                        rec = {
                            "event_id": ev_id,
                            "paper_id": paper_id,
                            "arxiv_version": arxiv_version,
                            "method_id": meth_cand,
                            "dataset_id": ds_target,
                            "metric": metric,
                            "phase": phase,
                            "normalized_value": _normalize_cell_number(val),
                            "layout": "method_in_columns",
                            "method_col": None,
                            "dataset_split": "Dev" if "dev" in hp.lower() else None,
                            "method_role": "proposed" if proposed_method and proposed_method.lower() in meth_cand.lower() else "baseline",
                            "assertion": "evaluated_on",
                            "attribution": attribution,
                            "ledger_status": "verified" if status == "accepted" else "candidate",
                            "status": status,
                            "evidence": [{
                                "source_uri": blk["source_uri"],
                                "source_sha256": blk["source_sha256"],
                                "parser_version": blk["parser_version"],
                                "block_id": blk["block_id"],
                                "dom_id": blk.get("dom_id"),
                                "row_dom_id": r_obj.get("row_dom_id"),
                                "cell_dom_id": cell_dom_ids[col_idx] if col_idx < len(cell_dom_ids) else None,
                                "table_id": blk["table_id"],
                                "row_id": r_obj["row_id"],
                                "cell_id": f"{r_obj['row_id']}:c{col_idx}",
                                "cell_value": val,
                                "header_path": hp,
                                "role": "method_in_columns",
                            }],
                        }
                        ev_key = (paper_id, meth_cand.lower(), ds_target.lower(), "evaluated_on", status, (metric or "").lower(), (phase or "").lower())
                        if status == "accepted" and ev_key not in seen_event_keys:
                            seen_event_keys.add(ev_key)
                            events.append(rec)
                        elif status == "rejected":
                            reviews.append({**rec, "rejection_reason": "survey_table_prior_work"})
                    continue

                # Method-in-rows (including multi-level category/dataset col 0 + method col 1)
                meth_col = default_meth_col
                if meth_col == 0 and len(cells) >= 3:
                    c0 = (cells[0] or "").strip()
                    c1 = (cells[1] or "").strip()
                    if (not c0 or re.match(r"^(?:training[- ]?(?:based|free)|llm[- ]?based|traditional|neural|graph|sequential)$", c0, re.I)) and c1 and not re.search(r"\d", c1) and any(re.search(r"\d", c or "") for c in cells[2:]):
                        meth_col = 1
                if has_col0_dataset_col and cells:
                    c0_ds_txt = (cells[0] or "").strip()
                    if c0_ds_txt and not METRIC_TOKEN_RE.match(c0_ds_txt) and not STOP_METHOD_RE.match(c0_ds_txt):
                        c0_ds_hits = _find_datasets(c0_ds_txt, paper_datasets, dataset_aliases=dataset_aliases)
                        if c0_ds_hits:
                            active_section_dataset = c0_ds_hits[0][0]
                        elif not re.search(r"\d", c0_ds_txt) and len(c0_ds_txt) >= 3:
                            active_section_dataset = c0_ds_txt
                meth_name = (cells[meth_col] or "").strip() if meth_col < len(cells) else ""
                is_subheader_row = all(
                    (not re.search(r"\d", c or "")) or bool(_extract_metric_from_text(c or ""))
                    for c in cells[meth_col + 1:] if (c or "").strip()
                )
                if is_subheader_row:
                    for ci in range(meth_col + 1, min(len(cells), len(active_col_headers))):
                        sub_txt = (cells[ci] or "").strip()
                        if sub_txt and (_extract_metric_from_text(sub_txt) or _extract_phase_from_text(sub_txt)):
                            base_hp = re.sub(r"\s*/\s*[^/]+$", "", active_col_headers[ci]) if _extract_metric_from_text(active_col_headers[ci]) else active_col_headers[ci]
                            active_col_headers[ci] = f"{base_hp} / {sub_txt}".strip(" /")
                    ds_sub_hits = _find_datasets(meth_name, paper_datasets, dataset_aliases=dataset_aliases) if meth_name else []
                    if ds_sub_hits:
                        active_section_dataset = ds_sub_hits[0][0]
                        reviews.append({
                            "paper_id": paper_id, "arxiv_version": arxiv_version, "block_id": blk["block_id"],
                            "table_id": blk["table_id"], "row_id": r_obj["row_id"], "method_id": meth_name,
                            "ledger_status": "candidate", "status": "rejected",
                            "rejection_reason": "dataset_section_header_not_method",
                        })
                    continue
                if not meth_name:
                    continue
                ds_col0 = _find_datasets(meth_name, paper_datasets, dataset_aliases=dataset_aliases)
                has_numeric_tail = any(re.search(r"\d", c or "") for c in cells[meth_col + 1:])
                if ds_col0 and (ds_col0[0][0].lower() == meth_name.lower() or not has_numeric_tail):
                    active_section_dataset = ds_col0[0][0]
                    for ci in range(meth_col + 1, min(len(cells), len(active_col_headers))):
                        sub_txt = (cells[ci] or "").strip()
                        if sub_txt:
                            if _extract_metric_from_text(sub_txt):
                                base_hp = re.sub(r"\s*/\s*[^/]+$", "", active_col_headers[ci]) if _extract_metric_from_text(active_col_headers[ci]) else active_col_headers[ci]
                                active_col_headers[ci] = f"{base_hp} / {sub_txt}".strip(" /")
                            else:
                                active_col_headers[ci] = sub_txt
                    reviews.append({
                        "paper_id": paper_id, "arxiv_version": arxiv_version, "block_id": blk["block_id"],
                        "table_id": blk["table_id"], "row_id": r_obj["row_id"], "method_id": meth_name,
                        "ledger_status": "candidate", "status": "rejected",
                        "rejection_reason": "dataset_section_header_not_method",
                    })
                    continue
                if CONFIG_ROW_RE.match(meth_name):
                    reviews.append({
                        "paper_id": paper_id,
                        "arxiv_version": arxiv_version,
                        "block_id": blk["block_id"],
                        "table_id": blk["table_id"],
                        "row_id": r_obj["row_id"],
                        "method_id": meth_name,
                        "ledger_status": "candidate",
                        "status": "rejected",
                        "rejection_reason": "hyperparameter_or_stat_not_method_eval",
                    })
                    continue
                if ABLATION_OR_ATTACK_ROW_RE.search(meth_name):
                    reviews.append({
                        "paper_id": paper_id,
                        "arxiv_version": arxiv_version,
                        "block_id": blk["block_id"],
                        "table_id": blk["table_id"],
                        "row_id": r_obj["row_id"],
                        "method_id": meth_name,
                        "ledger_status": "candidate",
                        "status": "rejected",
                        "rejection_reason": "ablation_or_attack_candidate_not_independent_method",
                    })
                    continue
                if len(meth_name.strip()) < 2 or METRIC_TOKEN_RE.match(meth_name) or STOP_METHOD_RE.match(meth_name) or (ds_col0 and "-" in meth_name) or not has_numeric_tail:
                    if not has_numeric_tail:
                        for ci in range(meth_col + 1, min(len(cells), len(active_col_headers))):
                            sub_txt = (cells[ci] or "").strip()
                            if sub_txt and (_extract_metric_from_text(sub_txt) or _extract_phase_from_text(sub_txt)):
                                base_hp = re.sub(r"\s*/\s*[^/]+$", "", active_col_headers[ci]) if _extract_metric_from_text(active_col_headers[ci]) else active_col_headers[ci]
                                active_col_headers[ci] = f"{base_hp} / {sub_txt}".strip(" /")
                    reviews.append({
                        "paper_id": paper_id,
                        "arxiv_version": arxiv_version,
                        "block_id": blk["block_id"],
                        "table_id": blk["table_id"],
                        "row_id": r_obj["row_id"],
                        "method_id": meth_name,
                        "ledger_status": "candidate",
                        "status": "rejected",
                        "rejection_reason": "metric_or_numeric_token_not_method",
                    })
                    continue
                if header_ds:
                    targets = [(ci, ds, active_col_headers[ci] if ci < len(active_col_headers) else hp) for ci, ds, hp in header_ds if ci > meth_col and ci < len(cells) and re.search(r"\d", cells[ci] or "")]
                else:
                    ds_target = active_section_dataset or (cap_ds[0][0] if cap_ds else None)
                    targets = [
                        (ci, ds_target, active_col_headers[ci] if ci < len(active_col_headers) else "")
                        for ci in range(meth_col + 1, len(cells))
                        if ds_target and re.search(r"\d", cells[ci] or "")
                    ]
                for col_idx, ds_name, hp in targets:
                    if col_idx >= len(cells) or not cells[col_idx]:
                        continue
                    metric = _extract_metric_from_text(hp)
                    phase = _extract_phase_from_text(hp) or _extract_phase_from_text(blk.get("caption") or "")
                    status = "rejected" if is_survey_tbl else "accepted"
                    attribution = "prior_work" if is_survey_tbl else "current_paper"
                    ev_id = hashlib.sha256(f"{paper_id}|{arxiv_version}|{meth_name}|{ds_name}|{metric or ''}|{phase or ''}|{blk['table_id']}|{r_obj['row_id']}|c{col_idx}".encode()).hexdigest()[:16]
                    rec = {
                        "event_id": ev_id,
                        "paper_id": paper_id,
                        "arxiv_version": arxiv_version,
                        "method_id": meth_name,
                        "dataset_id": ds_name,
                        "metric": metric,
                        "phase": phase,
                        "normalized_value": _normalize_cell_number(cells[col_idx]),
                        "layout": "method_in_rows",
                        "method_col": meth_col,
                        "dataset_split": "Dev" if "dev" in hp.lower() else None,
                        "method_role": "proposed" if proposed_method and proposed_method.lower() in meth_name.lower() else "baseline",
                        "assertion": "evaluated_on",
                        "attribution": attribution,
                        "ledger_status": "verified" if status == "accepted" else "candidate",
                        "status": status,
                        "evidence": [{
                            "source_uri": blk["source_uri"],
                            "source_sha256": blk["source_sha256"],
                            "parser_version": blk["parser_version"],
                            "block_id": blk["block_id"],
                            "dom_id": blk.get("dom_id"),
                            "row_dom_id": r_obj.get("row_dom_id"),
                            "cell_dom_id": cell_dom_ids[col_idx] if col_idx < len(cell_dom_ids) else None,
                            "table_id": blk["table_id"],
                            "row_id": r_obj["row_id"],
                            "cell_id": f"{r_obj['row_id']}:c{col_idx}",
                            "cell_value": cells[col_idx],
                            "header_path": hp,
                            "role": "dataset_header",
                        }],
                    }
                    ev_key = (paper_id, meth_name.lower(), ds_name.lower(), "evaluated_on", status, (metric or "").lower(), (phase or "").lower())
                    if status == "accepted" and ev_key not in seen_event_keys:
                        seen_event_keys.add(ev_key)
                        events.append(rec)
                    elif status == "rejected":
                        reviews.append({**rec, "rejection_reason": "survey_or_prior_work_table"})
    return events, reviews
