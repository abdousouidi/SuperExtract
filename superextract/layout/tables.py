"""Modular table scoring, fusion, booktabs detection, page cues, and multi-page stitching."""

from __future__ import annotations

import os
import re
import statistics
from collections import Counter
from typing import TYPE_CHECKING, Any, Sequence

from ..eval.metrics import _FENCE_OPEN_RE, _TABLE_SEP_LINE_RE
from ..normalize import markdown_table
from .superscripts import apply_superscripts_to_page_words

if TYPE_CHECKING:
    from ..backends.base import BBox, PageExtraction, TableBlock
from ..utils.geometry import bbox_iou

_EDGE_PUNCT = ".,;:!?\"'()[]{}"
_TABLE_CAPTION_CUE_RE = re.compile(r"(?im)^\s*(?:table|tab\.)\s+\d+\b")
_CONTINUED_RE = re.compile(r"\b(?:continued|cont\.?)\b", re.IGNORECASE)
_TOC_HEADER_RE = re.compile(r"^(?:table\s+of\s+)?contents\s*:?$", re.IGNORECASE)
_TOC_ENTRY_RE = re.compile(r"(?:\.{3,}|^(?:\d+(?:\.\d+)*|[IVX]+|[A-Z])\s+[A-Za-z])")
_TABLE_CAPTION_SLICE_RE = re.compile(r"^\s*(?:table|tab\.)\s*(?:[SA]?\d+|[IVXLC]+)(?:\s*[:.\-\u2013\u2014(|]|\s+[A-Za-z])", re.IGNORECASE)
_CONCAT_CODATA_RE = re.compile(r"(?:\d+\.\d+\(\d+\)){3,}")
_PURE_INT_PAGE_RE = re.compile(r"^\d{1,4}$")
_AXIS_TICK_NUM_RE = re.compile(r"(?<![A-Za-z0-9_.])-?\d+(?:\.\d+)?(?![A-Za-z0-9_.])")
_LEGACY_FIG_CELL_RE = re.compile(
    r"(?:^\s*(?:figure|fig\.?)\s+\d+(?:\s*[:.\-\u2013\u2014]|\s+[A-Za-z])|\bFIG\.\s*\d+\b)",
    re.IGNORECASE,
)
_LEGACY_PURE_NUMERIC_TICK_RE = re.compile(r"^[\d\s.\-+−eE×·^⁰¹²³⁴⁵⁶⁷⁸⁹()]+$")
_DOUBLE_STRUCK_TOKEN_RE = re.compile(r"(?:([A-Za-z0-9])\1){4,}")
_REF_SLICE_RE = re.compile(r"(?:\bdoi\.org/|oi\.org/10\.|\bPMID:\s*\d|\[CrossRef\]|\bet\s+al\.|\barXiv:\d)", re.IGNORECASE)
_LEGEND_PREFIX_RE = re.compile(r"^(?:Fit|In-Plane|Out-of-Plane|Data|Expt|Sim|Model)\s*:", re.IGNORECASE)
_BOOKTABS_SPLIT_CAP_RE = re.compile(
    r"^\s*(?:Table|Tab\.|Figure|Fig\.?)\s*(?:[SA]?\d+|[IVXLC]+)(?:\s*[:.\-\u2013\u2014(|]|\s+[A-Za-z]|\s*$)",
    re.IGNORECASE,
)
_FRONTMATTER_CUE_RE = re.compile(
    r"(?:\b(?:research\s+article|original\s+(?:research|article)|review\s+article|"
    r"article\s+info|department\s+of|university|published\s+(?:on|online)|"
    r"received\b|accepted\b|available\s+online|corresponding\s+author|"
    r"licensed\s+under|creative\s+commons|cite\s+this|keywords?\s*:|doi\s*:)\b|@)",
    re.IGNORECASE,
)
_MID_NUM_LEFT_RE = re.compile(r"[A-Za-z]\s+([12]\d{0,2})$")
_MID_NUM_RIGHT_RE = re.compile(r"^(\d{1,3})(?:\s|$)")
_PROSE_STOP_SET = frozenset({"the", "of", "and", "in", "to", "a", "for", "with", "is", "are", "that", "as", "by", "on"})
_PROSE_CONT_ALLOW_WORDS = frozenset(
    {
        "and", "or", "of", "in", "to", "for", "with", "by", "at", "on",
        "the", "a", "an", "is", "are", "was", "were", "as", "from", "per",
        "vs", "that", "which", "not", "no", "none", "yes", "all",
    }
)


def _clean_rows(raw_rows: Sequence[Sequence[Any]] | None) -> list[list[str]]:
    if not raw_rows:
        return []
    return [
        ["" if cell is None else " ".join(str(cell).split()) for cell in row]
        for row in raw_rows
    ]


def _tokenize_table_text(text: str) -> list[str]:
    tokens: list[str] = []
    for raw in text.lower().split():
        tok = raw.strip(_EDGE_PUNCT)
        tokens.append(tok if tok else raw)
    return [t for t in tokens if t]


def _table_tokens(rows: Sequence[Sequence[str | None]]) -> list[str]:
    tokens: list[str] = []
    for row in rows:
        for cell in row:
            if cell is None:
                continue
            tokens.extend(_tokenize_table_text(str(cell)))
    return tokens


def table_cell_jaccard(
    rows1: Sequence[Sequence[str | None]],
    rows2: Sequence[Sequence[str | None]],
) -> float:
    """Compute multiset Jaccard similarity over normalized table cell tokens."""
    t1 = _table_tokens(rows1)
    t2 = _table_tokens(rows2)
    if not t1 or not t2:
        return 0.0
    c1 = Counter(t1)
    c2 = Counter(t2)
    inter = sum((c1 & c2).values())
    union = sum((c1 | c2).values())
    return inter / union if union > 0 else 0.0


def table_quality_score(rows: Sequence[Sequence[str | None]]) -> float:
    """Score structural quality of an extracted 2D table in ``[0.0, 1.0]``."""
    if not rows:
        return 0.0
    row_lengths = [len(r) for r in rows]
    n_rows = len(rows)
    max_cols = max(row_lengths, default=0)
    if max_cols == 0:
        return 0.0

    non_empty_lens = [
        len(str(cell).strip())
        for row in rows
        for cell in row
        if cell is not None and str(cell).strip()
    ]
    total_cells = sum(row_lengths)
    if not non_empty_lens or total_cells == 0:
        return 0.0

    non_empty_ratio = len(non_empty_lens) / total_cells
    mode_cols = Counter(row_lengths).most_common(1)[0][1]
    col_consistency = 0.5 * (mode_cols / n_rows) + 0.5 * (min(row_lengths) / max_cols)
    non_empty_row_ratio = (
        sum(1 for row in rows if any(c is not None and str(c).strip() for c in row)) / n_rows
    )
    content_score = 0.45 * non_empty_ratio + 0.30 * col_consistency + 0.25 * non_empty_row_ratio

    row_factor = 1.0 if n_rows >= 2 else 0.25
    col_factor = 1.0 if max_cols >= 2 else 0.20

    median_len = statistics.median(non_empty_lens)
    if median_len > 100:
        prose_factor = max(0.05, min(0.25, 25.0 / median_len))
    elif median_len > 60:
        prose_factor = 1.0 - 0.5 * ((median_len - 60.0) / 40.0)
    else:
        prose_factor = 1.0

    score = row_factor * col_factor * prose_factor * content_score
    return max(0.0, min(1.0, float(score)))


def is_plausible_table(
    rows: Sequence[Sequence[str | None]],
    *,
    source_backend: str = "",
    page_num: int | None = None,
    bbox: tuple[float, float, float, float] | None = None,
    page_height: float | None = None,
) -> bool:
    """Reject empty vector plot grids, TOC blocks, figure/caption boxes, and mid-word sliced prose."""
    clean = _clean_rows(rows)
    n_rows = len(clean)
    if n_rows < 2:
        return False
    max_cols = max((len(r) for r in clean), default=0)
    if max_cols < 2:
        return False

    norm_rows = [list(r) + [""] * (max_cols - len(r)) for r in clean]
    total_cells = sum(len(r) for r in norm_rows)
    non_empty = [c for r in norm_rows for c in r if c]
    n_non_empty = len(non_empty)
    if total_cells == 0 or n_non_empty < 3 or (total_cells > 4 and n_non_empty < 4):
        return False

    fill = n_non_empty / total_cells
    if fill < 0.30 or (total_cells >= 12 and fill < 0.35):
        return False

    # Reject tables confined to top running header or bottom footer bands on ANY page.
    numeric_cells_all = sum(
        1
        for c in non_empty
        if _is_numeric_phrase(c)
        or re.search(r"\b\d+(?:\.\d+)?\s*(?:[%°]|[a-zA-Z]+/[a-zA-Z]+)\b", c)
    )
    numeric_ratio_all = numeric_cells_all / n_non_empty
    if bbox is not None and page_height is not None and page_height > 0:
        if (bbox[3] <= 0.08 * page_height or bbox[1] >= 0.92 * page_height) and n_rows <= 4 and numeric_ratio_all < 0.25:
            return False

    # Reject running page headers/mastheads on any page (e.g. DOI URLs, "7 of 21", journal mastheads).
    row0_joined_hdr = " ".join(c for c in norm_rows[0] if c)
    if n_rows <= 4 and (numeric_ratio_all < 0.35 or n_rows <= 2):
        if re.search(
            r"(?:https?://|doi\.org/|10\.\d{4,}/|\b\d+\s+of\s+\d+\b|"
            r"\b(?:ACS\s+Omega|RSC\s+Advances|Nature\s+Communications|Scientific\s+Reports|PLOS\s+ONE)\b)",
            row0_joined_hdr,
            re.IGNORECASE,
        ):
            return False

    sb_low = source_backend.lower()
    if any(tag in sb_low for tag in ("booktabs", "visual", "caption_rescue", "vector_")):
        if re.search(
            r"(?:www\.[a-z0-9\-]+\.[a-z]{2,}|https?://|doi\.org/|scientificreports|pubs\.acs\.org)",
            row0_joined_hdr,
            re.IGNORECASE,
        ):
            top_nums = sum(
                1 for r in norm_rows[:2] for c in r if c and _is_numeric_phrase(c)
            )
            if top_nums < 3:
                return False
        bib_rows = sum(
            1
            for r in norm_rows
            if re.match(
                r"^(?:\[\d{1,3}\]|\d{1,3})\s+[A-Z]\.\s*[A-Z]",
                " ".join(c for c in r if c).strip(),
            )
            or len(re.findall(r"(?:\b\d{1,3}\s+[A-Z]\.\s*[A-Z]|DOI:\s*10\.\d{4,}/|10\.\d{4,}/\S+)", " ".join(c for c in r if c))) >= 2
        )
        if bib_rows / max(1, n_rows) >= 0.30 or (max_cols == 2 and bib_rows >= 2):
            return False

    # Reject chart/plot-axis ladders and month-axis bar charts.
    _MONTH_TOKEN_RE = re.compile(r"\b(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)\b")
    if any(len(_MONTH_TOKEN_RE.findall(c)) >= 6 for c in non_empty):
        return False
    if max_cols <= 3 and (1.0 - fill) >= 0.40:
        if any(len(_AXIS_TICK_NUM_RE.findall(c)) >= 6 for c in non_empty):
            return False

    # Reject 2-column body-prose fragments and 2-column chart/plot axis ladders.
    if max_cols == 2:
        prose_like_2col = sum(
            1
            for c in non_empty
            if (len(c.split()) >= 6 and len(c) >= 38) or bool(re.search(r"[a-z]{3,}-$", c))
        )
        if prose_like_2col / n_non_empty > 0.50 and numeric_ratio_all < 0.15:
            return False
        sparse_rows_2 = sum(1 for r in norm_rows if sum(1 for c in r if c) <= 1)
        col0_empty_2 = sum(1 for r in norm_rows if not r[0])
        col1_empty_2 = sum(1 for r in norm_rows if not r[1])
        empty_col_frac = max(col0_empty_2, col1_empty_2) / n_rows
        short_tick_frac = sum(1 for c in non_empty if len(c) <= 8) / n_non_empty
        if sparse_rows_2 / n_rows >= 0.50 and (
            (n_rows >= 5 and empty_col_frac >= 0.70)
            or (empty_col_frac >= 0.50 and short_tick_frac >= 0.75 and numeric_ratio_all >= 0.35)
        ):
            return False
        if n_rows >= 6 and (sparse_rows_2 / n_rows) >= 0.75:
            return False

    # Reject small journal running-footer false positives (e.g. DOI URL + page counter "9 / 16" or pipe)
    if n_rows <= 4 and any("doi.org/10." in c for c in non_empty):
        if any(
            re.fullmatch(r"\d+\s*/\s*\d+", c)
            or re.search(r"\|\s*(?:https?://|\(\d{4}\))", c)
            for c in non_empty
        ):
            return False

    # Reject tables dominated by single-cell sparse rows or completely empty columns (e.g. plot grids).
    is_text_fallback = "text" in source_backend.lower()
    if max_cols >= 3:
        sparse_rows = sum(1 for r in norm_rows if sum(1 for c in r if c) <= 1)
        dense_rows = sum(1 for r in norm_rows if sum(1 for c in r if c) >= max(2, max_cols // 2))
        sparse_cols = {
            c_idx
            for r in norm_rows
            if sum(1 for c in r if c) == 1
            for c_idx, c in enumerate(r)
            if c
        }
        is_multiline_cell_cont = (
            not is_text_fallback
            and dense_rows >= 3
            and fill >= 0.35
            and len(sparse_cols) <= 2
        )
        if (sparse_rows / n_rows) >= 0.50 and not (n_rows <= 3 and fill >= 0.50) and not is_multiline_cell_cont:
            return False
        empty_cols = sum(
            1 for c in range(max_cols) if all(not norm_rows[r][c] for r in range(n_rows))
        )
        if (empty_cols / max_cols) >= 0.50:
            return False

    # Reject CID-font corruption tables, double-struck plot stats boxes, and concatenated plot numbers.
    cid_cells = sum(1 for c in non_empty if "(cid:" in c)
    if cid_cells / n_non_empty >= 0.25:
        return False
    if any(_CONCAT_CODATA_RE.search(c) for c in non_empty):
        return False
    if any(_DOUBLE_STRUCK_TOKEN_RE.search(c) for c in non_empty):
        return False

    # Opt-in legacy strict filters (for reproducible paired before/after benchmark diffs only).
    if os.environ.get("SUPEREXTRACT_LEGACY_TABLE_FILTERS") == "1":
        if any(_LEGACY_FIG_CELL_RE.search(c) for c in non_empty):
            return False
        has_row0_label = any(re.search(r"[A-Za-z]", c) for c in norm_rows[0] if c)
        has_col0_label = any(re.search(r"[A-Za-z]", r[0]) for r in norm_rows if r[0])
        if not has_row0_label and not has_col0_label and (n_rows >= 4 or max_cols >= 3):
            return False
        if not has_row0_label and (n_rows >= 4 or max_cols >= 3):
            if (sum(1 for c in non_empty if _LEGACY_PURE_NUMERIC_TICK_RE.fullmatch(c)) / n_non_empty) >= 0.75:
                return False

    max_cell_len = max(len(c) for c in non_empty)
    med_cell_len = statistics.median(len(c) for c in non_empty)

    # Reject pure-prose callout boxes bounded by two horizontal rules (e.g. Supplementary Information).
    if "booktabs" in source_backend.lower() and n_rows <= 4 and max_cols == 2:
        avg_words = sum(len(c.split()) for c in non_empty) / max(1, n_non_empty)
        no_url_digits = any(
            re.search(r"\d", re.sub(r"(?:https?://\S+|doi\.org/\S+|\S*10\.\d{4,}\S*)", "", c))
            for c in non_empty
        )
        if not no_url_digits and avg_words >= 3.0 and max_cell_len >= 24:
            return False

    # Reject 2-column booktabs plot-legend fragments without a numeric data column.
    if "booktabs" in source_backend.lower() and max_cols == 2:
        if any(_LEGEND_PREFIX_RE.match(c) for c in non_empty):
            col1_cells = [r[1] for r in norm_rows if r[1]]
            col1_num = sum(1 for c in col1_cells if re.search(r"\d", c))
            if not col1_cells or (col1_num / len(col1_cells)) < 0.25:
                return False

    # Reject small plot/diagram frames holding long axis-tick strings or dense caption dumps
    # (preserve genuine ruled 2-column Key | Description scientific tables with short categorical stubs).
    if n_rows <= 4 and max_cols <= 3:
        is_key_desc_booktabs = (
            "booktabs" in sb_low
            and max_cols == 2
            and n_rows >= 3
            and all(len(r[0]) <= 45 for r in norm_rows if r[0])
            and sum(1 for r in norm_rows if r[0]) >= n_rows - 1
        )
        if not is_key_desc_booktabs and (max_cell_len > 260 or med_cell_len > 85):
            return False
        if max_cell_len > 90 and any(len(_AXIS_TICK_NUM_RE.findall(c)) >= 8 for c in non_empty):
            return False
        if n_rows <= 3 and max_cols <= 2 and any(len(_AXIS_TICK_NUM_RE.findall(c)) >= 5 for c in non_empty):
            return False

    # Reject 2-3 column Table of Contents blocks (check all rows as well as body rows).
    if max_cols in (2, 3):
        if any(_TOC_HEADER_RE.match(c) for c in norm_rows[0] if c):
            return False
        if n_rows >= 4:
            toc_sec_all = sum(
                1
                for r in norm_rows
                if _TOC_ENTRY_RE.search(r[0] if max_cols == 2 else f"{r[0]} {r[1]}".strip())
            )
            toc_pg_all = sum(1 for r in norm_rows if _PURE_INT_PAGE_RE.match(r[-1]))
            if (toc_sec_all / n_rows) >= 0.50 and (toc_pg_all / n_rows) >= 0.60:
                return False

    # Reject bibliography / DOI slices and split-URL text-fallback artifacts.
    is_text_fallback = "text" in source_backend.lower()
    if (is_text_fallback or ("pdfplumber" in source_backend.lower() and n_rows <= 5)) and max_cols <= 4:
        if any(_REF_SLICE_RE.search(c) for c in non_empty) and not any(
            _TABLE_CAPTION_CUE_RE.search(c) for c in non_empty
        ):
            return False
    if is_text_fallback and sum(1 for c in norm_rows[0] if c.startswith((".", "/"))) >= 2:
        return False

    # Reject sliced table captions or prose paragraphs torn across fake text-strategy columns
    # (e.g. "characteristi | es" or "mposite | s").
    row0_joined = " ".join(c for c in norm_rows[0] if c)
    if max_cols >= 3 and sum(1 for c in norm_rows[0] if c) >= 2 and _TABLE_CAPTION_SLICE_RE.match(row0_joined):
        return False

    if max_cols >= 3 and source_backend.lower() != "apex_planar":
        midword_pairs = 0
        for r in norm_rows:
            for c_idx in range(max_cols - 1):
                left = r[c_idx]
                right = r[c_idx + 1]
                if not left or not right:
                    continue
                if re.search(r"[a-z]{2,}$", left):
                    m_first = re.match(r"^([a-z]{1,8})(?![A-Za-z])", right)
                    if m_first is not None:
                        w = m_first.group(1)
                        if w not in _PROSE_CONT_ALLOW_WORDS and (len(w) <= 3 or is_text_fallback):
                            midword_pairs += 1
                elif (page_num == 1 or n_rows <= 5) and re.search(r"[A-Z]{2,}$", left):
                    if re.match(r"^[A-Z]{2,8}(?![A-Za-z])", right):
                        midword_pairs += 1
                m_nl = _MID_NUM_LEFT_RE.search(left)
                m_nr = _MID_NUM_RIGHT_RE.match(right)
                if m_nl and m_nr:
                    combined_yr = m_nl.group(1) + m_nr.group(1)
                    if len(combined_yr) == 4 and (combined_yr.startswith(("19", "20"))):
                        if page_num == 1 or n_rows <= 5 or any(_FRONTMATTER_CUE_RE.search(c) for c in r if c):
                            return False
        if midword_pairs >= 2 or (is_text_fallback and midword_pairs >= 1):
            return False

    if page_num == 1:
        frontmatter_hits = sum(1 for c in non_empty if _FRONTMATTER_CUE_RE.search(c))
        numeric_cells = sum(
            1
            for c in non_empty
            if _is_numeric_phrase(c)
            or re.search(r"\b\d+(?:\.\d+)?\s*(?:[%°]|[a-zA-Z]+/[a-zA-Z]+)\b", c)
        )
        numeric_ratio = numeric_cells / n_non_empty
        if frontmatter_hits >= 2 and numeric_ratio < 0.25:
            return False
        if frontmatter_hits >= 1 and (n_rows <= 5 or max_cols == 2) and numeric_ratio < 0.20:
            return False
        if med_cell_len > 55 and numeric_ratio < 0.15:
            return False

    return table_quality_score(norm_rows) >= (0.45 if is_text_fallback else 0.30)


def _split_md_row(line: str) -> list[str]:
    stripped = line.strip()
    if stripped.startswith("|"):
        stripped = stripped[1:]
    if stripped.endswith("|") and not stripped.endswith("\\|"):
        stripped = stripped[:-1]
    cells = re.split(r"(?<!\\)\|", stripped)
    return [" ".join(c.replace("\\|", "|").split()) for c in cells]


def parse_markdown_tables(md: str) -> list[list[list[str]]]:
    """Extract GFM pipe tables from Markdown outside fenced code blocks."""
    if not md:
        return []
    lines = md.splitlines()
    tables: list[list[list[str]]] = []
    fence_char: str | None = None
    fence_len = 0
    i = 0

    while i < len(lines):
        line = lines[i]
        fence_match = _FENCE_OPEN_RE.match(line)
        if fence_match:
            marker = fence_match.group(1)
            if fence_char is None:
                fence_char = marker[0]
                fence_len = len(marker)
                i += 1
                continue
            if marker[0] == fence_char and len(marker) >= fence_len and line.strip() == marker:
                fence_char = None
                fence_len = 0
                i += 1
                continue

        if fence_char is not None:
            i += 1
            continue

        if i + 1 < len(lines) and "|" in line and _TABLE_SEP_LINE_RE.match(lines[i + 1]):
            rows = [_split_md_row(line)]
            j = i + 2
            while j < len(lines):
                row_line = lines[j].strip()
                if not row_line or "|" not in row_line:
                    break
                if _TABLE_SEP_LINE_RE.match(row_line):
                    j += 1
                    continue
                rows.append(_split_md_row(row_line))
                j += 1
            if len(rows) >= 2 and max((len(r) for r in rows), default=0) >= 2:
                tables.append(rows)
            i = j
            continue
        i += 1
    return tables


def _is_markdown_table_block(block: str) -> bool:
    lines = [ln.strip() for ln in block.splitlines() if ln.strip()]
    if len(lines) < 2:
        return False
    return "|" in lines[0] and bool(_TABLE_SEP_LINE_RE.match(lines[1]))


def replace_matching_markdown_table(
    page_md: str,
    old_rows: list[list[str]],
    new_rows: list[list[str]],
) -> str:
    """Replace the Markdown table matching ``old_rows`` in-place with ``new_rows``."""
    old_md = markdown_table(old_rows)
    new_md = markdown_table(new_rows)
    if not new_md:
        return page_md
    if old_md and old_md in page_md:
        return page_md.replace(old_md, new_md, 1)

    blocks = [b for b in re.split(r"\n{2,}", page_md.strip()) if b.strip()]
    best_idx: int | None = None
    best_sim = 0.0
    table_indices: list[int] = []
    for idx, blk in enumerate(blocks):
        if _is_markdown_table_block(blk):
            table_indices.append(idx)
            parsed = parse_markdown_tables(blk)
            if parsed:
                sim = table_cell_jaccard(parsed[0], old_rows)
                if sim > best_sim:
                    best_sim = sim
                    best_idx = idx

    if best_idx is not None and best_sim > 0.0:
        blocks[best_idx] = new_md
        return "\n\n".join(blocks)
    if len(table_indices) == 1:
        blocks[table_indices[0]] = new_md
        return "\n\n".join(blocks)
    return place_unmatched_table(page_md, new_rows)


def place_unmatched_table(page_md: str, rows: list[list[str]]) -> str:
    """Replace raw prose-table blocks in-place on ``page_md`` or append at end of page."""
    new_md = markdown_table(rows)
    if not new_md:
        return page_md
    if new_md in page_md:
        return page_md

    table_token_set = set(_table_tokens(rows))
    if not table_token_set:
        return f"{page_md.rstrip()}\n\n{new_md}" if page_md.strip() else new_md

    blocks = [b.strip() for b in re.split(r"\n{2,}", page_md.strip()) if b.strip()]
    eligible_stats: list[tuple[bool, int, int]] = []
    for blk in blocks:
        if blk.startswith("#") or blk.startswith("![") or _is_markdown_table_block(blk):
            eligible_stats.append((False, 0, 0))
            continue
        toks = _tokenize_table_text(blk)
        if not toks:
            eligible_stats.append((False, 0, 0))
            continue
        hits = sum(1 for t in toks if t in table_token_set)
        eligible = (hits / len(toks)) >= 0.70
        eligible_stats.append((eligible, hits, len(toks)))

    # Collect maximal contiguous runs of eligible blocks so tables split across
    # column fragments by PyMuPDF are replaced as one clean Markdown table.
    best_span: tuple[int, int] | None = None
    best_score = (-1, -1.0)
    idx = 0
    while idx < len(blocks):
        if not eligible_stats[idx][0]:
            idx += 1
            continue
        end = idx
        total_hits = 0
        total_toks = 0
        while end < len(blocks) and eligible_stats[end][0]:
            total_hits += eligible_stats[end][1]
            total_toks += eligible_stats[end][2]
            end += 1
        if total_toks >= 3 and (total_hits / total_toks) >= 0.70:
            cand_score = (total_hits, total_hits / total_toks)
            if cand_score > best_score:
                best_score = cand_score
                best_span = (idx, end)
        idx = end

    if best_span is not None:
        s, e = best_span
        updated = blocks[:s] + [new_md] + blocks[e:]
        return "\n\n".join(updated)

    return f"{page_md.rstrip()}\n\n{new_md}" if page_md.strip() else new_md


def _bbox_vertical_overlap_ratio(b1: BBox, b2: BBox) -> float:
    inter = max(0.0, min(b1[3], b2[3]) - max(b1[1], b2[1]))
    h1 = max(1.0, b1[3] - b1[1])
    h2 = max(1.0, b2[3] - b2[1])
    return inter / min(h1, h2)


_HDR_NUMERIC_CELL_RE = re.compile(
    r"^(?:\(?\s*[+\-−]?\d+(?:[.,]\d+)?(?:\s*[±+\-−]\s*\d+(?:[.,]\d+)?)?\s*[*†‡§#]*\s*\)?|"
    r"[+\-−]?\d+(?:[.,]\d+)?\s*\(\s*(?:\d+(?:[.,]\d+)?|NA|N/A)\s*\))$",
    re.IGNORECASE,
)


_HDR_UNIT_SUBHEADER_RE = re.compile(
    r"(?:^\s*[\(\[]\s*[A-Za-z°Ωµμ%·/\-\d\s]{1,22}\s*[\)\]]\s*$|"
    r"[\(\[]\s*(?:%|°[CF]?|K|s|ms|min|h|Hz|nm|µm|μm|mm|cm|m|mg|g|kg|mL|L|M|mM|µM|μM|mol|Pa|kPa|MPa|GPa|"
    r"V|mV|kV|A|mA|µA|μA|W|mW|J|kJ|eV|Ω|F|mF|ppm|ppb|Å|Debye|cm2|cm-1|cm-2|s-1|V1/2|mol-1)[^)\]]*[\)\]])",
    re.IGNORECASE,
)


def detect_table_header_rows(rows: Sequence[Sequence[Any]]) -> int:
    """Detect whether a table has 2-3 spanning or unit-bearing header rows above its numeric body."""
    if not rows or len(rows) < 3:
        return 1
    clean = _clean_rows(rows)
    max_cols = max((len(r) for r in clean), default=0)
    if max_cols < 3:
        return 1
    norm = [list(r) + [""] * (max_cols - len(r)) for r in clean]

    def _is_num_data(c: str) -> bool:
        s = c.strip()
        if not s or re.fullmatch(r"\(\s*n\s*=\s*\d+\s*\)", s, re.IGNORECASE):
            return False
        if _HDR_UNIT_SUBHEADER_RE.search(s):
            return False
        return bool(_HDR_NUMERIC_CELL_RE.match(s) or re.match(r"^[+\-−]?\d+(?:\.\d+)?\s*[±×]", s))

    r1_non_e = [c for c in norm[1] if c]
    row1_is_unit_row = (
        len(r1_non_e) >= 2
        and sum(1 for c in r1_non_e if _HDR_UNIT_SUBHEADER_RE.search(c)) >= max(2, len(r1_non_e) // 2)
        and not any(_is_num_data(c) for c in r1_non_e)
    )
    row0_has_span = (
        any(not c for c in norm[0][1:])
        or (norm[1][0] == "" and sum(1 for c in norm[1][1:] if c) >= 2)
        or row1_is_unit_row
    )
    if not row0_has_span:
        return 1
    r1_vals = [c for c in norm[1][1:] if c]
    if len(r1_vals) < 2 or any(_is_num_data(c) for c in r1_vals):
        return 1
    if re.match(r"^\[\d+\]", norm[1][0]):
        return 1
    if any(_is_num_data(c) for c in norm[2][1:] if c):
        return 2
    if len(norm) >= 4 and sum(1 for c in norm[2][1:] if c) >= 2 and any(_is_num_data(c) for c in norm[3][1:] if c):
        return 3
    return 1


def infer_multicolumn_headers(
    raw_rows: Sequence[Sequence[Any]],
    header_row_count: int = 1,
    span_map: dict[tuple[int, int], tuple[int, int]] | None = None,
) -> tuple[int, list[str], list[list[str]]]:
    """Infer composite column headers and propagate ``\\multirow`` cells in multi-row headers.

    Returns ``(header_rows, col_headers, normalized_rows)``.
    """
    rows = _clean_rows(raw_rows)
    if not rows:
        return 1, [], []
    width = max((len(r) for r in rows), default=0)
    if width == 0:
        return 1, [], []

    norm_rows = [list(r) + [""] * (width - len(r)) for r in rows]
    hdr_count = max(1, min(int(header_row_count), len(norm_rows)))
    if hdr_count == 1:
        return 1, list(norm_rows[0]), norm_rows

    spans = dict(span_map) if span_map else {}
    # Map (r, c) -> (r, parent_c) for horizontal spans covering c.
    covered_by_hspan: dict[tuple[int, int], tuple[int, int]] = {}
    hspan_ranges: dict[tuple[int, int], tuple[int, int]] = {}

    for r in range(hdr_count - 1):
        c = 0
        while c < width:
            if (r, c) in covered_by_hspan:
                c += 1
                continue
            val = norm_rows[r][c]
            if not val:
                c += 1
                continue

            explicit = spans.get((r, c))
            if explicit is not None and explicit[1] > 1:
                c_end = min(width, c + explicit[1])
                hspan_ranges[(r, c)] = (c, c_end)
                for cc in range(c, c_end):
                    covered_by_hspan[(r, cc)] = (r, c)
                c = c_end
                continue

            # Infer horizontal parent span when trailing cells in row r are empty
            # (or duplicate the parent label) while lower header rows have labels.
            c_end = c + 1
            while c_end < width:
                if any(bool(norm_rows[above][c_end]) for above in range(r)):
                    break
                next_val = norm_rows[r][c_end]
                has_lower_content = any(bool(norm_rows[rr][c_end]) for rr in range(r + 1, hdr_count))
                if next_val == "" and has_lower_content and (r, c_end) not in covered_by_hspan:
                    # Do not bleed a column's own upper label sideways onto an independent
                    # sibling column (e.g. "Best: Case" + "Architecture" -> "Best: Architecture")
                    # when c is a single-column stub/index pair and c_end is a distinct noun.
                    if r == 0 and c_end == c + 1 and norm_rows[r + 1][c]:
                        right_empty_more = (
                            c_end + 1 < width
                            and norm_rows[r][c_end + 1] == ""
                            and any(bool(norm_rows[rr][c_end + 1]) for rr in range(r + 1, hdr_count))
                        )
                        cur_low = norm_rows[r + 1][c].strip()
                        nxt_low = norm_rows[r + 1][c_end].strip()
                        if (
                            not right_empty_more
                            and re.fullmatch(r"(?:No\.?|Case|ID|Type|Name|Unit|Units)", cur_low, re.IGNORECASE)
                            and len(nxt_low) >= 6
                            and not re.search(r"[\(\[][A-Za-z%°Ωµ]", nxt_low)
                        ):
                            break
                    c_end += 1
                elif (
                    next_val == val
                    and has_lower_content
                    and any(bool(norm_rows[rr][c]) for rr in range(r + 1, hdr_count))
                    and norm_rows[r + 1][c] != norm_rows[r + 1][c_end]
                ):
                    c_end += 1
                else:
                    break

            if c_end - c >= 2:
                hspan_ranges[(r, c)] = (c, c_end)
                for cc in range(c, c_end):
                    covered_by_hspan[(r, cc)] = (r, c)
                c = c_end
            else:
                c += 1

    # Propagate \multirow header cells downward so no empty header cell remains.
    for r in range(hdr_count - 1):
        for c in range(width):
            if (r, c) in hspan_ranges:
                continue
            parent = covered_by_hspan.get((r, c))
            if parent is not None and parent != (r, c):
                continue
            val = norm_rows[r][c]
            if not val:
                continue

            explicit = spans.get((r, c))
            if explicit is not None and explicit[0] > 1:
                max_r = min(hdr_count, r + explicit[0])
                for rr in range(r + 1, max_r):
                    if not norm_rows[rr][c] and (rr, c) not in covered_by_hspan:
                        norm_rows[rr][c] = val
                continue

            if all(
                norm_rows[rr][c] == "" and (rr, c) not in covered_by_hspan
                for rr in range(r + 1, hdr_count)
            ):
                for rr in range(r + 1, hdr_count):
                    norm_rows[rr][c] = val

    col_headers: list[str] = []
    for c in range(width):
        path: list[str] = []
        for r in range(hdr_count):
            parent = covered_by_hspan.get((r, c))
            tok = norm_rows[parent[0]][parent[1]] if parent is not None else norm_rows[r][c]
            tok = tok.strip()
            if tok and (not path or path[-1] != tok):
                path.append(tok)
        col_headers.append(": ".join(path))

    return hdr_count, col_headers, norm_rows


def extract_header_and_body_spans(
    raw_rows: Sequence[Sequence[Any]],
    *,
    header_row_count: int = 1,
    explicit_spans: dict[tuple[int, int], tuple[int, int]] | None = None,
) -> dict[tuple[int, int], tuple[int, int]]:
    """Compute non-overlapping ``(rowspan, colspan)`` map for header and stub-body cells."""
    rows = _clean_rows(raw_rows)
    if not rows:
        return {}
    width = max((len(r) for r in rows), default=0)
    if width < 2:
        return {}
    norm_rows = [list(r) + [""] * (width - len(r)) for r in rows]
    hdr_count = max(1, min(int(header_row_count), len(norm_rows)))
    spans: dict[tuple[int, int], tuple[int, int]] = dict(explicit_spans or {})
    occupied: set[tuple[int, int]] = set()
    for (r0, c0), (rs, cs) in spans.items():
        for rr in range(r0, min(len(norm_rows), r0 + rs)):
            for cc in range(c0, min(width, c0 + cs)):
                occupied.add((rr, cc))

    # 1. Header horizontal spans and vertical multirow spans
    if hdr_count > 1:
        for r in range(hdr_count - 1):
            c = 0
            while c < width:
                if (r, c) in occupied or not norm_rows[r][c]:
                    c += 1
                    continue
                val = norm_rows[r][c]
                c_end = c + 1
                while c_end < width:
                    if (r, c_end) in occupied or any(bool(norm_rows[ab][c_end]) for ab in range(r)):
                        break
                    nxt = norm_rows[r][c_end]
                    has_low = any(bool(norm_rows[rr][c_end]) for rr in range(r + 1, hdr_count))
                    if not has_low:
                        break
                    if nxt == "" or (nxt == val and norm_rows[r + 1][c] != norm_rows[r + 1][c_end]):
                        c_end += 1
                    else:
                        break
                if c_end - c >= 2:
                    spans[(r, c)] = (1, c_end - c)
                    for cc in range(c, c_end):
                        occupied.add((r, cc))
                    c = c_end
                    continue
                if all(
                    norm_rows[rr][c] in ("", val) and (rr, c) not in occupied
                    for rr in range(r + 1, hdr_count)
                ):
                    rs = hdr_count - r
                    spans[(r, c)] = (rs, 1)
                    for rr in range(r, hdr_count):
                        occupied.add((rr, c))
                c += 1

    # 2. Body vertical rowspan runs in col 0 (when col 0 is empty and >=2 data cols exist)
    if len(norm_rows) >= hdr_count + 2 and width >= 3:
        r = hdr_count
        while r < len(norm_rows):
            c0_val = norm_rows[r][0]
            if not c0_val or _is_numeric_phrase(c0_val) or (r, 0) in occupied:
                r += 1
                continue
            run = 1
            while r + run < len(norm_rows):
                rr = r + run
                if norm_rows[rr][0] or (rr, 0) in occupied:
                    break
                if sum(1 for v in norm_rows[rr][1:] if v) < 2:
                    break
                run += 1
            if run >= 2:
                spans[(r, 0)] = (run, 1)
                for rr in range(r, r + run):
                    occupied.add((rr, 0))
                r += run
            else:
                r += 1

    return spans


_SECTION_SUBHEADER_RE = re.compile(
    r"(?:,\s*n\s*\(%\)\s*$|,\s*mean\s*±|,\s*median\b|:\s*$|\(%\)\s*$|n\s*=\s*\d+)",
    re.IGNORECASE,
)


def consolidate_wrapped_table_rows(
    grid: list[list[str]],
    cell_bboxes: list[list[BBox]],
    *,
    header_rows: int,
    med_h: float,
    rule_ys: Sequence[float] = (),
) -> tuple[list[list[str]], list[list[BBox]]]:
    """Merge wrapped multi-line cell continuations (including 2-column prose tables) safely."""
    if not grid or len(grid) <= header_rows + 1:
        return grid, cell_bboxes
    n_cols = max((len(r) for r in grid), default=0)
    if n_cols < 2:
        return grid, cell_bboxes

    merged_grid: list[list[str]] = []
    merged_bboxes: list[list[BBox]] = []
    for r_i, (r_cells, r_boxes) in enumerate(zip(grid, cell_bboxes)):
        if r_i > header_rows and merged_grid:
            non_e_idxs = [k for k, c in enumerate(r_cells) if c]
            prev_cells = merged_grid[-1]
            prev_boxes = merged_bboxes[-1]
            prev_non_e = [k for k, c in enumerate(prev_cells) if c]
            cur_ry0 = min(b[1] for b in r_boxes)
            prev_ry1 = max(b[3] for b in prev_boxes)
            has_rule_between = any(prev_ry1 < ry < cur_ry0 for ry in rule_ys)
            in_gap = -0.35 * max(med_h, 6.0) <= cur_ry0 - prev_ry1 <= 1.65 * max(med_h, 6.0)
            if in_gap and not has_rule_between and non_e_idxs:
                # Never merge a section-subheader row (e.g. "Type of follow-up, n (%)") upward into a numeric row
                c0_str = str(r_cells[0] or "").strip()
                prev_has_numeric_right = any(_is_numeric_phrase(prev_cells[k]) for k in range(1, len(prev_cells)))
                is_section_subhdr = (
                    non_e_idxs == [0]
                    and bool(c0_str)
                    and (
                        bool(_SECTION_SUBHEADER_RE.search(c0_str))
                        or (
                            prev_has_numeric_right
                            and c0_str[0].isupper()
                            and not str(prev_cells[0] or "").rstrip().endswith(("-", ",", "(", "/"))
                        )
                    )
                )
                # Never collide two standalone numeric values in the same column
                has_num_collision = any(
                    k > 0 and _is_numeric_phrase(prev_cells[k]) and _is_numeric_phrase(r_cells[k])
                    for k in non_e_idxs
                )
                if not is_section_subhdr and not has_num_collision:
                    can_merge_2col = (
                        n_cols == 2
                        and bool(prev_cells[1])
                        and not _is_numeric_phrase(prev_cells[1])
                        and (
                            (not c0_str and bool(r_cells[1]))
                            or (
                                bool(c0_str)
                                and (
                                    c0_str[0].islower()
                                    or c0_str.startswith("(")
                                    or str(prev_cells[0] or "").rstrip().endswith("-")
                                )
                            )
                        )
                    )
                    can_merge_right = (
                        n_cols >= 3
                        and not r_cells[0]
                        and 1 <= len(non_e_idxs) <= 2
                        and len(non_e_idxs) <= max(1, (len(prev_non_e) - 1) // 2)
                        and len(prev_non_e) >= 3
                        and all(bool(prev_cells[k]) for k in non_e_idxs)
                    )
                    can_merge_stub = (
                        n_cols >= 3
                        and non_e_idxs == [0]
                        and len(prev_non_e) >= 3
                        and bool(prev_cells[0])
                        and not _is_numeric_phrase(prev_cells[0])
                        and not _is_numeric_phrase(r_cells[0])
                        and not _ROW_FOOTNOTE_RE.match(r_cells[0])
                    )
                    if can_merge_2col or can_merge_right or can_merge_stub:
                        for k in non_e_idxs:
                            if prev_cells[k] and prev_cells[k].endswith("-") and r_cells[k] and r_cells[k][0].islower():
                                prev_cells[k] = f"{prev_cells[k][:-1]}{r_cells[k]}"
                            else:
                                prev_cells[k] = f"{prev_cells[k]} {r_cells[k]}".strip() if prev_cells[k] else r_cells[k]
                            pb = prev_boxes[k]
                            cb = r_boxes[k]
                            prev_boxes[k] = (
                                min(pb[0], cb[0]),
                                min(pb[1], cb[1]),
                                max(pb[2], cb[2]),
                                max(pb[3], cb[3]),
                            )
                        continue
        merged_grid.append(list(r_cells))
        merged_bboxes.append(list(r_boxes))
    return merged_grid, merged_bboxes


def _normalize_booktabs_cell_text(text: str) -> str:
    """Fix LaTeX degree-circle glyphs (◦C / ∘C) in extracted booktabs cells."""
    return re.sub(r"[\u25E6\u2218]\s*([CF]\b)", r"°\1", text)


def _phrases_from_word_row(
    rw: list[Any],
    gap_thr: float,
) -> list[tuple[float, float, str]]:
    rw_sorted = sorted(rw, key=lambda w: float(w[0]))
    phrases: list[list[Any]] = [
        [float(rw_sorted[0][0]), float(rw_sorted[0][2]), [str(rw_sorted[0][4])]]
    ]
    for w in rw_sorted[1:]:
        wx0, wx1, wtxt = float(w[0]), float(w[2]), str(w[4])
        if wx0 - phrases[-1][1] <= gap_thr:
            phrases[-1][1] = max(phrases[-1][1], wx1)
            phrases[-1][2].append(wtxt)
        else:
            phrases.append([wx0, wx1, [wtxt]])
    return [(p[0], p[1], _normalize_booktabs_cell_text(" ".join(p[2]))) for p in phrases]


def _cluster_words_into_rows(
    words_list: list[Any],
    row_tol: float,
) -> list[list[Any]]:
    if not words_list:
        return []
    ordered = sorted(words_list, key=lambda w: ((float(w[1]) + float(w[3])) / 2.0, float(w[0])))
    word_rows: list[list[Any]] = []
    for w in ordered:
        ym = (float(w[1]) + float(w[3])) / 2.0
        if not word_rows or abs(ym - word_rows[-1][0]) > row_tol:
            word_rows.append([ym, [w]])
        else:
            word_rows[-1][1].append(w)
            word_rows[-1][0] = sum(
                (float(x[1]) + float(x[3])) / 2.0 for x in word_rows[-1][1]
            ) / len(word_rows[-1][1])
    return [rw for _, rw in word_rows]


_NUMERIC_PHRASE_RE = re.compile(
    r"^(?:[-+−–—]?\s*\d+(?:[.,]\d+)?(?:\(\d{1,3}\))?(?:[eE][+-]?\d+)?(?:\s*[×x*·]\s*10[⁻⁺\-−]?\d+)?"
    r"(?:\s*[±]\s*\d+(?:[.,]\d+)?)?(?:\s*[-–—]\s*[-+−]?\d+(?:[.,]\d+)?)?(?:\s*[%°])?"
    r"|\[\d+(?:\s*[-–,]\s*\d+)*\]|[-–—]{1,3}|n\.?\s*d\.?)$",
    re.IGNORECASE,
)


def _is_numeric_phrase(txt: str) -> bool:
    s = " ".join(str(txt or "").split()).strip()
    return bool(s and _NUMERIC_PHRASE_RE.fullmatch(s))


def _split_interval_recursive(
    ix0: float,
    ix1: float,
    phrase_rows: Sequence[Sequence[tuple[float, float, str]]],
    *,
    min_gap: float = 2.0,
    _depth: int = 0,
) -> list[list[float]]:
    if _depth >= 24 or (ix1 - ix0) < 8.0:
        return [[ix0, ix1]]
    row_phrases: list[list[tuple[float, float, str]]] = []
    for pr in phrase_rows:
        in_iv = [p for p in pr if p[1] >= ix0 - 1.0 and p[0] <= ix1 + 1.0]
        if in_iv:
            row_phrases.append(sorted(in_iv, key=lambda p: (p[0], p[1])))
    iv_w = max(1.0, ix1 - ix0)
    non_span_rows = [
        rp
        for rp in row_phrases
        if not (len(rp) == 1 and (rp[0][1] - rp[0][0]) >= 0.70 * iv_w)
    ]
    active_rows = len(non_span_rows)
    if active_rows < 3:
        return [[ix0, ix1]]

    raw_cuts: list[float] = []
    for rp in non_span_rows:
        for k in range(len(rp) - 1):
            gap = rp[k + 1][0] - rp[k][1]
            if gap >= min_gap:
                cut = 0.5 * (rp[k][1] + rp[k + 1][0])
                if ix0 + 4.0 < cut < ix1 - 4.0:
                    raw_cuts.append(cut)
    if not raw_cuts:
        return [[ix0, ix1]]

    raw_cuts.sort()
    cand_cuts: list[float] = []
    for c in raw_cuts:
        if not cand_cuts or c - cand_cuts[-1] >= 1.5:
            cand_cuts.append(c)

    best_score: tuple[float, float, float] | None = None
    best_cut: float | None = None
    for x_cut in cand_cuts:
        both_sides = 0
        crossing = 0
        left_txts: list[str] = []
        right_txts: list[str] = []
        min_gap_w = float("inf")
        for rp in non_span_rows:
            if any(p[0] < x_cut - 1.5 and p[1] > x_cut + 1.5 for p in rp):
                crossing += 1
                continue
            ls = [p for p in rp if p[1] <= x_cut + 0.5]
            rs = [p for p in rp if p[0] >= x_cut - 0.5]
            if ls and rs:
                g = rs[0][0] - ls[-1][1]
                if g >= min_gap:
                    both_sides += 1
                    if g < min_gap_w:
                        min_gap_w = g
            left_txts.extend(p[2] for p in ls)
            right_txts.extend(p[2] for p in rs)
        if not left_txts or not right_txts:
            continue
        left_num = sum(1 for t in left_txts if _is_numeric_phrase(t)) / len(left_txts)
        right_num = sum(1 for t in right_txts if _is_numeric_phrase(t)) / len(right_txts)
        type_diff = abs(left_num - right_num)
        valid = (
            (both_sides >= max(2, int(0.55 * active_rows)) and crossing <= max(1, int(0.15 * active_rows)))
            or (both_sides >= 2 and crossing <= max(1, int(0.20 * active_rows)) and type_diff >= 0.55)
        )
        if not valid:
            continue
        score = (both_sides - 3.0 * crossing, round(type_diff, 3), min(min_gap_w, 40.0))
        if best_score is None or score > best_score:
            best_score = score
            best_cut = x_cut

    if best_cut is None:
        return [[ix0, ix1]]

    left_bounds = [
        p
        for rp in non_span_rows
        if not any(q[0] < best_cut - 1.5 and q[1] > best_cut + 1.5 for q in rp)
        for p in rp
        if p[1] <= best_cut + 0.5
    ]
    right_bounds = [
        p
        for rp in non_span_rows
        if not any(q[0] < best_cut - 1.5 and q[1] > best_cut + 1.5 for q in rp)
        for p in rp
        if p[0] >= best_cut - 0.5
    ]
    if not left_bounds or not right_bounds:
        return [[ix0, ix1]]

    lx0 = max(ix0, min(p[0] for p in left_bounds))
    lx1 = min(ix1, best_cut - 0.5, max(p[1] for p in left_bounds))
    rx0 = max(ix0, best_cut + 0.5, min(p[0] for p in right_bounds))
    rx1 = min(ix1, max(p[1] for p in right_bounds))
    if lx1 <= lx0 + 0.5 or rx1 <= rx0 + 0.5:
        return [[ix0, ix1]]
    span_w = ix1 - ix0
    left_ivs = (
        _split_interval_recursive(lx0, lx1, phrase_rows, min_gap=min_gap, _depth=_depth + 1)
        if (lx1 - lx0) < span_w - 0.5
        else [[lx0, lx1]]
    )
    right_ivs = (
        _split_interval_recursive(rx0, rx1, phrase_rows, min_gap=min_gap, _depth=_depth + 1)
        if (rx1 - rx0) < span_w - 0.5
        else [[rx0, rx1]]
    )
    return left_ivs + right_ivs


def _solve_column_intervals(
    phrase_rows: Sequence[Sequence[tuple[float, float, str]]],
    *,
    min_gap: float = 2.0,
) -> list[list[float]]:
    """Compute column x-intervals via single-linkage followed by MDL/type-homogeneity splitting."""
    ivs = sorted([px0, px1] for pr in phrase_rows for px0, px1, _ in pr)
    merged: list[list[float]] = []
    for iv in ivs:
        if not merged or iv[0] > merged[-1][1] + min_gap:
            merged.append([iv[0], iv[1]])
        else:
            merged[-1][1] = max(merged[-1][1], iv[1])
    out: list[list[float]] = []
    for ix0, ix1 in merged:
        out.extend(_split_interval_recursive(ix0, ix1, phrase_rows, min_gap=min_gap))
    return out


_ROW_CAPTION_RE = re.compile(
    r"^\s*(?:Table|Tab\.)\s*(?:[SA]?\d+|[IVXLC]+)(?:\s*[:.\-\u2013\u2014(|]|\s+[A-Z])",
    re.IGNORECASE,
)
_ROW_FOOTNOTE_RE = re.compile(
    r"^(?:[a-f*†‡§¶]\s+[A-Za-z]|Notes?\s*:|Sources?\s*:|Adapted\s+from\b)",
    re.IGNORECASE,
)


def _is_pure_unit_cell(text: str) -> bool:
    """Return True if a table cell represents a standalone column unit (e.g. '[mAh g−1]', '(eV)')."""
    from ..normalize.si import normalize_unicode, parse_recognized_unit

    cleaned = normalize_unicode(str(text or "").replace("\xad", "")).strip()
    if not cleaned:
        return False
    had_brackets = False
    if (cleaned.startswith("[") and cleaned.endswith("]")) or (
        cleaned.startswith("(") and cleaned.endswith(")")
    ):
        had_brackets = True
        cleaned = cleaned[1:-1].strip()
    if not cleaned:
        return False
    if re.fullmatch(r"[-+−]?\d+(?:[.,]\d+)?", cleaned):
        return False
    if not had_brackets and cleaned.lower() in {"in", "a", "s", "to", "at", "by", "of", "on", "or", "no", "min", "max"}:
        return False
    return parse_recognized_unit(cleaned) is not None


def classify_table_rows(
    rows: Sequence[Sequence[str]],
    *,
    header_rows: int = 1,
) -> list[str]:
    """Classify each table row into one of 6 structural roles (plus CAPTION)."""
    n_rows = len(rows)
    if n_rows == 0:
        return []
    n_cols = max((len(r) for r in rows), default=0)
    roles = ["DATA_ROW"] * n_rows

    # 1. Leading swallowed CAPTION rows (e.g. "Table 1 Energy densities...")
    cap_end = 0
    while cap_end < min(2, n_rows - 2):
        row = rows[cap_end]
        non_e = [str(c or "").strip() for c in row if str(c or "").strip()]
        joined = " ".join(non_e)
        if _ROW_CAPTION_RE.match(joined) and (
            len(non_e) == 1
            or (len(joined) >= 16 and not any(_is_numeric_phrase(c) for c in row[1:]))
        ):
            roles[cap_end] = "CAPTION"
            cap_end += 1
        else:
            break

    # 2. Trailing FOOTNOTE rows (contiguous trailing block of single-column note/continuation lines)
    foot_start = n_rows
    scan_idx = n_rows
    while scan_idx - 1 >= cap_end + 2 and n_cols >= 3:
        idx = scan_idx - 1
        row = rows[idx]
        c0 = str(row[0] or "").strip() if row else ""
        rest = [str(c or "").strip() for c in row[1:]]
        if c0 and not any(rest):
            scan_idx = idx
        else:
            break
    if scan_idx < n_rows:
        trail_c0 = [str(rows[idx][0] or "").strip() for idx in range(scan_idx, n_rows)]
        has_marker = any(_ROW_FOOTNOTE_RE.match(t) for t in trail_c0)
        all_note_sentences = all(len(t) >= 28 and t.endswith(".") for t in trail_c0)
        if has_marker or all_note_sentences:
            for idx in range(scan_idx, n_rows):
                roles[idx] = "FOOTNOTE"
            foot_start = scan_idx

    # 3. Header block & UNIT_ROW detection
    eff_hdr = max(1, min(int(header_rows or 1), foot_start - cap_end - 1))
    hdr_end = cap_end + eff_hdr
    unit_row_idx: int | None = None
    for idx in range(cap_end + 1, min(cap_end + 4, foot_start - 1)):
        row = rows[idx]
        non_e = [str(c or "").strip() for c in row if str(c or "").strip()]
        if not non_e:
            continue
        if (len(non_e) >= 2 or n_cols == 2) and not any(
            re.fullmatch(r"[-+−]?\d+(?:[.,]\d+)?", c) for c in non_e
        ):
            unit_hits = sum(1 for c in non_e if _is_pure_unit_cell(c))
            if unit_hits / len(non_e) >= 0.50:
                unit_row_idx = idx
                hdr_end = max(hdr_end, idx + 1)
                break

    for idx in range(cap_end, hdr_end):
        if idx == unit_row_idx:
            roles[idx] = "UNIT_ROW"
        elif idx == hdr_end - 1 or (unit_row_idx is not None and idx == unit_row_idx - 1):
            roles[idx] = "LEAF_HEADER"
        else:
            roles[idx] = "SUPER_HEADER"

    # 4. Body SECTION_DIVIDER rows
    for idx in range(hdr_end, foot_start):
        row = rows[idx]
        c0 = str(row[0] or "").strip() if row else ""
        if c0 and not any(str(c or "").strip() for c in row[1:]):
            roles[idx] = "SECTION_DIVIDER"

    return roles


def apply_row_role_structure(table: Any) -> None:
    """Normalize a TableNode using 6-state row roles (pop swallowed captions/footnotes, absorb unit rows)."""
    if not getattr(table, "rows", None) or len(table.rows) < 2:
        return
    roles = classify_table_rows(table.rows, header_rows=getattr(table, "header_rows", 1))
    n_cap = 0
    while n_cap < len(roles) and roles[n_cap] == "CAPTION":
        n_cap += 1
    n_foot = 0
    while n_foot < len(roles) and roles[len(roles) - 1 - n_foot] == "FOOTNOTE":
        n_foot += 1

    if len(table.rows) - n_cap - n_foot < 2:
        return

    if n_cap > 0:
        cap_txt = " ".join(
            str(c or "").strip()
            for r in table.rows[:n_cap]
            for c in r
            if str(c or "").strip()
        ).strip()
        if cap_txt and not getattr(table, "caption", None):
            table.caption = cap_txt

    if n_foot > 0:
        meta = getattr(table, "metadata", None)
        if isinstance(meta, dict):
            fn_list = meta.setdefault("footnotes", [])
            for r in table.rows[len(table.rows) - n_foot :]:
                ft = str(r[0] or "").strip()
                if ft:
                    m_mk = re.match(r"^([a-f*†‡§¶])\s+(.+)$", ft)
                    fn_list.append(
                        {
                            "marker": m_mk.group(1) if m_mk else "*",
                            "text": m_mk.group(2) if m_mk else ft,
                        }
                    )

    if n_cap > 0 or n_foot > 0:
        end_idx = len(table.rows) - n_foot
        table.rows = [list(r) for r in table.rows[n_cap:end_idx]]
        new_cells = []
        for c in getattr(table, "cells", []) or []:
            if n_cap <= c.row < end_idx:
                c.row -= n_cap
                new_cells.append(c)
        if hasattr(table, "cells"):
            table.cells = new_cells
        table.header_rows = max(1, int(getattr(table, "header_rows", 1) or 1) - n_cap)
        if getattr(table, "col_headers", None) and n_cap > 0:
            # Force col_headers rebuild from remaining header rows
            table.col_headers = []
        roles = classify_table_rows(table.rows, header_rows=table.header_rows)

    hdr_count = sum(1 for r in roles if r in {"SUPER_HEADER", "LEAF_HEADER", "UNIT_ROW"})
    if hdr_count > 0 and hdr_count < len(table.rows):
        has_unit_row = any(r == "UNIT_ROW" for r in roles[:hdr_count])
        if hdr_count > int(getattr(table, "header_rows", 1) or 1) or has_unit_row or n_cap > 0:
            table.header_rows = hdr_count
            for c in getattr(table, "cells", []) or []:
                c.is_header = c.row < hdr_count
            n_cols = max((len(r) for r in table.rows), default=0)
            merged_hdrs: list[str] = []
            for c_idx in range(n_cols):
                parts: list[str] = []
                for r_idx in range(hdr_count):
                    row = table.rows[r_idx]
                    val = "" if c_idx >= len(row) or row[c_idx] is None else str(row[c_idx]).replace("\xad", "").strip()
                    if val and (not parts or val != parts[-1]):
                        if roles[r_idx] == "UNIT_ROW" and parts:
                            parts[-1] = f"{parts[-1]} {val}".strip()
                        else:
                            parts.append(val)
                if not parts:
                    merged_hdrs.append("")
                elif len(parts) == 1:
                    merged_hdrs.append(parts[0])
                elif parts[-1].startswith(("(", "[")):
                    merged_hdrs.append(f"{' '.join(parts[:-1])} {parts[-1]}".strip())
                else:
                    merged_hdrs.append(": ".join(parts))
            table.col_headers = merged_hdrs


def _merge_collinear_h_lines(
    lines: list[tuple[float, float, float]],
    *,
    y_tol: float = 1.5,
    x_gap_tol: float = 1.5,
) -> list[tuple[float, float, float]]:
    """Merge segmented horizontal vector segments that form one continuous horizontal rule."""
    if not lines:
        return []
    ordered = sorted(lines, key=lambda item: (item[1], item[0], item[2]))
    bands: list[list[tuple[float, float, float]]] = []
    for seg in ordered:
        if not bands or abs(seg[1] - bands[-1][0][1]) > y_tol:
            bands.append([seg])
        else:
            bands[-1].append(seg)

    merged: list[tuple[float, float, float]] = []
    for band in bands:
        band.sort(key=lambda s: (s[0], s[2]))
        cur_x0, cur_y, cur_x1 = band[0]
        cur_ys = [cur_y]
        for x0, y, x1 in band[1:]:
            if x0 <= cur_x1 + x_gap_tol:
                cur_x1 = max(cur_x1, x1)
                cur_ys.append(y)
            else:
                merged.append((cur_x0, sum(cur_ys) / len(cur_ys), cur_x1))
                cur_x0, cur_y, cur_x1 = x0, y, x1
                cur_ys = [y]
        merged.append((cur_x0, sum(cur_ys) / len(cur_ys), cur_x1))
    return merged


def extract_booktabs_tables_for_page(
    page: Any,
    page_num: int,
    existing_bboxes: list[BBox],
) -> list[TableBlock]:
    """Detect borderless LaTeX booktabs tables bounded by horizontal rules."""
    from ..backends.base import TableBlock

    page_width = float(page.rect.width)
    page_height = float(page.rect.height or 792.0)
    min_full_rule_w = max(70.0, 0.14 * page_width)
    min_partial_rule_w = 15.0
    raw_h_lines: list[tuple[float, float, float]] = []
    v_lines: list[tuple[float, float, float]] = []

    for d in page.get_drawings() or []:
        fill = d.get("fill")
        is_shaded_fill = (
            isinstance(fill, (tuple, list))
            and len(fill) >= 3
            and min(float(c) for c in fill[:3]) < 0.985
        )
        for it in d.get("items", []):
            kind = it[0]
            if kind == "l":
                p0, p1 = it[1], it[2]
                if abs(p0.y - p1.y) <= 2.5:
                    lx0, lx1 = min(p0.x, p1.x), max(p0.x, p1.x)
                    if lx1 - lx0 >= min_partial_rule_w:
                        raw_h_lines.append((float(lx0), float((p0.y + p1.y) / 2.0), float(lx1)))
                elif abs(p0.x - p1.x) <= 2.5:
                    ly0, ly1 = min(p0.y, p1.y), max(p0.y, p1.y)
                    if ly1 - ly0 >= 20.0:
                        v_lines.append((float((p0.x + p1.x) / 2.0), float(ly0), float(ly1)))
            elif kind == "re":
                rect = it[1]
                if rect.height <= 3.5 and rect.width >= min_partial_rule_w:
                    raw_h_lines.append(
                        (float(rect.x0), float(rect.y0 + rect.y1) / 2.0, float(rect.x1))
                    )
                elif rect.width <= 3.5 and rect.height >= 20.0:
                    v_lines.append(
                        (float(rect.x0 + rect.x1) / 2.0, float(rect.y0), float(rect.y1))
                    )
                elif is_shaded_fill and 6.0 <= rect.height <= 36.0 and rect.width >= min_full_rule_w:
                    raw_h_lines.append((float(rect.x0), float(rect.y0), float(rect.x1)))
                    raw_h_lines.append((float(rect.x0), float(rect.y1), float(rect.x1)))
                elif d.get("color") is not None and rect.height >= 20.0 and rect.width >= min_full_rule_w:
                    raw_h_lines.append((float(rect.x0), float(rect.y0), float(rect.x1)))
                    raw_h_lines.append((float(rect.x0), float(rect.y1), float(rect.x1)))

    all_h_lines = _merge_collinear_h_lines(raw_h_lines)
    full_h_lines = [hl for hl in all_h_lines if (hl[2] - hl[0]) >= min_full_rule_w]
    if len(full_h_lines) < 2:
        return []

    groups: list[list[tuple[float, float, float]]] = []
    for hl in sorted(full_h_lines, key=lambda item: item[1]):
        placed = False
        for grp in groups:
            if abs(grp[0][0] - hl[0]) <= 24.0 and abs(grp[0][2] - hl[2]) <= 24.0:
                if all(abs(existing[1] - hl[1]) > 2.5 for existing in grp):
                    grp.append(hl)
                placed = True
                break
        if not placed:
            groups.append([hl])

    words = apply_superscripts_to_page_words(page, page.get_text("words") or [])
    if not words:
        return []

    split_groups: list[list[tuple[float, float, float]]] = []
    for grp in groups:
        grp_s = sorted(grp, key=lambda item: item[1])
        if len(grp_s) < 2:
            continue
        gx0_g = min(item[0] for item in grp_s)
        gx1_g = max(item[2] for item in grp_s)
        span_w = max(1.0, gx1_g - gx0_g)
        cur_sub: list[tuple[float, float, float]] = [grp_s[0]]
        for r_idx_g in range(1, len(grp_s)):
            r_prev = cur_sub[-1]
            r_curr = grp_s[r_idx_g]
            y_prev, y_curr = r_prev[1], r_curr[1]
            gap_y = y_curr - y_prev
            should_split = False
            if y_prev <= 0.085 * page_height and gap_y >= 120.0:
                should_split = True
            elif y_curr >= 0.94 * page_height and gap_y >= 100.0:
                should_split = True
            elif gap_y >= 16.0:
                has_prev_words = any(
                    float(w[2]) >= gx0_g - 6.0
                    and float(w[0]) <= gx1_g + 6.0
                    and cur_sub[0][1] - 2.0 <= (float(w[1]) + float(w[3])) / 2.0 <= cur_sub[-1][1] + 2.0
                    for w in words
                )
                band_ws = [
                    w
                    for w in words
                    if float(w[2]) >= gx0_g - 6.0
                    and float(w[0]) <= gx1_g + 6.0
                    and y_prev < (float(w[1]) + float(w[3])) / 2.0 < y_curr
                ]
                if not band_ws and len(cur_sub) >= 2 and r_idx_g + 1 < len(grp_s) and has_prev_words:
                    should_split = True
                if not should_split and len(cur_sub) >= 2 and has_prev_words:
                    full_band_ws = [
                        w
                        for w in words
                        if y_prev - 2.0 < (float(w[1]) + float(w[3])) / 2.0 < y_curr + 14.0
                    ]
                    if full_band_ws:
                        med_fb = statistics.median(max(1.0, float(w[3]) - float(w[1])) for w in full_band_ws)
                        for bl in _cluster_words_into_rows(full_band_ws, max(4.0, 0.55 * med_fb)):
                            bl_s = sorted(bl, key=lambda w: float(w[0]))
                            line_txt = " ".join(str(w[4]) for w in bl_s).strip()
                            if _BOOKTABS_SPLIT_CAP_RE.match(line_txt):
                                should_split = True
                                break
                if not should_split and band_ws:
                    med_bh = statistics.median(max(1.0, float(w[3]) - float(w[1])) for w in band_ws)
                    band_lines = _cluster_words_into_rows(band_ws, max(4.0, 0.55 * med_bh))
                    prose_lines = 0
                    for bl in band_lines:
                        bl_s = sorted(bl, key=lambda w: float(w[0]))
                        line_txt = " ".join(str(w[4]) for w in bl_s).strip()
                        if _BOOKTABS_SPLIT_CAP_RE.match(line_txt):
                            should_split = True
                            break
                        if gap_y >= 120.0 and len(bl_s) >= 8:
                            line_w = float(bl_s[-1][2]) - float(bl_s[0][0])
                            max_gap = max(
                                (float(bl_s[k + 1][0]) - float(bl_s[k][2]) for k in range(len(bl_s) - 1)),
                                default=0.0,
                            )
                            stop_hits = sum(
                                1 for w in bl_s if str(w[4]).strip(".,;:()").lower() in _PROSE_STOP_SET
                            )
                            if line_w >= 0.72 * span_w and max_gap < 18.0 and stop_hits >= 2:
                                prose_lines += 1
                    if not should_split and prose_lines >= 3:
                        should_split = True
            if should_split:
                if 2 <= len(cur_sub) <= 80:
                    split_groups.append(cur_sub)
                cur_sub = [r_curr]
            else:
                cur_sub.append(r_curr)
        if 2 <= len(cur_sub) <= 80:
            split_groups.append(cur_sub)

    detected: list[TableBlock] = []
    for grp in split_groups:
        if not (2 <= len(grp) <= 80):
            continue
        grp_sorted = sorted(grp, key=lambda item: item[1])
        gx0 = min(item[0] for item in grp_sorted)
        gx1 = max(item[2] for item in grp_sorted)
        gy0 = grp_sorted[0][1]
        gy1 = grp_sorted[-1][1]
        span_h = gy1 - gy0
        if span_h < 20.0:
            continue

        # Strip leading rule-band if it only encloses a "Table N ..." caption
        while len(grp_sorted) >= 3:
            b0_ws = [
                w
                for w in words
                if w[2] >= gx0 - 6.0
                and w[0] <= gx1 + 6.0
                and grp_sorted[0][1] - 2.0 <= (w[1] + w[3]) / 2.0 <= grp_sorted[1][1] + 2.0
            ]
            b0_txt = " ".join(str(w[4]) for w in sorted(b0_ws, key=lambda x: (x[1], x[0]))).strip()
            if b0_txt and _BOOKTABS_SPLIT_CAP_RE.match(b0_txt):
                grp_sorted = grp_sorted[1:]
                gy0 = grp_sorted[0][1]
                span_h = gy1 - gy0
            else:
                break

        # Open-bottom booktabs extension: if top+midrule exist without a bottomrule (<=3 rows in band),
        # probe downward until prose, footnote, caption, next rule, or large gap.
        if len(grp_sorted) == 2 and span_h < 90.0:
            band_ws_check = [
                w
                for w in words
                if w[2] >= gx0 - 6.0
                and w[0] <= gx1 + 6.0
                and gy0 - 4.0 <= (w[1] + w[3]) / 2.0 <= gy1 + 4.0
            ]
            if band_ws_check:
                med_h_chk = statistics.median(max(1.0, float(w[3]) - float(w[1])) for w in band_ws_check)
                band_rows_chk = _cluster_words_into_rows(band_ws_check, max(4.0, 0.55 * med_h_chk))
                if len(band_rows_chk) <= 4:
                    below_ws = [
                        w
                        for w in words
                        if w[2] >= gx0 - 12.0
                        and w[0] <= gx1 + 12.0
                        and gy1 + 2.0 < (w[1] + w[3]) / 2.0 <= 0.92 * page_height
                    ]
                    if below_ws:
                        below_rows = _cluster_words_into_rows(below_ws, max(4.0, 0.55 * med_h_chk))
                        ext_y1 = gy1
                        ext_count = 0
                        prev_row_y1 = gy1
                        gap_thr_chk = max(3.6, 0.44 * med_h_chk)
                        span_w_chk = max(1.0, gx1 - gx0)
                        for brw in below_rows:
                            br_s = sorted(brw, key=lambda w: float(w[0]))
                            ry0 = min(float(w[1]) for w in br_s)
                            ry1 = max(float(w[3]) for w in br_s)
                            if (ry0 - prev_row_y1) > max(26.0, 2.8 * med_h_chk):
                                break
                            line_txt = " ".join(str(w[4]) for w in br_s).strip()
                            if _BOOKTABS_SPLIT_CAP_RE.match(line_txt) or _ROW_FOOTNOTE_RE.match(line_txt):
                                break
                            phrases = _phrases_from_word_row(br_s, gap_thr_chk)
                            line_w = float(br_s[-1][2]) - float(br_s[0][0])
                            stop_hits = sum(
                                1 for w in br_s if str(w[4]).strip(".,;:()").lower() in _PROSE_STOP_SET
                            )
                            if len(phrases) == 1 and line_w >= 0.72 * span_w_chk and stop_hits >= 2:
                                break
                            ext_y1 = ry1 + 2.0
                            prev_row_y1 = ry1
                            if len(phrases) >= 2:
                                ext_count += 1
                        if ext_count >= 2 and ext_y1 > gy1 + 10.0:
                            gy1 = ext_y1
                            span_h = gy1 - gy0

        # Skip bordered grids with interior vertical dividers (ignore outer box edges).
        v_inside = [
            v
            for v in v_lines
            if gx0 + 10.0 <= v[0] <= gx1 - 10.0
            and max(0.0, min(v[2], gy1) - max(v[1], gy0)) >= 0.5 * span_h
        ]
        if len(v_inside) >= 2:
            continue

        cand_bbox: BBox = (gx0, gy0, gx1, gy1)
        if any(
            bbox_iou(cand_bbox, eb) >= 0.30
            or (
                _bbox_vertical_overlap_ratio(cand_bbox, eb) >= 0.50
                and min(gx1, eb[2]) > max(gx0, eb[0])
            )
            for eb in existing_bboxes
        ):
            continue

        region_words = [
            w
            for w in words
            if w[2] >= gx0 - 6.0
            and w[0] <= gx1 + 6.0
            and gy0 - 4.0 <= (w[1] + w[3]) / 2.0 <= gy1 + 4.0
        ]
        if len(region_words) < 4:
            continue

        med_h = statistics.median(max(1.0, float(w[3]) - float(w[1])) for w in region_words)
        row_tol = max(4.0, 0.55 * med_h)
        gap_thr = max(3.6, 0.44 * med_h)

        # Identify \midrule and any partial-width \cmidrule lines between toprule and midrule.
        toprule_y = gy0
        midrule_y: float | None = None
        midrule_idx: int | None = None
        for r_idx in range(1, len(grp_sorted) - 1):
            cand_mid_y = grp_sorted[r_idx][1]
            if (cand_mid_y - toprule_y) > 0.55 * span_h:
                break
            has_hdr_words = any(
                toprule_y - 2.0 <= (float(w[1]) + float(w[3])) / 2.0 < cand_mid_y
                for w in region_words
            )
            if has_hdr_words:
                midrule_y = cand_mid_y
                midrule_idx = r_idx
                break

        cmidrules = [
            hl
            for hl in all_h_lines
            if gx0 - 6.0 <= hl[0]
            and hl[2] <= gx1 + 6.0
            and gy0 + 2.0 < hl[1] < gy1 - 2.0
            and (hl[2] - hl[0]) < (gx1 - gx0) - 6.0
        ]
        header_cmidrules = (
            [c for c in cmidrules if toprule_y + 2.0 < c[1] < midrule_y - 2.0]
            if midrule_y is not None
            else []
        )

        cmid_levels: list[list[tuple[float, float, float]]] = []
        for cm in sorted(header_cmidrules, key=lambda c: c[1]):
            if not cmid_levels or abs(cm[1] - cmid_levels[-1][0][1]) > 3.5:
                cmid_levels.append([cm])
            else:
                cmid_levels[-1].append(cm)

        if midrule_y is not None and cmid_levels:
            cmid_ys = [sum(c[1] for c in lvl) / len(lvl) for lvl in cmid_levels]
            n_bands = len(cmid_ys) + 1
            header_words = [w for w in region_words if (float(w[1]) + float(w[3])) / 2.0 < midrule_y]
            body_words = [w for w in region_words if (float(w[1]) + float(w[3])) / 2.0 > midrule_y]

            band_words: list[list[Any]] = [[] for _ in range(n_bands)]
            multirow_words: list[Any] = []
            for w in header_words:
                wxm = (float(w[0]) + float(w[2])) / 2.0
                wy0, wy1 = float(w[1]), float(w[3])
                wym = (wy0 + wy1) / 2.0
                covered_by_any_cmid = any(
                    cm[0] - 4.0 <= wxm <= cm[2] + 4.0 for cm in header_cmidrules
                )
                straddles_cmid = any(
                    (wy0 < cy - 0.5 < wy1) or abs(wym - cy) <= 0.50 * med_h for cy in cmid_ys
                )
                if not covered_by_any_cmid and straddles_cmid:
                    multirow_words.append(w)
                else:
                    b_idx = 0
                    while b_idx < len(cmid_ys) and wym > cmid_ys[b_idx]:
                        b_idx += 1
                    band_words[b_idx].append(w)

            # Group each band into visual rows & phrases (tracking row y bounds for cell bboxes).
            header_band_phrase_rows: list[list[list[tuple[float, float, str]]]] = []
            header_band_y_bounds: list[list[tuple[float, float]]] = []
            for b_idx, bw in enumerate(band_words):
                b_rows = _cluster_words_into_rows(bw, row_tol)
                header_band_phrase_rows.append(
                    [_phrases_from_word_row(rw, gap_thr) for rw in b_rows]
                )
                header_band_y_bounds.append(
                    [
                        (min(float(w[1]) for w in rw), max(float(w[3]) for w in rw))
                        for rw in b_rows
                    ]
                )
            multirow_phrases: list[tuple[float, float, str]] = []
            for rw in _cluster_words_into_rows(multirow_words, row_tol):
                multirow_phrases.extend(_phrases_from_word_row(rw, gap_thr))

            body_word_rows = _cluster_words_into_rows(body_words, row_tol)
            body_phrase_rows = [_phrases_from_word_row(rw, gap_thr) for rw in body_word_rows]
            body_y_bounds = [
                (min(float(w[1]) for w in rw), max(float(w[3]) for w in rw))
                for rw in body_word_rows
            ]

            # Build leaf columns ONLY from lowest header band + multirow + body rows,
            # preventing upper \multicolumn parent headers from collapsing sub-columns.
            leaf_phrase_rows: list[list[tuple[float, float, str]]] = []
            leaf_phrase_rows.extend(header_band_phrase_rows[-1])
            if multirow_phrases:
                leaf_phrase_rows.append(multirow_phrases)
            leaf_phrase_rows.extend(body_phrase_rows)
            col_intervals = _solve_column_intervals(leaf_phrase_rows, min_gap=2.0)

            if len(col_intervals) < 2:
                continue

            n_cols = len(col_intervals)
            grid: list[list[str]] = []
            cell_bboxes_raw: list[list[BBox]] = []
            span_map: dict[tuple[int, int], tuple[int, int]] = {}

            def _nearest_col(px0: float, px1: float) -> int:
                cx = (px0 + px1) / 2.0
                return min(
                    range(n_cols),
                    key=lambda k: (
                        0.0
                        if col_intervals[k][0] <= cx <= col_intervals[k][1]
                        else min(abs(cx - col_intervals[k][0]), abs(cx - col_intervals[k][1]))
                    ),
                )

            header_row_count = sum(max(1, len(b_rows)) for b_rows in header_band_phrase_rows)
            for b_idx, b_rows in enumerate(header_band_phrase_rows):
                if not b_rows:
                    grid.append([""] * n_cols)
                    cell_bboxes_raw.append(
                        [(col_intervals[k][0], cand_bbox[1], col_intervals[k][1], cand_bbox[1] + med_h) for k in range(n_cols)]
                    )
                    continue
                for r_in_band, pr in enumerate(b_rows):
                    row_idx = len(grid)
                    ry0, ry1 = header_band_y_bounds[b_idx][r_in_band]
                    cells = [""] * n_cols
                    row_boxes: list[BBox] = [(col_intervals[k][0], ry0, col_intervals[k][1], ry1) for k in range(n_cols)]
                    cell_word_bounds: list[tuple[float, float] | None] = [None] * n_cols
                    for px0, px1, txt in pr:
                        if b_idx < n_bands - 1:
                            spanned = [
                                k
                                for k in range(n_cols)
                                if min(px1, col_intervals[k][1]) > max(px0, col_intervals[k][0])
                            ]
                            for cm in cmid_levels[b_idx]:
                                if min(px1 + 8.0, cm[2]) > max(px0 - 8.0, cm[0]):
                                    cm_cols = [
                                        k
                                        for k in range(n_cols)
                                        if cm[0] - 4.0
                                        <= (col_intervals[k][0] + col_intervals[k][1]) / 2.0
                                        <= cm[2] + 4.0
                                    ]
                                    if len(cm_cols) > len(spanned):
                                        spanned = cm_cols
                            if len(spanned) >= 2:
                                c_start, c_end = min(spanned), max(spanned)
                                cells[c_start] = (
                                    f"{cells[c_start]} {txt}".strip() if cells[c_start] else txt
                                )
                                span_map[(row_idx, c_start)] = (1, c_end - c_start + 1)
                                row_boxes[c_start] = (px0, ry0, px1, ry1)
                                continue
                        cidx = _nearest_col(px0, px1)
                        cells[cidx] = f"{cells[cidx]} {txt}".strip() if cells[cidx] else txt
                        prev_b = cell_word_bounds[cidx]
                        cell_word_bounds[cidx] = (px0, px1) if prev_b is None else (min(prev_b[0], px0), max(prev_b[1], px1))
                    for k, wb in enumerate(cell_word_bounds):
                        if wb is not None:
                            row_boxes[k] = (wb[0], ry0, wb[1], ry1)
                    grid.append(cells)
                    cell_bboxes_raw.append(row_boxes)

            # Place vertically-centered \multirow phrases into row 0 with rowspan=header_row_count.
            if grid and multirow_phrases:
                for px0, px1, txt in multirow_phrases:
                    cidx = _nearest_col(px0, px1)
                    grid[0][cidx] = f"{grid[0][cidx]} {txt}".strip() if grid[0][cidx] else txt
                    span_map[(0, cidx)] = (header_row_count, 1)

            for b_r_idx, pr in enumerate(body_phrase_rows):
                ry0, ry1 = body_y_bounds[b_r_idx]
                cells = [""] * n_cols
                cell_word_bounds = [None] * n_cols
                for px0, px1, txt in pr:
                    cidx = _nearest_col(px0, px1)
                    cells[cidx] = f"{cells[cidx]} {txt}".strip() if cells[cidx] else txt
                    prev_b = cell_word_bounds[cidx]
                    cell_word_bounds[cidx] = (px0, px1) if prev_b is None else (min(prev_b[0], px0), max(prev_b[1], px1))
                if any(cells):
                    row_boxes = [
                        (wb[0], ry0, wb[1], ry1) if wb is not None else (col_intervals[k][0], ry0, col_intervals[k][1], ry1)
                        for k, wb in enumerate(cell_word_bounds)
                    ]
                    grid.append(cells)
                    cell_bboxes_raw.append(row_boxes)

            kept_pairs = [(r, b) for r, b in zip(grid, cell_bboxes_raw) if any(r)]
            grid = [p[0] for p in kept_pairs]
            cell_bboxes = [p[1] for p in kept_pairs]
            if n_cols >= 3 and len(grid) > header_row_count + 1:
                grid, cell_bboxes = consolidate_wrapped_table_rows(
                    grid,
                    cell_bboxes,
                    header_rows=min(header_row_count, max(1, len(grid) - 1)),
                    med_h=med_h,
                    rule_ys=[g[1] for g in grp_sorted],
                )
            if len(grid) < 2:
                continue
            eff_hdr_n = min(
                max(header_row_count, detect_table_header_rows(grid)),
                max(1, len(grid) - 1),
            )
            hdr_rows, col_headers, clean_rows = infer_multicolumn_headers(
                grid, header_row_count=eff_hdr_n, span_map=span_map
            )
            cell_spans = extract_header_and_body_spans(
                clean_rows,
                header_row_count=hdr_rows,
                explicit_spans={(r, c): (rs, cs) for (r, c), (rs, cs) in span_map.items()},
            )
        else:
            word_rows = _cluster_words_into_rows(region_words, row_tol)
            if len(word_rows) < 2:
                continue

            # Determine column intervals, guarding against tight header phrases bridging disjoint body columns.
            header_rows_in_table = 1
            col_word_intervals: list[list[float]] = []
            use_word_level_hdr = False
            hdr_word_rows: list[list[Any]] = []
            bdy_word_rows: list[list[Any]] = []

            def _merge_x_ivs(p_rows: Sequence[Sequence[tuple[float, float, str]]]) -> list[list[float]]:
                return _solve_column_intervals(p_rows, min_gap=2.0)

            if midrule_y is not None:
                hdr_words_all = [w for w in region_words if (float(w[1]) + float(w[3])) / 2.0 < midrule_y]
                bdy_words_all = [w for w in region_words if (float(w[1]) + float(w[3])) / 2.0 > midrule_y]
                hdr_word_rows = _cluster_words_into_rows(hdr_words_all, row_tol)
                bdy_word_rows = _cluster_words_into_rows(bdy_words_all, row_tol)
                hdr_phrase_rows = [_phrases_from_word_row(rw, gap_thr) for rw in hdr_word_rows]
                bdy_phrase_rows = [_phrases_from_word_row(rw, gap_thr) for rw in bdy_word_rows]
                if hdr_phrase_rows and bdy_phrase_rows:
                    header_rows_in_table = len(hdr_phrase_rows)
                    bdy_cols = _merge_x_ivs(bdy_phrase_rows)
                    bridged_hdr = any(
                        sum(1 for cx0, cx1 in bdy_cols if min(px1, cx1) > max(px0, cx0) - 2.0) >= 2
                        for px0, px1, _ in hdr_phrase_rows[-1]
                    )
                    if len(bdy_cols) >= 2 and bridged_hdr:
                        col_intervals = bdy_cols
                        use_word_level_hdr = True
                    else:
                        col_intervals = _merge_x_ivs(hdr_phrase_rows[-1:] + bdy_phrase_rows)
                else:
                    phrase_rows = [_phrases_from_word_row(rw, gap_thr) for rw in word_rows]
                    col_intervals = _merge_x_ivs(phrase_rows)
            else:
                phrase_rows = [_phrases_from_word_row(rw, gap_thr) for rw in word_rows]
                col_intervals = _merge_x_ivs(phrase_rows)

            if len(col_intervals) < 2:
                continue

            # Detect \hline-per-row tables where consecutive full-width rules bound single wrapped logical rows.
            use_rule_bands = False
            if midrule_idx is not None and (len(grp_sorted) - midrule_idx - 1) >= 3:
                band_heights = [
                    grp_sorted[b + 1][1] - grp_sorted[b][1]
                    for b in range(midrule_idx, len(grp_sorted) - 1)
                ]
                if band_heights and max(band_heights) <= 5.5 * med_h:
                    band_line_counts = [
                        sum(
                            1
                            for rw in word_rows
                            if grp_sorted[b][1] < ((float(rw[0][1]) + float(rw[0][3])) / 2.0) < grp_sorted[b + 1][1]
                        )
                        for b in range(midrule_idx, len(grp_sorted) - 1)
                    ]
                    if max(band_line_counts, default=0) <= 5 and sum(1 for c in band_line_counts if c >= 2) >= 2:
                        use_rule_bands = True

            if use_word_level_hdr and hdr_word_rows and bdy_word_rows:
                # Re-pair word rows cleanly: word-level phrases for headers above midrule, normal phrases below.
                combined_rows_with_phrases: list[tuple[tuple[float, float], list[tuple[float, float, str]]]] = []
                for rw in hdr_word_rows:
                    ry0 = min(float(w[1]) for w in rw)
                    ry1 = max(float(w[3]) for w in rw)
                    w_sorted = sorted(rw, key=lambda w: float(w[0]))
                    w_phrases = [
                        (float(w[0]), float(w[2]), _normalize_booktabs_cell_text(str(w[4])))
                        for w in w_sorted
                    ]
                    combined_rows_with_phrases.append(((ry0, ry1), w_phrases))
                for rw in bdy_word_rows:
                    ry0 = min(float(w[1]) for w in rw)
                    ry1 = max(float(w[3]) for w in rw)
                    combined_rows_with_phrases.append(((ry0, ry1), _phrases_from_word_row(rw, gap_thr)))
            else:
                combined_rows_with_phrases = [
                    (
                        (min(float(w[1]) for w in rw), max(float(w[3]) for w in rw)),
                        _phrases_from_word_row(rw, gap_thr),
                    )
                    for rw in word_rows
                ]

            if use_rule_bands:
                rule_ys = [g[1] for g in grp_sorted]
                grouped_bands: list[list[tuple[tuple[float, float], list[tuple[float, float, str]]]]] = [
                    [] for _ in range(len(rule_ys) - 1)
                ]
                for y_b, pr in combined_rows_with_phrases:
                    ym = 0.5 * (y_b[0] + y_b[1])
                    placed_b = len(grouped_bands) - 1
                    for b_i in range(len(rule_ys) - 1):
                        if ym <= rule_ys[b_i + 1]:
                            placed_b = b_i
                            break
                    grouped_bands[placed_b].append((y_b, pr))
                if midrule_idx is not None:
                    non_empty_hdr_bands = sum(1 for bi in range(midrule_idx) if grouped_bands[bi])
                    if non_empty_hdr_bands > 0:
                        header_rows_in_table = non_empty_hdr_bands
            else:
                grouped_bands = [[item] for item in combined_rows_with_phrases]

            grid = []
            cell_bboxes = []
            for band_items in grouped_bands:
                if not band_items:
                    continue
                band_ry0 = min(item[0][0] for item in band_items)
                band_ry1 = max(item[0][1] for item in band_items)
                cells = [""] * len(col_intervals)
                cell_word_bounds: list[tuple[float, float] | None] = [None] * len(col_intervals)
                for _, pr in band_items:
                    for px0, px1, txt in pr:
                        cx = (px0 + px1) / 2.0
                        cidx = min(
                            range(len(col_intervals)),
                            key=lambda k: (
                                0.0
                                if col_intervals[k][0] <= cx <= col_intervals[k][1]
                                else min(abs(cx - col_intervals[k][0]), abs(cx - col_intervals[k][1]))
                            ),
                        )
                        cells[cidx] = f"{cells[cidx]} {txt}".strip() if cells[cidx] else txt
                        prev_b = cell_word_bounds[cidx]
                        cell_word_bounds[cidx] = (
                            (px0, px1) if prev_b is None else (min(prev_b[0], px0), max(prev_b[1], px1))
                        )
                if any(cells):
                    grid.append(cells)
                    cell_bboxes.append(
                        [
                            (wb[0], band_ry0, wb[1], band_ry1)
                            if wb is not None
                            else (col_intervals[k][0], band_ry0, col_intervals[k][1], band_ry1)
                            for k, wb in enumerate(cell_word_bounds)
                        ]
                    )

            # Digit-safe wrapped-row merging for non-rule-banded body rows.
            if not use_rule_bands and len(col_intervals) >= 3 and len(grid) > header_rows_in_table + 1:
                grid, cell_bboxes = consolidate_wrapped_table_rows(
                    grid,
                    cell_bboxes,
                    header_rows=header_rows_in_table,
                    med_h=med_h,
                    rule_ys=[g[1] for g in grp_sorted],
                )

            eff_hdr_n2 = min(
                max(header_rows_in_table, detect_table_header_rows(grid)),
                max(1, len(grid) - 1),
            )
            hdr_rows, col_headers, clean_rows = infer_multicolumn_headers(
                grid, header_row_count=eff_hdr_n2
            )
            cell_spans = extract_header_and_body_spans(clean_rows, header_row_count=hdr_rows)

        while clean_rows and not any(clean_rows[0]):
            clean_rows.pop(0)
            if cell_bboxes:
                cell_bboxes.pop(0)
        while clean_rows and not any(clean_rows[-1]):
            clean_rows.pop()
            if cell_bboxes:
                cell_bboxes.pop()

        if len(clean_rows) < 2 or max((len(r) for r in clean_rows), default=0) < 2:
            continue
        if not is_plausible_table(clean_rows, source_backend="pdfplumber-booktabs", page_num=page_num):
            continue
        non_empty_lens = [len(c) for r in clean_rows for c in r if c]
        if not non_empty_lens or statistics.median(non_empty_lens) > 80:
            continue
        score = table_quality_score(clean_rows)
        if score < 0.55:
            continue

        tb = TableBlock(
            page=page_num,
            rows=clean_rows,
            bbox=cand_bbox,
            source_backend="pdfplumber-booktabs",
            score=score,
            header_rows=hdr_rows,
            col_headers=col_headers,
            cell_bboxes=cell_bboxes,
            cell_spans=cell_spans,
        )
        detected.append(tb)
    return detected


def extract_rotated_tables_for_page(
    doc: Any,
    page_idx: int,
    page: Any,
    page_num: int,
    existing_bboxes: list[BBox],
    *,
    caption_rescue_fn: Any | None = None,
) -> list[Any]:
    """Extract 90°/270°-rotated tables on ``page`` without modifying the source document."""
    try:
        import pymupdf as _pm

        _dict_flags = getattr(_pm, "TEXTFLAGS_DICT", 0) & ~getattr(_pm, "TEXT_PRESERVE_IMAGES", 0)
        pdict = page.get_text("dict", flags=_dict_flags) or {}
    except Exception:
        return []

    up_lines: list[tuple[BBox, str]] = []
    down_lines: list[tuple[BBox, str]] = []
    horiz_lines: list[BBox] = []
    for blk in pdict.get("blocks", []):
        if blk.get("type", 0) != 0:
            continue
        for ln in blk.get("lines", []):
            d = ln.get("dir", (1.0, 0.0))
            if len(d) < 2:
                continue
            dx, dy = float(d[0]), float(d[1])
            lb = ln.get("bbox")
            if not lb or len(lb) < 4:
                continue
            lbox: BBox = (float(lb[0]), float(lb[1]), float(lb[2]), float(lb[3]))
            ltxt = " ".join(str(sp.get("text", "") or "") for sp in ln.get("spans", [])).strip()
            if abs(dx) < 0.25 and dy < -0.75:
                up_lines.append((lbox, ltxt))
            elif abs(dx) < 0.25 and dy > 0.75:
                down_lines.append((lbox, ltxt))
            elif abs(dx) > 0.75 and abs(dy) < 0.25:
                horiz_lines.append(lbox)

    max_vert = max(len(up_lines), len(down_lines))
    has_vert_cap = any(
        re.match(r"^\s*(?:Table|Tab\.)\s*(?:[SA]?\d+|[IVXLC]+)\b", txt, re.IGNORECASE)
        for _, txt in (up_lines + down_lines)
    )
    if max_vert < 12 and not (max_vert >= 6 and has_vert_cap):
        return []

    import pymupdf
    from ..graph.model import TableCellNode, TableNode

    target_lines = up_lines if len(up_lines) >= len(down_lines) else down_lines
    # PyMuPDF show_pdf_page(rotate=...) rotates counter-clockwise:
    # up_lines (dy < 0) need 270° (-90°) to become upright; down_lines (dy > 0) need 90°.
    rot_delta = 270 if len(up_lines) >= len(down_lines) else 90

    src_rect = page.rect
    src_w = float(src_rect.width or 612.0)
    src_h = float(src_rect.height or 792.0)
    if len(horiz_lines) >= 10 and target_lines:
        vx0 = max(0.0, min(b[0] for b, _ in target_lines) - 14.0)
        vy0 = max(0.0, min(b[1] for b, _ in target_lines) - 14.0)
        vx1 = min(src_w, max(b[2] for b, _ in target_lines) + 14.0)
        vy1 = min(src_h, max(b[3] for b, _ in target_lines) + 14.0)
        clip_rect = pymupdf.Rect(vx0, vy0, vx1, vy1)
    else:
        clip_rect = pymupdf.Rect(0.0, 0.0, src_w, src_h)

    cw = float(clip_rect.width)
    ch = float(clip_rect.height)
    if cw < 20.0 or ch < 20.0:
        return []

    tmp_doc = pymupdf.open()
    try:
        # Bake rotation natively via show_pdf_page so get_drawings() and get_text() match.
        tmp_pg = tmp_doc.new_page(width=ch, height=cw)
        tmp_pg.show_pdf_page(tmp_pg.rect, doc, page_idx, clip=clip_rect, rotate=rot_delta)

        cx0, cy0 = float(clip_rect.x0), float(clip_rect.y0)

        def _map_bbox(bb: BBox | None) -> BBox | None:
            if bb is None or len(bb) < 4:
                return None
            rx0, ry0, rx1, ry1 = float(bb[0]), float(bb[1]), float(bb[2]), float(bb[3])
            if rot_delta == 270:
                pts = [
                    (cx0 + ry0, cy0 + (ch - rx0)),
                    (cx0 + ry1, cy0 + (ch - rx1)),
                ]
            else:
                pts = [
                    (cx0 + (cw - ry0), cy0 + rx0),
                    (cx0 + (cw - ry1), cy0 + rx1),
                ]
            xs = [p[0] for p in pts]
            ys = [p[1] for p in pts]
            return (min(xs), min(ys), max(xs), max(ys))

        candidates: list[TableNode] = []
        tmp_w = float(tmp_pg.rect.width or 792.0)
        tmp_h = float(tmp_pg.rect.height or 612.0)

        for idx, blk in enumerate(extract_booktabs_tables_for_page(tmp_pg, page_num, [])):
            tbbox = blk.bbox or (0.0, 0.0, tmp_w, tmp_h)
            hdr_r = int(getattr(blk, "header_rows", 1) or 1)
            col_h = list(getattr(blk, "col_headers", []) or (blk.rows[0] if blk.rows else []))
            cbbs = getattr(blk, "cell_bboxes", None)
            cells: list[TableCellNode] = []
            n_cols = max((len(r) for r in blk.rows), default=0)
            for r_i, row in enumerate(blk.rows):
                for c_i in range(n_cols):
                    val = row[c_i] if c_i < len(row) else ""
                    eb = cbbs[r_i][c_i] if (cbbs and r_i < len(cbbs) and c_i < len(cbbs[r_i])) else None
                    cells.append(
                        TableCellNode(
                            row=r_i,
                            col=c_i,
                            text=val,
                            bbox=eb,
                            is_header=(r_i < hdr_r),
                            confidence=float(blk.score or 0.8),
                        )
                    )
            candidates.append(
                TableNode(
                    node_id=f"p{page_num}_rot_bt_{idx}",
                    page=page_num,
                    rows=blk.rows,
                    bbox=tbbox,
                    cells=cells,
                    source_backend="pdfplumber-booktabs_rotated",
                    confidence=float(blk.score or table_quality_score(blk.rows)),
                    header_rows=hdr_r,
                    col_headers=col_h,
                )
            )

        try:
            try:
                finder = tmp_pg.find_tables(use_layout=False)
            except TypeError:
                finder = tmp_pg.find_tables()
            for idx, tbl in enumerate(getattr(finder, "tables", []) or []):
                raw_rows = tbl.extract() or []
                clean_rows = [
                    ["" if c is None else " ".join(str(c).split()) for c in r]
                    for r in raw_rows
                    if any(c is not None and str(c).strip() for c in r)
                ]
                if len(clean_rows) < 2 or max((len(r) for r in clean_rows), default=0) < 2:
                    continue
                if not is_plausible_table(clean_rows, source_backend="pymupdf"):
                    continue
                tbbox = tuple(float(v) for v in tbl.bbox)
                q = max(0.05, table_quality_score(clean_rows))
                hdr_r = detect_table_header_rows(clean_rows)
                if hdr_r > 1:
                    hdr_r, col_h, _ = infer_multicolumn_headers(clean_rows, header_row_count=hdr_r)
                else:
                    col_h = list(clean_rows[0])
                raw_row_objs = getattr(tbl, "rows", None)
                cells = []
                n_cols = max((len(r) for r in clean_rows), default=0)
                for r_i, row in enumerate(clean_rows):
                    rc_list = getattr(raw_row_objs[r_i], "cells", None) if (raw_row_objs and r_i < len(raw_row_objs)) else None
                    for c_i in range(n_cols):
                        eb = rc_list[c_i] if (rc_list and c_i < len(rc_list)) else None
                        cells.append(
                            TableCellNode(
                                row=r_i,
                                col=c_i,
                                text=row[c_i] if c_i < len(row) else "",
                                bbox=tuple(float(v) for v in eb[:4]) if (eb is not None and len(eb) >= 4) else None,
                                is_header=(r_i < hdr_r),
                                confidence=q,
                            )
                        )
                candidates.append(
                    TableNode(
                        node_id=f"p{page_num}_rot_py_{idx}",
                        page=page_num,
                        rows=clean_rows,
                        bbox=tbbox,
                        cells=cells,
                        source_backend="pymupdf_rotated",
                        confidence=q,
                        header_rows=hdr_r,
                        col_headers=col_h,
                    )
                )
        except Exception:
            pass

        if caption_rescue_fn is not None:
            try:
                rescued = caption_rescue_fn(tmp_pg, page_num, candidates, tmp_w, tmp_h)
                for rc in rescued:
                    rc.source_backend = f"{rc.source_backend}_rotated"
                    candidates.append(rc)
            except Exception:
                pass

        if not candidates:
            return []

        rot_caps: list[tuple[BBox, str]] = []
        for blk in tmp_pg.get_text("blocks") or []:
            if len(blk) >= 5 and blk[6] == 0:
                txt = " ".join(str(blk[4]).split())
                if re.match(r"^(?:Table|Tab\.)\s+(?:[SA]?\d+|[IVXLC]+)(?:\s*[:.\-\u2013\u2014(|]|\s+[A-Z]|\s*$)", txt, re.IGNORECASE):
                    rot_caps.append(((float(blk[0]), float(blk[1]), float(blk[2]), float(blk[3])), txt))

        mapped_out: list[TableNode] = []
        for cand in candidates:
            if rot_caps and cand.bbox is not None and not cand.caption:
                best_cap = min(
                    rot_caps,
                    key=lambda item: min(abs(item[0][1] - cand.bbox[3]), abs(cand.bbox[1] - item[0][3])),
                )
                vdist = min(abs(best_cap[0][1] - cand.bbox[3]), abs(cand.bbox[1] - best_cap[0][3]))
                if vdist <= 90.0:
                    cand.caption = best_cap[1]
            cand.bbox = _map_bbox(cand.bbox)
            if cand.bbox is not None and any(bbox_iou(cand.bbox, eb) >= 0.45 for eb in existing_bboxes):
                continue
            for cell in cand.cells:
                if cell.bbox is not None:
                    cell.bbox = _map_bbox(cell.bbox)
            mapped_out.append(cand)
        return mapped_out
    finally:
        tmp_doc.close()


def _refresh_page_stats(pe: PageExtraction) -> None:
    from ..backends import _compute_page_stats

    backend_name = pe.stats.backend if pe.stats is not None else "auto"
    ocr_flag = pe.stats.ocr_triggered if pe.stats is not None else False
    img_count = pe.stats.image_count if pe.stats is not None else len(pe.images)
    cols = pe.stats.columns_detected if pe.stats is not None else 1
    pe.stats = _compute_page_stats(
        pe.page,
        backend_name,
        pe.markdown,
        ocr_triggered=ocr_flag,
        table_count=len(pe.tables),
        image_count=img_count,
        columns_detected=cols,
    )


def fuse_page_tables(pe: PageExtraction, candidate_tables: list[TableBlock]) -> None:
    """Fuse ``candidate_tables`` into ``pe`` via 1-to-1 greedy IoU/Jaccard matching."""
    py_tables = list(pe.tables)
    pl_tables = list(candidate_tables)
    for tb in py_tables:
        tb.score = table_quality_score(tb.rows)
    for tb in pl_tables:
        tb.score = table_quality_score(tb.rows)

    if not pl_tables:
        return

    from ..utils.geometry import bbox_containment

    candidates: list[tuple[tuple[float, float, float], int, int]] = []
    for i, py_tb in enumerate(py_tables):
        for j, pl_tb in enumerate(pl_tables):
            iou = bbox_iou(py_tb.bbox, pl_tb.bbox)
            jac = table_cell_jaccard(py_tb.rows, pl_tb.rows)
            has_spatial = (
                py_tb.bbox is None
                or pl_tb.bbox is None
                or iou >= 0.05
                or bbox_containment(py_tb.bbox, pl_tb.bbox) >= 0.15
                or bbox_containment(pl_tb.bbox, py_tb.bbox) >= 0.15
            )
            if iou >= 0.45 or (jac >= 0.55 and has_spatial):
                candidates.append(((max(iou, jac), iou, jac), i, j))
    candidates.sort(key=lambda item: item[0], reverse=True)

    matched_py: set[int] = set()
    matched_pl: set[int] = set()
    fused_tables = list(py_tables)

    for _, i, j in candidates:
        if i in matched_py or j in matched_pl:
            continue
        matched_py.add(i)
        matched_pl.add(j)
        old_tb = py_tables[i]
        cand_tb = pl_tables[j]
        if cand_tb.score > old_tb.score:
            fused_tables[i] = cand_tb
            pe.markdown = replace_matching_markdown_table(
                pe.markdown,
                old_tb.rows,
                cand_tb.rows,
            )

    for j, new_tb in enumerate(pl_tables):
        if j in matched_pl:
            continue
        if not markdown_table(new_tb.rows):
            continue
        fused_tables.append(new_tb)
        pe.markdown = place_unmatched_table(pe.markdown, new_tb.rows)

    fused_tables.sort(
        key=lambda tb: (
            tb.bbox[1] if tb.bbox is not None else float("inf"),
            tb.bbox[0] if tb.bbox is not None else 0.0,
        )
    )
    pe.tables = fused_tables
    _refresh_page_stats(pe)


def _segment_inside_any_bbox(seg: BBox, bboxes: list[BBox], pad: float = 4.0) -> bool:
    sx0, sy0, sx1, sy1 = seg
    for bx0, by0, bx1, by1 in bboxes:
        if (
            sx0 >= bx0 - pad
            and sx1 <= bx1 + pad
            and sy0 >= by0 - pad
            and sy1 <= by1 + pad
        ):
            return True
    return False


def page_has_table_cues(page: Any, existing_tables: list[TableBlock]) -> bool:
    """Fast (< 2 ms) PyMuPDF check determining whether ``PdfPlumberBackend`` should run on ``page``."""
    # Cue 1: any already-extracted table has low structural quality and may benefit from fusion.
    for tb in existing_tables:
        if table_quality_score(tb.rows) < 0.88:
            return True

    existing_bboxes = [tb.bbox for tb in existing_tables if tb.bbox is not None]

    # Cue 2: >= 2 uncovered horizontal/vertical vector drawing lines or thin rects.
    uncovered_segs: list[BBox] = []
    for d in page.get_drawings() or []:
        for it in d.get("items", []):
            kind = it[0]
            seg: BBox | None = None
            if kind == "l":
                p0, p1 = it[1], it[2]
                if abs(p0.y - p1.y) <= 2.5 and abs(p1.x - p0.x) >= 60.0:
                    seg = (min(p0.x, p1.x), min(p0.y, p1.y), max(p0.x, p1.x), max(p0.y, p1.y))
                elif abs(p0.x - p1.x) <= 2.5 and abs(p1.y - p0.y) >= 20.0:
                    seg = (min(p0.x, p1.x), min(p0.y, p1.y), max(p0.x, p1.x), max(p0.y, p1.y))
            elif kind == "re":
                rect = it[1]
                if (rect.height <= 3.5 and rect.width >= 60.0) or (
                    rect.width <= 3.5 and rect.height >= 20.0
                ):
                    seg = (float(rect.x0), float(rect.y0), float(rect.x1), float(rect.y1))
            if seg is not None and not _segment_inside_any_bbox(seg, existing_bboxes):
                uncovered_segs.append(seg)

    if len(uncovered_segs) >= 2:
        union_bbox: BBox = (
            min(s[0] for s in uncovered_segs),
            min(s[1] for s in uncovered_segs),
            max(s[2] for s in uncovered_segs),
            max(s[3] for s in uncovered_segs),
        )
        if not any(bbox_iou(union_bbox, eb) >= 0.35 for eb in existing_bboxes):
            return True

    # Cue 3: explicit "Table N" / "Tab. N" caption on a page where no table was extracted yet.
    if len(existing_tables) == 0:
        text = page.get_text("text") or ""
        if _TABLE_CAPTION_CUE_RE.search(text):
            return True

    return False


def _norm_row(row: Sequence[str]) -> list[str]:
    return [" ".join(str(cell).strip().lower().split()) for cell in row]


def _find_table_block_index(blocks: list[str], rows: list[list[str]]) -> int | None:
    target_md = markdown_table(rows)
    if target_md:
        for idx, blk in enumerate(blocks):
            if blk.strip() == target_md.strip():
                return idx

    best_idx: int | None = None
    best_sim = 0.0
    first_table_idx: int | None = None
    for idx, blk in enumerate(blocks):
        if _is_markdown_table_block(blk):
            if first_table_idx is None:
                first_table_idx = idx
            parsed = parse_markdown_tables(blk)
            if parsed:
                sim = table_cell_jaccard(parsed[0], rows)
                if sim > best_sim:
                    best_sim = sim
                    best_idx = idx
    if best_idx is not None and best_sim > 0.0:
        return best_idx
    return first_table_idx


def _remove_table_from_markdown(page_md: str, rows: list[list[str]]) -> str:
    if not page_md.strip():
        return ""
    blocks = [b.strip() for b in re.split(r"\n{2,}", page_md.strip()) if b.strip()]
    idx = _find_table_block_index(blocks, rows)
    if idx is None:
        return page_md
    remaining = blocks[:idx] + blocks[idx + 1 :]
    return "\n\n".join(remaining).strip()


def _text_before_table(page_md: str, rows: list[list[str]]) -> str:
    if not page_md.strip():
        return ""
    blocks = [b.strip() for b in re.split(r"\n{2,}", page_md.strip()) if b.strip()]
    idx = _find_table_block_index(blocks, rows)
    if idx is None or idx == 0:
        return ""
    return "\n\n".join(blocks[:idx])


def stitch_multipage_tables(
    pages: list[PageExtraction],
    page_heights: dict[int, float],
) -> int:
    """Stitch split multi-page tables across consecutive pages and return merge count."""
    if len(pages) < 2:
        return 0

    stitched_count = 0
    # Support tables continuing across 3+ consecutive pages by tracking the anchor table
    # when an intermediate page consisted solely of a stitched continuation fragment.
    carried: tuple[PageExtraction, TableBlock, BBox, int] | None = None

    for k in range(len(pages) - 1):
        curr_page = pages[k]
        next_page = pages[k + 1]

        if next_page.page != curr_page.page + 1:
            carried = None
            continue

        h_curr = page_heights.get(curr_page.page, 0.0)
        h_next = page_heights.get(next_page.page, 0.0)
        if h_curr <= 0.0 or h_next <= 0.0:
            carried = None
            continue

        # Select candidate trailing table on curr_page (or carried anchor if curr_page was stitched).
        anchor_page: PageExtraction | None = None
        prev_tb: TableBlock | None = None
        prev_bbox: BBox | None = None

        if curr_page.tables:
            anchor_page = curr_page
            prev_tb = curr_page.tables[-1]
            prev_bbox = prev_tb.bbox
        elif carried is not None and carried[3] == curr_page.page:
            anchor_page, prev_tb, prev_bbox, _ = carried

        if (
            anchor_page is None
            or prev_tb is None
            or prev_bbox is None
            or not prev_tb.rows
            or prev_bbox[3] < 0.72 * h_curr
        ):
            carried = None
            continue

        if not next_page.tables:
            carried = None
            continue

        next_tb = next_page.tables[0]
        if (
            next_tb.bbox is None
            or not next_tb.rows
            or next_tb.bbox[1] > 0.28 * h_next
        ):
            carried = None
            continue

        prev_cols = max((len(r) for r in prev_tb.rows), default=0)
        next_cols = max((len(r) for r in next_tb.rows), default=0)
        if prev_cols < 2 or prev_cols != next_cols:
            carried = None
            continue

        header_repeat = _norm_row(next_tb.rows[0]) == _norm_row(prev_tb.rows[0])
        preceding_text = _text_before_table(next_page.markdown, next_tb.rows)
        has_continued = bool(_CONTINUED_RE.search(preceding_text))

        if not (header_repeat or has_continued):
            carried = None
            continue

        continuation_rows = list(next_tb.rows[1:]) if header_repeat else list(next_tb.rows)
        old_prev_rows = list(prev_tb.rows)
        prev_tb.rows = old_prev_rows + continuation_rows
        prev_tb.score = table_quality_score(prev_tb.rows)

        anchor_page.markdown = replace_matching_markdown_table(
            anchor_page.markdown,
            old_prev_rows,
            prev_tb.rows,
        )
        # Update matching table DocumentBlock on anchor_page if present.
        merged_md = markdown_table(prev_tb.rows)
        old_md = markdown_table(old_prev_rows)
        for blk in anchor_page.blocks:
            if blk.kind == "table" and (blk.bbox == prev_tb.bbox or blk.text == old_md):
                blk.text = merged_md
                break

        next_tb_bbox = next_tb.bbox
        next_old_md = markdown_table(next_tb.rows)
        next_page.tables.pop(0)
        next_page.markdown = _remove_table_from_markdown(next_page.markdown, next_tb.rows)
        # Remove stitched table DocumentBlock from next_page if present.
        for b_idx, blk in enumerate(next_page.blocks):
            if blk.kind == "table" and (blk.bbox == next_tb_bbox or blk.text == next_old_md):
                next_page.blocks.pop(b_idx)
                break

        _refresh_page_stats(anchor_page)
        _refresh_page_stats(next_page)
        stitched_count += 1

        if not next_page.tables and next_tb_bbox[3] >= 0.72 * h_next:
            carried = (anchor_page, prev_tb, next_tb_bbox, next_page.page)
        else:
            carried = None

    return stitched_count
