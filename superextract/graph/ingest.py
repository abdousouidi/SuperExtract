"""Graph-first PDF & Tesseract TSV ingestion engine with span-level provenance."""

from __future__ import annotations

import contextlib
import io
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
import re
import shutil
import statistics
import subprocess
import tempfile
import time
import unicodedata
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from .conservation_repair import ObservationCapture

from ..backends import _import_pymupdf
from ..backends.ocr_backend import (
    _preprocess_ocr_image,
    _segment_scanned_columns_with_offsets,
)
from ..backends.base import TableBlock
from ..layout.superscripts import apply_superscripts_to_page_words
from ..layout.tables import (
    _clean_rows,
    extract_booktabs_tables_for_page,
    is_plausible_table,
    page_has_table_cues,
    table_quality_score,
)
from ..layout.typography import (
    _AFFIL_CHAIN_END_RE,
    _CAPTION_PREFIX_RE,
    _DIGITS_ONLY_RE,
    _EQUATION_NUM_END_RE,
    _LIST_ITEM_RE,
    _MATH_OPERATOR_RE,
    _MEASUREMENT_START_RE,
    _NUMBERED_SECTION_RE,
    _NUMBERED_SUBSECTION_RE,
    _PROSE_WORD_END_RE,
    _SPAN_CTRL_TRANS,
    _STANDARD_SECTION_RE,
    _SUB_TRANS,
    _SUBFIG_LABEL_RE,
    _SUP_AFFIL_LIST_RE,
    _SUP_NUM_RE,
    _SUP_TRANS,
    _UNIT_OR_POWER_END_RE,
    LineData,
    TextBlock,
    _compute_line_baseline_stats,
    _detect_heading_level,
    _is_chemical_formula_suffix,
    _is_monospace_span,
    is_margin_candidate,
    is_standalone_page_number,
)
from ..utils.pages import parse_page_ranges
from .model import (
    BBox,
    DocumentGraph,
    GraphNode,
    PageGraphSummary,
    SpanNode,
    TableCellNode,
    TableNode,
    union_bboxes,
)

_VALID_INGEST_MODES = frozenset({"fast", "auto", "ensemble"})
_CID_RE = re.compile(r"\(cid:\d+\)")
_EQ_NUM_ONLY_RE = re.compile(r"^\(\d+(?:\.\d+)*\)$")
_DEHYPHEN_PAIR_RE = re.compile(r"[A-Za-z]-$")
_STRICT_CAPTION_RE = re.compile(
    r"^\s*(?:Table|Tab\.|Figure|Fig\.?)\s+(?:[SA]?\d+|[IVXLC]+)(?:\s*[:.\-\u2013\u2014(|]|[\u2002\u2003\t]+\s*[A-Z]|\s{2,}[A-Z]|\s*$)",
    re.IGNORECASE,
)
_PAGE_INT_RE = re.compile(r"^(?:\d{1,4}|page\s+\d{1,4})$", re.IGNORECASE)
_MATH_FONT_EXT_RE = re.compile(
    r"(?:cmmi|cmsy|cmex|msam|msbm|mtmi|mtsy|mtex|cambria\s*math|"
    r"stix(?:two)?\s*math|stixmath|stixsize|stixintegrals|stixvariants|stixnonunicode|"
    r"latinmodern-math|lm-?math|asana|xits|texgyre.*math)",
    re.IGNORECASE,
)
_SIUNITX_PUNCT_CHARS = frozenset({".", ",", "−", "-", "+", "×", "·", "◦", "∘", "(", ")", "[", "]"})
_PROSE_LOWER_WORD_RE = re.compile(r"\b[a-z]{3,}\b")
_EQ_REL_OP_RE = re.compile(r"[=≈≠≤≥<>∑∫∂∇√→←]")

_BOOKTABS_SETTINGS = {
    "vertical_strategy": "text",
    "horizontal_strategy": "lines",
}


@dataclass
class _ProvenanceLineData(LineData):
    """Visual line paired with character-offset-tracked SpanNodes and raw span dicts."""

    span_nodes: list[SpanNode] = field(default_factory=list)
    raw_spans: list[dict[str, Any]] = field(default_factory=list)
    math_letter_chars: int = 0
    is_vertical: bool = False


def _is_math_font_ext(font_name: str) -> bool:
    return bool(font_name and _MATH_FONT_EXT_RE.search(font_name))


def _compute_text_quality(text: str) -> tuple[int, float, float]:
    """Return ``(char_count, printable_ratio, garbage_ratio)`` for ``text``."""
    char_count = len(text)
    if char_count == 0:
        return 0, 0.0, 0.0
    printable = sum(1 for ch in text if ch.isprintable() or ch in "\n\r\t")
    control_or_repl = sum(
        1
        for ch in text
        if ch == "\ufffd" or (unicodedata.category(ch) == "Cc" and ch not in "\n\r\t")
    )
    cid_chars = sum(len(m.group(0)) for m in _CID_RE.finditer(text))
    garbage_chars = min(char_count, control_or_repl + cid_chars)
    return char_count, printable / char_count, garbage_chars / char_count


def _next_non_empty_span(
    spans: list[dict[str, Any]], start_idx: int
) -> tuple[int, dict[str, Any]] | None:
    for idx in range(start_idx, len(spans)):
        if str(spans[idx].get("text", "") or "").strip():
            return idx, spans[idx]
    return None


def _spans_to_line_with_provenance(
    spans: list[dict[str, Any]],
    page_num: int,
) -> tuple[str, list[SpanNode]]:
    """Reconstruct a visual line with scientific scripts and exact SpanNode char offsets."""
    if not spans:
        return "", []

    line_size, line_cy, line_origin_y = _compute_line_baseline_stats(spans)
    shift_thresh = 0.14 * line_size

    # Maintain tokens as (kind, text, span_dict | None, script_tag | None)
    tokens: list[tuple[str, str, dict[str, Any] | None, str | None]] = []
    prev_x1: float | None = None
    prev_size: float = line_size
    prev_was_chem_sub = False
    prev_was_super_sign = False
    pending_space = False

    def _strip_trailing_spaces() -> None:
        while tokens:
            kind, txt, meta, sc = tokens[-1]
            trimmed = txt.rstrip(" \t")
            if trimmed:
                tokens[-1] = (kind, trimmed, meta, sc)
                return
            tokens.pop()

    for idx, sp in enumerate(spans):
        raw_txt = str(sp.get("text", "") or "").translate(_SPAN_CTRL_TRANS)
        if not raw_txt:
            continue

        bbox = sp.get("bbox", (0.0, 0.0, 0.0, 0.0))
        sx0 = float(bbox[0]) if len(bbox) >= 4 else 0.0
        sy0 = float(bbox[1]) if len(bbox) >= 4 else 0.0
        sx1 = float(bbox[2]) if len(bbox) >= 4 else 0.0
        sy1 = float(bbox[3]) if len(bbox) >= 4 else 0.0
        size = max(float(sp.get("size", line_size) or line_size), 1.0)
        flags = int(sp.get("flags", 0) or 0)

        # Pure whitespace spans never receive super/sub script tags; emit normal spaces.
        if not raw_txt.strip():
            if tokens:
                pending_space = True
            continue

        s_txt = raw_txt.strip()
        span_cy = (sy0 + sy1) / 2.0
        origin = sp.get("origin")
        span_origin_y = float(origin[1]) if (origin is not None and len(origin) >= 2) else None

        is_small = size <= 0.82 * line_size
        is_shifted_up = (span_cy <= line_cy - shift_thresh) or (
            span_origin_y is not None
            and line_origin_y is not None
            and span_origin_y <= line_origin_y - shift_thresh
        )
        is_shifted_down = (span_cy >= line_cy + shift_thresh) or (
            span_origin_y is not None
            and line_origin_y is not None
            and span_origin_y >= line_origin_y + shift_thresh
        )

        prev_joined = "".join(t[1] for t in tokens)
        prev_rstrip = prev_joined.rstrip()
        gap = (sx0 - prev_x1) if prev_x1 is not None else 0.0

        # Normalize elevated LaTeX degree symbol (◦/∘) immediately before C or F.
        if s_txt in {"\u25E6", "\u2218"} and (is_small or is_shifted_up):
            nxt = _next_non_empty_span(spans, idx + 1)
            if nxt is not None:
                _, nxt_sp = nxt
                nxt_txt = str(nxt_sp.get("text", "") or "").strip()
                nxt_bbox = nxt_sp.get("bbox", (0.0, 0.0, 0.0, 0.0))
                nxt_x0 = float(nxt_bbox[0]) if len(nxt_bbox) >= 4 else sx1
                if nxt_txt and nxt_txt[0] in {"C", "F"} and (nxt_x0 - sx1) <= 0.35 * line_size:
                    if tokens and not tokens[-1][1].endswith((" ", "\t")) and (
                        pending_space or (prev_x1 is not None and gap >= 0.18 * min(size, prev_size))
                    ):
                        tokens.append(("space", " ", None, None))
                    tokens.append(("span", "°", sp, None))
                    pending_space = False
                    prev_was_chem_sub = False
                    prev_was_super_sign = False
                    prev_x1 = sx1
                    prev_size = size
                    continue

        # 1. Superscript reconstruction (units/powers, split LaTeX '-' + digits, and footnotes)
        emitted_script = False
        if (
            tokens
            and is_small
            and len(s_txt) <= 8
            and (is_shifted_up or (bool(flags & 1) and not is_shifted_down))
        ):
            if s_txt in {"-", "−", "+"} and _UNIT_OR_POWER_END_RE.search(prev_rstrip):
                nxt = _next_non_empty_span(spans, idx + 1)
                if nxt is not None:
                    _, nxt_sp = nxt
                    nxt_txt = str(nxt_sp.get("text", "") or "").strip()
                    nxt_size = max(float(nxt_sp.get("size", line_size) or line_size), 1.0)
                    if nxt_size <= 0.82 * line_size and _DIGITS_ONLY_RE.match(nxt_txt):
                        _strip_trailing_spaces()
                        tokens.append(("span", s_txt.translate(_SUP_TRANS), sp, "super"))
                        emitted_script = True
                        prev_was_chem_sub = False
                        prev_was_super_sign = True
            elif prev_was_super_sign and _DIGITS_ONLY_RE.match(s_txt):
                _strip_trailing_spaces()
                tokens.append(("span", s_txt.translate(_SUP_TRANS), sp, "super"))
                emitted_script = True
                prev_was_chem_sub = False
                prev_was_super_sign = False
            elif _SUP_NUM_RE.match(s_txt) and _UNIT_OR_POWER_END_RE.search(prev_rstrip):
                _strip_trailing_spaces()
                tokens.append(("span", s_txt.translate(_SUP_TRANS), sp, "super"))
                emitted_script = True
                prev_was_chem_sub = False
                prev_was_super_sign = False
            elif _DIGITS_ONLY_RE.match(s_txt) and _PROSE_WORD_END_RE.search(prev_rstrip):
                _strip_trailing_spaces()
                tokens.append(("span", s_txt.translate(_SUP_TRANS), sp, "super"))
                emitted_script = True
                prev_was_chem_sub = False
                prev_was_super_sign = False
            elif _SUP_AFFIL_LIST_RE.match(s_txt) and (
                _PROSE_WORD_END_RE.search(prev_rstrip) or _AFFIL_CHAIN_END_RE.search(prev_rstrip)
            ):
                _strip_trailing_spaces()
                tokens.append(("span", s_txt.replace(" ", "").translate(_SUP_TRANS), sp, "super"))
                emitted_script = True
                prev_was_chem_sub = False
                prev_was_super_sign = False

        # 2. Subscript reconstruction (chemical formulas)
        if (
            not emitted_script
            and tokens
            and is_small
            and len(s_txt) <= 6
            and is_shifted_down
            and _DIGITS_ONLY_RE.match(s_txt)
            and _is_chemical_formula_suffix(prev_rstrip)
        ):
            _strip_trailing_spaces()
            tokens.append(("span", s_txt.translate(_SUB_TRANS), sp, "sub"))
            emitted_script = True
            prev_was_chem_sub = True
            prev_was_super_sign = False

        if emitted_script:
            pending_space = False
            prev_x1 = sx1
            prev_size = size
            continue

        out_txt = raw_txt
        if tokens:
            already_spaced = tokens[-1][1].endswith((" ", "\t")) or out_txt.startswith((" ", "\t"))
            is_chem_continuation = (
                prev_was_chem_sub
                and gap <= 0.20 * line_size
                and bool(s_txt)
                and (s_txt[0].isupper() or s_txt[0] in "()")
            )
            if is_chem_continuation:
                _strip_trailing_spaces()
                out_txt = out_txt.lstrip(" \t")
            else:
                ref_size = min(prev_size, size)
                is_cdot_tight = gap < 0.35 * ref_size and (
                    tokens[-1][1].rstrip().endswith(("·", "\u22C5", "\u2219"))
                    or s_txt.startswith(("·", "\u22C5", "\u2219"))
                )
                if is_cdot_tight:
                    _strip_trailing_spaces()
                    out_txt = out_txt.lstrip(" \t")
                elif not already_spaced:
                    if pending_space or (prev_x1 is not None and gap >= 0.18 * ref_size):
                        tokens.append(("space", " ", None, None))

        tokens.append(("span", out_txt, sp, None))
        pending_space = False
        prev_was_chem_sub = False
        prev_was_super_sign = False
        prev_x1 = sx1
        prev_size = size

    # Normalize whitespace inside each token while recording exact char_start/char_end.
    line_chars: list[str] = []
    span_nodes: list[SpanNode] = []
    cursor = 0

    for kind, raw_piece, sp_meta, script_tag in tokens:
        norm_piece = " ".join(raw_piece.split())
        if not norm_piece:
            if raw_piece and line_chars and not line_chars[-1].endswith(" "):
                line_chars.append(" ")
                cursor += 1
            continue

        leading_ws = raw_piece[0].isspace()
        trailing_ws = raw_piece[-1].isspace()
        if leading_ws and line_chars and not line_chars[-1].endswith(" "):
            line_chars.append(" ")
            cursor += 1

        start_idx = cursor
        line_chars.append(norm_piece)
        cursor += len(norm_piece)
        end_idx = cursor

        if sp_meta is not None:
            raw_bbox = sp_meta.get("bbox", (0.0, 0.0, 0.0, 0.0))
            sbbox: BBox = (
                float(raw_bbox[0]),
                float(raw_bbox[1]),
                float(raw_bbox[2]),
                float(raw_bbox[3]),
            )
            font_name = str(sp_meta.get("font", "") or "")
            font_lower = font_name.lower()
            flags = int(sp_meta.get("flags", 0) or 0)
            is_bold = (
                bool(flags & 16)
                or ("bold" in font_lower)
                or ("cmbx" in font_lower)
                or font_lower.endswith((".b", "-b", "_b"))
            )
            is_italic = (
                bool(flags & 2)
                or ("italic" in font_lower)
                or ("oblique" in font_lower)
                or ("cmti" in font_lower)
            )
            is_mono = _is_monospace_span(sp_meta)
            size_val = round(float(sp_meta.get("size", line_size) or line_size), 2)

            span_nodes.append(
                SpanNode(
                    text=norm_piece,
                    page=page_num,
                    bbox=sbbox,
                    char_start=start_idx,
                    char_end=end_idx,
                    font=font_name,
                    size=size_val,
                    is_bold=is_bold,
                    is_italic=is_italic,
                    is_mono=is_mono,
                    script=script_tag,
                    confidence=1.0,
                )
            )

        if trailing_ws and not line_chars[-1].endswith(" "):
            line_chars.append(" ")
            cursor += 1

    full_line = "".join(line_chars).strip()
    if not full_line:
        return "", []

    return full_line, span_nodes


def _build_provenance_line_data(
    spans: list[dict[str, Any]],
    fallback_bbox: BBox,
    page_num: int,
    *,
    is_vertical: bool = False,
) -> _ProvenanceLineData | None:
    text, span_nodes = _spans_to_line_with_provenance(spans, page_num)
    if not text:
        return None
    bboxes = [
        (float(sp["bbox"][0]), float(sp["bbox"][1]), float(sp["bbox"][2]), float(sp["bbox"][3]))
        for sp in spans
        if sp.get("bbox") and len(sp["bbox"]) >= 4
    ]
    bbox = union_bboxes(bboxes) or fallback_bbox

    weights: list[tuple[float, int, bool]] = []
    math_chars = 0
    math_letter_chars = 0
    total_chars = 0
    raw_spans: list[dict[str, Any]] = []
    for sp in spans:
        stext = str(sp.get("text", "") or "").translate(_SPAN_CTRL_TRANS)
        non_ws_str = "".join(stext.split())
        non_ws = len(non_ws_str)
        if non_ws <= 0:
            continue
        size = round(float(sp.get("size", 0.0) or 0.0), 1)
        font_name = str(sp.get("font", "") or "")
        font_lower = font_name.lower()
        is_bold = (
            bool(int(sp.get("flags", 0) or 0) & 16)
            or ("bold" in font_lower)
            or ("cmbx" in font_lower)
            or font_lower.endswith((".b", "-b", "_b"))
        )
        weights.append((size, non_ws, is_bold))
        total_chars += non_ws
        if _is_math_font_ext(font_name):
            math_chars += non_ws
            # Exclude siunitx decimal dots, commas, minus, multiplication cross, degree glyph.
            letter_cnt = sum(1 for ch in non_ws_str if ch not in _SIUNITX_PUNCT_CHARS)
            math_letter_chars += letter_cnt
        raw_spans.append(
            {
                "text": stext,
                "font": font_name,
                "size": float(sp.get("size", 0.0) or 0.0),
                "color": int(sp.get("color", 0) or 0),
                "bbox": [float(v) for v in sp.get("bbox", (0.0, 0.0, 0.0, 0.0))[:4]],
                "origin": [float(v) for v in sp["origin"][:2]] if sp.get("origin") else None,
            }
        )

    return _ProvenanceLineData(
        text=text,
        bbox=bbox,
        char_weights=weights,
        math_chars=math_chars,
        total_chars=total_chars,
        span_nodes=span_nodes,
        raw_spans=raw_spans,
        math_letter_chars=math_letter_chars,
        is_vertical=is_vertical,
    )


def _line_y_metrics(raw_line: dict[str, Any]) -> tuple[float, float, float, float]:
    spans = [sp for sp in raw_line.get("spans", []) if str(sp.get("text", "")).strip()]
    if spans:
        y0 = min(float(sp["bbox"][1]) for sp in spans if sp.get("bbox"))
        y1 = max(float(sp["bbox"][3]) for sp in spans if sp.get("bbox"))
        x0 = min(float(sp["bbox"][0]) for sp in spans if sp.get("bbox"))
    else:
        lb = raw_line.get("bbox", (0.0, 0.0, 0.0, 0.0))
        x0, y0, y1 = float(lb[0]), float(lb[1]), float(lb[3])
    return x0, y0, y1, max(1.0, y1 - y0)


def _is_raw_line_vertical(raw_line: dict[str, Any]) -> bool:
    d = raw_line.get("dir")
    if not d or len(d) < 2:
        return False
    return abs(float(d[1])) > abs(float(d[0]))


def _merge_same_baseline_raw_lines(
    raw_lines: list[dict[str, Any]],
) -> list[tuple[BBox, list[dict[str, Any]], bool]]:
    """Merge PyMuPDF ``lines`` on the same baseline (keeping vertical lines isolated)."""
    non_empty = [
        ln
        for ln in raw_lines
        if any(str(sp.get("text", "") or "").strip() for sp in ln.get("spans", []))
    ]
    if not non_empty:
        return []

    horiz_items = []
    vert_rows: list[tuple[BBox, list[dict[str, Any]], bool]] = []
    for ln in non_empty:
        if _is_raw_line_vertical(ln):
            spans = [sp for sp in ln.get("spans", []) if str(sp.get("text", ""))]
            lb = ln.get("bbox", (0.0, 0.0, 0.0, 0.0))
            rb: BBox = (float(lb[0]), float(lb[1]), float(lb[2]), float(lb[3]))
            if spans:
                vert_rows.append((rb, spans, True))
            continue
        x0, y0, y1, h = _line_y_metrics(ln)
        cy = 0.5 * (y0 + y1)
        horiz_items.append((cy, x0, y0, y1, h, ln))
    horiz_items.sort(key=lambda it: (it[0], it[1]))

    rows: list[list[Any]] = []
    for cy, x0, y0, y1, h, ln in horiz_items:
        if not rows:
            rows.append([cy, y0, y1, h, [ln]])
            continue
        r_cy, r_y0, r_y1, r_h, r_lns = rows[-1]
        v_overlap = min(y1, r_y1) - max(y0, r_y0)
        if abs(cy - r_cy) <= 0.45 * max(h, r_h) and v_overlap >= 0.35 * min(h, r_h):
            r_lns.append(ln)
            rows[-1][1] = min(r_y0, y0)
            rows[-1][2] = max(r_y1, y1)
            rows[-1][3] = max(1.0, rows[-1][2] - rows[-1][1])
            rows[-1][0] = 0.5 * (rows[-1][1] + rows[-1][2])
        else:
            rows.append([cy, y0, y1, h, [ln]])

    merged_rows: list[tuple[BBox, list[dict[str, Any]], bool]] = []
    for _, y0, y1, _, row_lns in rows:
        spans = [sp for ln in row_lns for sp in ln.get("spans", []) if str(sp.get("text", ""))]
        bboxes = [
            tuple(float(v) for v in ln["bbox"][:4])
            for ln in row_lns
            if ln.get("bbox") and len(ln["bbox"]) >= 4
        ]
        row_bbox = union_bboxes(bboxes) or (0.0, y0, 0.0, y1)
        merged_rows.append((row_bbox, spans, False))
    merged_rows.extend(vert_rows)
    return merged_rows


def _split_line_across_gap_with_provenance(
    spans_in: list[dict[str, Any]],
    fallback_bbox: BBox,
    page_width: float,
    page_num: int,
    *,
    is_vertical: bool = False,
) -> list[_ProvenanceLineData]:
    # Keep whitespace spans in line reconstruction so siunitx superscript spacing survives,
    # while checking column-split gaps strictly between non-whitespace spans.
    all_spans = [sp for sp in spans_in if str(sp.get("text", "") or "")]
    non_ws = [sp for sp in all_spans if str(sp.get("text", "") or "").strip()]
    if not non_ws:
        return []

    if is_vertical:
        ld = _build_provenance_line_data(all_spans, fallback_bbox, page_num, is_vertical=True)
        return [ld] if ld is not None else []

    all_spans.sort(key=lambda sp: float(sp.get("bbox", (0.0, 0.0, 0.0, 0.0))[0]))
    groups: list[list[dict[str, Any]]] = [[]]
    prev_non_ws: dict[str, Any] | None = None

    for sp in all_spans:
        is_ws = not str(sp.get("text", "") or "").strip()
        if is_ws:
            groups[-1].append(sp)
            continue

        if prev_non_ws is not None:
            prev_x1 = float(prev_non_ws.get("bbox", (0.0, 0.0, 0.0, 0.0))[2])
            curr_x0 = float(sp.get("bbox", (0.0, 0.0, 0.0, 0.0))[0])
            prev_size = max(float(prev_non_ws.get("size", 10.0) or 10.0), 1.0)
            curr_size = max(float(sp.get("size", 10.0) or 10.0), 1.0)
            avg_size = 0.5 * (prev_size + curr_size)
            curr_txt = str(sp.get("text", "")).strip()

            is_eq_num = bool(_EQ_NUM_ONLY_RE.match(curr_txt))
            # Pitfall A: do NOT split justified intra-column word gaps (~15-22pt) or \quad (~16pt).
            col_gap_thresh = max(2.8 * avg_size, 26.0)
            if (curr_x0 - prev_x1) >= col_gap_thresh and not is_eq_num:
                groups.append([sp])
            else:
                groups[-1].append(sp)
        else:
            groups[-1].append(sp)
        prev_non_ws = sp

    out: list[_ProvenanceLineData] = []
    for grp in groups:
        ld = _build_provenance_line_data(grp, fallback_bbox, page_num, is_vertical=False)
        if ld is not None:
            out.append(ld)
    return out


def _make_provenance_text_block(
    lines: list[_ProvenanceLineData],
    fallback_bbox: BBox | None = None,
) -> TextBlock:
    bbox = (
        union_bboxes([ln.bbox for ln in lines])
        if lines
        else (fallback_bbox or (0.0, 0.0, 0.0, 0.0))
    )
    assert bbox is not None
    size_counts: Counter[float] = Counter()
    bold_chars = 0
    total_chars = 0
    math_chars = 0
    math_letter_chars = 0
    total_line_chars = 0
    vert_chars = 0
    all_raw_spans: list[dict[str, Any]] = []

    for ln in lines:
        for size, weight, is_bold in ln.char_weights:
            if size > 0:
                size_counts[size] += weight
            total_chars += weight
            if is_bold:
                bold_chars += weight
        math_chars += ln.math_chars
        math_letter_chars += getattr(ln, "math_letter_chars", 0)
        total_line_chars += ln.total_chars
        if getattr(ln, "is_vertical", False):
            vert_chars += ln.total_chars
        all_raw_spans.extend(getattr(ln, "raw_spans", []))

    dom_size = max(size_counts.items(), key=lambda kv: (kv[1], kv[0]))[0] if size_counts else 11.0
    font_counts: Counter[str] = Counter()
    for sp in all_raw_spans:
        f_raw = str(sp.get("font", "") or "").strip()
        if f_raw:
            f_clean = re.sub(r"^[A-Z]{6}\+", "", f_raw)
            font_counts[f_clean] += max(1, len("".join(str(sp.get("text", "")).split())))
    dom_font = font_counts.most_common(1)[0][0] if font_counts else ""
    is_bold = total_chars > 0 and (bold_chars / total_chars) >= 0.65
    math_ratio = (math_chars / total_line_chars) if total_line_chars > 0 else 0.0
    math_letter_ratio = (math_letter_chars / total_line_chars) if total_line_chars > 0 else 0.0
    is_vertical = total_line_chars > 0 and (vert_chars / total_line_chars) >= 0.50
    text = "\n".join(ln.text for ln in lines)
    return TextBlock(
        bbox=bbox,
        lines=lines,  # type: ignore[arg-type]
        text=text,
        dom_size=dom_size,
        is_bold=is_bold,
        math_char_ratio=math_ratio,
        dom_font=dom_font,
        metadata={
            "math_letter_ratio": math_letter_ratio,
            "raw_spans": all_raw_spans,
            "fraction_bars": [],
            "is_vertical": is_vertical,
        },
    )


_DECORATIVE_BULLET_RE = re.compile(r"^[\u200b\ufeff\u200c\u200d■▪▸●◆]+\s*")
_SEMIBOLD_FONT_RE = re.compile(r"(?:bold|smbd|semibold|demi|heavy)", re.IGNORECASE)


def _line_heading_signature(ln: _ProvenanceLineData) -> tuple[bool, str, float, bool]:
    """Return ``(is_heading_like, font_family, non_bullet_size, is_bold_or_semibold)`` for a single line."""
    spans = [sp for sp in getattr(ln, "span_nodes", []) if sp.text.strip(" \t\u200b\ufeff■▪▸●◆")]
    if not spans:
        return False, "", 0.0, False
    dom_sp = max(spans, key=lambda s: len(s.text.strip()))
    fam = str(dom_sp.font or "").split("+", 1)[-1].split("-", 1)[0]
    sz = float(dom_sp.size or 0.0)
    is_b = bool(dom_sp.is_bold or _SEMIBOLD_FONT_RE.search(str(dom_sp.font or "")))

    txt = _DECORATIVE_BULLET_RE.sub("", ln.text.replace("\u200b", "").replace("\ufeff", "")).strip()
    if not (3 <= len(txt) <= 110) or len(txt.split()) > 14:
        return False, fam, sz, is_b
    if txt.rstrip().endswith((".", ";", ",", "?", "!")) or _STRICT_CAPTION_RE.match(txt):
        return False, fam, sz, is_b
    if re.match(r"^(?:Scheme|Chart)\s+\d+", txt, re.IGNORECASE):
        return False, fam, sz, is_b
    has_bullet = bool(re.match(r"^\s*[■▪▸●◆]", ln.text))
    is_std = bool(_STANDARD_SECTION_RE.match(txt.rstrip(":")))
    is_num = bool(_NUMBERED_SECTION_RE.match(txt) or _NUMBERED_SUBSECTION_RE.match(txt))
    is_allcaps_sec = has_bullet and txt.upper() == txt and len(txt.split()) <= 8
    return bool(is_b or is_std or is_num or is_allcaps_sec), fam, sz, is_b


def _split_heading_transition_lines(
    lines: list[_ProvenanceLineData],
) -> list[list[_ProvenanceLineData]]:
    """Split multi-line PyMuPDF blocks at transitions between heading-style lines and body prose."""
    if len(lines) < 2:
        return [lines]

    sigs = [_line_heading_signature(ln) for ln in lines]
    # Identify non-heading regular body baseline inside this block (if any)
    body_fams = [sig[1] for sig in sigs if not sig[0] and sig[1]]
    body_sizes = [sig[2] for sig in sigs if not sig[0] and sig[2] > 0]
    ref_body_fam = Counter(body_fams).most_common(1)[0][0] if body_fams else ""
    ref_body_sz = statistics.median(body_sizes) if body_sizes else 0.0

    is_hdg_line: list[bool] = []
    for idx, ln in enumerate(lines):
        cand, fam, sz, is_b = sigs[idx]
        if not cand:
            is_hdg_line.append(False)
            continue
        txt = _DECORATIVE_BULLET_RE.sub("", ln.text.replace("\u200b", "").replace("\ufeff", "")).strip()
        has_bullet = bool(re.match(r"^\s*[■▪▸●◆]", ln.text))
        is_std = bool(_STANDARD_SECTION_RE.match(txt.rstrip(":")))
        is_num = bool(_NUMBERED_SECTION_RE.match(txt) or _NUMBERED_SUBSECTION_RE.match(txt))
        if has_bullet and txt.upper() == txt and len(txt.split()) <= 8:
            is_hdg_line.append(True)
        elif ref_body_fam and fam and fam != ref_body_fam and (is_b or is_std or is_num):
            is_hdg_line.append(True)
        elif ref_body_sz > 0 and sz >= 1.15 * ref_body_sz and (is_b or is_std or is_num):
            is_hdg_line.append(True)
        elif is_b and ref_body_sz > 0 and (is_std or is_num):
            is_hdg_line.append(True)
        else:
            is_hdg_line.append(False)

    if not any(is_hdg_line) or all(is_hdg_line):
        # Even if all lines look heading-like (e.g. H2 followed immediately by H3),
        # split when font size or bold/semibold weight changes noticeably between consecutive lines.
        if all(is_hdg_line):
            groups: list[list[_ProvenanceLineData]] = [[lines[0]]]
            for idx in range(1, len(lines)):
                prev_sig = sigs[idx - 1]
                cur_sig = sigs[idx]
                if (
                    abs(cur_sig[2] - prev_sig[2]) >= 0.7
                    or cur_sig[1] != prev_sig[1]
                    or _STANDARD_SECTION_RE.match(
                        _DECORATIVE_BULLET_RE.sub("", lines[idx - 1].text.replace("\u200b", "")).strip().rstrip(":")
                    )
                ):
                    groups.append([lines[idx]])
                else:
                    groups[-1].append(lines[idx])
            return groups
        return [lines]

    groups = []
    cur: list[_ProvenanceLineData] = [lines[0]]
    for idx in range(1, len(lines)):
        prev_h = is_hdg_line[idx - 1]
        cur_h = is_hdg_line[idx]
        split_here = prev_h != cur_h
        if prev_h and cur_h:
            prev_sig = sigs[idx - 1]
            cur_sig = sigs[idx]
            if abs(cur_sig[2] - prev_sig[2]) >= 0.7 or cur_sig[1] != prev_sig[1]:
                split_here = True
        if split_here:
            groups.append(cur)
            cur = [lines[idx]]
        else:
            cur.append(lines[idx])
    groups.append(cur)
    return groups


def _extract_page_text_blocks_with_provenance(
    page_dict: dict[str, Any],
    page_width: float,
    page_num: int,
) -> list[TextBlock]:
    min_x_col_gap = max(26.0, page_width * 0.03)
    out: list[TextBlock] = []

    for blk in page_dict.get("blocks", []):
        if blk.get("type") != 0:
            continue
        raw_b = blk.get("bbox", (0.0, 0.0, 0.0, 0.0))
        raw_bbox: BBox = (float(raw_b[0]), float(raw_b[1]), float(raw_b[2]), float(raw_b[3]))

        merged_raw_rows = _merge_same_baseline_raw_lines(blk.get("lines", []))
        v_lines: list[_ProvenanceLineData] = []
        for row_bbox, row_spans, is_vert in merged_raw_rows:
            v_lines.extend(
                _split_line_across_gap_with_provenance(
                    row_spans, row_bbox, page_width, page_num, is_vertical=is_vert
                )
            )
        if not v_lines:
            continue

        if all(ln.is_vertical for ln in v_lines):
            out.append(_make_provenance_text_block(v_lines, fallback_bbox=raw_bbox))
            continue

        sorted_by_x = sorted(v_lines, key=lambda ln: (ln.bbox[0], ln.bbox[2]))
        x_groups: list[list[Any]] = []
        for ln in sorted_by_x:
            lx0, _, lx1, _ = ln.bbox
            if not x_groups or lx0 - x_groups[-1][1] >= min_x_col_gap:
                x_groups.append([lx0, lx1, [ln]])
            else:
                x_groups[-1][1] = max(x_groups[-1][1], lx1)
                x_groups[-1][2].append(ln)

        should_split = False
        if len(x_groups) >= 2:
            y_ranges = [
                (min(l.bbox[1] for l in g[2]), max(l.bbox[3] for l in g[2]))
                for g in x_groups
            ]
            # Do not split an equation block where a right-aligned "(1)" tag overlaps vertically.
            non_eq_groups = [
                g for g in x_groups if not (len(g[2]) == 1 and _EQ_NUM_ONLY_RE.match(g[2][0].text.strip()))
            ]
            if len(non_eq_groups) >= 2:
                should_split = any(
                    max(y_ranges[k][0], y_ranges[k + 1][0]) < min(y_ranges[k][1], y_ranges[k + 1][1])
                    for k in range(len(y_ranges) - 1)
                )

        if should_split:
            for g in x_groups:
                grp_lines = sorted(g[2], key=lambda l: (l.bbox[1], l.bbox[0]))
                for sub_lines in _split_heading_transition_lines(grp_lines):
                    out.append(_make_provenance_text_block(sub_lines))
        else:
            ordered_v = sorted(v_lines, key=lambda l: (l.bbox[1], l.bbox[0]))
            sub_groups = _split_heading_transition_lines(ordered_v)
            if len(sub_groups) == 1:
                out.append(_make_provenance_text_block(v_lines, fallback_bbox=raw_bbox))
            else:
                for sub_lines in sub_groups:
                    out.append(_make_provenance_text_block(sub_lines))

    return out


def _extract_page_fraction_bars(
    page: Any,
    page_width: float,
    table_bboxes: list[BBox],
) -> list[tuple[float, float, float]]:
    """Detect short horizontal vector fraction rules outside table regions."""
    bars: list[tuple[float, float, float]] = []
    max_bar_w = 0.45 * page_width

    for d in page.get_drawings() or []:
        for it in d.get("items", []):
            kind = it[0]
            cand: tuple[float, float, float] | None = None
            if kind == "l":
                p0, p1 = it[1], it[2]
                if abs(p0.y - p1.y) <= 1.5:
                    lx0, lx1 = min(float(p0.x), float(p1.x)), max(float(p0.x), float(p1.x))
                    if 4.0 <= (lx1 - lx0) <= max_bar_w:
                        cand = (lx0, float((p0.y + p1.y) / 2.0), lx1)
            elif kind == "re":
                rect = it[1]
                if rect.height <= 2.5 and 4.0 <= rect.width <= max_bar_w:
                    cand = (float(rect.x0), float(rect.y0 + rect.y1) / 2.0, float(rect.x1))
            if cand is None:
                continue
            cx = 0.5 * (cand[0] + cand[2])
            cy = cand[1]
            if any(tb[0] - 4.0 <= cx <= tb[2] + 4.0 and tb[1] - 4.0 <= cy <= tb[3] + 4.0 for tb in table_bboxes):
                continue
            bars.append(cand)
    return bars


def _block_has_fraction_geometry(
    blk: TextBlock,
    fraction_bars: list[tuple[float, float, float]],
) -> list[list[float]]:
    """Return fraction bars enclosed by ``blk`` that have both numerator & denominator spans."""
    if not fraction_bars:
        return []
    bx0, by0, bx1, by1 = blk.bbox
    raw_spans = blk.metadata.get("raw_spans", [])
    matched: list[list[float]] = []
    for hx0, hy, hx1 in fraction_bars:
        if hx1 < bx0 - 6.0 or hx0 > bx1 + 6.0 or hy < by0 - 4.0 or hy > by1 + 4.0:
            continue
        has_num = any(
            sp["bbox"][2] >= hx0 - 4.0
            and sp["bbox"][0] <= hx1 + 4.0
            and 0.5 * (sp["bbox"][1] + sp["bbox"][3]) < hy
            for sp in raw_spans
        )
        has_den = any(
            sp["bbox"][2] >= hx0 - 4.0
            and sp["bbox"][0] <= hx1 + 4.0
            and 0.5 * (sp["bbox"][1] + sp["bbox"][3]) > hy
            for sp in raw_spans
        )
        if has_num and has_den:
            matched.append([hx0, hy, hx1])
    return matched


def _merge_overlapping_math_blocks(
    blocks: list[TextBlock],
    fraction_bars: list[tuple[float, float, float]],
    page_width: float,
) -> list[TextBlock]:
    """Merge vertically overlapping math/fraction blocks within the same column."""
    if not blocks:
        return []

    def _is_math_candidate(blk: TextBlock) -> bool:
        if blk.metadata.get("math_letter_ratio", 0.0) >= 0.25:
            return True
        if _block_has_fraction_geometry(blk, fraction_bars):
            return True
        for hx0, hy, hx1 in fraction_bars:
            if (
                min(blk.bbox[2], hx1 + 6.0) > max(blk.bbox[0], hx0 - 6.0)
                and (blk.bbox[1] - 14.0 <= hy <= blk.bbox[3] + 14.0)
            ):
                return True
        return False

    used = [False] * len(blocks)
    merged: list[TextBlock] = []

    for i, blk in enumerate(blocks):
        if used[i]:
            continue
        used[i] = True
        if not _is_math_candidate(blk):
            matched_bars = _block_has_fraction_geometry(blk, fraction_bars)
            if matched_bars:
                blk.metadata["fraction_bars"] = matched_bars
            merged.append(blk)
            continue

        group_indices = [i]
        changed = True
        cur_bbox = blk.bbox
        cur_line_cnt = len(blk.lines)
        while changed:
            changed = False
            for j, other in enumerate(blocks):
                if used[j] or not _is_math_candidate(other):
                    continue
                ox0, oy0, ox1, oy1 = other.bbox
                # Same-column horizontal proximity check (never merge across columns)
                col_mid_diff = abs(0.5 * (cur_bbox[0] + cur_bbox[2]) - 0.5 * (ox0 + ox1))
                horiz_close = (
                    min(cur_bbox[2], ox1) >= max(cur_bbox[0], ox0) - 20.0
                    or (
                        col_mid_diff <= 0.30 * page_width
                        and (cur_bbox[2] - cur_bbox[0]) <= 0.48 * page_width
                        and (ox1 - ox0) <= 0.48 * page_width
                    )
                )
                v_gap = max(oy0 - cur_bbox[3], cur_bbox[1] - oy1)
                if horiz_close and v_gap <= 14.0:
                    # Also skip if both blocks are clear prose paragraphs
                    if (
                        len(_PROSE_LOWER_WORD_RE.findall(other.text)) >= 4
                        or len(_PROSE_LOWER_WORD_RE.findall(blk.text)) >= 4
                    ):
                        continue
                    cand_bbox = union_bboxes([cur_bbox, other.bbox]) or cur_bbox
                    cand_lines = cur_line_cnt + len(other.lines)
                    if (cand_bbox[3] - cand_bbox[1]) > 120.0 or cand_lines > 6:
                        continue
                    used[j] = True
                    group_indices.append(j)
                    cur_bbox = cand_bbox
                    cur_line_cnt = cand_lines
                    changed = True

        if len(group_indices) == 1:
            blk.metadata["fraction_bars"] = _block_has_fraction_geometry(blk, fraction_bars)
            merged.append(blk)
        else:
            all_lines: list[_ProvenanceLineData] = []
            for idx in group_indices:
                all_lines.extend(blocks[idx].lines)  # type: ignore[arg-type]
            all_lines.sort(key=lambda ln: (0.5 * (ln.bbox[1] + ln.bbox[3]), ln.bbox[0]))
            combined = _make_provenance_text_block(all_lines)
            combined.metadata["fraction_bars"] = _block_has_fraction_geometry(combined, fraction_bars)
            merged.append(combined)

    return merged


def _is_equation_block_v1(
    block: TextBlock,
    single_line: str,
    page_width: float,
) -> bool:
    """Detect display equations accurately without misclassifying ``siunitx`` prose."""
    if not single_line:
        return False
    if _LIST_ITEM_RE.match(single_line) or _STRICT_CAPTION_RE.match(single_line):
        return False

    if len(block.lines) > 6 or len(single_line) > 260:
        return False

    fraction_bars = block.metadata.get("fraction_bars") or []
    if 1 <= len(fraction_bars) <= 4 and (block.bbox[3] - block.bbox[1]) <= 120.0:
        return True

    if len(block.lines) > 5 or len(single_line) > 180:
        return False

    math_letter_ratio = float(block.metadata.get("math_letter_ratio", block.math_char_ratio))
    has_rel_op = bool(_EQ_REL_OP_RE.search(single_line))
    has_math_op = bool(_MATH_OPERATOR_RE.search(single_line))
    has_eq_tag = bool(_EQUATION_NUM_END_RE.search(single_line))
    prose_words = _PROSE_LOWER_WORD_RE.findall(single_line)

    # Reject multi-word prose sentences that happen to contain inline siunitx or κ = ...
    if len(prose_words) >= 4 and not has_eq_tag:
        return False

    if has_eq_tag:
        cx = 0.5 * (block.bbox[0] + block.bbox[2])
        is_centered = abs(cx - page_width / 2.0) <= 0.25 * page_width or block.bbox[0] >= 0.12 * page_width
        if is_centered or has_math_op or math_letter_ratio >= 0.15:
            return True

    if math_letter_ratio >= 0.35 and (has_rel_op or has_math_op or len(prose_words) <= 2):
        return True

    if has_rel_op and math_letter_ratio >= 0.20 and len(prose_words) <= 2 and len(single_line) <= 100:
        return True

    return False


def _assemble_block_text_and_spans(
    block: TextBlock,
    *,
    join_with_space: bool = False,
) -> tuple[str, list[SpanNode]]:
    """Combine line texts (with dehyphenation) while keeping exact SpanNode char offsets."""
    lines: list[_ProvenanceLineData] = block.lines  # type: ignore[assignment]
    if not lines:
        return "", []

    text_parts: list[str] = []
    block_spans: list[SpanNode] = []
    cursor = 0

    for line_idx, ln in enumerate(lines):
        line_text = ln.text
        line_spans = [
            SpanNode(
                text=sp.text,
                page=sp.page,
                bbox=sp.bbox,
                char_start=sp.char_start,
                char_end=sp.char_end,
                font=sp.font,
                size=sp.size,
                is_bold=sp.is_bold,
                is_italic=sp.is_italic,
                is_mono=sp.is_mono,
                script=sp.script,
                confidence=sp.confidence,
            )
            for sp in getattr(ln, "span_nodes", [])
        ]

        next_starts_lower = (
            line_idx + 1 < len(lines)
            and bool(lines[line_idx + 1].text)
            and lines[line_idx + 1].text[0].islower()
        )
        dehyphenate_line = (
            next_starts_lower
            and bool(_DEHYPHEN_PAIR_RE.search(line_text))
        )

        if dehyphenate_line:
            line_text = line_text[:-1]
            new_len = len(line_text)
            for sp in line_spans:
                if sp.char_end > new_len:
                    sp.char_end = max(sp.char_start, new_len)
                    if sp.text.endswith("-"):
                        sp.text = sp.text[:-1]

        for sp in line_spans:
            sp.char_start += cursor
            sp.char_end += cursor
            if sp.char_end > sp.char_start:
                block_spans.append(sp)

        text_parts.append(line_text)
        cursor += len(line_text)

        if line_idx + 1 < len(lines) and not dehyphenate_line:
            next_starts_upper = bool(lines[line_idx + 1].text) and lines[line_idx + 1].text[0].isupper()
            if join_with_space and line_text.endswith("-") and next_starts_upper:
                sep = ""
            else:
                sep = " " if join_with_space else "\n"
            if sep:
                text_parts.append(sep)
                cursor += len(sep)

    full_text = "".join(text_parts)
    return full_text, block_spans


def _classify_margin_kind(
    block: TextBlock,
    page_width: float,
    page_height: float,
    repeated_margin_keys: set[tuple[str, str]],
    num_pages: int,
) -> str | None:
    """Return ``'header'`` or ``'footer'`` if ``block`` is a margin page number, vertical stamp, or running band."""
    bx0, by0, bx1, by1 = block.bbox
    if block.metadata.get("is_vertical") and (bx1 <= 0.12 * page_width or bx0 >= 0.88 * page_width):
        return "header"
    if len(block.lines) != 1:
        return None
    line_text = block.lines[0].text.strip()
    if not line_text or len(line_text) > 120:
        return None

    cx = 0.5 * (bx0 + bx1)
    is_centered = abs(cx - 0.5 * page_width) <= 0.20 * page_width
    is_edge = bx0 <= 0.22 * page_width or bx1 >= 0.78 * page_width

    # Pitfall C: standalone integer page numbers even on 1-2 page PDFs.
    if _PAGE_INT_RE.match(line_text):
        if by0 > page_height * 0.85 and (is_centered or is_edge or by0 >= page_height * 0.90):
            return "footer"
        if by1 < page_height * 0.08 and (is_centered or is_edge):
            return "header"

    if num_pages >= 3:
        cand = is_margin_candidate(block, page_height)
        if cand is not None:
            band, norm_text, norm_masked = cand
            if (band, norm_masked) in repeated_margin_keys or is_standalone_page_number(norm_text):
                return "header" if band == "top" else "footer"

    return None


_TOC_SKIP_TITLE_RE = re.compile(
    r"^(?:table\s+of\s+contents|contents|cover|title\s+page|bibliography|references?|"
    r"(?:figure|fig\.?|table|tab\.?)\s+(?:[SA]?\d+|[IVXLC]+)(?:[:.\s|]|$))$",
    re.IGNORECASE,
)
_HEADING_NORM_SPACE_RE = re.compile(r"[\u00a0\u2002\u2003\u2007\u2009\u200a\u202f\s]+")
_HEADING_LEAD_NUM_RE = re.compile(
    r"^(?:\d+(?:\.\d+)*\.?\s*\|?\s+|[IVXLCDM]+\.\s+|[A-Z]\.\s+)"
)
_FRONTMATTER_AUTHOR_LIKE_RE = re.compile(
    r"(?:[⁰¹²³⁴⁵⁶⁷⁸⁹*†‡§]|@|https?://|\bdoi\s*:|"
    r"^(?:received|accepted|revised|published|keywords?|correspondence)\s*:)",
    re.IGNORECASE,
)


def _norm_heading_match_key(text: str, *, strip_num: bool = False) -> str:
    s = _HEADING_NORM_SPACE_RE.sub(" ", str(text or "")).strip()
    if strip_num:
        s = _HEADING_LEAD_NUM_RE.sub("", s, count=1).strip()
    s = s.rstrip(".:;").strip()
    return s.casefold()


def _ground_bookmarks_and_learn_typography(
    pass1_data: list[tuple[int, float, float, list[TextBlock], list[TableNode], bool]],
    raw_toc: list[list[Any]],
    body_font_size: float,
    body_font_family: str,
) -> dict[tuple[str, float, bool], int]:
    """Match PDF bookmark entries to visible TextBlocks and learn per-document heading styles."""
    if not pass1_data:
        return {}

    blocks_by_page_1based: dict[int, list[TextBlock]] = {
        i + 1: blks for i, _, _, blks, _, needs_ocr in pass1_data if not needs_ocr
    }
    page_heights_1based: dict[int, float] = {i + 1: ph for i, _, ph, _, _, _ in pass1_data}

    # Identify pages that contain a "Contents" / "Table of Contents" block so we don't ground there.
    toc_pages: set[int] = set()
    for p_num, blks in blocks_by_page_1based.items():
        if p_num <= 4 and any(
            _HEADING_NORM_SPACE_RE.sub(" ", blk.text).strip().casefold()
            in {"contents", "table of contents"}
            for blk in blks
        ):
            toc_pages.add(p_num)

    # Determine bookmark level offset: if level-1 on page 1 is the paper title, keep 1->1, else 1->2.
    valid_toc: list[tuple[int, str, int]] = []
    for entry in raw_toc or []:
        if not isinstance(entry, (list, tuple)) or len(entry) < 3:
            continue
        lvl_raw, title_raw, pg_raw = entry[0], entry[1], entry[2]
        try:
            lvl = int(lvl_raw)
            dest_pg = int(pg_raw)
        except (TypeError, ValueError):
            continue
        title = _HEADING_NORM_SPACE_RE.sub(" ", str(title_raw or "")).strip()
        if not title or dest_pg < 1 or _TOC_SKIP_TITLE_RE.match(title):
            continue
        valid_toc.append((lvl, title, dest_pg))

    lvl1_entries = [(lvl, t, pg) for lvl, t, pg in valid_toc if lvl == 1]
    lvl2_sec_entries = [
        (lvl, t, pg)
        for lvl, t, pg in valid_toc
        if lvl == 2 and (_NUMBERED_SECTION_RE.match(t) or _STANDARD_SECTION_RE.match(t.rstrip(":.")))
    ]
    lvl1_sec_entries = [
        (lvl, t, pg)
        for lvl, t, pg in lvl1_entries
        if _NUMBERED_SECTION_RE.match(t) or _STANDARD_SECTION_RE.match(t.rstrip(":."))
    ]
    # Use shift=0 if level-1 is title/article-root and sections are at level-2; shift=1 if sections are level-1.
    level_shift = 1 if (lvl1_sec_entries and not lvl2_sec_entries) else 0

    grounded_styles: dict[tuple[str, float, bool], list[int]] = defaultdict(list)

    for lvl, title, dest_pg in valid_toc:
        if _NUMBERED_SUBSECTION_RE.match(title):
            number = re.match(r"^\d+(?:\.\d+)+", title)
            mapped_lvl = min(4, 2 + number.group().count(".")) if number else 3
        elif _NUMBERED_SECTION_RE.match(title):
            mapped_lvl = 2
        else:
            mapped_lvl = max(1, min(4, lvl + level_shift))
        key_exact = _norm_heading_match_key(title, strip_num=False)
        key_nonum = _norm_heading_match_key(title, strip_num=True)
        if not key_nonum or len(key_nonum) < 2:
            continue

        matched_blk: TextBlock | None = None
        for cand_pg in (dest_pg, dest_pg + 1, dest_pg - 1):
            if cand_pg not in blocks_by_page_1based or cand_pg in toc_pages:
                continue
            p_h = page_heights_1based.get(cand_pg, 792.0)
            for blk in blocks_by_page_1based[cand_pg]:
                if blk.metadata.get("is_vertical") or blk.metadata.get("grounded_heading_level"):
                    continue
                if blk.bbox[1] >= 0.92 * p_h or blk.bbox[3] <= 0.06 * p_h:
                    continue
                single = _HEADING_NORM_SPACE_RE.sub(" ", " ".join(ln.text.strip() for ln in blk.lines)).strip()
                if not single or len(blk.lines) > 4 or len(single) > 180:
                    continue
                if _STRICT_CAPTION_RE.match(single) or _LIST_ITEM_RE.match(single):
                    continue
                b_exact = _norm_heading_match_key(single, strip_num=False)
                b_nonum = _norm_heading_match_key(single, strip_num=True)
                if b_exact == key_exact or b_nonum == key_nonum:
                    matched_blk = blk
                    break
            if matched_blk is not None:
                break

        if matched_blk is None:
            for cand_pg in (dest_pg, dest_pg + 1, dest_pg - 1):
                if cand_pg not in blocks_by_page_1based or cand_pg in toc_pages:
                    continue
                p_h = page_heights_1based.get(cand_pg, 792.0)
                pg_blks = blocks_by_page_1based[cand_pg]
                for b_i, blk in enumerate(pg_blks):
                    if blk.metadata.get("is_vertical") or blk.metadata.get("grounded_heading_level"):
                        continue
                    if len(blk.lines) < 2:
                        continue
                    if blk.bbox[1] >= 0.92 * p_h or blk.bbox[3] <= 0.06 * p_h:
                        continue
                    l0_txt = _HEADING_NORM_SPACE_RE.sub(" ", blk.lines[0].text.strip()).strip()
                    if not l0_txt or len(l0_txt) > 180:
                        continue
                    if _STRICT_CAPTION_RE.match(l0_txt) or _LIST_ITEM_RE.match(l0_txt):
                        continue
                    l0_exact = _norm_heading_match_key(l0_txt, strip_num=False)
                    l0_nonum = _norm_heading_match_key(l0_txt, strip_num=True)
                    if l0_exact == key_exact or l0_nonum == key_nonum:
                        head_blk = _make_provenance_text_block([blk.lines[0]])  # type: ignore[arg-type]
                        body_blk = _make_provenance_text_block(blk.lines[1:])  # type: ignore[arg-type]
                        pg_blks[b_i : b_i + 1] = [head_blk, body_blk]
                        matched_blk = head_blk
                        break
                if matched_blk is not None:
                    break

        if matched_blk is not None:
            matched_blk.metadata["grounded_heading_level"] = mapped_lvl
            sig = (matched_blk.dom_font, round(matched_blk.dom_size, 1), matched_blk.is_bold)
            body_sig = (body_font_family, round(body_font_size, 1), False)
            if sig != body_sig:
                grounded_styles[sig].append(mapped_lvl)

    learned: dict[tuple[str, float, bool], int] = {}
    for sig, lvls in grounded_styles.items():
        if len(lvls) >= 2:
            learned[sig] = Counter(lvls).most_common(1)[0][0]
    return learned


def _detect_heading_level_v1(
    block: TextBlock,
    single_line: str,
    body_font_size: float,
    page_idx: int,
    page_width: float,
    page_height: float,
    top_title_state: dict[str, Any],
    *,
    body_font_family: str = "",
    learned_heading_styles: dict[tuple[str, float, bool], int] | None = None,
    med_line_gap: float = 0.0,
    gap_above: float = 0.0,
) -> int | None:
    """Refine heading detection for Computer Modern and publisher typography."""
    if block.metadata.get("is_vertical"):
        return None
    if _SUBFIG_LABEL_RE.match(single_line.strip()) or _MEASUREMENT_START_RE.match(single_line):
        return None
    if _is_equation_block_v1(block, single_line, page_width):
        return None

    grounded = block.metadata.get("grounded_heading_level")
    if isinstance(grounded, int) and 1 <= grounded <= 4:
        return grounded

    ratio = block.dom_size / max(body_font_size, 1.0)
    is_page1_title_zone = (
        page_idx == 0 and ratio >= 1.35 and block.bbox[1] <= 0.35 * page_height
    )
    max_len = 280 if is_page1_title_zone else 180
    max_lines = 6 if is_page1_title_zone else 4
    norm_single = _DECORATIVE_BULLET_RE.sub(
        "",
        _HEADING_NORM_SPACE_RE.sub(" ", single_line.replace("\u200b", "").replace("\ufeff", "")).strip(),
    ).strip()
    is_short = len(norm_single) <= max_len and len(block.lines) <= max_lines
    if not is_short or _LIST_ITEM_RE.match(norm_single) or _STRICT_CAPTION_RE.match(norm_single):
        return None
    if re.match(r"^(?:Scheme|Chart)\s+\d+", norm_single, re.IGNORECASE):
        return None

    is_numbered_sec = bool(_NUMBERED_SECTION_RE.match(norm_single))
    is_numbered_sub = bool(_NUMBERED_SUBSECTION_RE.match(norm_single))
    is_std_sec = bool(_STANDARD_SECTION_RE.match(norm_single.rstrip(":.")))

    # Suppress Page-1 top-14% 1-4 word journal mastheads (e.g. "Heliyon", "RSC Advances PAPER", "PAPER", "OPEN").
    if (
        page_idx == 0
        and block.bbox[1] <= 0.18 * page_height
        and (
            (block.bbox[1] <= 0.14 * page_height and len(norm_single.split()) <= 4)
            or re.fullmatch(
                r"(?:OPEN(?:\s+ACCESS)?|ACCESS|ARTICLE|PAPER|LETTER|COMMUNICATION|REVIEW|ORIGINAL\s+RESEARCH|RESEARCH\s+ARTICLE)",
                norm_single.strip(),
                re.IGNORECASE,
            )
        )
        and not (is_numbered_sec or is_numbered_sub or is_std_sec)
    ):
        return None

    # Suppress Page-1 author/metadata lines with superscripts, emails, or comma-separated author lists.
    if (
        page_idx == 0
        and block.bbox[1] <= 0.45 * page_height
        and not (is_numbered_sec or is_numbered_sub or is_std_sec)
        and (
            bool(_FRONTMATTER_AUTHOR_LIKE_RE.search(norm_single))
            or (norm_single.count(",") >= 2 and bool(re.search(r"(?:\b(?:and|&)\b|[*†‡§])", norm_single)))
        )
    ):
        return None

    # Guard: on page 1, non-bold CMR12 author/date lines (ratio ~1.20) are NOT headings.
    if (
        page_idx == 0
        and not block.is_bold
        and ratio < 1.35
        and not is_numbered_sec
        and not is_numbered_sub
        and not is_std_sec
    ):
        return None

    # Allow standard "Abstract" heading even at body size when bold or isolated centered.
    if is_std_sec and len(block.lines) == 1 and norm_single.strip().lower() == "abstract":
        if block.is_bold or ratio >= 0.95:
            return 2

    lvl = _detect_heading_level(
        block,
        norm_single,
        body_font_size,
        page_idx,
        page_width,
        page_height,
        top_title_state,
    )
    if lvl == 2 and is_numbered_sub and ratio < 1.35:
        return 3
    if lvl is not None:
        return lvl

    # Check learned per-document heading typography (from bookmark-grounded matches)
    sig = (block.dom_font, round(block.dom_size, 1), block.is_bold)
    is_page1_frontmatter_author = (
        page_idx == 0
        and not (is_numbered_sec or is_numbered_sub or is_std_sec)
        and (
            block.bbox[1] <= 0.35 * page_height
            or bool(_FRONTMATTER_AUTHOR_LIKE_RE.search(norm_single))
            or (
                norm_single.count(",") >= 2
                and bool(re.search(r"\b(?:and|&)\b", norm_single))
            )
        )
    )
    if (
        learned_heading_styles
        and sig in learned_heading_styles
        and not is_page1_frontmatter_author
        and len(block.lines) <= 2
        and len(norm_single) <= 120
        and not norm_single.rstrip().endswith((".", ";", ","))
        and not (page_idx == 0 and block.bbox[1] <= 0.15 * page_height)
    ):
        return learned_heading_styles[sig]

    # Conservative fallback for unbookmarked body-sized standard/pipe-numbered headings
    if (
        body_font_family
        and block.dom_font
        and block.dom_font != body_font_family
        and block.math_char_ratio < 0.25
        and ratio >= 0.95
        and len(block.lines) <= 2
        and len(norm_single) <= 95
        and (is_std_sec or is_numbered_sec or is_numbered_sub)
        and not norm_single.rstrip().endswith((".", ";", ","))
    ):
        return 3 if is_numbered_sub else 2

    # GROBID-style unsupervised typography + whitespace subheading detector
    all_spans = [sp for ln in block.lines for sp in getattr(ln, "span_nodes", [])]
    is_italic_blk = bool(all_spans) and all(sp.is_italic for sp in all_spans)
    is_mono_blk = any(sp.is_mono for sp in all_spans)
    is_semibold_blk = bool(block.is_bold or any(_SEMIBOLD_FONT_RE.search(str(sp.font or "")) for sp in all_spans))
    diff_family = bool(body_font_family and block.dom_font and block.dom_font != body_font_family)
    has_distinct_font = bool(is_semibold_blk or is_italic_blk or diff_family)
    n_words = len(norm_single.split())
    max_sub_len = 95 if is_semibold_blk else 75
    max_sub_lines = 2 if is_semibold_blk else 1
    max_sub_words = 12 if is_semibold_blk else 8
    has_spacing_or_family_cue = (
        (med_line_gap > 0.0 and gap_above >= 1.30 * med_line_gap)
        or (is_semibold_blk and diff_family and len(block.lines) <= 2 and len(norm_single) <= 110)
    )
    is_top_masthead = page_idx == 0 and block.bbox[1] <= 0.20 * page_height and n_words <= 2 and not is_std_sec
    if (
        has_distinct_font
        and not is_mono_blk
        and not is_top_masthead
        and not is_page1_frontmatter_author
        and not (page_idx == 0 and block.bbox[1] <= 0.35 * page_height and not (is_std_sec or is_numbered_sec or is_numbered_sub))
        and block.bbox[1] > 0.08 * page_height
        and block.bbox[3] < 0.90 * page_height
        and has_spacing_or_family_cue
        and 3 <= len(norm_single) <= max_sub_len
        and len(block.lines) <= max_sub_lines
        and n_words <= max_sub_words
        and block.math_char_ratio < 0.20
        and ratio >= 0.88
        and re.search(r"[A-Za-z]{2,}", norm_single)
        and re.match(r"^[A-Z0-9]", norm_single)
        and not norm_single.rstrip().endswith(("-", ".", ";", ",", "?", "!", ":"))
        and not (not (is_numbered_sec or is_numbered_sub) and re.search(r"[.!?]\s+[A-Z]", norm_single))
        and not re.search(r"(?:\.py\b|\.com\b|\.org\b|https?://|www\.)", norm_single, re.IGNORECASE)
        and not _FRONTMATTER_AUTHOR_LIKE_RE.search(norm_single)
        and not any(ch in norm_single for ch in ("=", "±", "<", ">", "%"))
        and not norm_single.lower().startswith(
            ("http", "doi", "www.", "cite this", "received", "accepted", "published", "copyright", "licensed")
        )
    ):
        return 2 if (is_std_sec or (is_semibold_blk and diff_family and ratio >= 1.04)) else 3
    return None


def _split_runin_headings_in_blocks(blocks: list[TextBlock]) -> list[TextBlock]:
    """Split bold/numbered run-in headings (e.g. ``2.2.1 Synthesis. The product...``) cleanly."""
    if not blocks:
        return blocks
    out: list[TextBlock] = []
    for blk in blocks:
        if len(blk.lines) < 1:
            out.append(blk)
            continue
        ln0 = blk.lines[0]
        raw_sp = getattr(ln0, "raw_spans", None) or []
        if len(raw_sp) < 2 or not isinstance(ln0, _ProvenanceLineData):
            out.append(blk)
            continue
        # Find leading bold/numbered span prefix ending at "." or ":" before non-bold prose
        bold_end_idx = -1
        for k, sp in enumerate(raw_sp):
            sp_txt = str(sp.get("text", "") or "")
            if not sp_txt.strip():
                continue
            font_low = str(sp.get("font", "") or "").lower()
            is_b = ("bold" in font_low) or ("cmbx" in font_low) or font_low.endswith((".b", "-b", "_b"))
            if is_b:
                bold_end_idx = k
            else:
                break
        if bold_end_idx < 0 or bold_end_idx >= len(raw_sp) - 1:
            out.append(blk)
            continue
        prefix_txt = " ".join(str(s.get("text", "") or "").strip() for s in raw_sp[: bold_end_idx + 1]).strip()
        tail_txt = " ".join(str(s.get("text", "") or "").strip() for s in raw_sp[bold_end_idx + 1 :]).strip()
        if (
            3 <= len(prefix_txt) <= 120
            and len(tail_txt) >= 12
            and prefix_txt.endswith((".", ":"))
            and (
                _NUMBERED_SECTION_RE.match(prefix_txt)
                or _NUMBERED_SUBSECTION_RE.match(prefix_txt)
                or _STANDARD_SECTION_RE.match(prefix_txt.rstrip(".: "))
            )
        ):
            # Reconstruct head & tail line dicts from raw_spans
            h_spans = [
                {
                    "text": s["text"],
                    "font": s["font"],
                    "size": s["size"],
                    "bbox": tuple(s["bbox"]),
                    "origin": s["origin"],
                    "flags": 16,
                }
                for s in raw_sp[: bold_end_idx + 1]
            ]
            t_spans = [
                {
                    "text": s["text"],
                    "font": s["font"],
                    "size": s["size"],
                    "bbox": tuple(s["bbox"]),
                    "origin": s["origin"],
                    "flags": 0,
                }
                for s in raw_sp[bold_end_idx + 1 :]
            ]
            h_ln = _build_provenance_line_data(h_spans, ln0.bbox, blk.lines[0].span_nodes[0].page if ln0.span_nodes else 1)
            t_ln = _build_provenance_line_data(t_spans, ln0.bbox, blk.lines[0].span_nodes[0].page if ln0.span_nodes else 1)
            if h_ln is not None and t_ln is not None:
                h_blk = _make_provenance_text_block([h_ln])
                h_blk.metadata.update(blk.metadata)
                t_blk = _make_provenance_text_block([t_ln, *blk.lines[1:]])
                t_blk.metadata.update(blk.metadata)
                out.append(h_blk)
                out.append(t_blk)
                continue
        out.append(blk)
    return out


def _build_graph_node_from_text_block(
    block: TextBlock,
    node_id: str,
    page_idx: int,
    body_font_size: float,
    page_width: float,
    page_height: float,
    top_title_state: dict[str, Any],
    repeated_margin_keys: set[tuple[str, str]],
    num_pages: int,
    *,
    body_font_family: str = "",
    learned_heading_styles: dict[tuple[str, float, bool], int] | None = None,
    med_line_gap: float = 0.0,
    gap_above: float = 0.0,
) -> GraphNode | None:
    single_line = " ".join(ln.text.strip() for ln in block.lines).strip()
    if not single_line:
        return None

    margin_kind = _classify_margin_kind(
        block, page_width, page_height, repeated_margin_keys, num_pages
    )
    visual_lbl = str(block.metadata.get("visual_label") or "").lower()
    if (
        margin_kind is None
        and visual_lbl in {"page-header", "page-footer"}
        and not block.metadata.get("grounded_heading_level")
    ):
        margin_kind = "header" if visual_lbl == "page-header" else "footer"
    kind = "paragraph"
    heading_level: int | None = None

    if margin_kind is not None:
        kind = margin_kind
    elif _STRICT_CAPTION_RE.match(single_line):
        kind = "caption"
    elif _is_equation_block_v1(block, single_line, page_width):
        kind = "equation"
    else:
        heading_level = _detect_heading_level_v1(
            block,
            single_line,
            body_font_size,
            page_idx,
            page_width,
            page_height,
            top_title_state,
            body_font_family=body_font_family,
            learned_heading_styles=learned_heading_styles,
            med_line_gap=med_line_gap,
            gap_above=gap_above,
        )
        if heading_level is None and visual_lbl in {"section-header", "title"}:
            norm_s = _DECORATIVE_BULLET_RE.sub(
                "", _HEADING_NORM_SPACE_RE.sub(" ", single_line).strip()
            ).strip()
            is_badge = bool(
                re.fullmatch(
                    r"(?:OPEN(?:\s+ACCESS)?|ACCESS|ARTICLE|PAPER|LETTER|COMMUNICATION|REVIEW|ORIGINAL\s+RESEARCH|RESEARCH\s+ARTICLE)",
                    norm_s,
                    re.IGNORECASE,
                )
            )
            is_author_like = page_idx == 0 and (
                bool(_FRONTMATTER_AUTHOR_LIKE_RE.search(norm_s))
                or (norm_s.count(",") >= 2 and bool(re.search(r"(?:\b(?:and|&)\b|[*†‡§])", norm_s)))
                or ("@" in norm_s)
            )
            if (
                norm_s
                and not is_badge
                and not is_author_like
                and not _LIST_ITEM_RE.match(norm_s)
                and not _MEASUREMENT_START_RE.match(norm_s)
                and not _SUBFIG_LABEL_RE.match(norm_s)
                and len(norm_s) <= (240 if visual_lbl == "title" else 140)
                and len(block.lines) <= (5 if visual_lbl == "title" else 3)
            ):
                if visual_lbl == "title" and page_idx == 0 and not top_title_state.get("emitted_h1") and block.bbox[1] <= 0.45 * page_height:
                    heading_level = 1
                elif visual_lbl == "section-header" and not norm_s.rstrip().endswith((";", ",")):
                    is_num_sub = bool(_NUMBERED_SUBSECTION_RE.match(norm_s))
                    is_num_sec = bool(_NUMBERED_SECTION_RE.match(norm_s))
                    is_std = bool(_STANDARD_SECTION_RE.match(norm_s.rstrip(":.")))
                    if is_num_sub:
                        heading_level = 3
                    elif is_num_sec or is_std or (block.dom_size / max(body_font_size, 1.0)) >= 1.12:
                        heading_level = 2
                    else:
                        heading_level = 3
        if heading_level is not None:
            kind = "heading"
            if heading_level == 1 and not (
                page_idx == 0 and len(single_line.split()) == 1 and block.bbox[3] <= 0.12 * page_height
            ):
                top_title_state["emitted_h1"] = True

    if kind == "heading":
        text, spans = _assemble_block_text_and_spans(block, join_with_space=True)
        text = text.replace("\u200b", "").replace("\ufeff", "")
        stripped = _DECORATIVE_BULLET_RE.sub("", text.lstrip("#").lstrip()).lstrip()
        trim_count = len(text) - len(stripped)
        if trim_count > 0:
            text = stripped
            updated_spans: list[SpanNode] = []
            for sp in spans:
                ns = max(0, sp.char_start - trim_count)
                ne = max(ns, sp.char_end - trim_count)
                if ne > ns:
                    sp.char_start = ns
                    sp.char_end = ne
                    sp.text = text[ns:ne]
                    updated_spans.append(sp)
            spans = updated_spans
    else:
        text, spans = _assemble_block_text_and_spans(block, join_with_space=False)

    if not text.strip():
        return None

    node_bbox = union_bboxes([sp.bbox for sp in spans]) or block.bbox
    metadata: dict[str, Any] = {}
    if kind == "equation":
        metadata["equation_spans"] = list(block.metadata.get("raw_spans", []))
        if block.metadata.get("fraction_bars"):
            metadata["fraction_bars"] = list(block.metadata["fraction_bars"])

    return GraphNode(
        node_id=node_id,
        kind=kind,
        page=page_idx + 1,
        text=text,
        bbox=node_bbox,
        level=heading_level,
        confidence=1.0,
        source_backend="pymupdf",
        spans=spans,
        metadata=metadata,
    )


def _subdivide_table_cell_bbox(
    table_bbox: BBox,
    r_idx: int,
    c_idx: int,
    n_rows: int,
    n_cols: int,
) -> BBox:
    tx0, ty0, tx1, ty1 = table_bbox
    tw = max(1.0, tx1 - tx0)
    th = max(1.0, ty1 - ty0)
    nr = max(1, n_rows)
    nc = max(1, n_cols)
    cx0 = tx0 + tw * (c_idx / nc)
    cx1 = tx0 + tw * ((c_idx + 1) / nc)
    cy0 = ty0 + th * (r_idx / nr)
    cy1 = ty0 + th * ((r_idx + 1) / nr)
    return (float(cx0), float(cy0), float(cx1), float(cy1))


def _build_table_cells(
    rows: list[list[str]],
    table_bbox: BBox,
    raw_row_objects: list[Any] | None = None,
    confidence: float = 1.0,
    header_rows: int = 1,
    cell_bboxes: list[list[BBox]] | None = None,
    cell_spans: dict[tuple[int, int], tuple[int, int]] | None = None,
) -> list[TableCellNode]:
    n_rows = len(rows)
    n_cols = max((len(r) for r in rows), default=0)
    if n_rows == 0 or n_cols == 0:
        return []

    hdr_limit = max(1, header_rows)
    span_map = cell_spans or {}
    occupied: set[tuple[int, int]] = set()
    cells: list[TableCellNode] = []
    for r_idx, row in enumerate(rows):
        raw_row_cells: list[Any] | None = None
        if raw_row_objects is not None and r_idx < len(raw_row_objects):
            raw_row_cells = getattr(raw_row_objects[r_idx], "cells", None)

        explicit_row_boxes = (
            cell_bboxes[r_idx] if (cell_bboxes is not None and r_idx < len(cell_bboxes)) else None
        )

        for c_idx in range(n_cols):
            if (r_idx, c_idx) in occupied:
                continue
            val = row[c_idx] if c_idx < len(row) else ""
            rs, cs = span_map.get((r_idx, c_idx), (1, 1))
            rs = max(1, min(rs, n_rows - r_idx))
            cs = max(1, min(cs, n_cols - c_idx))
            for rr in range(r_idx, r_idx + rs):
                for cc in range(c_idx, c_idx + cs):
                    occupied.add((rr, cc))
            cbbox: BBox | None = None
            if explicit_row_boxes is not None and c_idx < len(explicit_row_boxes):
                eb = explicit_row_boxes[c_idx]
                if eb is not None and len(eb) >= 4:
                    cbbox = (float(eb[0]), float(eb[1]), float(eb[2]), float(eb[3]))
            if cbbox is None and raw_row_cells is not None and c_idx < len(raw_row_cells):
                rc = raw_row_cells[c_idx]
                if rc is not None and len(rc) >= 4:
                    cbbox = (float(rc[0]), float(rc[1]), float(rc[2]), float(rc[3]))
            if cbbox is None:
                cbbox = _subdivide_table_cell_bbox(table_bbox, r_idx, c_idx, n_rows, n_cols)

            cells.append(
                TableCellNode(
                    row=r_idx,
                    col=c_idx,
                    text=val,
                    bbox=cbbox,
                    is_header=(r_idx < hdr_limit),
                    colspan=cs,
                    rowspan=rs,
                    confidence=confidence,
                )
            )
    return cells


def _maybe_split_merged_numeric_columns(
    page: Any,
    tbbox: BBox,
    clean_rows: list[list[str]],
    raw_rows: list[Any] | None,
) -> tuple[list[list[str]], list[Any] | None]:
    """Recover columns merged into one wide cell when a bordered table omits inner vertical rules."""
    if len(clean_rows) < 2 or not all(len(r) == 2 for r in clean_rows):
        return clean_rows, raw_rows

    split_lists = [r[1].split() for r in clean_rows]
    tok_counts = {len(parts) for parts in split_lists}
    if len(tok_counts) != 1:
        return clean_rows, raw_rows
    k = next(iter(tok_counts))
    if k < 3:
        return clean_rows, raw_rows
    all_toks = [tok for parts in split_lists for tok in parts]
    if any(len(tok) > 16 for tok in all_toks):
        return clean_rows, raw_rows
    numeric_frac = sum(1 for tok in all_toks if re.search(r"\d", tok)) / max(1, len(all_toks))
    if numeric_frac < 0.70:
        return clean_rows, raw_rows

    pymupdf = _import_pymupdf()
    try:
        clip_rect = pymupdf.Rect(tbbox[0] - 2.0, tbbox[1] - 2.0, tbbox[2] + 2.0, tbbox[3] + 2.0)
        try:
            sub_finder = page.find_tables(
                clip=clip_rect,
                vertical_strategy="text",
                horizontal_strategy="lines",
                use_layout=False,
            )
        except TypeError:
            sub_finder = page.find_tables(
                clip=clip_rect,
                vertical_strategy="text",
                horizontal_strategy="lines",
            )
        sub_tables = getattr(sub_finder, "tables", []) or []
        if len(sub_tables) == 1:
            sub_rows = _clean_rows(sub_tables[0].extract())
            sub_cols = max((len(r) for r in sub_rows), default=0)
            if (
                len(sub_rows) == len(clean_rows)
                and sub_cols == k + 1
                and is_plausible_table(sub_rows, source_backend="pymupdf")
            ):
                return sub_rows, getattr(sub_tables[0], "rows", None)
    except Exception:
        pass

    expanded = [[r[0], *parts] for r, parts in zip(clean_rows, split_lists)]
    return expanded, None


_DENSE_TABLE_CAPTION_RE = re.compile(
    r"(?:^|\n)\s*(?:Table|Tab\.)\s+(?:[SA]?\d+|[IVXLC]+)(?:\s*[:.\-\u2013\u2014(|]|[\u2002\u2003\u2009\t]+\s*[A-Z]|\s{2,}[A-Z]|\s*\n|\s*$)",
    re.IGNORECASE,
)
_RESCUE_TABLE_CAP_RE = re.compile(
    r"^\s*(?:Table|Tab\.)\s+(?:[SA]?\d+|[IVXLC]+)(?:\s*[:.\-\u2013\u2014(|]|[\u2002\u2003\u2009\t]+\s*[A-Z]|\s{2,}[A-Z]|\s*\n|\s*$)",
    re.IGNORECASE,
)
_RESCUE_FOOTNOTE_RE = re.compile(
    r"^(?:[a-f*†‡§¶]\s+[A-Za-z]|[a-f](?=[A-Z][a-z]{2,}))"
)
_RESCUE_STOPWORDS = frozenset(
    {"the", "of", "and", "in", "to", "a", "for", "with", "is", "are", "that", "as", "by", "on", "we"}
)
_SIGN_TOKENS = frozenset({"-", "\u2212", "\u2013", "\u2014"})


def _attach_detached_sign_words(words: list[Any], med_h: float) -> list[Any]:
    """Reattach standalone minus/dash tokens immediately preceding a numeric word."""
    if len(words) < 2:
        return words
    ordered = sorted(words, key=lambda w: ((float(w[1]) + float(w[3])) * 0.5, float(w[0])))
    out: list[Any] = []
    skip: set[int] = set()
    for i, w in enumerate(ordered):
        if i in skip:
            continue
        txt = str(w[4]).strip()
        if txt in _SIGN_TOKENS and i + 1 < len(ordered):
            nxt = ordered[i + 1]
            wy = 0.5 * (float(w[1]) + float(w[3]))
            ny = 0.5 * (float(nxt[1]) + float(nxt[3]))
            dx = float(nxt[0]) - float(w[2])
            if abs(wy - ny) <= 0.65 * med_h and -2.0 <= dx <= 5.5 and re.match(r"^\d", str(nxt[4]).strip()):
                merged = list(nxt)
                merged[0] = min(float(w[0]), float(nxt[0]))
                merged[1] = min(float(w[1]), float(nxt[1]))
                merged[3] = max(float(w[3]), float(nxt[3]))
                merged[4] = f"-{str(nxt[4]).strip()}"
                out.append(tuple(merged))
                skip.add(i + 1)
                continue
        out.append(w)
    return out


def _table_has_structure_defects(rows: list[list[str]], page: Any, tbbox: BBox) -> bool:
    """Detect collapsed bodies, dash-only artifact rows, or mid-word column bisections."""
    if not rows:
        return True
    if len(rows) <= 2 and any(
        len(c) >= 80 or len(re.findall(r"\d+(?:\.\d+)?", c)) >= 4
        for r in rows[1:]
        for c in r
    ):
        return True
    for r in rows[1:]:
        non_empty = [c.strip() for c in r if c and c.strip()]
        if len(non_empty) >= 2 and all(re.fullmatch(r"[-–—−\s]+", c) for c in non_empty):
            return True
    try:
        words = page.get_text("words", clip=tbbox) or []
    except Exception:
        words = []
    if words:
        joined_cells = " || ".join(str(c or "") for r in rows for c in r)
        bisected = 0
        for w in words:
            wt = str(w[4]).strip()
            if len(wt) >= 4 and any(ch.isalnum() for ch in wt) and wt not in joined_cells:
                bisected += 1
        if bisected >= 2:
            return True
    return False


def _reconstruct_borderless_table_in_clip(
    page: Any,
    page_num: int,
    clip_rect: Any,
    existing_bboxes: list[BBox],
    start_idx: int,
) -> list[TableNode]:
    """Reconstruct borderless tables inside a tight caption-bounded clip via body-anchored word gutters."""
    from ..layout.tables import (
        _cluster_words_into_rows,
        _phrases_from_word_row,
        bbox_iou,
        detect_table_header_rows,
        infer_multicolumn_headers,
    )

    words = page.get_text("words", clip=clip_rect) or []
    if len(words) < 6:
        return []

    med_h = statistics.median(max(1.0, float(w[3]) - float(w[1])) for w in words)
    words = _attach_detached_sign_words(words, med_h)
    row_tol = max(3.5, 0.50 * med_h)
    gap_thr = max(3.6, 0.44 * med_h)
    word_rows = _cluster_words_into_rows(words, row_tol)
    if len(word_rows) < 2:
        return []

    phrase_rows = [_phrases_from_word_row(rw, gap_thr) for rw in word_rows]
    # Stop before trailing footnote or wide prose rows
    trimmed_word_rows: list[list[Any]] = []
    trimmed_phrase_rows: list[list[tuple[float, float, str]]] = []
    prev_y_bot: float | None = None
    for wr, pr in zip(word_rows, phrase_rows):
        row_y_top = min(float(w[1]) for w in wr)
        row_y_bot = max(float(w[3]) for w in wr)
        row_txt = " ".join(t for _, _, t in pr).strip()
        if trimmed_phrase_rows and (
            _RESCUE_FOOTNOTE_RE.match(row_txt)
            or (
                len(pr) == 1
                and len(row_txt) >= 50
                and (prev_y_bot is None or row_y_top - prev_y_bot >= 1.2 * med_h or len(trimmed_phrase_rows) >= 2)
            )
        ):
            break
        trimmed_word_rows.append(wr)
        trimmed_phrase_rows.append(pr)
        prev_y_bot = row_y_bot

    if len(trimmed_phrase_rows) < 2:
        return []

    from ..layout.tables import _solve_column_intervals

    body_cols = _solve_column_intervals(trimmed_phrase_rows[1:], min_gap=2.0)
    hdr_bridged = any(
        sum(1 for cx0, cx1 in body_cols if min(px1, cx1) > max(px0, cx0) - 2.0) >= 2
        for px0, px1, _ in trimmed_phrase_rows[0]
    )
    if len(body_cols) >= 2 and hdr_bridged:
        col_intervals = body_cols
        hdr_word_level = True
    else:
        col_intervals = _solve_column_intervals(trimmed_phrase_rows, min_gap=2.0)
        hdr_word_level = False

    if len(col_intervals) < 2 or len(col_intervals) > 18:
        return []

    n_cols = len(col_intervals)
    grid: list[list[str]] = []
    cell_bboxes: list[list[BBox]] = []
    kept_words: list[Any] = []
    for r_i, (wr, pr) in enumerate(zip(trimmed_word_rows, trimmed_phrase_rows)):
        kept_words.extend(wr)
        ry0 = min(float(w[1]) for w in wr)
        ry1 = max(float(w[3]) for w in wr)
        items = (
            [(float(w[0]), float(w[2]), str(w[4])) for w in sorted(wr, key=lambda x: float(x[0]))]
            if (r_i == 0 and hdr_word_level)
            else pr
        )
        cells = [""] * n_cols
        wb_bounds: list[tuple[float, float] | None] = [None] * n_cols
        for px0, px1, txt in items:
            cx = 0.5 * (px0 + px1)
            cidx = min(
                range(n_cols),
                key=lambda k: (
                    0.0
                    if col_intervals[k][0] <= cx <= col_intervals[k][1]
                    else min(abs(cx - col_intervals[k][0]), abs(cx - col_intervals[k][1]))
                ),
            )
            cells[cidx] = f"{cells[cidx]} {txt}".strip() if cells[cidx] else txt
            pb = wb_bounds[cidx]
            wb_bounds[cidx] = (px0, px1) if pb is None else (min(pb[0], px0), max(pb[1], px1))
        if any(cells):
            grid.append(cells)
            cell_bboxes.append(
                [
                    (wb[0], ry0, wb[1], ry1)
                    if wb is not None
                    else (col_intervals[k][0], ry0, col_intervals[k][1], ry1)
                    for k, wb in enumerate(wb_bounds)
                ]
            )

    if len(grid) < 2 or not is_plausible_table(grid, source_backend="pymupdf_caption_rescue"):
        return []
    q = table_quality_score(grid)
    if q < 0.55:
        return []

    tbbox: BBox = (
        float(min(w[0] for w in kept_words)),
        float(min(w[1] for w in kept_words)),
        float(max(w[2] for w in kept_words)),
        float(max(w[3] for w in kept_words)),
    )
    if any(bbox_iou(tbbox, eb) >= 0.45 for eb in existing_bboxes):
        return []

    hdr_rows = detect_table_header_rows(grid)
    if hdr_rows > 1:
        hdr_rows, col_hdrs, norm_rows = infer_multicolumn_headers(grid, header_row_count=hdr_rows)
    else:
        hdr_rows, col_hdrs, norm_rows = infer_multicolumn_headers(grid)
    use_rows = norm_rows or grid
    cells = _build_table_cells(
        use_rows, tbbox, confidence=q, header_rows=hdr_rows, cell_bboxes=cell_bboxes
    )
    return [
        TableNode(
            node_id=f"p{page_num}_caprescue_{start_idx}_grid",
            page=page_num,
            rows=use_rows,
            cells=cells,
            bbox=tbbox,
            confidence=q,
            source_backend="pymupdf_caption_rescue",
            header_rows=hdr_rows,
            col_headers=col_hdrs,
        )
    ]


def _expand_outer_column_halo_tables(
    page: Any,
    page_num: int,
    tables: list[TableNode],
    page_width: float,
    page_height: float,
) -> list[TableNode]:
    """Reconstruct full-width tables when a line-based table captures only an inner shaded slice."""
    if not tables or page_width <= 0:
        return tables

    candidates = [
        idx
        for idx, t in enumerate(tables)
        if t.bbox is not None
        and len(t.rows) >= 2
        and (t.bbox[2] - t.bbox[0]) < 0.90 * page_width
        and (t.source_backend or "") in {"pymupdf", "pdfplumber"}
    ]
    if not candidates:
        return tables

    words = apply_superscripts_to_page_words(page, page.get_text("words") or [])
    if len(words) < 8:
        return tables

    pymupdf = _import_pymupdf()
    from ..layout.tables import _cluster_words_into_rows

    _outer_prose_stops = frozenset(
        {
            "the", "of", "and", "in", "to", "a", "for", "with", "is", "are",
            "that", "as", "by", "on", "this", "from", "an", "or", "was", "were",
            "be", "been", "have", "has", "it", "its", "which", "into",
        }
    )

    # Pre-extract horizontal rules and shaded regions from page drawings once.
    h_rules: list[tuple[float, float, float, float]] = []
    shaded_rects: list[tuple[float, float, float, float]] = []
    try:
        drawings = page.get_drawings() or []
    except Exception:
        drawings = []
    for d in drawings:
        fill = d.get("fill")
        d_rect = d.get("rect")
        if fill is not None and d_rect is not None:
            is_white = (
                isinstance(fill, (tuple, list))
                and len(fill) >= 3
                and all(float(c) >= 0.98 for c in fill[:3])
            )
            if not is_white and float(d_rect.width) >= 20.0 and float(d_rect.height) >= 6.0:
                shaded_rects.append(
                    (float(d_rect.x0), float(d_rect.y0), float(d_rect.x1), float(d_rect.y1))
                )
        for it in d.get("items", []):
            kind = it[0]
            if kind == "l":
                p0, p1 = it[1], it[2]
                if abs(float(p0.y) - float(p1.y)) <= 2.0:
                    lx0, lx1 = min(float(p0.x), float(p1.x)), max(float(p0.x), float(p1.x))
                    ly = 0.5 * (float(p0.y) + float(p1.y))
                    if (lx1 - lx0) >= 24.0:
                        h_rules.append((lx0, ly - 1.0, lx1, ly + 1.0))
            elif kind == "re":
                rect = it[1]
                if float(rect.height) <= 3.0 and float(rect.width) >= 24.0:
                    h_rules.append(
                        (float(rect.x0), float(rect.y0), float(rect.x1), float(rect.y1))
                    )

    def _has_rule_or_shade(tx0: float, ty0: float, tx1: float, ty1: float) -> bool:
        min_rule_w = max(24.0, 0.35 * (tx1 - tx0))
        for rx0, ry0, rx1, ry1 in h_rules:
            if (rx1 - rx0) >= min_rule_w and min(rx1, tx1 + 4.0) > max(rx0, tx0 - 4.0) and min(ry1, ty1 + 4.0) > max(ry0, ty0 - 4.0):
                return True
        for sx0, sy0, sx1, sy1 in shaded_rects:
            if min(sx1, tx1 + 4.0) > max(sx0, tx0 - 4.0) and min(sy1, ty1 + 4.0) > max(sy0, ty0 - 4.0):
                return True
        return False

    def _is_non_prose_outer(outer_ws: list[Any], row_tol: float) -> bool:
        if not outer_ws:
            return False
        o_rows = _cluster_words_into_rows(outer_ws, row_tol)
        if not o_rows:
            return False
        prose_rows = 0
        row_lens: list[int] = []
        for rw in o_rows:
            r_words = [str(w[4]) for w in sorted(rw, key=lambda x: float(x[0]))]
            rt = " ".join(r_words)
            row_lens.append(len(rt))
            n_words = len(r_words)
            n_stops = sum(
                1 for tk in r_words if tk.strip(".,;:()[]{}").lower() in _outer_prose_stops
            )
            if (
                n_words >= 6
                or len(rt) >= 45
                or n_stops >= 2
                or (n_stops >= 1 and n_words >= 4 and not any(ch.isdigit() for ch in rt) and "(" not in rt)
            ):
                prose_rows += 1
        if prose_rows / len(o_rows) >= 0.25:
            return False
        if statistics.median(row_lens) >= 45:
            return False
        tokens = [str(w[4]).strip(".,;:()[]{}") for w in outer_ws]
        num_toks = sum(1 for tk in tokens if any(ch.isdigit() for ch in tk))
        num_ratio = num_toks / max(1, len(tokens))
        stop_toks = sum(1 for tk in tokens if tk.lower() in _outer_prose_stops)
        stop_ratio = stop_toks / max(1, len(tokens))
        if len(tokens) >= 12 and stop_ratio >= 0.22 and num_ratio < 0.20:
            return False
        return True

    out = list(tables)
    for idx in candidates:
        tbl = out[idx]
        assert tbl.bbox is not None
        tx0, ty0, tx1, ty1 = tbl.bbox
        if not _has_rule_or_shade(tx0, ty0, tx1, ty1):
            continue
        band_ws = [
            w for w in words if ty0 - 2.0 <= 0.5 * (float(w[1]) + float(w[3])) <= ty1 + 2.0
        ]
        if len(band_ws) < 8:
            continue
        med_h = statistics.median(max(1.0, float(w[3]) - float(w[1])) for w in band_ws)
        row_tol = max(4.0, 0.55 * med_h)

        inner_ws = [
            w for w in band_ws if tx0 - 2.0 <= 0.5 * (float(w[0]) + float(w[2])) <= tx1 + 2.0
        ]
        inner_rows = _cluster_words_into_rows(inner_ws, row_tol)
        if len(inner_rows) < 3:
            continue
        inner_ys = [
            statistics.median(0.5 * (float(w[1]) + float(w[3])) for w in rw) for rw in inner_rows
        ]
        hdr_skip = max(1, min(int(tbl.header_rows or 1), len(inner_rows) - 1))
        body_ys = inner_ys[hdr_skip:]

        left_ws = [w for w in band_ws if float(w[2]) < tx0 - 2.0]
        right_ws = [w for w in band_ws if float(w[0]) > tx1 + 2.0]

        def _align_hits_and_ratio(outer_ws: list[Any]) -> tuple[int, float]:
            if not outer_ws or not body_ys:
                return 0, 0.0
            o_ys = [0.5 * (float(w[1]) + float(w[3])) for w in outer_ws]
            hits = sum(1 for iy in body_ys if any(abs(oy - iy) <= row_tol for oy in o_ys))
            return hits, hits / len(body_ys)

        def _outer_passes(outer_ws: list[Any]) -> bool:
            hits, ratio = _align_hits_and_ratio(outer_ws)
            req = 1.0 if len(body_ys) == 1 else 0.55
            min_hits = 1 if len(body_ys) == 1 else 2
            return hits >= min_hits and ratio >= req and _is_non_prose_outer(outer_ws, row_tol)

        use_left = _outer_passes(left_ws)
        use_right = _outer_passes(right_ws)
        if not use_left and not use_right:
            continue

        hx0 = min(tx0, min(float(w[0]) for w in left_ws)) - 4.0 if use_left else tx0 - 4.0
        hx1 = max(tx1, max(float(w[2]) for w in right_ws)) + 4.0 if use_right else tx1 + 4.0
        halo_rect = pymupdf.Rect(
            max(0.0, hx0), max(0.0, ty0 - 2.0), min(page_width, hx1), min(page_height, ty1 + 2.0)
        )
        reconstructed = _reconstruct_borderless_table_in_clip(
            page, page_num, halo_rect, [], idx
        )
        if not reconstructed:
            continue
        rec = reconstructed[0]
        if rec.bbox is None or rec.bbox[1] < ty0 - 2.0 or rec.bbox[3] > ty1 + 2.0:
            continue
        rec_cols = max((len(r) for r in rec.rows), default=0)
        tbl_cols = max((len(r) for r in tbl.rows), default=0)
        if not (
            tbl_cols < rec_cols <= tbl_cols + 4
            and max(3, int(0.8 * len(tbl.rows))) <= len(rec.rows) <= len(tbl.rows) + 1
            and table_quality_score(rec.rows) >= 0.72
            and is_plausible_table(rec.rows, source_backend="pymupdf_halo_reconstructed", page_num=page_num)
        ):
            continue
        # Verify >= 1 shared row-y alignment across every added outer column
        col_cells: dict[int, list[Any]] = {}
        for cell in rec.cells:
            if str(cell.text or "").strip() and cell.bbox is not None:
                col_cells.setdefault(int(cell.col), []).append(cell)
        added_cols = [
            c
            for c, c_list in col_cells.items()
            if (
                statistics.median(0.5 * (float(cl.bbox[0]) + float(cl.bbox[2])) for cl in c_list) < tx0 - 2.0
                or statistics.median(0.5 * (float(cl.bbox[0]) + float(cl.bbox[2])) for cl in c_list) > tx1 + 2.0
            )
        ]
        if not added_cols:
            continue
        if not all(
            any(
                abs(0.5 * (float(cl.bbox[1]) + float(cl.bbox[3])) - iy) <= row_tol
                for cl in col_cells[c]
                for iy in inner_ys
            )
            for c in added_cols
        ):
            continue
        rec.node_id = f"p{page_num}_tbl_halo_{idx}"
        rec.source_backend = "pymupdf_halo_reconstructed"
        out[idx] = rec
    return out


def _is_dense_vector_page(doc: Any, page: Any, *, stream_bytes_thresh: int = 500_000) -> bool:
    """Zero-drawing-allocation check for dense vector plot pages via page + XObject stream sizes."""
    try:
        total_bytes = len(page.read_contents() or b"")
        if total_bytes >= stream_bytes_thresh:
            return True
        for xobj in page.get_xobjects() or ():
            xref = int(xobj[0])
            raw_x = doc.xref_stream(xref)
            if raw_x:
                total_bytes += len(raw_x)
                if total_bytes >= stream_bytes_thresh:
                    return True
    except Exception:
        return False
    return False


def _rescue_caption_bounded_tables_for_page(
    page: Any,
    page_num: int,
    text_blocks: list[TextBlock],
    existing_tables: list[TableNode],
    p_width: float,
    p_height: float,
) -> list[TableNode]:
    """Run tight column-aware caption-bounded table detection for unmatched Table captions."""
    from ..layout.tables import bbox_iou, infer_multicolumn_headers

    pymupdf = _import_pymupdf()
    rescued: list[TableNode] = []
    cap_blocks = [
        b
        for b in text_blocks
        if _RESCUE_TABLE_CAP_RE.match(b.text.strip())
    ]
    if not cap_blocks:
        return rescued

    existing_bboxes = [t.bbox for t in existing_tables if t.bbox is not None]

    def _is_prose_stopper(blk: TextBlock) -> bool:
        if len(blk.lines) < 3:
            return False
        avg_len = sum(len(ln.text.strip()) for ln in blk.lines) / max(1, len(blk.lines))
        if avg_len < 42.0 or not blk.text.rstrip().endswith("."):
            return False
        toks = [w.strip(".,;:()").lower() for w in blk.text.split()]
        if sum(1 for t in toks if t in _RESCUE_STOPWORDS) < 2:
            return False
        # Avoid stopping on dense multi-column table rows that happen to have 3+ lines
        l0 = blk.lines[0]
        raw_sp = getattr(l0, "raw_spans", None) or []
        if len(raw_sp) >= 3:
            gaps = [
                float(raw_sp[k + 1]["bbox"][0]) - float(raw_sp[k]["bbox"][2])
                for k in range(len(raw_sp) - 1)
            ]
            if sum(1 for g in gaps if g >= 14.0) >= 2:
                return False
        return True

    for cap in cap_blocks:
        cx0, cy0, cx1, cy1 = cap.bbox
        has_near = any(
            min(abs(tb[1] - cy1), abs(cy0 - tb[3])) <= 90.0
            and min(tb[2], cx1) > max(tb[0], cx0) - 20.0
            for tb in existing_bboxes
        )
        if has_near:
            continue

        # Column-aware horizontal clip only when another column has prose blocks at the same y-band.
        def _is_col_prose_block(blk: TextBlock) -> bool:
            return (
                len(blk.lines) >= 2
                and len(blk.text.strip()) >= 80
                and max(len(ln.text.strip()) for ln in blk.lines) >= 35
            )

        has_right_col = any(
            b is not cap
            and b.bbox[0] >= 0.51 * p_width
            and b.bbox[3] >= cy1
            and b.bbox[1] <= min(p_height, cy1 + 260.0)
            and _is_col_prose_block(b)
            for b in text_blocks
        )
        has_left_col = any(
            b is not cap
            and b.bbox[2] <= 0.49 * p_width
            and b.bbox[3] >= cy1
            and b.bbox[1] <= min(p_height, cy1 + 260.0)
            and _is_col_prose_block(b)
            for b in text_blocks
        )
        if cx0 < 0.18 * p_width and cx1 <= 0.53 * p_width and has_right_col:
            clip_x0, clip_x1 = max(0.0, cx0 - 20.0), min(0.53 * p_width, cx1 + 20.0)
        elif cx0 >= 0.47 * p_width and has_left_col:
            clip_x0, clip_x1 = max(0.47 * p_width, cx0 - 20.0), min(p_width, cx1 + 20.0)
        else:
            clip_x0, clip_x1 = 0.0, p_width

        # Try below caption first when space permits (handles bottom-of-page tables like 0.78*h),
        # then fall back to above if below finds nothing.
        search_clips: list[Any] = []
        if p_height - cy1 >= 42.0:
            y_top_b = cy1 + 1.5
            y_bot_b = min(p_height - 10.0, cy1 + 360.0)
            for other in text_blocks:
                if other is cap or other.bbox[1] <= cy1 + 6.0:
                    continue
                if min(other.bbox[2], clip_x1) <= max(other.bbox[0], clip_x0):
                    continue
                ot = other.text.strip()
                if (
                    _STRICT_CAPTION_RE.match(ot)
                    or (other.dom_size >= 11.5 and len(ot) <= 90)
                    or (_RESCUE_FOOTNOTE_RE.match(ot) and other.bbox[1] >= cy1 + 24.0)
                    or _is_prose_stopper(other)
                ):
                    y_bot_b = min(y_bot_b, other.bbox[1] - 2.0)
            if y_bot_b - y_top_b >= 32.0:
                search_clips.append(pymupdf.Rect(clip_x0, y_top_b, clip_x1, y_bot_b))

        if cy0 >= 50.0 and (cy1 > 0.72 * p_height or not search_clips):
            y_top_a = max(18.0, cy0 - 340.0)
            y_bot_a = min(p_height, cy0 + 2.0)
            for other in text_blocks:
                if other is cap or other.bbox[3] >= cy0 - 6.0:
                    continue
                if min(other.bbox[2], clip_x1) <= max(other.bbox[0], clip_x0):
                    continue
                ot = other.text.strip()
                if (
                    _STRICT_CAPTION_RE.match(ot)
                    or (other.dom_size >= 11.5 and len(ot) <= 90)
                    or _is_prose_stopper(other)
                ):
                    y_top_a = max(y_top_a, other.bbox[3] + 2.0)
            if y_bot_a - y_top_a >= 32.0:
                search_clips.append(pymupdf.Rect(clip_x0, y_top_a, clip_x1, y_bot_a))

        if not search_clips:
            continue

        best_cands: list[TableNode] = []
        for clip_rect in search_clips:
            best_score = -1.0
            used_clean_lines = False
            for h_strat in ("lines", "text"):
                try:
                    finder = page.find_tables(
                        clip=clip_rect,
                        vertical_strategy="text",
                        horizontal_strategy=h_strat,
                        use_layout=False,
                    )
                except TypeError:
                    finder = page.find_tables(
                        clip=clip_rect,
                        vertical_strategy="text",
                        horizontal_strategy=h_strat,
                    )
                raw_tbls = getattr(finder, "tables", []) or []
                strat_cands: list[TableNode] = []
                for idx, tbl in enumerate(raw_tbls):
                    raw_rows = tbl.extract() or []
                    rows = [
                        ["" if c is None else " ".join(str(c).split()) for c in r]
                        for r in raw_rows
                        if any(c is not None and str(c).strip() for c in r)
                    ]
                    if len(rows) < 2 or max((len(r) for r in rows), default=0) < 2:
                        continue
                    if not is_plausible_table(rows, source_backend="pymupdf_caption_rescue"):
                        continue
                    q = table_quality_score(rows)
                    if q < 0.55:
                        continue
                    tbbox = tuple(float(v) for v in tbl.bbox)
                    if any(bbox_iou(tbbox, eb) >= 0.45 for eb in existing_bboxes):
                        continue
                    if _table_has_structure_defects(rows, page, tbbox):
                        continue
                    hdr_rows, col_hdrs, norm_rows = infer_multicolumn_headers(rows)
                    use_rows = norm_rows or rows
                    cells = _build_table_cells(
                        use_rows, tbbox, raw_row_objects=getattr(tbl, "rows", None), confidence=q, header_rows=hdr_rows
                    )
                    strat_cands.append(
                        TableNode(
                            node_id=f"p{page_num}_caprescue_{len(rescued)}_{idx}",
                            page=page_num,
                            rows=use_rows,
                            cells=cells,
                            bbox=tbbox,
                            confidence=q,
                            source_backend="pymupdf_caption_rescue",
                            header_rows=hdr_rows,
                            col_headers=col_hdrs,
                        )
                    )
                if strat_cands:
                    strat_score = max(c.confidence for c in strat_cands)
                    if strat_score > best_score:
                        best_score = strat_score
                        best_cands = strat_cands
                    if h_strat == "lines":
                        used_clean_lines = True
                    break

            if not used_clean_lines:
                grid_cands = _reconstruct_borderless_table_in_clip(
                    page, page_num, clip_rect, existing_bboxes, len(rescued)
                )
                if grid_cands:
                    if not best_cands:
                        best_cands = grid_cands
                    else:
                        best_cols = max((len(r) for r in best_cands[0].rows), default=0)
                        grid_cols = max((len(r) for r in grid_cands[0].rows), default=0)
                        if (
                            len(grid_cands[0].rows) >= len(best_cands[0].rows)
                            and (grid_cols, grid_cands[0].confidence) > (best_cols, best_cands[0].confidence)
                        ):
                            best_cands = grid_cands
            if best_cands:
                break

        for cand in best_cands:
            rescued.append(cand)
            if cand.bbox is not None:
                existing_bboxes.append(cand.bbox)
    return rescued


_FIG_CAP_PRUNE_RE = re.compile(
    r"^\s*(?:FIG(?:URE)?S?|Fig\.?)\s*\.?\s*(?:[A-Z]?\d+|[IVXLC]+)\b", re.IGNORECASE
)


def _prune_figure_false_positive_tables(
    page: Any,
    tables: list[TableNode],
    text_blocks: list[TextBlock],
    page_figs: list[Any],
    *,
    skip_drawings: bool = False,
) -> list[TableNode]:
    """Prune heatmap/plot-grid false positives while preserving captioned and monochrome numeric tables."""
    if not tables:
        return []
    from .model import bbox_containment

    pymupdf = _import_pymupdf()
    tbl_cap_bboxes = [b.bbox for b in text_blocks if _RESCUE_TABLE_CAP_RE.match(b.text.strip())]
    fig_cap_bboxes = [b.bbox for b in text_blocks if _FIG_CAP_PRUNE_RE.match(b.text.strip())]

    try:
        page_imgs = [
            tuple(float(v) for v in info["bbox"][:4])
            for info in (page.get_image_info() or [])
            if info.get("bbox") and len(info["bbox"]) >= 4
        ]
    except Exception:
        page_imgs = []

    page_cdrawings: list[Any] = []
    if not skip_drawings:
        try:
            page_cdrawings = page.get_cdrawings() or []
        except Exception:
            page_cdrawings = []

    kept: list[TableNode] = []
    for tbl in tables:
        if "_rotated" in (tbl.source_backend or "").lower() and len(tbl.rows) >= 4 and max((len(r) for r in tbl.rows), default=0) >= 3:
            kept.append(tbl)
            continue
        if tbl.bbox is None or not any(
            tag in (tbl.source_backend or "").lower()
            for tag in ("pymupdf", "pdfplumber", "booktabs", "visibility")
        ):
            kept.append(tbl)
            continue

        tb = tbl.bbox
        # Safe Harbor 1: explicitly near a Table caption -> always keep
        nearest_tbl_dist = min(
            (
                min(abs(cb[1] - tb[3]), abs(tb[1] - cb[3]))
                for cb in tbl_cap_bboxes
                if min(cb[2], tb[2]) > max(cb[0], tb[0]) - 60.0
            ),
            default=float("inf"),
        )
        if nearest_tbl_dist <= 90.0:
            kept.append(tbl)
            continue

        # Cue 1: Inside a detected FigureRegion
        if page_figs and any(
            getattr(fr, "bbox", None) is not None and bbox_containment(tb, fr.bbox) >= 0.70
            for fr in page_figs
        ):
            continue

        # Cue 2 & 3: Clipped C-level vector chromaticity & plot-ink cues
        chromatic_fills: set[tuple[float, float, float]] = set()
        curves_diags = 0
        short_ticks = 0
        if page_cdrawings:
            clip_r = pymupdf.Rect(tb[0] - 8.0, tb[1] - 8.0, tb[2] + 8.0, tb[3] + 8.0)
            for dr in page_cdrawings:
                r_dr = dr.get("rect")
                if r_dr is None or not clip_r.intersects(r_dr):
                    continue
                fill = dr.get("fill")
                if isinstance(fill, (tuple, list)) and len(fill) >= 3:
                    r, g, b = float(fill[0]), float(fill[1]), float(fill[2])
                    if max(r, g, b) - min(r, g, b) > 0.08:
                        chromatic_fills.add((round(r, 2), round(g, 2), round(b, 2)))
                for it in dr.get("items", []):
                    kind = it[0]
                    if kind == "c":
                        curves_diags += 1
                    elif kind == "l":
                        p0, p1 = it[1], it[2]
                        x0_p = float(p0[0] if isinstance(p0, (tuple, list)) else p0.x)
                        y0_p = float(p0[1] if isinstance(p0, (tuple, list)) else p0.y)
                        x1_p = float(p1[0] if isinstance(p1, (tuple, list)) else p1.x)
                        y1_p = float(p1[1] if isinstance(p1, (tuple, list)) else p1.y)
                        dx = abs(x0_p - x1_p)
                        dy = abs(y0_p - y1_p)
                        if dx > 2.0 and dy > 2.0:
                            curves_diags += 1
                        elif 1.0 <= max(dx, dy) <= 8.0:
                            short_ticks += 1

        if len(chromatic_fills) >= 6:
            continue
        if len(chromatic_fills) >= 3 and fig_cap_bboxes:
            continue

        # Cue 4: Figure-caption Voronoi ownership + any plot/image/sparse-tick cue
        nearest_fig_dist = min(
            (
                min(abs(cb[1] - tb[3]), abs(tb[1] - cb[3]))
                for cb in fig_cap_bboxes
                if (min(cb[2], tb[2]) - max(cb[0], tb[0]))
                >= 0.25 * max(1.0, min(cb[2] - cb[0], tb[2] - tb[0]))
            ),
            default=float("inf"),
        )
        if nearest_fig_dist <= 140.0 and nearest_fig_dist < nearest_tbl_dist:
            img_overlap = any(bbox_containment(ib, tb) >= 0.30 or bbox_containment(tb, ib) >= 0.30 for ib in page_imgs)
            all_cells = [str(c or "").strip() for row in tbl.rows for c in row]
            sparse_or_tick = (
                sum(1 for c in all_cells if not c or len(c) == 1) / max(1, len(all_cells))
            ) >= 0.50
            if (
                curves_diags >= 4
                or len(chromatic_fills) >= 2
                or short_ticks >= 8
                or img_overlap
                or sparse_or_tick
            ):
                continue

        kept.append(tbl)
    return kept


def _detect_dense_vector_regions(
    page: Any,
    *,
    tile_nx: int = 8,
    tile_ny: int = 8,
    page_vec_thresh: int = 2000,
    tile_vec_thresh: int = 120,
) -> tuple[list[BBox], list[BBox], int]:
    """Low-allocation ``get_bboxlog()`` probe returning ``(dense_regions, clean_clips, total_vec_ops)``."""
    try:
        bboxlog = page.get_bboxlog() or []
    except Exception:
        return [], [], 0

    vec_boxes: list[tuple[float, float, float, float]] = []
    for typ, bb in bboxlog:
        if "path" in typ and len(bb) >= 4:
            vec_boxes.append((float(bb[0]), float(bb[1]), float(bb[2]), float(bb[3])))

    total_vec = len(vec_boxes)
    if total_vec < page_vec_thresh:
        return [], [], total_vec

    pw = max(1.0, float(page.rect.width or 612.0))
    ph = max(1.0, float(page.rect.height or 792.0))
    tw = pw / tile_nx
    th = ph / tile_ny
    tile_counts: dict[tuple[int, int], int] = defaultdict(int)
    for x0, y0, x1, y1 in vec_boxes:
        cx = max(0.0, min(pw - 1e-3, 0.5 * (x0 + x1)))
        cy = max(0.0, min(ph - 1e-3, 0.5 * (y0 + y1)))
        tx = min(tile_nx - 1, int(cx / tw))
        ty = min(tile_ny - 1, int(cy / th))
        tile_counts[(tx, ty)] += 1

    dense_tiles = [
        (tx * tw, ty * th, (tx + 1) * tw, (ty + 1) * th)
        for (tx, ty), cnt in tile_counts.items()
        if cnt >= tile_vec_thresh
    ]
    if not dense_tiles:
        return [], [], total_vec

    dx0 = max(0.0, min(t[0] for t in dense_tiles) - 4.0)
    dy0 = max(0.0, min(t[1] for t in dense_tiles) - 4.0)
    dx1 = min(pw, max(t[2] for t in dense_tiles) + 4.0)
    dy1 = min(ph, max(t[3] for t in dense_tiles) + 4.0)
    dense_regions: list[BBox] = [(dx0, dy0, dx1, dy1)]

    clean_clips: list[BBox] = []
    if dy0 >= 36.0:
        clean_clips.append((0.0, 0.0, pw, dy0))
    if ph - dy1 >= 36.0:
        clean_clips.append((0.0, dy1, pw, ph))
    if dx0 >= 80.0 and dy1 - dy0 >= 36.0:
        clean_clips.append((0.0, dy0, dx0, dy1))
    if pw - dx1 >= 80.0 and dy1 - dy0 >= 36.0:
        clean_clips.append((dx1, dy0, pw, dy1))

    return dense_regions, clean_clips, total_vec


def _resnap_pymupdf_table_words(
    page: Any,
    clean_rows: list[list[str]],
    raw_rows: Any,
) -> list[list[str]]:
    """Repair glued words or split decimals in PyMuPDF table cells using native word bboxes."""
    if not clean_rows or not raw_rows:
        return clean_rows
    needs_repair = False
    for r in clean_rows:
        for c in r:
            s = str(c or "")
            if (
                re.search(r"[a-z]{3,}[A-Z]", s)
                or re.search(r"[A-Za-z]{16,}", s)
                or re.search(r"\d\s*\n\s*\.", s)
            ):
                needs_repair = True
                break
        if needs_repair:
            break
    if not needs_repair:
        return clean_rows

    words = apply_superscripts_to_page_words(page, page.get_text("words") or [])
    if not words:
        return clean_rows

    repaired: list[list[str]] = [list(r) for r in clean_rows]
    for r_idx, raw_r in enumerate(raw_rows):
        if r_idx >= len(repaired):
            break
        cells = getattr(raw_r, "cells", None) or []
        for c_idx, c_box in enumerate(cells):
            if c_idx >= len(repaired[r_idx]) or c_box is None or len(c_box) < 4:
                continue
            bx0, by0, bx1, by1 = (float(c_box[0]), float(c_box[1]), float(c_box[2]), float(c_box[3]))
            c_words = [
                (float(w[0]), float(w[1]), float(w[2]), float(w[3]), str(w[4]).strip())
                for w in words
                if len(w) >= 5
                and str(w[4]).strip()
                and bx0 - 1.5 <= 0.5 * (float(w[0]) + float(w[2])) <= bx1 + 1.5
                and by0 - 1.5 <= 0.5 * (float(w[1]) + float(w[3])) <= by1 + 1.5
            ]
            if c_words:
                c_words.sort(key=lambda item: (round(item[1] / 3.0), item[0]))
                repaired[r_idx][c_idx] = " ".join(item[4] for item in c_words)
    return repaired


def _extract_pymupdf_tables_for_page(
    page: Any,
    page_num: int,
    warnings: list[str],
    *,
    clip_rect: Any | None = None,
    use_layout: bool = False,
) -> list[TableNode]:
    try:
        kwargs: dict[str, Any] = {"use_layout": bool(use_layout)}
        if clip_rect is not None:
            kwargs["clip"] = clip_rect
        try:
            finder = page.find_tables(**kwargs)
        except TypeError as exc:
            if "unexpected keyword argument" in str(exc):
                kwargs.pop("use_layout", None)
                finder = page.find_tables(**kwargs)
            else:
                raise
    except Exception as exc:
        warnings.append(f"page {page_num} PyMuPDF table extraction failed: {exc}")
        return []

    page_rect = page.rect
    page_h = float(page_rect.height or 792.0)
    default_bbox: BBox = (
        0.0,
        0.0,
        float(page_rect.width or 612.0),
        page_h,
    )

    from ..layout.tables import (
        detect_table_header_rows,
        extract_header_and_body_spans,
        infer_multicolumn_headers,
    )

    out: list[TableNode] = []
    backend_tag = "pymupdf_layout" if use_layout else "pymupdf"
    for t_idx, tbl in enumerate(getattr(finder, "tables", [])):
        clean_rows = _clean_rows(tbl.extract())
        if not clean_rows or not any(cell for row in clean_rows for cell in row):
            continue
        raw_bbox = getattr(tbl, "bbox", None)
        tbbox: BBox = (
            (float(raw_bbox[0]), float(raw_bbox[1]), float(raw_bbox[2]), float(raw_bbox[3]))
            if raw_bbox is not None and len(raw_bbox) >= 4
            else default_bbox
        )
        raw_rows = getattr(tbl, "rows", None)
        clean_rows = _resnap_pymupdf_table_words(page, clean_rows, raw_rows)
        clean_rows, raw_rows = _maybe_split_merged_numeric_columns(page, tbbox, clean_rows, raw_rows)
        if not is_plausible_table(
            clean_rows,
            source_backend=backend_tag,
            page_num=page_num,
            bbox=tbbox,
            page_height=page_h,
        ):
            continue
        score = max(0.05, table_quality_score(clean_rows))
        hdr_rows = detect_table_header_rows(clean_rows)
        if hdr_rows > 1:
            hdr_rows, col_hdrs, _ = infer_multicolumn_headers(clean_rows, header_row_count=hdr_rows)
        else:
            col_hdrs = list(clean_rows[0])
        cell_spans = extract_header_and_body_spans(clean_rows, header_row_count=hdr_rows)
        cell_nodes = _build_table_cells(
            clean_rows,
            tbbox,
            raw_row_objects=raw_rows,
            confidence=score,
            header_rows=hdr_rows,
            cell_spans=cell_spans,
        )
        out.append(
            TableNode(
                node_id=f"p{page_num}_tbl_{backend_tag}_{t_idx}",
                page=page_num,
                rows=clean_rows,
                bbox=tbbox,
                cells=cell_nodes,
                source_backend=backend_tag,
                confidence=score,
                header_rows=hdr_rows,
                col_headers=col_hdrs,
            )
        )
    return out


def _extract_booktabs_table_nodes(
    page: Any,
    page_num: int,
    existing_bboxes: list[BBox],
) -> list[TableNode]:
    tb_blocks = extract_booktabs_tables_for_page(page, page_num, existing_bboxes)
    out: list[TableNode] = []
    for idx, blk in enumerate(tb_blocks):
        tbbox: BBox = blk.bbox or (0.0, 0.0, float(page.rect.width), float(page.rect.height))
        score = max(0.05, float(blk.score or table_quality_score(blk.rows)))
        hdr_rows = int(getattr(blk, "header_rows", 1) or 1)
        col_hdrs = list(getattr(blk, "col_headers", []) or (blk.rows[0] if blk.rows else []))
        cells = _build_table_cells(
            blk.rows,
            tbbox,
            raw_row_objects=None,
            confidence=score,
            header_rows=hdr_rows,
            cell_bboxes=getattr(blk, "cell_bboxes", None) or None,
            cell_spans=getattr(blk, "cell_spans", None) or None,
        )
        out.append(
            TableNode(
                node_id=f"p{page_num}_tbl_booktabs_{idx}",
                page=page_num,
                rows=blk.rows,
                bbox=tbbox,
                cells=cells,
                source_backend=blk.source_backend,
                confidence=score,
                header_rows=hdr_rows,
                col_headers=col_hdrs,
            )
        )
    return out


def _is_valid_borderless_table(rows: list[list[str]]) -> bool:
    return is_plausible_table(rows, source_backend="pdfplumber-text")


def _extract_pdfplumber_tables_for_page(
    pdfplumber_doc: Any,
    page_idx: int,
    warnings: list[str],
    *,
    clean_clips: list[BBox] | None = None,
) -> list[TableNode]:
    page_num = page_idx + 1
    pl_page = None
    try:
        pl_page = pdfplumber_doc.pages[page_idx]
        target_pages: list[Any] = []
        if clean_clips:
            for cl in clean_clips:
                try:
                    target_pages.append(pl_page.crop(cl))
                except Exception:
                    pass
        else:
            if len(getattr(pl_page, "curves", ()) or ()) > 1500:
                target_pages.append(
                    pl_page.filter(
                        lambda obj: obj.get("object_type") != "curve"
                        or obj.get("width", 0) > 2
                        or obj.get("height", 0) > 2
                    )
                )
            else:
                target_pages.append(pl_page)

        raw_tables: list[Any] = []
        used_fallback = False
        for tp in target_pages:
            found = tp.find_tables() or []
            if found:
                raw_tables.extend(found)
            else:
                fb = tp.find_tables(table_settings=_BOOKTABS_SETTINGS) or []
                if fb:
                    raw_tables.extend(fb)
                    used_fallback = True
    except Exception as exc:
        warnings.append(f"page {page_num} pdfplumber table extraction failed: {exc}")
        return []
    finally:
        if pl_page is not None:
            try:
                pl_page.flush_cache()
            except Exception:
                pass

    default_bbox: BBox = (
        0.0,
        0.0,
        float(getattr(pl_page, "width", 612.0) or 612.0),
        float(getattr(pl_page, "height", 792.0) or 792.0),
    )
    from ..layout.tables import detect_table_header_rows, infer_multicolumn_headers

    backend_tag = "pdfplumber-text" if used_fallback else "pdfplumber"
    out: list[TableNode] = []
    for idx, tbl in enumerate(raw_tables):
        clean_rows = _clean_rows(tbl.extract())
        if not clean_rows or not any(cell for row in clean_rows for cell in row):
            continue
        if not is_plausible_table(clean_rows, source_backend=backend_tag, page_num=page_num):
            continue
        raw_bbox = getattr(tbl, "bbox", None)
        tbbox: BBox = (
            (float(raw_bbox[0]), float(raw_bbox[1]), float(raw_bbox[2]), float(raw_bbox[3]))
            if raw_bbox is not None and len(raw_bbox) >= 4
            else default_bbox
        )
        score = max(0.05, table_quality_score(clean_rows))
        raw_rows = getattr(tbl, "rows", None)
        hdr_rows = detect_table_header_rows(clean_rows)
        if hdr_rows > 1:
            hdr_rows, col_hdrs, _ = infer_multicolumn_headers(clean_rows, header_row_count=hdr_rows)
        else:
            col_hdrs = list(clean_rows[0])
        cells = _build_table_cells(
            clean_rows, tbbox, raw_row_objects=raw_rows, confidence=score, header_rows=hdr_rows
        )
        out.append(
            TableNode(
                node_id=f"p{page_num}_tbl_pdfplumber_{idx}",
                page=page_num,
                rows=clean_rows,
                bbox=tbbox,
                cells=cells,
                source_backend=backend_tag,
                confidence=score,
                header_rows=hdr_rows,
                col_headers=col_hdrs,
            )
        )
    return out


def _run_tesseract_tsv(
    img_path: Path,
    *,
    psm: int = 3,
    lang: str = "eng",
) -> tuple[list[dict[str, Any]], str | None]:
    """Run ``tesseract <crop.png> stdout --psm <psm> tsv`` and parse word rows."""
    cmd = ["tesseract", str(img_path), "stdout", "--psm", str(psm), "-l", lang, "tsv"]
    try:
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=60,
        )
    except Exception as exc:
        return [], f"tesseract TSV execution failed: {exc}"

    if proc.returncode != 0:
        detail = (proc.stderr or "").strip() or f"exit code {proc.returncode}"
        return [], f"tesseract TSV failed (rc={proc.returncode}): {detail}"

    words: list[dict[str, Any]] = []
    lines = (proc.stdout or "").splitlines()
    for line in lines[1:]:
        parts = line.split("\t")
        if len(parts) < 12:
            continue
        if parts[0].strip() != "5":
            continue
        conf_str = parts[10].strip()
        if conf_str == "-1":
            continue
        txt = parts[11].strip()
        if not txt:
            continue
        try:
            block_num = int(parts[2])
            par_num = int(parts[3])
            line_num = int(parts[4])
            word_num = int(parts[5])
            left = int(parts[6])
            top = int(parts[7])
            width = int(parts[8])
            height = int(parts[9])
            conf = float(conf_str)
        except ValueError:
            continue
        words.append(
            {
                "block_num": block_num,
                "par_num": par_num,
                "line_num": line_num,
                "word_num": word_num,
                "left": left,
                "top": top,
                "width": max(1, width),
                "height": max(1, height),
                "conf": max(0.0, min(1.0, conf / 100.0)),
                "text": txt,
            }
        )
    return words, None


def _ocr_page_to_graph_nodes(
    page: Any,
    page_idx: int,
    *,
    dpi: int = 300,
    warnings: list[str],
) -> tuple[list[GraphNode], int]:
    """Rasterize ``page``, run column-aware Tesseract TSV, and return BBox-grounded GraphNodes."""
    page_num = page_idx + 1
    if shutil.which("tesseract") is None:
        warnings.append(f"page {page_num} OCR skipped: tesseract binary not found")
        return [], 1

    scale = 72.0 / float(dpi)
    page_width = float(page.rect.width or 612.0)
    page_height = float(page.rect.height or 792.0)

    tmp_dir = tempfile.mkdtemp(prefix=f"scigraph_ocr_p{page_num}_")
    try:
        pix = page.get_pixmap(dpi=dpi)
        full_img_path = Path(tmp_dir) / f"page_{page_num}.png"
        pix.save(str(full_img_path))
        pix = None

        from PIL import Image

        with Image.open(full_img_path) as raw_img:
            pre_img = _preprocess_ocr_image(raw_img)
            crops_with_offsets, cols_detected = _segment_scanned_columns_with_offsets(pre_img)

        all_words: list[dict[str, Any]] = []
        for crop_idx, (crop_img, off_x, off_y, is_header_banner) in enumerate(crops_with_offsets):
            crop_path = Path(tmp_dir) / f"page_{page_num}_c{crop_idx}.png"
            crop_img.save(str(crop_path))
            words, warn = _run_tesseract_tsv(crop_path, psm=3)
            if warn:
                warnings.append(f"page {page_num}: {warn}")
            if not words:
                words_fb, warn_fb = _run_tesseract_tsv(crop_path, psm=6)
                if words_fb:
                    words = words_fb
                elif warn_fb:
                    warnings.append(f"page {page_num}: {warn_fb}")

            for w in words:
                px0 = w["left"] + off_x
                py0 = w["top"] + off_y
                pw = w["width"]
                ph = w["height"]
                x0 = max(0.0, min(page_width, px0 * scale))
                y0 = max(0.0, min(page_height, py0 * scale))
                x1 = max(x0 + 0.1, min(page_width, (px0 + pw) * scale))
                y1 = max(y0 + 0.1, min(page_height, (py0 + ph) * scale))
                w["bbox"] = (float(x0), float(y0), float(x1), float(y1))
                w["pdf_height"] = float(y1 - y0)
                w["crop_idx"] = crop_idx
                w["is_header_banner"] = is_header_banner
                if cols_detected == 2 and not is_header_banner:
                    w["column"] = 1 if off_x == 0 else 2
                else:
                    w["column"] = None
                all_words.append(w)
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)

    if not all_words:
        return [], cols_detected

    grouped: dict[tuple[int, int, int], list[dict[str, Any]]] = defaultdict(list)
    for w in all_words:
        key = (int(w["crop_idx"]), int(w["block_num"]), int(w["par_num"]))
        grouped[key].append(w)

    nodes: list[GraphNode] = []

    for g_idx, ((crop_idx, blk_num, par_num), grp_words) in enumerate(grouped.items()):
        grp_words.sort(key=lambda w: (int(w["line_num"]), int(w["word_num"]), w["bbox"][0]))

        lines_by_num: dict[int, list[dict[str, Any]]] = defaultdict(list)
        for w in grp_words:
            lines_by_num[int(w["line_num"])].append(w)

        ordered_lines = [lines_by_num[k] for k in sorted(lines_by_num)]
        chunk_spans: list[SpanNode] = []
        text_parts: list[str] = []
        cursor = 0

        for l_i, ln_words in enumerate(ordered_lines):
            for w_i, w in enumerate(ln_words):
                if w_i > 0:
                    text_parts.append(" ")
                    cursor += 1
                w_txt = str(w["text"])
                start_c = cursor
                text_parts.append(w_txt)
                cursor += len(w_txt)
                end_c = cursor
                chunk_spans.append(
                    SpanNode(
                        text=w_txt,
                        page=page_num,
                        bbox=w["bbox"],
                        char_start=start_c,
                        char_end=end_c,
                        size=round(float(w["pdf_height"]), 2),
                        confidence=float(w["conf"]),
                    )
                )
            if l_i + 1 < len(ordered_lines):
                text_parts.append("\n")
                cursor += 1

        node_text = "".join(text_parts).strip()
        if not node_text or not chunk_spans:
            continue

        node_bbox = union_bboxes([sp.bbox for sp in chunk_spans])
        assert node_bbox is not None
        mean_conf = sum(sp.confidence for sp in chunk_spans) / len(chunk_spans)
        single_line = " ".join(node_text.split())
        col_val = ordered_lines[0][0].get("column")

        # Never promote uppercase OCR blocks to headings (Pitfall E).
        kind = "caption" if _STRICT_CAPTION_RE.match(single_line) else "paragraph"

        nodes.append(
            GraphNode(
                node_id=f"p{page_num}_ocr_{g_idx}_0",
                kind=kind,
                page=page_num,
                text=node_text,
                bbox=node_bbox,
                level=None,
                column=col_val,
                reading_order=len(nodes),
                confidence=mean_conf,
                source_backend="ocr-tesseract",
                spans=chunk_spans,
            )
        )

    return nodes, cols_detected


def _apply_pua_map_to_page_dict(
    page_dict: dict[str, Any],
    pua_map: dict[tuple[str, str], str],
) -> None:
    """Decode PUA ligatures & legacy math symbols in-place on a PyMuPDF page dict."""
    if not pua_map or not page_dict:
        return
    from ..ingest.pua_decoder import decode_pua_and_math_text

    for blk in page_dict.get("blocks", []):
        if blk.get("type", 0) != 0:
            continue
        for ln in blk.get("lines", []):
            for sp in ln.get("spans", []):
                txt = sp.get("text")
                if txt:
                    sp["text"] = decode_pua_and_math_text(
                        str(txt), str(sp.get("font", "") or ""), pua_map
                    )


def _apply_pua_map_to_table(
    tbl: TableNode,
    pua_map: dict[tuple[str, str], str],
) -> None:
    """Decode PUA ligatures & legacy math symbols in-place on a TableNode."""
    if not pua_map:
        return
    from ..ingest.pua_decoder import decode_pua_and_math_text

    # Table cells don't carry individual font names, so apply unambiguous PUA/math replacements.
    char_map: dict[tuple[str, str], str] = {("", ch): repl for (_, ch), repl in pua_map.items()}
    if not char_map:
        return
    tbl.rows = [
        [decode_pua_and_math_text(str(c or ""), "", char_map) for c in r]
        for r in (tbl.rows or [])
    ]
    if tbl.col_headers:
        tbl.col_headers = [
            decode_pua_and_math_text(str(h or ""), "", char_map) for h in tbl.col_headers
        ]
    if tbl.caption:
        tbl.caption = decode_pua_and_math_text(tbl.caption, "", char_map)
    for cell in tbl.cells or []:
        if cell.text:
            cell.text = decode_pua_and_math_text(cell.text, "", char_map)


def build_raw_document_graph(
    path: str | Path,
    *,
    mode: str = "auto",  # "fast" | "auto" | "ensemble"
    pages: str | None = None,
    ocr_min_chars: int = 80,
    ocr_max_garbage_ratio: float = 0.25,
    password: str | None = None,
    dpi: int = 300,
    timings_ms: dict[str, float] | None = None,
    cmap_decrypt: bool = False,
    excise_vector_plots: bool = False,
    use_visibility_tables: bool = False,
    digitize_vector_plots: bool = False,
    guard_dense_vector_pages: bool = False,
    use_visual_layout: bool = False,
    low_memory_mode: bool = False,
    use_vector_grid_solver: bool = False,
    use_heading_grammar: bool = False,
    use_apex_table_engine: bool = False,
    observations: ObservationCapture | None = None,
) -> DocumentGraph:
    """Ingest a PDF into an un-fused ``DocumentGraph`` with span- and cell-level PDF bboxes."""
    if mode not in _VALID_INGEST_MODES:
        raise ValueError(
            f"Invalid mode {mode!r}; expected one of {sorted(_VALID_INGEST_MODES)}"
        )

    t_start = time.perf_counter()
    pymupdf = _import_pymupdf()
    src_path = Path(path)
    cmap_plan = None
    patched_stream: bytes | None = None

    warnings: list[str] = []
    all_nodes: list[GraphNode] = []
    all_tables: list[TableNode] = []
    figure_regions: list[Any] = []
    page_summaries: list[PageGraphSummary] = []
    page_heights: dict[int, float] = {}
    page_widths: dict[int, float] = {}

    t_open0 = time.perf_counter()
    with contextlib.ExitStack() as stack:
        if low_memory_mode:
            from ..layout.light_gate import mupdf_low_memory_scope

            stack.enter_context(mupdf_low_memory_scope(32 * 1024 * 1024))
        doc = stack.enter_context(pymupdf.open(str(src_path)))
        if doc.needs_pass:
            if not doc.authenticate(password or "") or doc.is_encrypted:
                raise ValueError("PDF is encrypted and requires a valid password")
        elif doc.is_encrypted:
            if not doc.authenticate(password or "") or doc.is_encrypted:
                raise ValueError("PDF is encrypted and requires a valid password")
        if timings_ms is not None:
            timings_ms["open_ms"] = (time.perf_counter() - t_open0) * 1000.0

        page_indices = parse_page_ranges(pages, len(doc))
        try:
            raw_toc = doc.get_toc(simple=True) or []
        except Exception:
            raw_toc = []

        if cmap_decrypt:
            # Repair the text layer at its source: rewrite the corrupted
            # /ToUnicode streams, then reopen the patched bytes so tables,
            # dict, rawdict and markdown all read the same corrected glyphs.
            t_cmap0 = time.perf_counter()
            from ..ingest.cmap_repair import repaired_bytes
            from ..ingest.cmap_decrypt import plan_cmap_repair

            cmap_plan = plan_cmap_repair(doc)
            patched = repaired_bytes(doc, cmap_plan) if cmap_plan.has_repairs() else None
            if patched is not None:
                patched_stream = patched
                doc = stack.enter_context(pymupdf.open(stream=patched))
                page_indices = parse_page_ranges(pages, len(doc))
            # Re-read the TOC from the (possibly patched) doc; previously this
            # re-read lived in a separate try whose except referenced t_cmap0
            # without cmap_decrypt — a reachable NameError on get_toc failure.
            try:
                raw_toc = doc.get_toc(simple=True) or []
            except Exception:
                raw_toc = []
            if timings_ms is not None:
                timings_ms["cmap_scan_ms"] = (time.perf_counter() - t_cmap0) * 1000.0

        # Build font-scoped PUA ligature & legacy math-symbol map once if any page needs it.
        pua_map: dict[tuple[str, str], str] = {}
        needs_pua_scan = False
        for i in page_indices:
            try:
                pg_txt = doc[i].get_text("text") or ""
            except Exception:
                continue
            if any((0xE000 <= ord(c) <= 0xF8FF) or c in "¼ÀþÆ" for c in pg_txt):
                needs_pua_scan = True
                break
            if low_memory_mode or use_vector_grid_solver:
                try:
                    if any(
                        re.search(r"(?:symbol|advps|mtsymbol|standardsym)", str(f[3] or ""), re.IGNORECASE)
                        for f in (doc.get_page_fonts(i) or ())
                    ):
                        needs_pua_scan = True
                        break
                except Exception:
                    pass
        if needs_pua_scan:
            from ..ingest.pua_decoder import build_document_pua_map

            pua_map = build_document_pua_map(doc)
            if low_memory_mode:
                from ..layout.light_gate import shrink_mupdf_store

                shrink_mupdf_store()

        geometry_worker = None
        if use_apex_table_engine:
            from .page_worker import PageWorker

            geometry_worker = stack.enter_context(PageWorker(src_path, password, patched_stream))
            geometry_worker.prepare(doc, page_indices)

        # Pass 1: native text blocks, PyMuPDF + booktabs tables, font mode, and margin candidates.
        t_p1_0 = time.perf_counter()
        pass1_data: list[
            tuple[int, float, float, list[TextBlock], list[TableNode], bool]
        ] = []
        font_char_counts: Counter[float] = Counter()
        font_family_counts: Counter[str] = Counter()
        margin_pages: dict[tuple[str, str], set[int]] = defaultdict(set)
        pages_needing_pdfplumber: set[int] = set()
        clean_clips_by_page: dict[int, list[BBox]] = {}
        rotated_pages: set[int] = set()
        dense_pages_guarded: list[int] = []
        resource_warnings: list[dict[str, Any]] = []
        digitized_plots: list[dict[str, Any]] = []
        digitized_tables: list[TableNode] = []
        visual_layouts_by_page: dict[int, Any] = {}
        visual_table_targets: dict[int, list[BBox]] = {}
        try:
            raw_pdf_meta = dict(doc.metadata or {})
        except Exception:
            raw_pdf_meta = {}

        for i in page_indices:
            page_num = i + 1
            page = doc[i]
            if geometry_worker is not None:
                page = geometry_worker.page(page)
            p_width = float(page.rect.width or 612.0)
            p_height = float(page.rect.height or 792.0)
            page_widths[page_num] = p_width
            page_heights[page_num] = p_height

            dense_regions, clean_clips, vec_ops = _detect_dense_vector_regions(page)
            has_spatial_dense = bool(dense_regions)
            auto_dense_vec = vec_ops >= 6000
            is_dense_vec = (guard_dense_vector_pages and (_is_dense_vector_page(doc, page) or has_spatial_dense)) or (
                auto_dense_vec and not has_spatial_dense
            )
            has_dense_tbl_cap = False
            if is_dense_vec:
                if guard_dense_vector_pages:
                    dense_pages_guarded.append(page_num)
                    warnings.append(
                        f"page {page_num}: dense-page guard limited table and figure extraction"
                    )
                has_dense_tbl_cap = bool(_DENSE_TABLE_CAPTION_RE.search(page.get_text("text") or ""))

            if has_spatial_dense:
                clean_clips_by_page[i] = clean_clips
                resource_warnings.append(
                    {
                        "page": page_num,
                        "step": "spatial_vector_guard",
                        "vec_ops": vec_ops,
                        "dense_regions": [[round(v, 1) for v in r] for r in dense_regions],
                        "clean_clips": [[round(v, 1) for v in c] for c in clean_clips],
                    }
                )
                if not is_dense_vec:
                    warnings.append(
                        f"page {page_num}: spatial vector guard isolated {len(dense_regions)} dense region(s) "
                        f"({vec_ops} vector ops); running clipped table extraction on {len(clean_clips)} clean region(s)"
                    )

            pre_page_dict: dict[str, Any] | None = None
            pre_text_blocks: list[TextBlock] | None = None
            ultra_cand_regions: list[BBox] | None = None
            ultra_cand_regions: list[tuple[float, float, float, float]] = []
            if low_memory_mode:
                pre_page_dict = page.get_text(
                    "dict",
                    flags=getattr(pymupdf, "TEXTFLAGS_DICT", 0)
                    & ~getattr(pymupdf, "TEXT_PRESERVE_IMAGES", 0),
                )
                if pua_map:
                    _apply_pua_map_to_page_dict(pre_page_dict, pua_map)
                pre_text_blocks = _split_runin_headings_in_blocks(
                    _extract_page_text_blocks_with_provenance(pre_page_dict, p_width, page_num)
                )
                if use_apex_table_engine:
                    from ..layout.light_gate import (
                        classify_page_table_regions,
                        extract_lightweight_vector_primitives,
                    )

                    h_rules_u, v_rules_u, shaded_u = extract_lightweight_vector_primitives(page)
                    ultra_cand_regions = classify_page_table_regions(
                        page, pre_text_blocks, h_rules_u, v_rules_u, shaded_u, p_width, p_height
                    )
                    has_rotated_text_u = any(
                        abs(float(ln.get("dir", (1.0, 0.0))[1])) > 0.5
                        for blk_d in pre_page_dict.get("blocks", ())
                        for ln in blk_d.get("lines", ())
                    )
                    if not ultra_cand_regions and not has_rotated_text_u:
                        page_tables = []
                    else:
                        from ..ingest.pua_decoder import decode_words_with_symbol_spans
                        from .model import bbox_containment, bbox_iou
                        from ..layout.apex_table_engine import extract_apex_tables_for_page
                        from ..layout.vector_grid_solver import (
                            audit_table_geometric_defects,
                            solve_cohesive_table_grid,
                        )

                        raw_words_u = apply_superscripts_to_page_words(
                            page, page.get_text("words") or [], page_dict=pre_page_dict
                        )
                        if pua_map:
                            raw_words_u = decode_words_with_symbol_spans(raw_words_u, pre_page_dict, pua_map)

                        apex_tables, apex_had_rot = extract_apex_tables_for_page(
                            page, page_num, pre_page_dict, raw_words_u, p_width, p_height,
                            observations=observations,
                        )
                        if apex_had_rot:
                            rotated_pages.add(i)

                        bt_exclude = [
                            t.bbox
                            for t in apex_tables
                            if t.bbox is not None
                            and "_rotated" in (t.source_backend or "")
                        ]
                        bt_tables = _extract_booktabs_table_nodes(page, page_num, bt_exclude)

                        vgrid_tables: list[TableNode] = []
                        cand_pool = apex_tables + bt_tables
                        for cr_idx, cr in enumerate(ultra_cand_regions):
                            if (cr[3] - cr[1]) < 16.0 or (cr[2] - cr[0]) < 45.0:
                                continue
                            overlapping = [
                                c
                                for c in cand_pool
                                if c.bbox is not None
                                and (bbox_iou(c.bbox, cr) >= 0.35 or bbox_containment(c.bbox, cr) >= 0.50)
                            ]
                            if overlapping and any(
                                audit_table_geometric_defects(c, raw_words_u)["shattered_paren_pairs"] > 0
                                for c in overlapping
                            ):
                                vg = solve_cohesive_table_grid(
                                    page,
                                    page_num,
                                    cr,
                                    raw_words_u,
                                    h_rules_u,
                                    v_rules_u,
                                    p_width,
                                    p_height,
                                    idx_tag=cr_idx,
                                )
                                if vg is not None:
                                    vgrid_tables.append(vg)

                        page_tables = apex_tables + bt_tables + vgrid_tables
                else:
                    from ..layout.light_gate import (
                        classify_page_table_regions,
                        extract_lightweight_vector_primitives,
                    )

                    h_rules_u, v_rules_u, shaded_u = extract_lightweight_vector_primitives(page)
                    ultra_cand_regions = classify_page_table_regions(
                        page, pre_text_blocks, h_rules_u, v_rules_u, shaded_u, p_width, p_height
                    )
                    has_rotated_text_u = any(
                        abs(float(ln.get("dir", (1.0, 0.0))[1])) > 0.5
                        for blk_d in pre_page_dict.get("blocks", ())
                        for ln in blk_d.get("lines", ())
                    )
                    if not ultra_cand_regions:
                        page_tables = []
                    else:
                        from ..ingest.pua_decoder import decode_words_with_symbol_spans
                        from .model import bbox_containment, bbox_iou
                        from ..layout.vector_grid_solver import (
                            audit_table_geometric_defects,
                            extract_shaded_tessellation_tables,
                            solve_cohesive_table_grid,
                        )

                        raw_words_u = apply_superscripts_to_page_words(
                            page, page.get_text("words") or [], page_dict=pre_page_dict
                        )
                        if pua_map:
                            raw_words_u = decode_words_with_symbol_spans(raw_words_u, pre_page_dict, pua_map)

                        tess_tables = extract_shaded_tessellation_tables(
                            page, page_num, raw_words_u, h_rules_u, shaded_u, p_width, p_height
                        )

                        clip_py_tables: list[TableNode] = []
                        vgrid_tables: list[TableNode] = []
                        for cr_idx, cr in enumerate(ultra_cand_regions):
                            px0 = max(0.0, cr[0] - 8.0)
                            py0 = max(0.0, cr[1] - 6.0)
                            px1 = min(p_width, cr[2] + 8.0)
                            py1 = min(p_height, cr[3] + 6.0)
                            cr_rect = pymupdf.Rect(px0, py0, px1, py1)
                            if cr_rect.height < 16.0 or cr_rect.width < 45.0:
                                continue
                            covered_by_tess = any(
                                t.bbox is not None
                                and (bbox_iou(t.bbox, cr) >= 0.45 or bbox_containment(t.bbox, cr) >= 0.65)
                                for t in tess_tables
                            )
                            if covered_by_tess:
                                continue
                            cands = _extract_pymupdf_tables_for_page(
                                page, page_num, warnings, clip_rect=cr_rect
                            )
                            clip_py_tables.extend(cands)
                            if cands and any(
                                audit_table_geometric_defects(c, raw_words_u)["shattered_paren_pairs"] > 0
                                for c in cands
                            ):
                                vg = solve_cohesive_table_grid(
                                    page, page_num, cr, raw_words_u, h_rules_u, v_rules_u, p_width, p_height, idx_tag=cr_idx
                                )
                                if vg is not None:
                                    vgrid_tables.append(vg)

                        base_tables = tess_tables + clip_py_tables
                        existing_bboxes_u = [
                            t.bbox
                            for t in base_tables
                            if t.bbox is not None
                            and not (
                                len(t.rows) <= 2
                                or (
                                    max((len(r) for r in t.rows), default=0) == 2
                                    and sum(1 for c in t.rows[0] if str(c or "").strip()) <= 1
                                )
                                or any(
                                    len(re.findall(r"[\(\[][A-Za-z0-9°Ωµ/%·.\-\s]{1,18}[\)\]]", str(hc or ""))) >= 2
                                    for hc in (t.col_headers or (t.rows[0] if t.rows else []))
                                )
                            )
                        ]
                        bt_tables = _extract_booktabs_table_nodes(page, page_num, existing_bboxes_u)
                        page_tables = base_tables + bt_tables + vgrid_tables

                    if ultra_cand_regions or has_rotated_text_u:
                        from ..layout.tables import extract_rotated_tables_for_page

                        rot_tables = extract_rotated_tables_for_page(
                            doc,
                            i,
                            page,
                            page_num,
                            [],
                            caption_rescue_fn=lambda tp, pn, ex, pw, ph: _rescue_caption_bounded_tables_for_page(
                                tp,
                                pn,
                                _extract_page_text_blocks_with_provenance(
                                    tp.get_text(
                                        "dict",
                                        flags=getattr(pymupdf, "TEXTFLAGS_DICT", 0)
                                        & ~getattr(pymupdf, "TEXT_PRESERVE_IMAGES", 0),
                                    ),
                                    pw,
                                    pn,
                                ),
                                ex,
                                pw,
                                ph,
                            ),
                        )
                        if rot_tables:
                            from ..layout.tables import bbox_iou

                            rotated_pages.add(i)
                            rot_bboxes = [rt.bbox for rt in rot_tables if rt.bbox is not None]
                            page_tables = [
                                pt
                                for pt in page_tables
                                if pt.bbox is None or not any(bbox_iou(pt.bbox, rb) >= 0.45 for rb in rot_bboxes)
                            ] + rot_tables
            elif is_dense_vec and not has_dense_tbl_cap and not has_spatial_dense:
                page_tables = []
            elif has_spatial_dense:
                page_tables = []
                for cl in clean_clips:
                    cl_rect = pymupdf.Rect(
                        cl[0],
                        max(cl[1], 0.08 * p_height),
                        cl[2],
                        min(cl[3], 0.92 * p_height),
                    )
                    if cl_rect.height < 30.0:
                        continue
                    page_tables.extend(
                        _extract_pymupdf_tables_for_page(
                            page, page_num, warnings, clip_rect=cl_rect
                        )
                    )
                    cl_txt = page.get_text("text", clip=cl_rect) or ""
                    if _DENSE_TABLE_CAPTION_RE.search(cl_txt):
                        page_tables.extend(
                            _reconstruct_borderless_table_in_clip(
                                page,
                                page_num,
                                cl_rect,
                                [t.bbox for t in page_tables if t.bbox is not None],
                                len(page_tables),
                            )
                        )
            elif is_dense_vec and has_dense_tbl_cap:
                # Run caption-bounded clipped PyMuPDF table detection only
                page_tables = _extract_pymupdf_tables_for_page(page, page_num, warnings)
            else:
                py_tables = _extract_pymupdf_tables_for_page(page, page_num, warnings)
                if mode == "fast":
                    page_tables = py_tables
                else:
                    existing_bboxes = [
                        t.bbox
                        for t in py_tables
                        if t.bbox is not None
                        and not (
                            len(t.rows) <= 2
                            or (
                                max((len(r) for r in t.rows), default=0) == 2
                                and sum(1 for c in t.rows[0] if str(c or "").strip()) <= 1
                            )
                            or any(
                                len(re.findall(r"[\(\[][A-Za-z0-9°Ωµ/%·.\-\s]{1,18}[\)\]]", str(hc or ""))) >= 2
                                for hc in (t.col_headers or (t.rows[0] if t.rows else []))
                            )
                        )
                    ]
                    bt_tables = _extract_booktabs_table_nodes(page, page_num, existing_bboxes)
                    page_tables = py_tables + bt_tables
                    from ..layout.tables import extract_rotated_tables_for_page

                    rot_tables = extract_rotated_tables_for_page(
                        doc,
                        i,
                        page,
                        page_num,
                        [],
                        caption_rescue_fn=lambda tp, pn, ex, pw, ph: _rescue_caption_bounded_tables_for_page(
                            tp,
                            pn,
                            _extract_page_text_blocks_with_provenance(
                                tp.get_text(
                                    "dict",
                                    flags=getattr(pymupdf, "TEXTFLAGS_DICT", 0)
                                    & ~getattr(pymupdf, "TEXT_PRESERVE_IMAGES", 0),
                                ),
                                pw,
                                pn,
                            ),
                            ex,
                            pw,
                            ph,
                        ),
                    )
                    if rot_tables:
                        from ..layout.tables import bbox_iou

                        rotated_pages.add(i)
                        rot_bboxes = [rt.bbox for rt in rot_tables if rt.bbox is not None]
                        page_tables = [
                            pt
                            for pt in page_tables
                            if pt.bbox is None or not any(bbox_iou(pt.bbox, rb) >= 0.45 for rb in rot_bboxes)
                        ] + rot_tables

            if vec_ops >= 2000:
                import gc

                gc.collect()

            page_regions: list[Any] = []
            if (excise_vector_plots or digitize_vector_plots) and not ((is_dense_vec or has_spatial_dense) and not digitize_vector_plots):
                from ..layout.plot_excisor import detect_figure_regions

                raw_page_words = page.get_text("words") or []
                tbl_cap_bboxes = [
                    (float(w[0]), float(w[1]), float(w[2]), float(w[3]))
                    for w in raw_page_words
                    if re.match(r"^(?:Table|Tab\.)$", str(w[4]).strip(), re.IGNORECASE)
                ]
                has_fig_cap_on_page = any(
                    re.match(r"^(?:Figure|Fig\.?)$", str(w[4]).strip(), re.IGNORECASE)
                    for w in raw_page_words
                )
                protected_tbl_bboxes = []
                for t in page_tables:
                    if t.bbox is None:
                        continue
                    has_cap_near = any(
                        min(abs(cb[1] - t.bbox[3]), abs(t.bbox[1] - cb[3])) <= 80.0
                        and min(cb[2], t.bbox[2]) > max(cb[0], t.bbox[0]) - 60.0
                        for cb in tbl_cap_bboxes
                    )
                    is_ruled_pymupdf = t.source_backend == "pymupdf" and len(t.rows) >= 3 and not has_fig_cap_on_page
                    if is_ruled_pymupdf or has_cap_near:
                        protected_tbl_bboxes.append(t.bbox)

                page_regions = detect_figure_regions(
                    page,
                    page_num,
                    protected_bboxes=protected_tbl_bboxes,
                )
                figure_regions.extend(page_regions)
                if digitize_vector_plots and page_regions:
                    from ..layout.plot_digitizer import digitize_figure_region_panels

                    for reg in page_regions:
                        for dig in digitize_figure_region_panels(page, reg, page_number=page_num):
                            digitized_tables.append(dig.table)
                            digitized_plots.append(dig.to_dict())
            if (
                use_visibility_tables
                and not (is_dense_vec or has_spatial_dense)
                and (not use_apex_table_engine or bool(ultra_cand_regions))
            ):
                from ..layout.visibility_grid import merge_visibility_tables

                page_tables = merge_visibility_tables(
                    page, page_num, page_tables, figure_regions=page_regions
                )

            table_bboxes = [t.bbox for t in page_tables if t.bbox is not None]
            if pre_page_dict is not None and pre_text_blocks is not None:
                page_dict = pre_page_dict
                text_blocks = pre_text_blocks
            else:
                page_dict = page.get_text(
                    "dict",
                    flags=getattr(pymupdf, "TEXTFLAGS_DICT", 0)
                    & ~getattr(pymupdf, "TEXT_PRESERVE_IMAGES", 0),
                )
                if pua_map:
                    _apply_pua_map_to_page_dict(page_dict, pua_map)
                text_blocks = _extract_page_text_blocks_with_provenance(page_dict, p_width, page_num)
                text_blocks = _split_runin_headings_in_blocks(text_blocks)
            v_layout = None
            if use_visual_layout and not is_dense_vec:
                from ..layout.visual_layout import (
                    analyze_page_visual_layout,
                    apply_visual_layout_to_text_blocks,
                    fuse_visual_table_boxes,
                )

                v_layout = analyze_page_visual_layout(page, page_num)
                if v_layout is not None:
                    visual_layouts_by_page[i] = v_layout
                    apply_visual_layout_to_text_blocks(text_blocks, v_layout)
                    tbl_caps = [
                        b.bbox
                        for b in text_blocks
                        if _RESCUE_TABLE_CAP_RE.match(b.text.strip())
                    ]
                    page_tables, vis_targets = fuse_visual_table_boxes(
                        page,
                        page_num,
                        page_tables,
                        v_layout,
                        extract_clip_fn=lambda cr: _extract_pymupdf_tables_for_page(
                            page, page_num, warnings, clip_rect=cr, use_layout=True
                        ),
                        borderless_clip_fn=lambda cr, idx_start: _reconstruct_borderless_table_in_clip(
                            page,
                            page_num,
                            cr,
                            [],
                            idx_start,
                        ),
                        tbl_cap_bboxes=tbl_caps,
                    )
                    if vis_targets:
                        visual_table_targets[page_num] = vis_targets
                    table_bboxes = [t.bbox for t in page_tables if t.bbox is not None]
            if mode != "fast" and not is_dense_vec and not use_apex_table_engine:
                rescued_tables = _rescue_caption_bounded_tables_for_page(
                    page, page_num, text_blocks, page_tables, p_width, p_height
                )
                if rescued_tables:
                    page_tables = page_tables + rescued_tables
                    table_bboxes = [t.bbox for t in page_tables if t.bbox is not None]
                if not has_spatial_dense and _DENSE_TABLE_CAPTION_RE.search(page.get_text("text") or ""):
                    has_good_tbl = any(
                        len(t.rows) >= 3
                        and not any(
                            len(re.findall(r"[\(\[][A-Za-z0-9°Ωµ/%·.\-\s]{1,18}[\)\]]", str(hc or ""))) >= 2
                            for hc in (t.col_headers or (t.rows[0] if t.rows else []))
                        )
                        for t in page_tables
                    )
                    if not has_good_tbl:
                        layout_tables = [
                            lt
                            for lt in _extract_pymupdf_tables_for_page(
                                page, page_num, warnings, use_layout=True
                            )
                            if len(lt.rows) >= 3 and max((len(r) for r in lt.rows), default=0) >= 3
                        ]
                        if layout_tables:
                            page_tables = page_tables + layout_tables
                            table_bboxes = [t.bbox for t in page_tables if t.bbox is not None]
            fraction_bars = (
                []
                if (is_dense_vec or has_spatial_dense)
                else _extract_page_fraction_bars(page, p_width, table_bboxes)
            )
            text_blocks = _merge_overlapping_math_blocks(text_blocks, fraction_bars, p_width)
            if page_regions:
                from ..layout.plot_excisor import filter_text_blocks

                text_blocks = filter_text_blocks(text_blocks, page_regions)

            raw_page_text = "\n".join(b.text for b in text_blocks).strip()
            c_cnt, _, g_ratio = _compute_text_quality(raw_page_text)
            if page_tables and c_cnt > 0:
                non_tbl_text = "\n".join(
                    b.text
                    for b in text_blocks
                    if not any(
                        tb[0] <= 0.5 * (b.bbox[0] + b.bbox[2]) <= tb[2]
                        and tb[1] <= 0.5 * (b.bbox[1] + b.bbox[3]) <= tb[3]
                        for tb in table_bboxes
                    )
                ).strip()
                tbl_md_len = sum(len(t.to_markdown()) for t in page_tables)
                c_cnt = max(c_cnt, len(non_tbl_text) + tbl_md_len)
            needs_ocr = (c_cnt < ocr_min_chars) or (g_ratio > ocr_max_garbage_ratio)

            if not needs_ocr:
                has_clean_clip_tbl_cap = (
                    not has_spatial_dense
                    or any(
                        len(page.get_text("words", clip=pymupdf.Rect(*cl)) or []) >= 8
                        and _DENSE_TABLE_CAPTION_RE.search(
                            page.get_text("text", clip=pymupdf.Rect(*cl)) or ""
                        )
                        for cl in clean_clips
                    )
                )
                if (
                    mode != "fast"
                    and not use_apex_table_engine
                    and not is_dense_vec
                    and has_clean_clip_tbl_cap
                    and not (low_memory_mode and not ultra_cand_regions)
                ):
                    if mode == "ensemble":
                        pages_needing_pdfplumber.add(i)
                    else:
                        v_lay = visual_layouts_by_page.get(i)
                        has_vector_rules = False
                        if (
                            use_visual_layout
                            and v_lay is not None
                            and not v_lay.boxes_with_label("table")
                            and not page_tables
                        ):
                            rule_cnt = 0
                            for dr in page.get_drawings() or ():
                                for it in dr.get("items", ()):
                                    if it[0] == "l":
                                        p0, p1 = it[1], it[2]
                                        if (abs(p0.y - p1.y) <= 2.5 and abs(p1.x - p0.x) >= 60.0) or (
                                            abs(p0.x - p1.x) <= 2.5 and abs(p1.y - p0.y) >= 20.0
                                        ):
                                            rule_cnt += 1
                                    elif it[0] == "re":
                                        rc = it[1]
                                        if (rc.height <= 3.5 and rc.width >= 60.0) or (
                                            rc.width <= 3.5 and rc.height >= 20.0
                                        ):
                                            rule_cnt += 1
                                if rule_cnt >= 4:
                                    has_vector_rules = True
                                    break
                        skip_plumber_via_visual = bool(
                            use_visual_layout
                            and v_lay is not None
                            and not v_lay.boxes_with_label("table")
                            and not page_tables
                            and not has_vector_rules
                            and not _DENSE_TABLE_CAPTION_RE.search(page.get_text("text") or "")
                        )
                        if not skip_plumber_via_visual:
                            shim_tables = [
                                TableBlock(
                                    page=t.page,
                                    rows=t.rows,
                                    bbox=t.bbox,
                                    source_backend=t.source_backend,
                                    score=t.confidence,
                                )
                                for t in page_tables
                            ]
                            if page_has_table_cues(page, shim_tables):
                                pages_needing_pdfplumber.add(i)

                for blk in text_blocks:
                    # Exclude table-overlapping blocks and margin bands from body_font_size mode.
                    bx0, by0, bx1, by1 = blk.bbox
                    cx, cy = 0.5 * (bx0 + bx1), 0.5 * (by0 + by1)
                    in_table = any(
                        tb[0] <= cx <= tb[2] and tb[1] <= cy <= tb[3] for tb in table_bboxes
                    )
                    if in_table:
                        continue
                    if len(page_indices) >= 3:
                        cand = is_margin_candidate(blk, p_height)
                        if cand is not None:
                            band, _, norm_masked = cand
                            margin_pages[(band, norm_masked)].add(i)
                    if by0 > p_height * 0.85 or by1 < p_height * 0.08:
                        if len(blk.lines) == 1 and _PAGE_INT_RE.match(blk.lines[0].text.strip()):
                            continue
                    for ln in blk.lines:
                        for size, weight, _ in ln.char_weights:
                            if size > 0:
                                font_char_counts[size] += weight
                    if blk.dom_font:
                        font_family_counts[blk.dom_font] += max(1, len("".join(blk.text.split())))

            pass1_data.append((i, p_width, p_height, text_blocks, page_tables, needs_ocr))
            if low_memory_mode:
                from ..layout.light_gate import shrink_mupdf_store

                shrink_mupdf_store()
            if (use_visual_layout or low_memory_mode) and ((i + 1) % 6 == 0):
                import gc

                gc.collect()

        if timings_ms is not None:
            timings_ms["pass1_native_ms"] = (time.perf_counter() - t_p1_0) * 1000.0

        # Selective pdfplumber execution only on native pages with table cues (skipped in fast mode)
        pl_tables_by_page: dict[int, list[TableNode]] = defaultdict(list)
        if mode != "fast" and pages_needing_pdfplumber:
            t_pl0 = time.perf_counter()
            try:
                import pdfplumber

                pl_source = (
                    io.BytesIO(patched_stream) if patched_stream is not None else str(src_path)
                )
                with pdfplumber.open(pl_source, password=password) as pl_doc:
                    for p_idx in sorted(pages_needing_pdfplumber):
                        pl_tables_by_page[p_idx] = _extract_pdfplumber_tables_for_page(
                            pl_doc,
                            p_idx,
                            warnings,
                            clean_clips=clean_clips_by_page.get(p_idx),
                        )
            except Exception as exc:
                warnings.append(f"pdfplumber selective table extraction failed: {exc}")
            if timings_ms is not None:
                timings_ms["pdfplumber_ms"] = (time.perf_counter() - t_pl0) * 1000.0
        elif timings_ms is not None:
            timings_ms["pdfplumber_ms"] = 0.0

        body_font_size = (
            max(font_char_counts.items(), key=lambda kv: (kv[1], -kv[0]))[0]
            if font_char_counts
            else 11.0
        )
        body_font_family = (
            font_family_counts.most_common(1)[0][0]
            if font_family_counts
            else ""
        )
        line_pitches: list[float] = []
        for _, _, _, blks, _, needs_ocr in pass1_data:
            if needs_ocr:
                continue
            for blk in blks:
                if not blk.is_bold and abs(blk.dom_size - body_font_size) <= 1.5 and len(blk.lines) >= 2:
                    for k in range(len(blk.lines) - 1):
                        pitch = blk.lines[k + 1].bbox[1] - blk.lines[k].bbox[1]
                        if 0.5 * body_font_size <= pitch <= 3.5 * body_font_size:
                            line_pitches.append(pitch)
        med_line_gap = statistics.median(line_pitches) if line_pitches else (1.25 * body_font_size)
        learned_heading_styles = _ground_bookmarks_and_learn_typography(
            pass1_data, raw_toc, body_font_size, body_font_family
        )
        if use_heading_grammar:
            from ..layout.heading_grammar import learn_document_heading_styles

            for h_sig, h_lvl in learn_document_heading_styles(
                pass1_data, body_font_size, body_font_family
            ).items():
                learned_heading_styles.setdefault(h_sig, h_lvl)
        repeated_margin_keys = {
            key
            for key, pg_set in margin_pages.items()
            if len(pg_set) >= max(3, int(0.5 * len(page_indices)))
        }

        page1_sizes = sorted(
            {
                blk.dom_size
                for i, _, p_h, blks, _, needs_ocr in pass1_data
                if i == 0 and not needs_ocr
                for blk in blks
                if blk.dom_size >= 1.20 * body_font_size
                and not blk.metadata.get("is_vertical")
                and blk.bbox[1] < 0.85 * p_h
            },
            reverse=True,
        )
        top_title_state: dict[str, Any] = {
            "emitted_h1": False,
            "second_heading_size": page1_sizes[1] if len(page1_sizes) > 1 else 0.0,
        }

        # Pass 2: construct GraphNodes, TableNodes, and PageGraphSummaries
        ocr_elapsed_ms = 0.0
        t_p2_0 = time.perf_counter()
        num_pages = len(page_indices)

        for i, p_width, p_height, text_blocks, page_tables, needs_ocr in pass1_data:
            page_num = i + 1
            page = doc[i]
            if geometry_worker is not None:
                page = geometry_worker.page(page)

            if needs_ocr:
                t_ocr0 = time.perf_counter()
                ocr_nodes, cols_detected = _ocr_page_to_graph_nodes(
                    page,
                    i,
                    dpi=dpi,
                    warnings=warnings,
                )
                ocr_elapsed_ms += (time.perf_counter() - t_ocr0) * 1000.0
                if ocr_nodes:
                    all_nodes.extend(ocr_nodes)
                    ocr_text = "\n\n".join(n.text for n in ocr_nodes)
                    c_cnt, p_ratio, g_ratio = _compute_text_quality(ocr_text)
                    mean_conf = sum(n.confidence for n in ocr_nodes) / len(ocr_nodes)
                    page_summaries.append(
                        PageGraphSummary(
                            page=page_num,
                            width=p_width,
                            height=p_height,
                            backend="ocr-tesseract",
                            char_count=c_cnt,
                            printable_ratio=p_ratio,
                            garbage_ratio=g_ratio,
                            ocr_triggered=True,
                            columns_detected=cols_detected,
                            table_count=0,
                            measurement_count=0,
                            mean_confidence=mean_conf,
                        )
                    )
                    continue

            page_figs = [fr for fr in figure_regions if getattr(fr, "page", None) == page_num]
            pl_raw = pl_tables_by_page.get(i, [])
            if i in rotated_pages and pl_raw:
                from ..layout.tables import bbox_iou as _tbl_bbox_iou

                rot_boxes = [
                    t.bbox for t in page_tables if "_rotated" in (t.source_backend or "") and t.bbox is not None
                ]
                pl_page_tbls = [
                    pt
                    for pt in pl_raw
                    if pt.bbox is None or not any(_tbl_bbox_iou(pt.bbox, rb) >= 0.45 for rb in rot_boxes)
                ]
            else:
                pl_page_tbls = pl_raw
            combined_raw_tables = list(page_tables) + pl_page_tbls
            combined_tables = _prune_figure_false_positive_tables(
                page,
                combined_raw_tables,
                text_blocks,
                page_figs,
                skip_drawings=(guard_dense_vector_pages and _is_dense_vector_page(doc, page))
                or (i in clean_clips_by_page),
            )
            combined_tables = _expand_outer_column_halo_tables(
                page, page_num, combined_tables, p_width, p_height
            )
            if (low_memory_mode or use_vector_grid_solver) and combined_tables:
                from ..layout.vector_grid_solver import audit_table_geometric_defects

                aud_words = page.get_text("words") or []
                aud_pdict = None
                if pua_map:
                    from ..ingest.pua_decoder import decode_words_with_symbol_spans

                    aud_pdict = page.get_text(
                        "dict",
                        flags=getattr(pymupdf, "TEXTFLAGS_DICT", 0)
                        & ~getattr(pymupdf, "TEXT_PRESERVE_IMAGES", 0),
                    )
                    aud_words = decode_words_with_symbol_spans(aud_words, aud_pdict, pua_map)
                combined_tables = [
                    tbl
                    for tbl in combined_tables
                    if not audit_table_geometric_defects(tbl, aud_words)["reject"]
                ]
            if combined_tables:
                if pua_map:
                    has_ascii_sym = any(len(ch) == 1 and ord(ch) < 128 for _, ch in pua_map)
                    sym_pdict = None
                    if has_ascii_sym:
                        sym_pdict = (
                            aud_pdict
                            if (low_memory_mode or use_vector_grid_solver) and "aud_pdict" in locals() and aud_pdict is not None
                            else page.get_text(
                                "dict",
                                flags=getattr(pymupdf, "TEXTFLAGS_DICT", 0)
                                & ~getattr(pymupdf, "TEXT_PRESERVE_IMAGES", 0),
                            )
                        )
                    from ..ingest.pua_decoder import decode_table_with_symbol_spans

                    for tbl in combined_tables:
                        _apply_pua_map_to_table(tbl, pua_map)
                        if sym_pdict is not None:
                            decode_table_with_symbol_spans(tbl, sym_pdict, pua_map)
                from ..metrology.symbol_recovery import recover_missing_unit_symbols_on_page

                recover_missing_unit_symbols_on_page(doc, page, combined_tables)
            all_tables.extend(combined_tables)

            page_nodes: list[GraphNode] = []
            for b_idx, blk in enumerate(text_blocks):
                prev_blk: TextBlock | None = None
                for p_cand in reversed(text_blocks[:b_idx]):
                    if (
                        min(blk.bbox[2], p_cand.bbox[2]) > max(blk.bbox[0], p_cand.bbox[0])
                        and p_cand.bbox[3] <= blk.bbox[1] + 2.0
                    ):
                        prev_blk = p_cand
                        break
                gap_above = (
                    (blk.bbox[1] - prev_blk.lines[-1].bbox[1])
                    if (prev_blk is not None and prev_blk.lines)
                    else (2.0 * med_line_gap)
                )
                gnode = _build_graph_node_from_text_block(
                    blk,
                    f"p{page_num}_b{b_idx}",
                    i,
                    body_font_size,
                    p_width,
                    p_height,
                    top_title_state,
                    repeated_margin_keys,
                    num_pages,
                    body_font_family=body_font_family,
                    learned_heading_styles=learned_heading_styles,
                    med_line_gap=med_line_gap,
                    gap_above=gap_above,
                )
                if gnode is not None:
                    gnode.reading_order = len(page_nodes)
                    page_nodes.append(gnode)

            # Merge split multi-line H1 title blocks on page 1 (never merge journal mastheads or mismatched font sizes).
            if i == 0 and len(page_nodes) >= 2:
                def _node_dom_size(gn: GraphNode) -> float:
                    if not gn.spans:
                        return 0.0
                    sizes = [sp.size for sp in gn.spans if sp.size > 0]
                    return max(sizes) if sizes else 0.0

                merged_p1: list[GraphNode] = []
                for gnode in page_nodes:
                    if (
                        merged_p1
                        and merged_p1[-1].kind == "heading"
                        and merged_p1[-1].level == 1
                        and gnode.kind == "heading"
                        and gnode.level == 1
                        and merged_p1[-1].bbox is not None
                        and gnode.bbox is not None
                    ):
                        prev_b = merged_p1[-1].bbox
                        cur_b = gnode.bbox
                        prev_txt = merged_p1[-1].text
                        cur_txt = gnode.text
                        prev_sz = _node_dom_size(merged_p1[-1])
                        cur_sz = _node_dom_size(gnode)
                        is_masthead = len(prev_txt.split()) == 1 and prev_b[3] <= 0.12 * p_height
                        size_mismatch = (
                            prev_sz > 0.0
                            and cur_sz > 0.0
                            and (abs(prev_sz - cur_sz) / max(prev_sz, cur_sz)) >= 0.25
                        )
                        avg_h = max(10.0, 0.5 * ((prev_b[3] - prev_b[1]) + (cur_b[3] - cur_b[1])))
                        if not is_masthead and not size_mismatch and -4.0 <= (cur_b[1] - prev_b[3]) <= 1.8 * avg_h:
                            if prev_txt.endswith("-") and cur_txt and cur_txt[0].islower():
                                prev_txt = prev_txt[:-1]
                                joiner = ""
                            elif prev_txt.endswith("-") and cur_txt and cur_txt[0].isupper():
                                joiner = ""
                            else:
                                joiner = " "
                            shift = len(prev_txt) + len(joiner)
                            merged_p1[-1].text = prev_txt + joiner + cur_txt
                            merged_p1[-1].bbox = union_bboxes([prev_b, cur_b])
                            for sp in gnode.spans:
                                sp.char_start += shift
                                sp.char_end += shift
                                merged_p1[-1].spans.append(sp)
                            continue
                    gnode.reading_order = len(merged_p1)
                    merged_p1.append(gnode)
                page_nodes = merged_p1

            all_nodes.extend(page_nodes)
            native_text = "\n\n".join(
                n.text for n in page_nodes if n.kind not in {"header", "footer"}
            )
            c_cnt, p_ratio, g_ratio = _compute_text_quality(native_text)
            mean_conf = (
                sum(n.confidence for n in page_nodes) / len(page_nodes)
                if page_nodes
                else 1.0
            )
            page_summaries.append(
                PageGraphSummary(
                    page=page_num,
                    width=p_width,
                    height=p_height,
                    backend="pymupdf",
                    char_count=c_cnt,
                    printable_ratio=p_ratio,
                    garbage_ratio=g_ratio,
                    ocr_triggered=False,
                    columns_detected=1,
                    table_count=len(combined_tables),
                    measurement_count=0,
                    mean_confidence=mean_conf,
                )
            )

        page_transactions = geometry_worker.summary() if geometry_worker is not None else None
        if timings_ms is not None:
            timings_ms["ocr_ms"] = ocr_elapsed_ms
            timings_ms["pass2_assemble_ms"] = max(
                0.0, (time.perf_counter() - t_p2_0) * 1000.0 - ocr_elapsed_ms
            )

    if digitized_tables:
        all_tables.extend(digitized_tables)

    if figure_regions:
        from ..layout.plot_excisor import link_caption_nodes

        link_caption_nodes(figure_regions, all_nodes)

    if timings_ms is not None:
        timings_ms["total_ms"] = (time.perf_counter() - t_start) * 1000.0

    graph = DocumentGraph(
        source_path=str(src_path),
        backend=f"superextract-{mode}",
        nodes=all_nodes,
        edges=[],
        tables=all_tables,
        measurements=[],
        page_summaries=page_summaries,
        figure_regions=figure_regions,
        metadata={
            "mode": mode,
            "pages": len(page_indices),
            "body_font_size": body_font_size,
            "page_numbers": [i + 1 for i in page_indices],
            "page_heights": page_heights,
            "page_widths": page_widths,
            "pdfplumber_pages": sorted(p_idx + 1 for p_idx in pages_needing_pdfplumber),
            **({"page_transactions": page_transactions} if page_transactions is not None else {}),
            **(
                {"dense_pages_guarded": dense_pages_guarded}
                if dense_pages_guarded
                else {}
            ),
            **(
                {"resource_warnings": resource_warnings}
                if resource_warnings
                else {}
            ),
            "ocr_pages": sorted(ps.page for ps in page_summaries if ps.ocr_triggered),
            "dpi": dpi,
            **(
                {"digitized_plots": digitized_plots}
                if digitized_plots
                else {}
            ),
            **(
                {"pdf_metadata": raw_pdf_meta}
                if raw_pdf_meta
                else {}
            ),
            **(
                {"visual_table_targets": {str(k): v for k, v in visual_table_targets.items()}}
                if visual_table_targets
                else {}
            ),
            **(
                {"pua_decoded": [[bf, ch, repl] for (bf, ch), repl in sorted(pua_map.items())]}
                if pua_map
                else {}
            ),
            **(
                {"cmap_repair": cmap_plan.audit()}
                if cmap_plan is not None and cmap_plan.has_repairs()
                else {}
            ),
        },
        warnings=warnings,
    )
    if geometry_worker is not None:
        graph.runtime_stats["geometry_worker_exit"] = {
            "monotonic_ns": geometry_worker.exit_monotonic_ns,
            "pid": geometry_worker.exit_pid,
            "reaped_before_assembly": geometry_worker._sealed,
        }
    return graph
