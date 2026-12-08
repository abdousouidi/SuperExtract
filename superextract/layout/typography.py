"""Span-level scientific typography, heading detection, and margin classification."""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from ..backends.base import BBox
else:
    BBox = tuple[float, float, float, float]

_SUP_TRANS = str.maketrans("+-−0123456789", "⁺⁻⁻⁰¹²³⁴⁵⁶⁷⁸⁹")
_SUB_TRANS = str.maketrans("0123456789", "₀₁₂₃₄₅₆₇₈₉")

_SUP_NUM_RE = re.compile(r"^[+\-−]?\d+$")
_SUP_AFFIL_LIST_RE = re.compile(r"^(?=.*\d)[0-9,\-–*†‡§\s]{1,16}$")
_DIGITS_ONLY_RE = re.compile(r"^\d+$")
_PROSE_WORD_END_RE = re.compile(r"[A-Za-z]{3,}[.,;:!?]?$")
_AFFIL_CHAIN_END_RE = re.compile(r"[⁰¹²³⁴⁵⁶⁷⁸⁹*†‡§][,\s\-–]*$")
_SPAN_CTRL_TRANS = str.maketrans(
    {
        **{chr(c): " " for c in range(0x00, 0x20) if chr(c) not in "\n\r\t"},
        "\x7f": " ",
        "\u00a0": " ",
        "\u2002": " ",
        "\u2003": " ",
        "\u2007": " ",
        "\u2009": " ",
        "\u200a": " ",
        "\ufb00": "ff",
        "\ufb01": "fi",
        "\ufb02": "fl",
        "\ufb03": "ffi",
        "\ufb04": "ffl",
    }
)

_MONOSPACE_FONT_RE = re.compile(r"(?:courier|consolas|mono|cmtt|inconsolata)", re.IGNORECASE)
_MATH_FONT_RE = re.compile(
    r"(?:cmmi|cmsy|cmex|cambria\s*math|latinmodern-math|"
    r"stix(?:two)?\s*math|stixmath|stixsize|stixintegrals|stixvariants|stixnonunicode)",
    re.IGNORECASE,
)
_EQUATION_NUM_END_RE = re.compile(r"\(\d+(?:\.\d+)*\)\s*$")
_MATH_OPERATOR_RE = re.compile(r"[=≈≠≤≥∑∫∂∇√±×÷→←∞∈∉⊂⊃∪∩∧∨]")

_DEHYPHEN_RE = re.compile(r"([A-Za-z])-\n([a-z])")
_STANDALONE_PAGE_NUM_RE = re.compile(r"^(?:\d+|page\s+\d+)$", re.IGNORECASE)
_NUMBERED_SECTION_RE = re.compile(r"^(?:[1-9]\d?\.?\s*\|?\s+[A-Z]|[IVX]+\.?\s+[A-Z])")
_NUMBERED_SUBSECTION_RE = re.compile(r"^\d+\.\d+(?:\.\d+)*\.?\s*\|?\s+[A-Z]")
_LETTERED_SUBSECTION_RE = re.compile(r"^[A-Z]\.\s+[A-Z][A-Za-z0-9\s,\-:/()]{2,80}$")
_SUBFIG_LABEL_RE = re.compile(r"^\([a-zA-Z0-9]{1,2}\)$")
_MEASUREMENT_START_RE = re.compile(
    r"^\s*\d+(?:[.,]\d+)?\s*(?:wt%|vol%|mol%|at%|%|dB|mm|cm|nm|µm|μm|°C|°F|K|"
    r"eV|keV|MeV|GeV|V|mV|A|mA|W|mW|Hz|kHz|MHz|GHz|Pa|kPa|MPa|GPa|s|ms|h|min)(?![A-Za-z])"
)
_SUBSECTION_YEAR_GUARD_RE = re.compile(r"\b(?:19|20)\d{2}\b")
_STANDARD_SECTION_RE = re.compile(
    r"^(?:abstract|introduction|background|related\s+work|methods?|methodology|"
    r"experiments?|results?|discussion|conclusions?|acknowledg(?:e)?ments?|"
    r"references|bibliography|appendix(?:\s+[a-z0-9]+)?)$",
    re.IGNORECASE,
)
_LIST_ITEM_RE = re.compile(r"^(?:[-*•◦▪]|\([a-z0-9]+\)|[a-z0-9]+\))\s+", re.IGNORECASE)
_CAPTION_PREFIX_RE = re.compile(r"^(?:table|tab\.|figure|fig\.?)\s+\d+(?:[:.\s]|$)", re.IGNORECASE)

# Units / power base tokens that legitimately take a raised numeric exponent.
_UNIT_OR_POWER_END_RE = re.compile(
    r"(?:"
    r"[\d)\]]"
    r"|(?<![A-Za-z])(?:"
    r"km|cm|mm|dm|µm|μm|um|nm|pm|fm|Å|m"
    r"|ms|µs|μs|us|ns|ps|fs|s"
    r"|kg|mg|µg|μg|ug|ng|pg|g"
    r"|mL|µL|μL|uL|dL|cL|L"
    r"|mmol|µmol|μmol|umol|nmol|mol"
    r"|GPa|MPa|kPa|hPa|Pa"
    r"|GeV|MeV|keV|eV"
    r"|GJ|MJ|kJ|mJ|J"
    r"|GW|MW|kW|mW|µW|μW|W"
    r"|kA|mA|µA|μA|uA|A"
    r"|kV|mV|µV|μV|uV|V"
    r"|MΩ|kΩ|Ω|Ω"
    r"|GHz|MHz|kHz|Hz"
    r"|MN|kN|mN|N"
    r"|mT|µT|μT|uT|T"
    r"|K|C|F|H|S|Wb|lm|lx|Bq|Gy|Sv|kat|rad|sr|bar|atm|cal|kcal|hr|h|min|d|yr"
    r"|x|y|z|e|n"
    r")"
    r")$"
)

_ELEMENT_SYMBOLS = frozenset(
    {
        "H", "He", "Li", "Be", "B", "C", "N", "O", "F", "Ne",
        "Na", "Mg", "Al", "Si", "P", "S", "Cl", "Ar", "K", "Ca",
        "Sc", "Ti", "V", "Cr", "Mn", "Fe", "Co", "Ni", "Cu", "Zn",
        "Ga", "Ge", "As", "Se", "Br", "Kr", "Rb", "Sr", "Y", "Zr",
        "Nb", "Mo", "Tc", "Ru", "Rh", "Pd", "Ag", "Cd", "In", "Sn",
        "Sb", "Te", "I", "Xe", "Cs", "Ba", "La", "Ce", "Pr", "Nd",
        "Pm", "Sm", "Eu", "Gd", "Tb", "Dy", "Ho", "Er", "Tm", "Yb",
        "Lu", "Hf", "Ta", "W", "Re", "Os", "Ir", "Pt", "Au", "Hg",
        "Tl", "Pb", "Bi", "Po", "At", "Rn", "Fr", "Ra", "Ac", "Th",
        "Pa", "U", "Np", "Pu", "Am", "Cm", "Bk", "Cf", "Es", "Fm",
        "Md", "No", "Lr", "Rf", "Db", "Sg", "Bh", "Hs", "Mt", "Ds",
        "Rg", "Cn", "Nh", "Fl", "Mc", "Lv", "Ts", "Og",
    }
)
_FORMULA_PART_RE = re.compile(r"[A-Z][a-z]?|[0-9₀-₉]+|[()\[\]]")


@dataclass
class LineData:
    """Normalized visual line extracted from one or more PDF spans."""

    text: str
    bbox: BBox
    char_weights: list[tuple[float, int, bool]]
    math_chars: int = 0
    total_chars: int = 0


@dataclass
class TextBlock:
    """Logical text block composed of vertically stacked visual lines."""

    bbox: BBox
    lines: list[LineData]
    text: str
    dom_size: float
    is_bold: bool
    math_char_ratio: float = 0.0
    dom_font: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)


# Backward-compatible aliases matching historical internal names.
_LineData = LineData
_TextBlock = TextBlock


def union_bboxes(bboxes: list[BBox]) -> BBox:
    """Return the tight axis-aligned bounding box enclosing ``bboxes``."""
    return (
        min(b[0] for b in bboxes),
        min(b[1] for b in bboxes),
        max(b[2] for b in bboxes),
        max(b[3] for b in bboxes),
    )


def dehyphenate(text: str) -> str:
    """Join words hyphenated across line breaks."""
    return _DEHYPHEN_RE.sub(r"\1\2", text).strip()


def _is_monospace_span(span: dict[str, Any]) -> bool:
    flags = int(span.get("flags", 0) or 0)
    if flags & 8:
        return True
    font_name = str(span.get("font", "") or "")
    return bool(_MONOSPACE_FONT_RE.search(font_name))


def _is_math_font(font_name: str) -> bool:
    return bool(font_name and _MATH_FONT_RE.search(font_name))


def _is_chemical_formula_suffix(prev_text: str) -> bool:
    """Return True if ``prev_text`` ends with a chemical element/formula token."""
    stripped = prev_text.rstrip()
    if not stripped:
        return False
    # Extract trailing token after whitespace or delimiter punctuation.
    m = re.search(r"([A-Za-z0-9₀-₉()\[\]]+)$", stripped)
    if not m:
        return False
    token = m.group(1).lstrip("([")
    if not token:
        return False

    pos = 0
    has_element = False
    while pos < len(token):
        part = _FORMULA_PART_RE.match(token, pos)
        if not part:
            return False
        piece = part.group(0)
        if piece[0].isalpha():
            if piece not in _ELEMENT_SYMBOLS:
                return False
            has_element = True
        pos = part.end()

    return has_element and (token[-1].isalpha() or token[-1] in ")]")


def _compute_line_baseline_stats(
    spans: list[dict[str, Any]],
) -> tuple[float, float, float | None]:
    """Compute dominant font size, vertical center, and baseline origin_y for a line."""
    size_weights: Counter[float] = Counter()
    span_metrics: list[tuple[float, int, float, float | None]] = []

    for sp in spans:
        txt = sp.get("text", "")
        non_ws = len("".join(txt.split()))
        if non_ws <= 0:
            continue
        size = max(float(sp.get("size", 10.0) or 10.0), 1.0)
        rounded_size = round(size, 1)
        size_weights[rounded_size] += non_ws

        bbox = sp.get("bbox")
        if bbox and len(bbox) >= 4:
            cy = (float(bbox[1]) + float(bbox[3])) / 2.0
        else:
            cy = 0.0
        origin = sp.get("origin")
        origin_y = float(origin[1]) if (origin is not None and len(origin) >= 2) else None
        span_metrics.append((size, non_ws, cy, origin_y))

    if not size_weights:
        return 10.0, 0.0, None

    # Tie-break toward the larger font size so short tokens like "10⁻³" or "m²"
    # choose the main-line font size rather than the script size.
    line_size = max(size_weights.items(), key=lambda kv: (kv[1], kv[0]))[0]

    # Compute baseline center and origin_y from main-sized spans so scripts do not skew it.
    main_metrics = [m for m in span_metrics if m[0] >= 0.85 * line_size]
    if not main_metrics:
        main_metrics = span_metrics

    total_w = sum(m[1] for m in main_metrics)
    line_cy = sum(m[2] * m[1] for m in main_metrics) / total_w

    origin_entries = [(m[3], m[1]) for m in main_metrics if m[3] is not None]
    if origin_entries:
        orig_w = sum(w for _, w in origin_entries)
        line_origin_y: float | None = sum(oy * w for oy, w in origin_entries) / orig_w
    else:
        line_origin_y = None

    return float(line_size), float(line_cy), line_origin_y


def _strip_trailing_space_in_parts(parts: list[str]) -> None:
    """Remove trailing ASCII spaces from ``parts`` so scripts attach tightly."""
    while parts:
        trimmed = parts[-1].rstrip(" \t")
        if trimmed:
            parts[-1] = trimmed
            return
        parts.pop()


def spans_to_line_text(
    spans: list[dict[str, Any]],
    *,
    preserve_inline_styles: bool = False,
) -> str:
    """Concatenate PDF spans into a visual line with scientific script reconstruction."""
    if not spans:
        return ""

    line_size, line_cy, line_origin_y = _compute_line_baseline_stats(spans)
    shift_thresh = 0.14 * line_size

    parts: list[str] = []
    prev_x1: float | None = None
    prev_was_chem_sub = False
    pending_space = False

    for sp in spans:
        raw_txt = sp.get("text", "")
        if not raw_txt:
            continue
        raw_txt = raw_txt.translate(_SPAN_CTRL_TRANS)

        bbox = sp.get("bbox", (0.0, 0.0, 0.0, 0.0))
        sx0 = float(bbox[0]) if len(bbox) >= 4 else 0.0
        sy0 = float(bbox[1]) if len(bbox) >= 4 else 0.0
        sx1 = float(bbox[2]) if len(bbox) >= 4 else 0.0
        sy1 = float(bbox[3]) if len(bbox) >= 4 else 0.0
        size = max(float(sp.get("size", line_size) or line_size), 1.0)
        flags = int(sp.get("flags", 0) or 0)

        # Defer whitespace-only spans so synthetic PyMuPDF spaces do not break
        # tight script attachment or chemical formula continuation.
        if not raw_txt.strip():
            if parts:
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

        prev_joined = "".join(parts)
        prev_rstrip = prev_joined.rstrip()
        gap = (sx0 - prev_x1) if prev_x1 is not None else 0.0

        # 1. Superscript reconstruction (units/powers and prose footnote markers)
        emitted_script = False
        if (
            parts
            and is_small
            and len(s_txt) <= 8
            and (is_shifted_up or (bool(flags & 1) and not is_shifted_down))
        ):
            if _SUP_NUM_RE.match(s_txt) and _UNIT_OR_POWER_END_RE.search(prev_rstrip):
                _strip_trailing_space_in_parts(parts)
                parts.append(s_txt.translate(_SUP_TRANS))
                emitted_script = True
                prev_was_chem_sub = False
            elif _DIGITS_ONLY_RE.match(s_txt) and _PROSE_WORD_END_RE.search(prev_rstrip):
                _strip_trailing_space_in_parts(parts)
                parts.append(s_txt.translate(_SUP_TRANS))
                emitted_script = True
                prev_was_chem_sub = False
            elif _SUP_AFFIL_LIST_RE.match(s_txt) and (
                _PROSE_WORD_END_RE.search(prev_rstrip) or _AFFIL_CHAIN_END_RE.search(prev_rstrip)
            ):
                _strip_trailing_space_in_parts(parts)
                parts.append(s_txt.replace(" ", "").translate(_SUP_TRANS))
                emitted_script = True
                prev_was_chem_sub = False

        # 2. Subscript reconstruction (chemical formulas)
        if (
            not emitted_script
            and parts
            and is_small
            and len(s_txt) <= 6
            and is_shifted_down
            and _DIGITS_ONLY_RE.match(s_txt)
            and _is_chemical_formula_suffix(prev_rstrip)
        ):
            _strip_trailing_space_in_parts(parts)
            parts.append(s_txt.translate(_SUB_TRANS))
            emitted_script = True
            prev_was_chem_sub = True

        if emitted_script:
            pending_space = False
            prev_x1 = sx1
            continue

        # 3. Normal span (optionally wrapped as inline code if monospace)
        out_txt = raw_txt
        if preserve_inline_styles and _is_monospace_span(sp):
            lead_ws = raw_txt[: len(raw_txt) - len(raw_txt.lstrip())]
            trail_ws = raw_txt[len(raw_txt.rstrip()) :]
            core = raw_txt.strip()
            if core:
                out_txt = f"{lead_ws}`{core}`{trail_ws}"

        if parts:
            already_spaced = parts[-1].endswith((" ", "\t")) or out_txt.startswith((" ", "\t"))
            is_chem_continuation = (
                prev_was_chem_sub
                and gap <= 0.20 * line_size
                and bool(s_txt)
                and (s_txt[0].isupper() or s_txt[0] in "()")
            )
            if is_chem_continuation:
                _strip_trailing_space_in_parts(parts)
                out_txt = out_txt.lstrip(" \t")
            elif not already_spaced:
                if pending_space or (prev_x1 is not None and gap > 0.15 * size):
                    parts.append(" ")

        parts.append(out_txt)
        pending_space = False
        prev_was_chem_sub = False
        prev_x1 = sx1

    return " ".join("".join(parts).split())


def build_line_data(
    spans: list[dict[str, Any]],
    fallback_bbox: BBox,
    *,
    preserve_inline_styles: bool = False,
) -> LineData | None:
    """Build a :class:`LineData` instance from raw PyMuPDF spans."""
    text = spans_to_line_text(spans, preserve_inline_styles=preserve_inline_styles)
    if not text:
        return None
    bboxes = [tuple(float(v) for v in sp["bbox"]) for sp in spans if sp.get("bbox")]
    bbox = union_bboxes(bboxes) if bboxes else fallback_bbox

    weights: list[tuple[float, int, bool]] = []
    math_chars = 0
    total_chars = 0
    for sp in spans:
        stext = sp.get("text", "")
        non_ws = len("".join(stext.split()))
        if non_ws <= 0:
            continue
        size = round(float(sp.get("size", 0.0) or 0.0), 1)
        font_name = str(sp.get("font", "") or "")
        font_lower = font_name.lower()
        is_bold = bool(int(sp.get("flags", 0) or 0) & 16) or ("bold" in font_lower)
        weights.append((size, non_ws, is_bold))
        total_chars += non_ws
        if _is_math_font(font_name):
            math_chars += non_ws

    return LineData(
        text=text,
        bbox=bbox,
        char_weights=weights,
        math_chars=math_chars,
        total_chars=total_chars,
    )


def make_text_block(lines: list[LineData], fallback_bbox: BBox | None = None) -> TextBlock:
    """Aggregate visual lines into a :class:`TextBlock` with dominant typography stats."""
    bbox = union_bboxes([ln.bbox for ln in lines]) if lines else (fallback_bbox or (0.0, 0.0, 0.0, 0.0))
    size_counts: Counter[float] = Counter()
    bold_chars = 0
    total_chars = 0
    math_chars = 0
    total_line_chars = 0

    for ln in lines:
        for size, weight, is_bold in ln.char_weights:
            if size > 0:
                size_counts[size] += weight
            total_chars += weight
            if is_bold:
                bold_chars += weight
        math_chars += ln.math_chars
        total_line_chars += ln.total_chars

    dom_size = max(size_counts.items(), key=lambda kv: (kv[1], kv[0]))[0] if size_counts else 11.0
    is_bold = total_chars > 0 and (bold_chars / total_chars) >= 0.65
    math_ratio = (math_chars / total_line_chars) if total_line_chars > 0 else 0.0
    text = "\n".join(ln.text for ln in lines)
    return TextBlock(
        bbox=bbox,
        lines=lines,
        text=text,
        dom_size=dom_size,
        is_bold=is_bold,
        math_char_ratio=math_ratio,
    )


def is_margin_candidate(block: TextBlock, page_height: float) -> tuple[str, str, str] | None:
    """Return ``(band, norm_text, norm_masked)`` if ``block`` is a short margin-band line."""
    if len(block.lines) != 1:
        return None
    line_text = block.lines[0].text.strip()
    if not line_text or len(line_text) > 120:
        return None
    _, y0, _, y1 = block.bbox
    if y1 <= 0.08 * page_height:
        band = "top"
    elif y0 >= 0.92 * page_height:
        band = "bottom"
    else:
        return None
    norm_text = " ".join(line_text.split()).casefold()
    norm_masked = re.sub(r"\d+", "#", norm_text)
    return band, norm_text, norm_masked


def is_standalone_page_number(norm_text: str) -> bool:
    """Return True if ``norm_text`` looks like a standalone page number."""
    return bool(_STANDALONE_PAGE_NUM_RE.match(norm_text.strip()))


def _is_equation_block(block: TextBlock, single_line: str, page_width: float) -> bool:
    if block.math_char_ratio >= 0.35:
        return True
    if not single_line or len(block.lines) > 4 or len(single_line) > 160:
        return False
    if _LIST_ITEM_RE.match(single_line) or _CAPTION_PREFIX_RE.match(single_line):
        return False
    if _EQUATION_NUM_END_RE.search(single_line):
        cx = (block.bbox[0] + block.bbox[2]) / 2.0
        is_centered = abs(cx - page_width / 2.0) <= 0.22 * page_width and block.bbox[0] >= 0.12 * page_width
        has_math_op = bool(_MATH_OPERATOR_RE.search(single_line))
        if is_centered or has_math_op:
            return True
    return False


def _detect_heading_level(
    block: TextBlock,
    single_line: str,
    body_font_size: float,
    page_idx: int,
    page_width: float,
    page_height: float,
    top_title_state: dict[str, Any] | None,
) -> int | None:
    if block.metadata.get("is_vertical"):
        return None
    if _SUBFIG_LABEL_RE.match(single_line.strip()) or _MEASUREMENT_START_RE.match(single_line):
        return None

    ratio = block.dom_size / max(body_font_size, 1.0)
    is_page1_title_zone = (
        page_idx == 0 and ratio >= 1.35 and block.bbox[1] <= 0.35 * page_height
    )
    max_len = 280 if is_page1_title_zone else 180
    max_lines = 6 if is_page1_title_zone else 4
    is_short = len(single_line) <= max_len and len(block.lines) <= max_lines
    is_list_or_caption = bool(
        _LIST_ITEM_RE.match(single_line) or _CAPTION_PREFIX_RE.match(single_line)
    )
    if not is_short or is_list_or_caption or _is_equation_block(block, single_line, page_width):
        return None

    is_numbered_sec = bool(_NUMBERED_SECTION_RE.match(single_line))
    is_numbered_sub = bool(_NUMBERED_SUBSECTION_RE.match(single_line))
    is_lettered_sub = bool(
        _LETTERED_SUBSECTION_RE.match(single_line)
        and block.is_bold
        and len(block.lines) <= 2
        and not single_line.rstrip().endswith((".", ";", ","))
    )
    is_std_sec = bool(_STANDARD_SECTION_RE.match(single_line.rstrip(":.")))

    emitted_h1 = bool(top_title_state.get("emitted_h1", False)) if top_title_state else False
    second_heading_size = (
        float(top_title_state.get("second_heading_size", 0.0)) if top_title_state else 0.0
    )

    if ratio >= 1.60:
        return 1
    if (
        page_idx == 0
        and not emitted_h1
        and ratio >= 1.30
        and block.bbox[1] <= 0.30 * page_height
        and not is_numbered_sec
        and not is_numbered_sub
        and not is_std_sec
        and (
            block.dom_size > second_heading_size
            or abs(((block.bbox[0] + block.bbox[2]) / 2.0) - (page_width / 2.0))
            <= page_width * 0.12
        )
    ):
        return 1
    if ratio >= 1.20 or (
        block.is_bold
        and len(block.lines) <= 2
        and len(single_line) <= 100
        and not is_numbered_sub
        and (is_numbered_sec or is_std_sec)
    ):
        return 2
    sub_body = re.sub(r"^\d+\.\d+(?:\.\d+)*\.?\s+", "", single_line) if is_numbered_sub else ""
    is_clean_sub = (
        is_numbered_sub
        and ratio >= 0.90
        and len(block.lines) <= 2
        and len(single_line) <= 120
        and not single_line.rstrip().endswith((".", ";", ","))
        and ". " not in sub_body
        and (block.is_bold or not _SUBSECTION_YEAR_GUARD_RE.search(single_line))
    )
    if (
        ratio >= 1.05 and block.is_bold and len(block.lines) <= 2 and len(single_line) <= 120
    ) or is_clean_sub or is_lettered_sub:
        return 3
    return None


def classify_block_kind(
    block: TextBlock,
    body_font_size: float = 11.0,
    page_idx: int = 0,
    page_width: float = 612.0,
    page_height: float = 792.0,
    top_title_state: dict[str, Any] | None = None,
) -> str:
    """Classify a text block as ``'heading'``, ``'caption'``, ``'equation'``, or ``'paragraph'``."""
    single_line = " ".join(ln.text.strip() for ln in block.lines).strip()
    if not single_line:
        return "paragraph"
    if _CAPTION_PREFIX_RE.match(single_line):
        return "caption"
    if _is_equation_block(block, single_line, page_width):
        return "equation"
    level = _detect_heading_level(
        block,
        single_line,
        body_font_size,
        page_idx,
        page_width,
        page_height,
        top_title_state,
    )
    if level is not None:
        return "heading"
    return "paragraph"


def render_text_block_with_meta(
    block: TextBlock,
    body_font_size: float,
    page_idx: int,
    page_width: float,
    page_height: float,
    top_title_state: dict[str, Any],
) -> tuple[str, str, int | None]:
    """Render a text block to Markdown and return ``(rendered_text, kind, heading_level)``."""
    single_line = " ".join(ln.text.strip() for ln in block.lines).strip()
    if _CAPTION_PREFIX_RE.match(single_line):
        return dehyphenate(block.text), "caption", None
    if _is_equation_block(block, single_line, page_width):
        return dehyphenate(block.text), "equation", None

    heading_level = _detect_heading_level(
        block,
        single_line,
        body_font_size,
        page_idx,
        page_width,
        page_height,
        top_title_state,
    )
    if heading_level == 1:
        top_title_state["emitted_h1"] = True
    if heading_level is not None:
        clean_heading = re.sub(r"^#+\s*", "", single_line).strip()
        return f"{'#' * heading_level} {clean_heading}", "heading", heading_level

    return dehyphenate(block.text), "paragraph", None


def render_text_block(
    block: TextBlock,
    body_font_size: float,
    page_idx: int,
    page_width: float,
    page_height: float,
    top_title_state: dict[str, Any],
) -> str:
    """Format a text block as a Markdown heading or de-hyphenated paragraph."""
    rendered, _, _ = render_text_block_with_meta(
        block,
        body_font_size,
        page_idx,
        page_width,
        page_height,
        top_title_state,
    )
    return rendered
