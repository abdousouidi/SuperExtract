"""Honest, non-gameable evaluation metrics for scientific PDF-to-Markdown extraction."""

from __future__ import annotations

from bisect import bisect_left
from collections import Counter
import difflib
import math
import re
import unicodedata
from typing import Any, Sequence

# Patterns for stripping visual/syntax bloat before text similarity evaluation.
_DATA_URI_RE = re.compile(r"data:image/[^\s)\"'>]+", re.IGNORECASE)
_MD_IMAGE_RE = re.compile(r"!\[[^\]]*\]\([^)]*\)")
_MD_LINK_RE = re.compile(r"\[([^\[\]]*)\]\([^)]*\)")
_HTML_COMMENT_RE = re.compile(r"<!--[\s\S]*?-->")
_HTML_IMG_RE = re.compile(r"<img\b[^>]*>", re.IGNORECASE)
_FENCE_LINE_RE = re.compile(r"^\s*(?:`{3,}|~{3,})[^\n]*$", re.MULTILINE)
_TABLE_SEP_LINE_RE = re.compile(
    r"^\s*\|?(?:\s*:?-{2,}:?\s*\|)+\s*(?::?-{2,}:?\s*\|?)?\s*$",
    re.MULTILINE,
)
_HR_LINE_RE = re.compile(r"^\s*(?:[-*_]\s*){3,}$", re.MULTILINE)
_ATX_HEADING_RE = re.compile(r"^\s*(#{1,6})\s+(.+?)(?:\s+#+)?\s*$")
_SYNTHETIC_PAGE_RE = re.compile(r"^page\s+\d+$", re.IGNORECASE)
_FENCE_OPEN_RE = re.compile(r"^\s*(`{3,}|~{3,})")

# Boundary punctuation trimmed during word-token extraction (preserves internal . , / - _).
_TOKEN_STRIP_CHARS = ".,;:!?()[]{}\"'“”‘’<>«»"

# Unit canonicalization & fallback SI parsing (used if si.extract_si_quantities is unavailable).
_UNIT_CHAR_MAP = str.maketrans({
    "\u03bc": "\u00b5",  # Greek small letter mu -> micro sign
    "\u2126": "\u03a9",  # Ohm sign -> Greek capital omega
    "\u212b": "\u00c5",  # Angstrom sign -> Latin capital A with ring above
    "\u2103": "°C",      # Degree Celsius compatibility sign -> °C
    "\u2109": "°F",      # Degree Fahrenheit compatibility sign -> °F
    "\u212a": "K",       # Kelvin sign -> K
    "\u22c5": "·",       # Dot operator -> middle dot
    "\u2219": "·",       # Bullet operator -> middle dot
    "\u2212": "-",       # Unicode minus -> hyphen-minus
    "\u2013": "-",       # En-dash -> hyphen-minus
})

_U_MICRO_PREFIX_RE = re.compile(
    r"^u(?=(?:mol|Hz|Pa|bar|[mgLlAVWsMTFHSCΩJNK]))"
)

_FALLBACK_UNITS = sorted(
    [
        "m/s²", "m/s^2", "m·s⁻²", "m s⁻²", "m/s", "km/h",
        "W/mK", "W/(m·K)", "W m⁻¹ K⁻¹", "W·m⁻¹·K⁻¹", "g/cm³", "g/cm^3",
        "mAh/g", "mA/cm²", "mA/cm^2", "F/g", "mV/s", "kJ/mol",
        "mg/kg", "mL/min", "µΩ·cm", "μΩ·cm", "µΩ", "μΩ",
        "mg/L", "µg/L", "μg/L", "ug/L",
        "nM", "µM", "mM", "GB", "MB", "TB", "K⁻¹", "K^-1",
        "m²", "m^2", "cm²", "cm^2", "mm²", "mm^2",
        "m³", "m^3", "cm³", "cm^3", "mm³", "mm^3",
        "km", "cm", "mm", "µm", "μm", "um", "nm", "pm", "Å", "Å", "m",
        "ms", "µs", "μs", "us", "ns", "ps", "s",
        "GPa", "MPa", "kPa", "hPa", "Pa",
        "GeV", "MeV", "keV", "eV", "MJ", "kJ", "J",
        "GW", "MW", "kW", "mW", "W",
        "kA", "mA", "µA", "μA", "uA", "A",
        "kV", "mV", "µV", "μV", "uV", "V",
        "MΩ", "kΩ", "kΩ", "Ω", "Ω",
        "°C", "℃", "°F", "℉", "K",
        "mmol", "µmol", "μmol", "umol", "mol",
        "kg", "mg", "µg", "μg", "ug", "g", "t",
        "mL", "µL", "μL", "uL", "L",
        "GHz", "MHz", "kHz", "Hz",
        "MN", "kN", "N",
        "mT", "µT", "μT", "uT", "T",
        "rad", "sr", "dB", "ppm", "ppb", "%",
    ],
    key=len,
    reverse=True,
)
_FALLBACK_UNIT_ALT = "|".join(re.escape(u) for u in _FALLBACK_UNITS)
_FALLBACK_NUM_RE = r"(?:-?\d{1,3}(?:,\d{3})+|-?\d+(?:[.,]\d+)?)(?:[eE][+-]?\d+)?"
_FALLBACK_SI_RE = re.compile(
    rf"(?<![A-Za-z0-9_])(?P<num>{_FALLBACK_NUM_RE})(?P<space>\s*)(?P<unit>{_FALLBACK_UNIT_ALT})(?![A-Za-z0-9_])"
)
_LABEL_PREFIX_RE = re.compile(
    r"(?:\b(?:section|sec|figure|fig|table|appendix|chapter|part|phase|step|item|model|type)\.?)\s+$",
    re.IGNORECASE,
)


def _strip_syntax_keep_lines(md: str) -> str:
    """Remove Markdown images, data URIs, comments, and syntax tokens while preserving line breaks."""
    if not md:
        return ""
    text = md.replace("\u00a0", " ")
    text = _HTML_COMMENT_RE.sub(" ", text)
    text = _MD_IMAGE_RE.sub(" ", text)
    text = _HTML_IMG_RE.sub(" ", text)
    text = _DATA_URI_RE.sub(" ", text)
    text = _MD_LINK_RE.sub(r"\1", text)
    text = _FENCE_LINE_RE.sub(" ", text)
    text = _TABLE_SEP_LINE_RE.sub(" ", text)
    text = _HR_LINE_RE.sub(" ", text)
    text = re.sub(r"\\\|", " ", text)
    text = re.sub(r"\|", " ", text)
    text = re.sub(r"#+", " ", text)
    text = re.sub(r"^\s*>+\s*", " ", text, flags=re.MULTILINE)
    text = text.replace("*", "").replace("`", "")
    return text


def strip_markdown_artifacts(md: str) -> str:
    """Strip Markdown/image/base64 artifacts and normalize whitespace cleanly.

    Ensures embedded base64 data URIs, HTML comments, Markdown syntax tokens
    (``#``, ``|``, ``---`` separators, ``*``, backticks), and link targets do not
    inflate character or token metrics.
    """
    text = _strip_syntax_keep_lines(md)
    return re.sub(r"\s+", " ", text).strip()


_EDIT_SIM_EXACT_CELL_LIMIT = 25_000_000
_CELL_LEV_LIMIT = 40_000


def _unique_kgram_positions(words: list[str], k: int) -> dict[tuple[str, ...], int]:
    """Return mapping of unique ``k``-grams in ``words`` to their 0-based index."""
    pos: dict[tuple[str, ...], int | None] = {}
    limit = len(words) - k + 1
    for i in range(limit):
        gram = tuple(words[i : i + k])
        if gram in pos:
            pos[gram] = None
        else:
            pos[gram] = i
    return {g: p for g, p in pos.items() if p is not None}


def _anchored_word_spans(
    a_words: list[str],
    b_words: list[str],
) -> list[tuple[bool, int, int, int, int]]:
    """Segment word sequences into ``(is_exact, i0, i1, j0, j1)`` blocks via unique k-gram LIS."""
    na, nb = len(a_words), len(b_words)
    if max(na, nb) <= 1200:
        return [(False, 0, na, 0, nb)]

    chosen_k = 0
    matched: list[tuple[int, int]] = []
    for k in (5, 3):
        if na < k or nb < k:
            continue
        pa = _unique_kgram_positions(a_words, k)
        pb = _unique_kgram_positions(b_words, k)
        cand = sorted((i, pb[g]) for g, i in pa.items() if g in pb)
        if len(cand) >= 4:
            chosen_k = k
            matched = cand
            break

    coalesced: list[tuple[int, int, int, int]] = []
    if matched:
        # Longest strictly increasing subsequence in j (Patience LIS).
        tails: list[int] = []
        tail_idx: list[int] = []
        parent = [-1] * len(matched)
        for idx, (_, j) in enumerate(matched):
            pos = bisect_left(tails, j)
            if pos == len(tails):
                tails.append(j)
                tail_idx.append(idx)
            else:
                tails[pos] = j
                tail_idx[pos] = idx
            if pos > 0:
                parent[idx] = tail_idx[pos - 1]

        lis_rev: list[tuple[int, int]] = []
        cur_p = tail_idx[-1]
        while cur_p != -1:
            lis_rev.append(matched[cur_p])
            cur_p = parent[cur_p]
        lis_pairs = list(reversed(lis_rev))

        for ai, bj in lis_pairs:
            if not coalesced:
                coalesced.append((ai, ai + chosen_k, bj, bj + chosen_k))
                continue
            li0, li1, lj0, lj1 = coalesced[-1]
            if ai <= li1 and bj <= lj1 and (ai - li0) == (bj - lj0):
                coalesced[-1] = (li0, max(li1, ai + chosen_k), lj0, max(lj1, bj + chosen_k))
            elif ai >= li1 and bj >= lj1:
                coalesced.append((ai, ai + chosen_k, bj, bj + chosen_k))

    spans: list[tuple[bool, int, int, int, int]] = []
    cur_a = 0
    cur_b = 0

    def _emit_gap(ga0: int, ga1: int, gb0: int, gb1: int) -> None:
        if ga0 >= ga1 and gb0 >= gb1:
            return
        span_a = ga1 - ga0
        span_b = gb1 - gb0
        if max(span_a, span_b) <= 1200:
            spans.append((False, ga0, ga1, gb0, gb1))
            return
        n_chunks = max(2, math.ceil(max(span_a, span_b) / 600.0))
        for c in range(n_chunks):
            sa0 = ga0 + (span_a * c) // n_chunks
            sa1 = ga0 + (span_a * (c + 1)) // n_chunks
            sb0 = gb0 + (span_b * c) // n_chunks
            sb1 = gb0 + (span_b * (c + 1)) // n_chunks
            if sa1 > sa0 or sb1 > sb0:
                spans.append((False, sa0, sa1, sb0, sb1))

    for ai0, ai1, aj0, aj1 in coalesced:
        _emit_gap(cur_a, ai0, cur_b, aj0)
        spans.append((True, ai0, ai1, aj0, aj1))
        cur_a, cur_b = ai1, aj1
    _emit_gap(cur_a, na, cur_b, nb)
    return spans


def _word_chunked_edit_similarity(a: str, b: str) -> float:
    """Linear-scaling anchored word-aligned edit similarity for long multi-page documents."""
    if a == b:
        return 1.0
    a_words = a.split()
    b_words = b.split()
    if not a_words or not b_words:
        return 0.0

    matched_chars = 0.0
    chunk_size = 500
    for is_exact, ga0, ga1, gb0, gb1 in _anchored_word_spans(a_words, b_words):
        if is_exact:
            seg = " ".join(a_words[ga0:ga1])
            matched_chars += len(seg) + (1.0 if (ga0 > 0 and gb0 > 0) else 0.0)
            continue
        sm = difflib.SequenceMatcher(None, a_words[ga0:ga1], b_words[gb0:gb1], autojunk=False)
        for tag, i1, i2, j1, j2 in sm.get_opcodes():
            if tag == "equal":
                seg = " ".join(a_words[ga0 + i1 : ga0 + i2])
                matched_chars += len(seg) + (1.0 if (ga0 + i1 > 0 and gb0 + j1 > 0) else 0.0)
            elif tag == "replace":
                sub_a = " ".join(a_words[ga0 + i1 : ga0 + i2])
                sub_b = " ".join(b_words[gb0 + j1 : gb0 + j2])
                if len(sub_a) * len(sub_b) <= _EDIT_SIM_EXACT_CELL_LIMIT:
                    ratio = difflib.SequenceMatcher(None, sub_a, sub_b, autojunk=False).ratio()
                    matched_chars += 0.5 * ratio * (len(sub_a) + len(sub_b))
                else:
                    chunks_a = [sub_a[k : k + chunk_size] for k in range(0, len(sub_a), chunk_size)]
                    chunks_b = [sub_b[k : k + chunk_size] for k in range(0, len(sub_b), chunk_size)]
                    for ca, cb in zip(chunks_a, chunks_b):
                        ratio = difflib.SequenceMatcher(None, ca, cb, autojunk=False).ratio()
                        matched_chars += 0.5 * ratio * (len(ca) + len(cb))

    denom = max(len(a) + len(b), 1)
    return max(0.0, min(1.0, (2.0 * matched_chars) / denom))


def normalized_edit_similarity(pred: str, ref: str) -> float:
    """Compute bounded ``[0.0, 1.0]`` edit similarity on artifact-stripped lowercase text."""
    pred_norm = strip_markdown_artifacts(pred).lower()
    ref_norm = strip_markdown_artifacts(ref).lower()
    if not pred_norm and not ref_norm:
        return 1.0
    if not pred_norm or not ref_norm:
        return 0.0
    if len(pred_norm) * len(ref_norm) <= _EDIT_SIM_EXACT_CELL_LIMIT:
        return float(difflib.SequenceMatcher(None, pred_norm, ref_norm, autojunk=False).ratio())
    return _word_chunked_edit_similarity(pred_norm, ref_norm)


def char_error_rate(pred: str, ref: str) -> float:
    """Compute bounded ``[0.0, 1.0]`` character error rate as ``1.0 - normalized_edit_similarity``."""
    return max(0.0, min(1.0, 1.0 - normalized_edit_similarity(pred, ref)))


_LEVENSHTEIN_CELL_LIMIT = 2_000_000


def _levenshtein_distance(a: str, b: str) -> int:
    """Compute exact Levenshtein edit distance via Myers bit-parallel DP (exact & O(|a|) ints)."""
    if a == b:
        return 0
    if not a:
        return len(b)
    if not b:
        return len(a)

    # Strip exact common prefix and suffix (preserves exact edit distance).
    start = 0
    min_len = min(len(a), len(b))
    while start < min_len and a[start] == b[start]:
        start += 1
    end_a = len(a)
    end_b = len(b)
    while end_a > start and end_b > start and a[end_a - 1] == b[end_b - 1]:
        end_a -= 1
        end_b -= 1

    a = a[start:end_a]
    b = b[start:end_b]
    if not a:
        return len(b)
    if not b:
        return len(a)
    if len(a) > len(b):
        a, b = b, a

    m = len(a)
    peq: dict[str, int] = {}
    for idx, ch in enumerate(a):
        peq[ch] = peq.get(ch, 0) | (1 << idx)

    mask = 1 << (m - 1)
    all_ones = (1 << m) - 1
    pv = all_ones
    mv = 0
    score = m

    for ch in b:
        eq = peq.get(ch, 0)
        xv = eq | mv
        xh = (((eq & pv) + pv) ^ pv) | eq
        ph = mv | (~(xh | pv) & all_ones)
        mh = pv & xh
        if ph & mask:
            score += 1
        elif mh & mask:
            score -= 1
        ph = ((ph << 1) | 1) & all_ones
        mh = (mh << 1) & all_ones
        pv = mh | (~(xv | ph) & all_ones)
        mv = ph & xv
    return score


def _word_chunked_levenshtein(a: str, b: str) -> int:
    """Word-aligned anchored chunked Levenshtein distance for very large documents."""
    a_words = a.split()
    b_words = b.split()
    if not a_words or not b_words:
        return max(len(a), len(b))

    total = 0
    chunk_size = 500
    for is_exact, ga0, ga1, gb0, gb1 in _anchored_word_spans(a_words, b_words):
        if is_exact:
            continue
        sm = difflib.SequenceMatcher(None, a_words[ga0:ga1], b_words[gb0:gb1], autojunk=False)
        for tag, i1, i2, j1, j2 in sm.get_opcodes():
            if tag == "equal":
                continue
            if tag == "delete":
                seg = " ".join(a_words[ga0 + i1 : ga0 + i2])
                total += len(seg) + (1 if (ga0 + i1 > 0 or ga0 + i2 < len(a_words)) else 0)
            elif tag == "insert":
                seg = " ".join(b_words[gb0 + j1 : gb0 + j2])
                total += len(seg) + (1 if (gb0 + j1 > 0 or gb0 + j2 < len(b_words)) else 0)
            else:  # "replace"
                sub_a = " ".join(a_words[ga0 + i1 : ga0 + i2])
                sub_b = " ".join(b_words[gb0 + j1 : gb0 + j2])
                if len(sub_a) * len(sub_b) <= _LEVENSHTEIN_CELL_LIMIT:
                    total += _levenshtein_distance(sub_a, sub_b)
                else:
                    chunks_a = [sub_a[k:k + chunk_size] for k in range(0, len(sub_a), chunk_size)]
                    chunks_b = [sub_b[k:k + chunk_size] for k in range(0, len(sub_b), chunk_size)]
                    shared = min(len(chunks_a), len(chunks_b))
                    for idx in range(shared):
                        total += _levenshtein_distance(chunks_a[idx], chunks_b[idx])
                    for idx in range(shared, len(chunks_a)):
                        total += len(chunks_a[idx])
                    for idx in range(shared, len(chunks_b)):
                        total += len(chunks_b[idx])
    return total


def exact_levenshtein_cer(pred: str, ref: str) -> float:
    """Compute true normalized Levenshtein CER clamped to ``[0.0, 1.0]``.

    Evaluates ``levenshtein(pred_norm, ref_norm) / max(len(ref_norm), 1)`` on
    ``strip_markdown_artifacts`` lowercase text using O(min(m, n)) rolling-row
    DP, automatically falling back to word-chunked alignment when
    ``len(pred_norm) * len(ref_norm) > 2_000_000``.
    """
    pred_norm = strip_markdown_artifacts(pred).lower()
    ref_norm = strip_markdown_artifacts(ref).lower()
    if not pred_norm and not ref_norm:
        return 0.0
    if not pred_norm or not ref_norm:
        return 1.0

    if len(pred_norm) * len(ref_norm) <= _LEVENSHTEIN_CELL_LIMIT:
        dist = _levenshtein_distance(pred_norm, ref_norm)
    else:
        dist = _word_chunked_levenshtein(pred_norm, ref_norm)
    return max(0.0, min(1.0, dist / max(len(ref_norm), 1)))


def _tokenize_words(text: str) -> list[str]:
    cleaned = strip_markdown_artifacts(text).lower()
    tokens: list[str] = []
    for raw in cleaned.split():
        tok = raw.strip(_TOKEN_STRIP_CHARS)
        if tok:
            tokens.append(tok)
    return tokens


def token_f1(pred: str, ref: str) -> dict[str, float]:
    """Compute multiset word-token precision, recall, and F1 on artifact-stripped text."""
    pred_tokens = _tokenize_words(pred)
    ref_tokens = _tokenize_words(ref)
    if not pred_tokens and not ref_tokens:
        return {"precision": 1.0, "recall": 1.0, "f1": 1.0}
    if not pred_tokens or not ref_tokens:
        return {"precision": 0.0, "recall": 0.0, "f1": 0.0}

    pred_counts = Counter(pred_tokens)
    ref_counts = Counter(ref_tokens)
    overlap = sum((pred_counts & ref_counts).values())
    precision = overlap / len(pred_tokens)
    recall = overlap / len(ref_tokens)
    f1 = (2.0 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    return {"precision": precision, "recall": recall, "f1": f1}


def _order_norm(text: str) -> str:
    """Lowercase and strip punctuation for the versioned reading-order metric."""
    s = unicodedata.normalize("NFKC", strip_markdown_artifacts(text)).lower()
    s = s.replace("_", " ")
    s = re.sub(r"[^\w\s]", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def _tau_from_positions(found_positions: Sequence[int], total_anchors: int) -> float:
    if total_anchors <= 1:
        if total_anchors == 0:
            return 1.0
        return 1.0 if found_positions else 0.0
    if len(found_positions) < 2:
        return 0.0
    concordant = 0
    discordant = 0
    k = len(found_positions)
    for i in range(k):
        for j in range(i + 1, k):
            if found_positions[i] < found_positions[j]:
                concordant += 1
            elif found_positions[i] > found_positions[j]:
                discordant += 1
    total_pairs = k * (k - 1) // 2
    tau = (concordant - discordant) / total_pairs
    return float(tau * (k / total_anchors))


def reading_order_tau(pred: str, ordered_anchors: Sequence[str]) -> float:
    """Compute coverage-scaled Kendall's tau over ordered anchor strings found in ``pred``."""
    anchors = [strip_markdown_artifacts(a).lower() for a in ordered_anchors]
    anchors = [a for a in anchors if a]
    if len(anchors) <= 1:
        if not anchors:
            return 1.0
        pred_norm = strip_markdown_artifacts(pred).lower()
        return 1.0 if anchors[0] in pred_norm else 0.0

    pred_norm = strip_markdown_artifacts(pred).lower()
    found_positions = [
        pos for anchor in anchors if (pos := pred_norm.find(anchor)) != -1
    ]
    return _tau_from_positions(found_positions, len(anchors))


def anchor_coverage(pred: str, ordered_anchors: Sequence[str]) -> float:
    """Fraction of ordered anchors present under punctuation-normalized matching."""
    anchors = [_order_norm(a) for a in ordered_anchors]
    anchors = [a for a in anchors if a]
    if not anchors:
        return 1.0
    pred_norm = _order_norm(pred)
    return sum(1 for anchor in anchors if anchor in pred_norm) / len(anchors)


def reading_order_tau_v2(pred: str, ordered_anchors: Sequence[str]) -> float:
    """Versioned coverage-scaled Kendall tau with punctuation-normalized anchors."""
    anchors = [_order_norm(a) for a in ordered_anchors]
    anchors = [a for a in anchors if a]
    if len(anchors) <= 1:
        if not anchors:
            return 1.0
        return 1.0 if anchors[0] in _order_norm(pred) else 0.0
    pred_norm = _order_norm(pred)
    found_positions = [
        pos for anchor in anchors if (pos := pred_norm.find(anchor)) != -1
    ]
    return _tau_from_positions(found_positions, len(anchors))


def _normalize_heading_text(text: str) -> str:
    cleaned = strip_markdown_artifacts(text).lower()
    cleaned = re.sub(r"[^\w\s]", " ", cleaned)
    return re.sub(r"\s+", " ", cleaned).strip()


def _parse_atx_headings(pred_md: str) -> list[tuple[int, str]]:
    """Extract genuine ATX headings outside fenced code blocks, ignoring ``## Page N``."""
    headings: list[tuple[int, str]] = []
    fence_char: str | None = None
    fence_len = 0

    for line in pred_md.splitlines():
        fence_match = _FENCE_OPEN_RE.match(line)
        if fence_match:
            marker = fence_match.group(1)
            if fence_char is None:
                fence_char = marker[0]
                fence_len = len(marker)
                continue
            if marker[0] == fence_char and len(marker) >= fence_len and line.strip() == marker:
                fence_char = None
                fence_len = 0
                continue

        if fence_char is not None:
            continue

        m = _ATX_HEADING_RE.match(line)
        if not m:
            continue
        level = len(m.group(1))
        raw_title = m.group(2).strip()
        if _SYNTHETIC_PAGE_RE.fullmatch(raw_title):
            continue
        norm_title = _normalize_heading_text(raw_title)
        if norm_title:
            headings.append((level, norm_title))
    return headings


def heading_ast_f1(
    pred_md: str,
    ref_headings: Sequence[tuple[int, str] | Sequence[Any] | str],
) -> dict[str, float]:
    """Evaluate genuine Markdown ATX headings against reference headings and levels."""
    pred_list = _parse_atx_headings(pred_md)
    ref_list: list[tuple[int | None, str]] = []
    for item in ref_headings:
        if isinstance(item, str):
            norm = _normalize_heading_text(item)
            if norm:
                ref_list.append((None, norm))
        elif isinstance(item, (tuple, list)) and len(item) >= 2:
            lvl = int(item[0]) if item[0] is not None else None
            norm = _normalize_heading_text(str(item[1]))
            if norm:
                ref_list.append((lvl, norm))

    if not pred_list and not ref_list:
        return {"precision": 1.0, "recall": 1.0, "f1": 1.0, "level_accuracy": 1.0}
    if not pred_list or not ref_list:
        return {"precision": 0.0, "recall": 0.0, "f1": 0.0, "level_accuracy": 0.0}

    used_pred: set[int] = set()
    matched_pairs: list[tuple[int, int | None]] = []

    for ref_lvl, ref_txt in ref_list:
        # Prefer a candidate that matches both text and level if multiple duplicates exist.
        best_idx: int | None = None
        for idx, (pred_lvl, pred_txt) in enumerate(pred_list):
            if idx in used_pred or pred_txt != ref_txt:
                continue
            best_idx = idx
            if ref_lvl is not None and pred_lvl == ref_lvl:
                break
        if best_idx is not None:
            used_pred.add(best_idx)
            matched_pairs.append((pred_list[best_idx][0], ref_lvl))

    tp = len(matched_pairs)
    precision = tp / len(pred_list)
    recall = tp / len(ref_list)
    f1 = (2.0 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0

    leveled = [(p, r) for p, r in matched_pairs if r is not None]
    if leveled:
        level_accuracy = sum(1 for p, r in leveled if p == r) / len(leveled)
    else:
        level_accuracy = 1.0 if tp > 0 else 0.0

    return {
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "level_accuracy": level_accuracy,
    }


def _normalize_table_rows(table: Sequence[Sequence[str | None]]) -> list[list[str]]:
    norm_rows: list[list[str]] = []
    for row in table:
        norm_row = [
            re.sub(r"\s+", " ", ("" if c is None else str(c)).replace("\u00a0", " ")).strip().lower()
            for c in row
        ]
        norm_rows.append(norm_row)
    n_rows = len(norm_rows)
    n_cols = max((len(r) for r in norm_rows), default=0)
    if n_rows == 0 or n_cols == 0:
        return []
    return [r + [""] * (n_cols - len(r)) for r in norm_rows]


def _normalize_table(table: Sequence[Sequence[str | None]]) -> tuple[tuple[int, int], list[str]]:
    padded_rows = _normalize_table_rows(table)
    if not padded_rows:
        return (0, 0), []
    n_rows = len(padded_rows)
    n_cols = len(padded_rows[0])
    padded_cells = [cell for row in padded_rows for cell in row]
    return (n_rows, n_cols), padded_cells


def _table_pair_score(
    pred_shape: tuple[int, int],
    pred_cells: list[str],
    ref_shape: tuple[int, int],
    ref_cells: list[str],
) -> float:
    if not pred_cells and not ref_cells:
        return 1.0
    if not pred_cells or not ref_cells:
        return 0.0

    pc = Counter(pred_cells)
    rc = Counter(ref_cells)
    overlap = sum((pc & rc).values())
    if overlap == 0:
        return 0.0
    prec = overlap / len(pred_cells)
    rec = overlap / len(ref_cells)
    cell_f1 = 2.0 * prec * rec / (prec + rec)

    pr, pcol = pred_shape
    rr, rcol = ref_shape
    shape_sim = 0.5 * (min(pr, rr) / max(pr, rr)) + 0.5 * (min(pcol, rcol) / max(pcol, rcol))
    return cell_f1 * (0.7 + 0.3 * shape_sim)


def _hungarian_dense(weights: list[list[float]]) -> list[tuple[int, int]]:
    """Dense Kuhn-Munkres (Hungarian) maximum-weight bipartite matching."""
    n_rows = len(weights)
    n_cols = len(weights[0]) if n_rows else 0
    n = max(n_rows, n_cols)
    if n == 0:
        return []

    # Minimize (max_w - w) on padded square matrix.
    max_w = max((w for row in weights for w in row), default=0.0)
    cost = [[max_w for _ in range(n + 1)] for _ in range(n + 1)]
    for i in range(n_rows):
        for j in range(n_cols):
            cost[i + 1][j + 1] = max_w - weights[i][j]

    u = [0.0] * (n + 1)
    v = [0.0] * (n + 1)
    p = [0] * (n + 1)
    way = [0] * (n + 1)

    for i in range(1, n + 1):
        p[0] = i
        j0 = 0
        minv = [math.inf] * (n + 1)
        used = [False] * (n + 1)
        while True:
            used[j0] = True
            i0 = p[j0]
            delta = math.inf
            j1 = 0
            for j in range(1, n + 1):
                if not used[j]:
                    cur = cost[i0][j] - u[i0] - v[j]
                    if cur < minv[j]:
                        minv[j] = cur
                        way[j] = j0
                    if minv[j] < delta:
                        delta = minv[j]
                        j1 = j
            for j in range(n + 1):
                if used[j]:
                    u[p[j]] += delta
                    v[j] -= delta
                else:
                    minv[j] -= delta
            j0 = j1
            if p[j0] == 0:
                break
        while True:
            j1 = way[j0]
            p[j0] = p[j1]
            j0 = j1
            if j0 == 0:
                break

    assignment: list[tuple[int, int]] = []
    for j in range(1, n + 1):
        i = p[j]
        if 1 <= i <= n_rows and 1 <= j <= n_cols:
            assignment.append((i - 1, j - 1))
    return assignment


def _max_weight_matching(weights: list[list[float]]) -> list[tuple[int, int]]:
    """Exact maximum-weight bipartite matching with sparse component decomposition."""
    n_rows = len(weights)
    n_cols = len(weights[0]) if n_rows else 0
    if n_rows == 0 or n_cols == 0:
        return []
    if max(n_rows, n_cols) <= 32 or any(w < 0.0 for row in weights for w in row):
        return _hungarian_dense(weights)

    row_adj: list[list[int]] = [[] for _ in range(n_rows)]
    col_adj: list[list[int]] = [[] for _ in range(n_cols)]
    for i, row in enumerate(weights):
        for j, w in enumerate(row):
            if w > 0.0:
                row_adj[i].append(j)
                col_adj[j].append(i)

    vis_row = [False] * n_rows
    vis_col = [False] * n_cols
    assignments: list[tuple[int, int]] = []

    for start_r in range(n_rows):
        if vis_row[start_r] or not row_adj[start_r]:
            continue
        vis_row[start_r] = True
        comp_rows = [start_r]
        comp_cols: list[int] = []
        queue: list[tuple[bool, int]] = [(True, start_r)]
        q_idx = 0
        while q_idx < len(queue):
            is_r, idx = queue[q_idx]
            q_idx += 1
            if is_r:
                for c in row_adj[idx]:
                    if not vis_col[c]:
                        vis_col[c] = True
                        comp_cols.append(c)
                        queue.append((False, c))
            else:
                for r in col_adj[idx]:
                    if not vis_row[r]:
                        vis_row[r] = True
                        comp_rows.append(r)
                        queue.append((True, r))

        if len(comp_rows) == 1:
            r0 = comp_rows[0]
            best_c = max(comp_cols, key=lambda c: weights[r0][c])
            assignments.append((r0, best_c))
        elif len(comp_cols) == 1:
            c0 = comp_cols[0]
            best_r = max(comp_rows, key=lambda r: weights[r][c0])
            assignments.append((best_r, c0))
        else:
            sub_w = [[weights[r][c] for c in comp_cols] for r in comp_rows]
            for sr, sc in _hungarian_dense(sub_w):
                if sub_w[sr][sc] > 0.0:
                    assignments.append((comp_rows[sr], comp_cols[sc]))

    return assignments


def table_structural_f1(
    pred_tables: Sequence[Sequence[Sequence[str | None]]],
    ref_tables: Sequence[Sequence[Sequence[str | None]]],
) -> dict[str, float]:
    """Compute 1-to-1 matched structural F1 and exact-dimension rate across tables."""
    norm_preds = [_normalize_table(t) for t in pred_tables]
    norm_refs = [_normalize_table(t) for t in ref_tables]

    p_count = len(norm_preds)
    r_count = len(norm_refs)

    if p_count == 0 and r_count == 0:
        return {"precision": 1.0, "recall": 1.0, "f1": 1.0, "exact_dim_rate": 1.0}
    if p_count == 0 or r_count == 0:
        return {"precision": 0.0, "recall": 0.0, "f1": 0.0, "exact_dim_rate": 0.0}

    score_matrix = [
        [_table_pair_score(ps, pc, rs, rc) for rs, rc in norm_refs]
        for ps, pc in norm_preds
    ]
    matches = _max_weight_matching(score_matrix)

    matched_score = 0.0
    exact_dims = 0
    for i, j in matches:
        s = score_matrix[i][j]
        if s > 0.0:
            matched_score += s
            if norm_preds[i][0] == norm_refs[j][0]:
                exact_dims += 1

    precision = matched_score / p_count
    recall = matched_score / r_count
    f1 = (2.0 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    exact_dim_rate = exact_dims / max(p_count, r_count)

    return {
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "exact_dim_rate": exact_dim_rate,
    }


def _cell_edit_cost(
    cell_a: str,
    cell_b: str,
    cell_cache: dict[tuple[str, str], float] | None = None,
) -> float:
    """Normalized Levenshtein substitution cost in ``[0.0, 1.0]`` for two table cells."""
    if cell_a == cell_b:
        return 0.0
    if not cell_a or not cell_b:
        return 1.0
    if cell_cache is not None:
        key = (cell_a, cell_b) if cell_a <= cell_b else (cell_b, cell_a)
        cached = cell_cache.get(key)
        if cached is not None:
            return cached
    denom = max(len(cell_a), len(cell_b))
    if len(cell_a) * len(cell_b) <= _CELL_LEV_LIMIT:
        val = min(1.0, _levenshtein_distance(cell_a, cell_b) / denom)
    else:
        val = max(0.0, min(1.0, 1.0 - difflib.SequenceMatcher(None, cell_a, cell_b, autojunk=False).ratio()))
    if cell_cache is not None:
        cell_cache[key] = val
    return val


def _row_edit_cost(
    row_a: Sequence[str],
    row_b: Sequence[str],
    cell_cache: dict[tuple[str, str], float] | None = None,
) -> float:
    """Ordered cell-sequence Levenshtein DP cost between two table rows."""
    m = len(row_a)
    n = len(row_b)
    prev = [float(j) for j in range(n + 1)]
    for i in range(1, m + 1):
        curr = [float(i)] + [0.0] * n
        ca = row_a[i - 1]
        for j in range(1, n + 1):
            sub = prev[j - 1] + _cell_edit_cost(ca, row_b[j - 1], cell_cache)
            dele = prev[j] + 1.0
            ins = curr[j - 1] + 1.0
            best = sub if sub < dele else dele
            if ins < best:
                best = ins
            curr[j] = best
        prev = curr
    return prev[n]


def table_teds(
    pred_table: Sequence[Sequence[str | None]],
    ref_table: Sequence[Sequence[str | None]],
) -> float:
    """Compute Tree-Edit-Distance-based Similarity (TEDS) over ordered table trees.

    Models each table as an ordered tree ``table -> tr[0..R-1] -> td[0..C-1]``
    with ``nodes(t) = 1 + R + R * C``. Row substitution uses ordered cell-sequence
    Levenshtein DP with normalized Levenshtein cell substitution costs; inserting
    or deleting a row of ``k`` cells costs ``1 + k`` (the ``<tr>`` node plus its
    ``<td>`` children).
    """
    pred_rows = _normalize_table_rows(pred_table)
    ref_rows = _normalize_table_rows(ref_table)

    if not pred_rows and not ref_rows:
        return 1.0
    if not pred_rows or not ref_rows:
        return 0.0

    pr = len(pred_rows)
    pc = len(pred_rows[0])
    rr = len(ref_rows)
    rc = len(ref_rows[0])

    row_del_cost = 1.0 + pc
    row_ins_cost = 1.0 + rc
    cell_cache: dict[tuple[str, str], float] = {}

    prev = [j * row_ins_cost for j in range(rr + 1)]
    for i in range(1, pr + 1):
        curr = [i * row_del_cost] + [0.0] * rr
        p_row = pred_rows[i - 1]
        for j in range(1, rr + 1):
            sub = prev[j - 1] + _row_edit_cost(p_row, ref_rows[j - 1], cell_cache)
            dele = prev[j] + row_del_cost
            ins = curr[j - 1] + row_ins_cost
            best = sub if sub < dele else dele
            if ins < best:
                best = ins
            curr[j] = best
        prev = curr

    tree_edit_dist = prev[rr]
    nodes_pred = 1 + pr + pr * pc
    nodes_ref = 1 + rr + rr * rc
    teds = 1.0 - tree_edit_dist / max(nodes_pred, nodes_ref)
    return max(0.0, min(1.0, teds))


def tables_macro_teds(
    pred_tables: Sequence[Sequence[Sequence[str | None]]],
    ref_tables: Sequence[Sequence[Sequence[str | None]]],
) -> float:
    """Compute 1-to-1 optimal-matched macro TEDS across predicted and reference tables."""
    p_count = len(pred_tables)
    r_count = len(ref_tables)
    if p_count == 0 and r_count == 0:
        return 1.0
    if p_count == 0 or r_count == 0:
        return 0.0

    score_matrix = [
        [table_teds(p_tbl, r_tbl) for r_tbl in ref_tables]
        for p_tbl in pred_tables
    ]
    matches = _max_weight_matching(score_matrix)
    matched_teds = sum(score_matrix[i][j] for i, j in matches)
    return max(0.0, min(1.0, matched_teds / max(p_count, r_count)))


class _HTMLTreeNode:
    __slots__ = ("tag", "attrs", "text", "children")

    def __init__(self, tag: str, attrs: tuple[tuple[str, str], ...] = (), text: str = "") -> None:
        self.tag = tag
        self.attrs = attrs
        self.text = text
        self.children: list[_HTMLTreeNode] = []


def _build_html_table_tree(table_obj: Any, *, structure_only: bool = False) -> _HTMLTreeNode:
    """Build an ordered HTML table tree ``table -> tbody -> tr -> td`` with span attributes."""
    root = _HTMLTreeNode("table")
    tbody = _HTMLTreeNode("tbody")
    root.children.append(tbody)

    if isinstance(table_obj, str):
        # Lightweight HTML parser for <tr> / <td|th> with colspan/rowspan
        for tr_m in re.finditer(r"<tr\b[^>]*>(.*?)</tr>", table_obj, re.IGNORECASE | re.DOTALL):
            tr_node = _HTMLTreeNode("tr")
            for td_m in re.finditer(
                r"<(td|th)\b([^>]*)>(.*?)</\1>", tr_m.group(1), re.IGNORECASE | re.DOTALL
            ):
                attr_s = td_m.group(2)
                cs_m = re.search(r'colspan\s*=\s*["\']?(\d+)', attr_s, re.IGNORECASE)
                rs_m = re.search(r'rowspan\s*=\s*["\']?(\d+)', attr_s, re.IGNORECASE)
                attrs: list[tuple[str, str]] = []
                if cs_m and int(cs_m.group(1)) > 1:
                    attrs.append(("colspan", cs_m.group(1)))
                if rs_m and int(rs_m.group(1)) > 1:
                    attrs.append(("rowspan", rs_m.group(1)))
                txt = "" if structure_only else " ".join(re.sub(r"<[^>]+>", " ", td_m.group(3)).split()).lower()
                tr_node.children.append(_HTMLTreeNode("td", tuple(attrs), txt))
            if tr_node.children:
                tbody.children.append(tr_node)
        return root

    if hasattr(table_obj, "rows") and hasattr(table_obj, "cells"):
        rows = getattr(table_obj, "rows") or []
        cell_map = {(c.row, c.col): c for c in (getattr(table_obj, "cells") or [])}
        covered: set[tuple[int, int]] = set()
        for r_i, row in enumerate(rows):
            tr_node = _HTMLTreeNode("tr")
            for c_i, val in enumerate(row):
                if (r_i, c_i) in covered:
                    continue
                cell = cell_map.get((r_i, c_i))
                cs = int(getattr(cell, "colspan", 1) or 1) if cell else 1
                rs = int(getattr(cell, "rowspan", 1) or 1) if cell else 1
                for rr in range(r_i, r_i + rs):
                    for cc in range(c_i, c_i + cs):
                        if (rr, cc) != (r_i, c_i):
                            covered.add((rr, cc))
                attrs_t: list[tuple[str, str]] = []
                if cs > 1:
                    attrs_t.append(("colspan", str(cs)))
                if rs > 1:
                    attrs_t.append(("rowspan", str(rs)))
                txt = "" if structure_only else " ".join(str(val or "").split()).lower()
                tr_node.children.append(_HTMLTreeNode("td", tuple(attrs_t), txt))
            tbody.children.append(tr_node)
        return root

    for row in _normalize_table_rows(table_obj):
        tr_node = _HTMLTreeNode("tr")
        for cell in row:
            tr_node.children.append(_HTMLTreeNode("td", (), "" if structure_only else cell))
        tbody.children.append(tr_node)
    return root


def _postorder_tree(root: _HTMLTreeNode) -> tuple[list[_HTMLTreeNode], list[int]]:
    nodes: list[_HTMLTreeNode] = []
    lmds: list[int] = []

    def _walk(node: _HTMLTreeNode) -> int:
        if not node.children:
            idx = len(nodes)
            nodes.append(node)
            lmds.append(idx)
            return idx
        first_lmd = _walk(node.children[0])
        for ch in node.children[1:]:
            _walk(ch)
        nodes.append(node)
        lmds.append(first_lmd)
        return first_lmd

    _walk(root)
    return nodes, lmds


def _html_node_cost(a: _HTMLTreeNode, b: _HTMLTreeNode, cell_cache: dict[tuple[str, str], float]) -> float:
    if a.tag != b.tag:
        return 1.0
    if a.attrs != b.attrs:
        return 1.0
    if a.tag == "td" and (a.text or b.text):
        return _cell_edit_cost(a.text, b.text, cell_cache)
    return 0.0


def table_html_teds(
    pred_table: Any,
    ref_table: Any,
    *,
    structure_only: bool = False,
) -> float:
    """Compute exact Zhang-Shasha HTML-tree TEDS (table -> tbody -> tr -> td[colspan,rowspan])."""
    t1 = _build_html_table_tree(pred_table, structure_only=structure_only)
    t2 = _build_html_table_tree(ref_table, structure_only=structure_only)
    n1, lmd1 = _postorder_tree(t1)
    n2, lmd2 = _postorder_tree(t2)
    m, n = len(n1), len(n2)
    if m <= 2 and n <= 2:
        return 1.0
    if m <= 2 or n <= 2:
        return 0.0

    def _keyroots(lmds: list[int]) -> list[int]:
        seen: set[int] = set()
        kr: list[int] = []
        for idx in range(len(lmds) - 1, -1, -1):
            if lmds[idx] not in seen:
                seen.add(lmds[idx])
                kr.append(idx)
        kr.reverse()
        return kr

    kr1 = _keyroots(lmd1)
    kr2 = _keyroots(lmd2)
    td = [[0.0] * (n + 1) for _ in range(m + 1)]
    cell_cache: dict[tuple[str, str], float] = {}

    for i in kr1:
        for j in kr2:
            li, lj = lmd1[i], lmd2[j]
            rows_fd = i - li + 2
            cols_fd = j - lj + 2
            fd = [[0.0] * cols_fd for _ in range(rows_fd)]
            for di in range(1, rows_fd):
                fd[di][0] = fd[di - 1][0] + 1.0
            for dj in range(1, cols_fd):
                fd[0][dj] = fd[0][dj - 1] + 1.0
            for di in range(1, rows_fd):
                pi = li + di - 1
                for dj in range(1, cols_fd):
                    pj = lj + dj - 1
                    if lmd1[pi] == li and lmd2[pj] == lj:
                        cost = _html_node_cost(n1[pi], n2[pj], cell_cache)
                        fd[di][dj] = min(
                            fd[di - 1][dj] + 1.0,
                            fd[di][dj - 1] + 1.0,
                            fd[di - 1][dj - 1] + cost,
                        )
                        td[pi + 1][pj + 1] = fd[di][dj]
                    else:
                        pi_l = lmd1[pi] - li
                        pj_l = lmd2[pj] - lj
                        fd[di][dj] = min(
                            fd[di - 1][dj] + 1.0,
                            fd[di][dj - 1] + 1.0,
                            fd[pi_l][pj_l] + td[pi + 1][pj + 1],
                        )

    dist = td[m][n]
    return max(0.0, min(1.0, 1.0 - dist / max(m, n)))


def tables_macro_html_teds(
    pred_tables: Sequence[Any],
    ref_tables: Sequence[Any],
    *,
    structure_only: bool = False,
) -> float:
    """Compute 1-to-1 optimal-matched macro HTML-tree TEDS across predicted and reference tables."""
    p_count = len(pred_tables)
    r_count = len(ref_tables)
    if p_count == 0 and r_count == 0:
        return 1.0
    if p_count == 0 or r_count == 0:
        return 0.0
    score_matrix = [
        [table_html_teds(p_tbl, r_tbl, structure_only=structure_only) for r_tbl in ref_tables]
        for p_tbl in pred_tables
    ]
    matches = _max_weight_matching(score_matrix)
    matched = sum(score_matrix[i][j] for i, j in matches)
    return max(0.0, min(1.0, matched / max(p_count, r_count)))


def _canonicalize_unit(unit: str) -> str:
    u = unit.strip().translate(_UNIT_CHAR_MAP)
    # TeX / pdflatex siunitx \celsius renders degree as U+25E6 (white bullet)
    u = u.replace("\u25e6C", "°C").replace("\u25e6 C", "°C")
    u = u.replace("\u25e6F", "°F").replace("\u25e6 F", "°F")
    # Normalize braced/unbraced caret exponents and middle-dot spacing
    u = re.sub(r"\^\{(-?\d+)\}", r"^\1", u)
    u = u.replace("^2", "²").replace("^3", "³").replace("^-3", "⁻³").replace("^-2", "⁻²").replace("^-1", "⁻¹")
    u = re.sub(r"\s*·\s*", "·", u)
    u = re.sub(r"\s+", " ", u).strip()

    # Handle space- and dot-separated composite TeX/SI units BEFORE stripping spaces
    # so "m s⁻¹" is not conflated with "ms⁻¹".
    composite_spaced = (
        ("W·m⁻¹·K⁻¹", "W/mK"),
        ("W m⁻¹ K⁻¹", "W/mK"),
        ("W/(m·K)", "W/mK"),
        ("W/(m K)", "W/mK"),
        ("W/(m*K)", "W/mK"),
        ("W/(mK)", "W/mK"),
        ("W/m·K", "W/mK"),
        ("m·s⁻²", "m/s²"),
        ("m s⁻²", "m/s²"),
        ("m/s^2", "m/s²"),
        ("m*s^-2", "m/s²"),
        ("m·s⁻¹", "m/s"),
        ("m s⁻¹", "m/s"),
        ("kJ·mol⁻¹", "kJ/mol"),
        ("kJ mol⁻¹", "kJ/mol"),
        ("J·mol⁻¹", "J/mol"),
        ("J mol⁻¹", "J/mol"),
        ("J·kg⁻¹·K⁻¹", "J/(kg·K)"),
        ("J kg⁻¹ K⁻¹", "J/(kg·K)"),
        ("J/(kg K)", "J/(kg·K)"),
        ("mAh·g⁻¹", "mAh/g"),
        ("mAh g⁻¹", "mAh/g"),
        ("F·g⁻¹", "F/g"),
        ("F g⁻¹", "F/g"),
        ("mA·cm⁻²", "mA/cm²"),
        ("mA cm⁻²", "mA/cm²"),
        ("mV·s⁻¹", "mV/s"),
        ("mV s⁻¹", "mV/s"),
        ("mg·kg⁻¹", "mg/kg"),
        ("mg kg⁻¹", "mg/kg"),
        ("mL·min⁻¹", "mL/min"),
        ("mL min⁻¹", "mL/min"),
        ("g·cm⁻³", "g/cm³"),
        ("g cm⁻³", "g/cm³"),
        ("kg·m⁻³", "kg/m³"),
        ("kg m⁻³", "kg/m³"),
        ("µΩ·cm", "µΩ·cm"),
        ("µΩ cm", "µΩ·cm"),
        ("uΩ·cm", "µΩ·cm"),
        ("uΩ cm", "µΩ·cm"),
    )
    for src, dst in composite_spaced:
        if u == src:
            u = dst
            break

    u = re.sub(r"\s+", "", u)
    u = u.replace("m/s^2", "m/s²").replace("m·s⁻²", "m/s²").replace("m*s^-2", "m/s²")
    u = (
        u.replace("W/(m·K)", "W/mK")
        .replace("W/(m*K)", "W/mK")
        .replace("W/(mK)", "W/mK")
        .replace("W/m·K", "W/mK")
        .replace("W·m⁻¹·K⁻¹", "W/mK")
        .replace("Wm⁻¹K⁻¹", "W/mK")
    )
    u = _U_MICRO_PREFIX_RE.sub("µ", u)
    # Fall back to algebraic compositional unit canonicalization for remaining compound strings
    # so equivalent forms like "MW/(m²·K)" and "MW·m⁻²·K⁻¹" compare equal.
    if not any(u == dst for _, dst in composite_spaced) and any(
        sep in u for sep in ("/", "·", "*", "⁻¹", "⁻²", "⁻³", "^")
    ):
        try:
            from ..metrology.units import parse_compound_unit

            parsed = parse_compound_unit(u)
            if parsed is not None:
                return f"{parsed.exponents}@{parsed.scale_to_si:.12g}+{parsed.offset_to_si:.12g}"
        except Exception:
            pass
    return u


def _parse_numeric_token(raw_num: str) -> float | None:
    if re.fullmatch(r"-?\d{1,3}(?:,\d{3})+", raw_num):
        cleaned = raw_num.replace(",", "")
    elif "," in raw_num and "." not in raw_num:
        cleaned = raw_num.replace(",", ".")
    else:
        cleaned = raw_num.replace(",", "")
    try:
        return float(cleaned)
    except ValueError:
        return None


def _parse_si_quantities_fallback(text: str) -> list[tuple[float, str]]:
    out: list[tuple[float, str]] = []
    for m in _FALLBACK_SI_RE.finditer(text):
        num_str = m.group("num")
        space = m.group("space")
        unit = m.group("unit")

        # Guard label references like "Section 2A" or "Table 1T".
        prefix = text[max(0, m.start() - 24):m.start()]
        if not space and len(unit) == 1 and unit.isalpha() and _LABEL_PREFIX_RE.search(prefix):
            continue

        # Guard decades like "2020s" / "1990s".
        if not space and unit == "s" and re.fullmatch(r"(?:19|20)\d{2}", num_str):
            continue

        # Guard resolution tags like "4K video" / "8K display".
        if not space and unit == "K" and num_str in {"2", "4", "8", "16"}:
            suffix = text[m.end():m.end() + 24].lstrip().lower()
            if suffix.startswith(("video", "tv", "display", "monitor", "screen", "uhd")):
                continue

        val = _parse_numeric_token(num_str)
        if val is not None:
            out.append((val, _canonicalize_unit(unit)))
    return out


def _extract_si_pairs(pred_md: str) -> list[tuple[float, str]]:
    cleaned = _strip_syntax_keep_lines(pred_md)
    try:
        from superextract.normalize.si import extract_si_quantities  # type: ignore[attr-defined]
    except (ImportError, AttributeError):
        return _parse_si_quantities_fallback(cleaned)

    quantities = extract_si_quantities(cleaned)
    out: list[tuple[float, str]] = []
    for q in quantities:
        if isinstance(q, dict):
            val = float(q["value"])
            unit = _canonicalize_unit(str(q["unit"]))
        else:
            val = float(q.value)
            unit = _canonicalize_unit(str(q.unit))
        out.append((val, unit))
    return out


def _extract_quantity_tuple(item: Any) -> tuple[float, str]:
    """Extract ``(value, canonical_unit)`` from an SIQuantity, dict, or 2-sequence."""
    if isinstance(item, dict):
        raw_val = item.get("value")
        if raw_val is None and item.get("range_min") is not None and item.get("range_max") is not None:
            val = 0.5 * (float(item["range_min"]) + float(item["range_max"]))
        else:
            val = float(raw_val)
        unit = _canonicalize_unit(str(item["unit"]))
        return val, unit
    if hasattr(item, "value") and hasattr(item, "unit"):
        raw_val = item.value
        if raw_val is None and getattr(item, "range_min", None) is not None and getattr(item, "range_max", None) is not None:
            val = 0.5 * (float(item.range_min) + float(item.range_max))
        else:
            val = float(raw_val)
        unit = _canonicalize_unit(str(item.unit))
        return val, unit
    val = float(item[0])
    unit = _canonicalize_unit(str(item[1]))
    return val, unit


def _normalize_ref_quantities(
    ref_quantities: Sequence[dict[str, Any] | tuple[float, str] | list[Any]],
) -> list[tuple[float, str]]:
    return [_extract_quantity_tuple(item) for item in ref_quantities]


def _normalize_pred_quantities(pred_quantities: Sequence[Any]) -> list[tuple[float, str]]:
    return [_extract_quantity_tuple(item) for item in pred_quantities]


def si_quantity_f1(
    pred_md: str,
    ref_quantities: Sequence[dict[str, Any] | tuple[float, str] | list[Any]],
    negative_controls: Sequence[str] | None = None,
    pred_quantities: Sequence[Any] | None = None,
) -> dict[str, float]:
    """Evaluate extracted ``(value, unit)`` SI pairs and negative-control preservation.

    When ``pred_quantities`` is provided (not ``None``), pairs are extracted
    directly from those structured quantities (e.g., ``SIQuantity`` objects
    including header-inherited table quantities, ranges, and uncertainties);
    otherwise pairs are parsed from ``pred_md``.
    """
    if pred_quantities is not None:
        pred_pairs = _normalize_pred_quantities(pred_quantities)
    else:
        pred_pairs = _extract_si_pairs(pred_md)
    ref_pairs = _normalize_ref_quantities(ref_quantities)

    if not pred_pairs and not ref_pairs:
        precision = recall = f1 = 1.0
    elif not pred_pairs or not ref_pairs:
        precision = recall = f1 = 0.0
    else:
        used_pred: set[int] = set()
        tp = 0
        for rv, ru in ref_pairs:
            for idx, (pv, pu) in enumerate(pred_pairs):
                if idx in used_pred:
                    continue
                if pu == ru and math.isclose(pv, rv, rel_tol=1e-4, abs_tol=1e-4):
                    used_pred.add(idx)
                    tp += 1
                    break
        precision = tp / len(pred_pairs)
        recall = tp / len(ref_pairs)
        f1 = (2.0 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0

    if not negative_controls:
        neg_rate = 1.0
    else:
        pred_h = re.sub(r"[ \t\u00a0]+", " ", pred_md)
        hits = 0
        for ctrl in negative_controls:
            ctrl_h = re.sub(r"[ \t\u00a0]+", " ", ctrl).strip()
            if ctrl_h and ctrl_h in pred_h:
                hits += 1
        neg_rate = hits / len(negative_controls)

    return {
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "negative_preservation_rate": neg_rate,
    }


def evaluate_document(
    pred_md: str,
    pred_tables: Sequence[Sequence[Sequence[str | None]]],
    ground_truth: dict[str, Any],
    pred_quantities: Sequence[Any] | None = None,
) -> dict[str, Any]:
    """Aggregate all honest scientific extraction metrics for a single document."""
    ref_text = str(ground_truth.get("reference_text", ""))
    anchors = list(ground_truth.get("ordered_anchors", []))
    ref_headings = list(ground_truth.get("headings", []))
    ref_tables = list(ground_truth.get("tables", []))
    ref_quantities = list(ground_truth.get("si_quantities", []))
    neg_controls = list(ground_truth.get("negative_controls", []))
    expected_hf = list(ground_truth.get("expected_headers_footers", []))

    edit_sim = normalized_edit_similarity(pred_md, ref_text)
    cer = max(0.0, min(1.0, 1.0 - edit_sim))
    lev_cer = exact_levenshtein_cer(pred_md, ref_text)
    tok = token_f1(pred_md, ref_text)
    tau = reading_order_tau(pred_md, anchors)
    tau_v2 = reading_order_tau_v2(pred_md, anchors)
    coverage = anchor_coverage(pred_md, anchors)
    head = heading_ast_f1(pred_md, ref_headings)
    tbl = table_structural_f1(pred_tables, ref_tables)
    teds = tables_macro_teds(pred_tables, ref_tables)
    si = si_quantity_f1(
        pred_md,
        ref_quantities,
        negative_controls=neg_controls,
        pred_quantities=pred_quantities,
    )

    if expected_hf:
        stripped_lower = strip_markdown_artifacts(pred_md).lower()
        leaks = sum(1 for hf in expected_hf if strip_markdown_artifacts(hf).lower() in stripped_lower)
        hf_leak_rate: float | None = leaks / len(expected_hf)
    else:
        hf_leak_rate = None

    return {
        "doc_id": ground_truth.get("doc_id", ""),
        "normalized_edit_similarity": edit_sim,
        "char_error_rate": cer,
        "levenshtein_cer": lev_cer,
        "token_precision": tok["precision"],
        "token_recall": tok["recall"],
        "token_f1": tok["f1"],
        "reading_order_tau": tau,
        "reading_order_tau_v2": tau_v2,
        "anchor_coverage": coverage,
        "heading_precision": head["precision"],
        "heading_recall": head["recall"],
        "heading_f1": head["f1"],
        "heading_level_accuracy": head["level_accuracy"],
        "table_precision": tbl["precision"],
        "table_recall": tbl["recall"],
        "table_f1": tbl["f1"],
        "table_teds": teds,
        "table_exact_dim_rate": tbl["exact_dim_rate"],
        "si_precision": si["precision"],
        "si_recall": si["recall"],
        "si_f1": si["f1"],
        "negative_preservation_rate": si["negative_preservation_rate"],
        "header_footer_leak_rate": hf_leak_rate,
        "raw_char_count": len(pred_md),
        "stripped_char_count": len(strip_markdown_artifacts(pred_md)),
        "pred_table_count": len(pred_tables),
    }


def expected_calibration_error(
    confidences: Sequence[float],
    correctness: Sequence[bool | int | float],
    n_bins: int = 10,
) -> float:
    """Compute Expected Calibration Error (ECE) in ``[0.0, 1.0]`` over uniform bins."""
    if n_bins <= 0:
        raise ValueError(f"n_bins must be positive, got {n_bins}")
    if len(confidences) != len(correctness):
        raise ValueError(
            f"confidences and correctness must have equal length ({len(confidences)} != {len(correctness)})"
        )
    n = len(confidences)
    if n == 0:
        return 0.0

    bin_conf_sums = [0.0] * n_bins
    bin_acc_sums = [0.0] * n_bins
    bin_counts = [0] * n_bins

    for raw_conf, raw_corr in zip(confidences, correctness):
        conf = float(raw_conf)
        if not math.isfinite(conf):
            conf = 0.0
        conf = max(0.0, min(1.0, conf))

        corr = float(raw_corr)
        if not math.isfinite(corr):
            corr = 0.0
        corr = max(0.0, min(1.0, corr))

        bin_idx = min(n_bins - 1, int(conf * n_bins))
        bin_conf_sums[bin_idx] += conf
        bin_acc_sums[bin_idx] += corr
        bin_counts[bin_idx] += 1

    ece = 0.0
    for b in range(n_bins):
        cnt = bin_counts[b]
        if cnt > 0:
            mean_acc = bin_acc_sums[b] / cnt
            mean_conf = bin_conf_sums[b] / cnt
            ece += (cnt / n) * abs(mean_acc - mean_conf)
    return max(0.0, min(1.0, float(ece)))


_REL_SUB_SUP_TRANS = str.maketrans("₀₁₂₃₄₅₆₇₈₉⁰¹²³⁴⁵⁶⁷⁸⁹", "01234567890123456789")


def _norm_rel_tokens(text: Any) -> list[str]:
    if text is None:
        return []
    s = strip_markdown_artifacts(str(text)).translate(_REL_SUB_SUP_TRANS).lower()
    s = re.sub(r"[^a-z0-9]+", " ", s)
    return [t for t in s.split() if t]


def _rel_field_similarity(pred_toks: list[str], gt_toks: list[str]) -> float:
    """Return positive match weight iff non-empty token sets satisfy containment or Jaccard >= 0.5."""
    if not pred_toks or not gt_toks:
        return 0.0
    p_set = set(pred_toks)
    r_set = set(gt_toks)
    inter = len(p_set & r_set)
    if inter == 0:
        return 0.0
    union = len(p_set | r_set)
    jaccard = inter / union
    is_containment = p_set.issubset(r_set) or r_set.issubset(p_set)
    if not is_containment and jaccard < 0.5:
        return 0.0
    score = max(jaccard, 0.5 if is_containment else 0.0)
    if pred_toks == gt_toks:
        score = 1.0 + 1e-4
    return score


def _extract_relational_record(item: Any) -> tuple[list[str], list[str], float, str] | None:
    if isinstance(item, dict):
        ent = _norm_rel_tokens(item.get("entity"))
        prop = _norm_rel_tokens(item.get("property_name"))
        raw_val = item.get("value")
        if raw_val is None and item.get("range_min") is not None and item.get("range_max") is not None:
            val = 0.5 * (float(item["range_min"]) + float(item["range_max"]))
        elif raw_val is not None:
            val = float(raw_val)
        else:
            return None
        unit = _canonicalize_unit(str(item.get("unit", "")))
        return (ent, prop, val, unit)

    ent = _norm_rel_tokens(getattr(item, "entity", None))
    prop = _norm_rel_tokens(getattr(item, "property_name", None))
    raw_val = getattr(item, "value", None)
    if raw_val is None:
        rmin = getattr(item, "range_min", None)
        rmax = getattr(item, "range_max", None)
        if rmin is not None and rmax is not None:
            val = 0.5 * (float(rmin) + float(rmax))
        else:
            return None
    else:
        val = float(raw_val)
    unit = _canonicalize_unit(str(getattr(item, "unit", "")))
    return (ent, prop, val, unit)


def relational_measurement_f1(
    predicted: Sequence[dict[str, Any] | Any],
    ground_truth: Sequence[dict[str, Any]],
) -> dict[str, float]:
    """Compute strict 1-to-1 optimal-matched relational F1 over ``(entity, property_name, value, unit)``."""
    pred_records = [r for r in (_extract_relational_record(p) for p in predicted) if r is not None]
    gt_records = [r for r in (_extract_relational_record(g) for g in ground_truth) if r is not None]

    n_pred = max(len(predicted), len(pred_records))
    n_gt = max(len(ground_truth), len(gt_records))

    if n_pred == 0 and n_gt == 0:
        return {"f1": 1.0, "precision": 1.0, "recall": 1.0, "value_unit_f1": 1.0}
    if n_pred == 0 or n_gt == 0 or not pred_records or not gt_records:
        return {"f1": 0.0, "precision": 0.0, "recall": 0.0, "value_unit_f1": 0.0}

    rel_weights: list[list[float]] = []
    vu_weights: list[list[float]] = []
    for p_ent, p_prop, p_val, p_unit in pred_records:
        rel_row: list[float] = []
        vu_row: list[float] = []
        for g_ent, g_prop, g_val, g_unit in gt_records:
            vu_ok = (p_unit == g_unit) and math.isclose(p_val, g_val, rel_tol=1e-3, abs_tol=1e-9)
            vu_row.append(1.0 if vu_ok else 0.0)
            if not vu_ok:
                rel_row.append(0.0)
                continue
            ent_sim = _rel_field_similarity(p_ent, g_ent)
            prop_sim = _rel_field_similarity(p_prop, g_prop)
            if ent_sim > 0.0 and prop_sim > 0.0:
                rel_row.append(0.5 * ent_sim + 0.5 * prop_sim)
            else:
                rel_row.append(0.0)
        rel_weights.append(rel_row)
        vu_weights.append(vu_row)

    rel_matches = _max_weight_matching(rel_weights)
    tp_rel = sum(1 for i, j in rel_matches if rel_weights[i][j] > 0.0)
    precision = tp_rel / n_pred
    recall = tp_rel / n_gt
    f1 = (2.0 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0

    vu_matches = _max_weight_matching(vu_weights)
    tp_vu = sum(1 for i, j in vu_matches if vu_weights[i][j] > 0.0)
    vu_p = tp_vu / n_pred
    vu_r = tp_vu / n_gt
    value_unit_f1 = (2.0 * vu_p * vu_r / (vu_p + vu_r)) if (vu_p + vu_r) > 0 else 0.0

    return {
        "f1": f1,
        "precision": precision,
        "recall": recall,
        "value_unit_f1": value_unit_f1,
    }


def _expand_citation_marker(raw: Any) -> list[str]:
    """Normalize a citation marker string (or CitationLink/dict) into atomic canonical markers."""
    if raw is None:
        return []
    if isinstance(raw, dict):
        text = str(raw.get("marker", "")).strip()
    elif hasattr(raw, "marker"):
        text = str(getattr(raw, "marker", "")).strip()
    else:
        text = str(raw).strip()
    if not text:
        return []

    text = text.replace("\u2013", "-").replace("\u2014", "-").replace("\u2212", "-")
    text = re.sub(r"\s+", " ", text).strip()

    inner = text
    had_brackets = False
    if (inner.startswith("[") and inner.endswith("]")) or (inner.startswith("(") and inner.endswith(")")):
        had_brackets = True
        inner = inner[1:-1].strip()
    if not inner:
        return []

    parts = [p.strip() for p in re.split(r"[,;]", inner) if p.strip()]
    if parts and all(re.fullmatch(r"\d+(?:\s*-\s*\d+)?", p) for p in parts):
        out: list[str] = []
        for p in parts:
            if "-" in p:
                a_s, b_s = [x.strip() for x in p.split("-", 1)]
                a, b = int(a_s), int(b_s)
                if 0 < b - a <= 25:
                    out.extend(f"[{k}]" for k in range(a, b + 1))
                else:
                    out.append(f"[{a}-{b}]")
            else:
                out.append(f"[{int(p)}]")
        return out

    semi_parts = [p.strip() for p in inner.split(";") if p.strip()]
    out_markers: list[str] = []
    for part in semi_parts:
        norm = part.lower()
        norm = re.sub(r"\s*&\s*", " and ", norm)
        norm = re.sub(r"\bet\s+al\.?", "et al.", norm)
        norm = re.sub(r"\(\s*((?:19|20)\d{2}[a-z]?)\s*\)", r", \1", norm)
        norm = re.sub(r"(?:,\s*|\s+)((?:19|20)\d{2}[a-z]?)\b", r", \1", norm)
        norm = re.sub(r"\s*,\s*", ", ", norm)
        norm = re.sub(r"\s+", " ", norm).strip(" ,")
        if norm:
            if had_brackets or re.search(r"\b(?:19|20)\d{2}[a-z]?\b", norm):
                out_markers.append(f"({norm})")
            else:
                out_markers.append(norm)
    return out_markers


def citation_link_f1(
    predicted_markers: Sequence[str],
    gt_markers: Sequence[str],
) -> dict[str, float]:
    """Compute normalized multiset precision, recall, and F1 over citation markers."""
    pred_norm = [m for raw in predicted_markers for m in _expand_citation_marker(raw)]
    gt_norm = [m for raw in gt_markers for m in _expand_citation_marker(raw)]

    if not pred_norm and not gt_norm:
        return {"precision": 1.0, "recall": 1.0, "f1": 1.0}
    if not pred_norm or not gt_norm:
        return {"precision": 0.0, "recall": 0.0, "f1": 0.0}

    pred_counts = Counter(pred_norm)
    gt_counts = Counter(gt_norm)
    tp = sum((pred_counts & gt_counts).values())
    precision = tp / len(pred_norm)
    recall = tp / len(gt_norm)
    f1 = (2.0 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    return {"precision": precision, "recall": recall, "f1": f1}


def _is_valid_nondegenerate_bbox(bbox: Any) -> bool:
    if not isinstance(bbox, (tuple, list)) or len(bbox) != 4:
        return False
    try:
        x0, y0, x1, y1 = float(bbox[0]), float(bbox[1]), float(bbox[2]), float(bbox[3])
    except (TypeError, ValueError):
        return False
    if not (math.isfinite(x0) and math.isfinite(y0) and math.isfinite(x1) and math.isfinite(y1)):
        return False
    return x1 > x0 and y1 > y0


def provenance_coverage(items: Sequence[Any]) -> dict[str, float]:
    """Compute fraction of items with valid ``page >= 1`` and valid non-degenerate 4-tuple ``bbox``."""
    if not items:
        return {"page_coverage": 0.0, "bbox_coverage": 0.0}

    valid_pages = 0
    valid_bboxes = 0
    for item in items:
        page = item.get("page") if isinstance(item, dict) else getattr(item, "page", None)
        if isinstance(page, int) and not isinstance(page, bool) and page >= 1:
            valid_pages += 1
        bbox = item.get("bbox") if isinstance(item, dict) else getattr(item, "bbox", None)
        if _is_valid_nondegenerate_bbox(bbox):
            valid_bboxes += 1

    total = len(items)
    return {
        "page_coverage": valid_pages / total,
        "bbox_coverage": valid_bboxes / total,
    }
