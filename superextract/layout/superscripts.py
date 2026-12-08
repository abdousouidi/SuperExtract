"""Superscript-preserving word re-encoding for word-level extraction paths.

PyMuPDF marks superscript spans with ``flags & 1`` on ``get_text("dict")``
output, but the ``get_text("words")`` API drops that signal. Table engines
that join raw words therefore flatten raised exponents into ordinary digits
(``1.0 · 10`` + ``20`` -> ``"1.0 · 1020"``), which corrupts scientific values
for downstream consumers. This module builds a per-page superscript-span map
from the span dict and re-encodes affected words with Unicode superscript
characters, mirroring ``typography._SUP_TRANS`` used on the prose path.

Zero model load, negligible memory (a short list of small tuples per page,
freed after use), and no fabricated characters: only characters present in
the source word are translated.
"""

from __future__ import annotations

from typing import Any

# Mirrors typography._SUP_TRANS: ASCII digit/sign -> Unicode superscript.
_SUP_CHAR_TRANS = str.maketrans("+-−0123456789", "⁺⁻⁻⁰¹²³⁴⁵⁶⁷⁸⁹")

# Reject absurdly long flagged spans (renderer mis-flags); exponents and
# footnote markers are short by nature.
_MAX_SUP_SPAN_CHARS = 12

# Fraction of a word's area that must overlap a superscript span before the
# word is treated as fully superscript text.
_MIN_OVERLAP_FRAC = 0.55

# PyMuPDF's words API often fuses a normal-size token with its raised
# exponent into one word ("10" + "20" -> "1020"); the superscript span then
# covers only the word's tail (typically ~0.25-0.40 of the word area). When
# the word text ends exactly with the flagged span text, rewrite only that
# suffix. The endswith guard makes this precise: no match, no rewrite.
_MIN_SUFFIX_OVERLAP_FRAC = 0.05


def build_superscript_span_map(
    page: Any = None,
    page_dict: dict[str, Any] | None = None,
) -> list[tuple[tuple[float, float, float, float], str]]:
    """Collect ``(bbox, text)`` for spans PyMuPDF flags as superscript."""
    if page_dict is None:
        if page is None:
            return []
        try:
            page_dict = page.get_text("dict") or {}
        except Exception:  # noqa: BLE001 - defensive: any dict failure must not break extraction
            return []
    out: list[tuple[tuple[float, float, float, float], str]] = []
    for blk in page_dict.get("blocks", []):
        if blk.get("type") != 0:
            continue
        for ln in blk.get("lines", []):
            for sp in ln.get("spans", []):
                txt = str(sp.get("text") or "").strip()
                if not txt or len(txt) > _MAX_SUP_SPAN_CHARS:
                    continue
                if not (int(sp.get("flags", 0) or 0) & 1):
                    continue
                bbox = sp.get("bbox")
                if not bbox or len(bbox) < 4:
                    continue
                sb = (float(bbox[0]), float(bbox[1]), float(bbox[2]), float(bbox[3]))
                if sb[2] <= sb[0] or sb[3] <= sb[1]:
                    continue
                out.append((sb, txt))
    return out


def _sup_overlap_frac(
    wbbox: tuple[float, float, float, float],
    sbbox: tuple[float, float, float, float],
) -> float:
    ix0 = max(wbbox[0], sbbox[0])
    iy0 = max(wbbox[1], sbbox[1])
    ix1 = min(wbbox[2], sbbox[2])
    iy1 = min(wbbox[3], sbbox[3])
    if ix1 <= ix0 or iy1 <= iy0:
        return 0.0
    inter = (ix1 - ix0) * (iy1 - iy0)
    warea = max(1e-9, (wbbox[2] - wbbox[0]) * (wbbox[3] - wbbox[1]))
    return inter / warea


def reencode_words_with_superscripts(
    words: list[Any],
    sup_map: list[tuple[tuple[float, float, float, float], str]],
) -> list[Any]:
    """Return ``words`` with words inside superscript spans re-encoded.

    Word tuples follow the PyMuPDF ``get_text("words")`` layout
    ``(x0, y0, x1, y1, text, ...)``; all fields other than the text are
    preserved unchanged. Words already containing superscript characters are
    left untouched (the translation table only maps ASCII, so the operation
    is naturally idempotent).
    """
    if not sup_map or not words:
        return words
    out: list[Any] = []
    for w in words:
        try:
            wb = (float(w[0]), float(w[1]), float(w[2]), float(w[3]))
            txt = str(w[4])
        except (TypeError, ValueError, IndexError):
            out.append(w)
            continue
        new_txt: str | None = None
        for sb, stxt in sup_map:
            frac = _sup_overlap_frac(wb, sb)
            if frac >= _MIN_OVERLAP_FRAC:
                # Word (almost) entirely inside a superscript span.
                new_txt = txt.translate(_SUP_CHAR_TRANS)
                break
            if frac >= _MIN_SUFFIX_OVERLAP_FRAC and stxt and txt.endswith(stxt) and len(txt) > len(stxt):
                # Fused word: normal-size prefix + raised exponent suffix
                # (e.g. word "1020" with sup span "20"). Rewrite the suffix only,
                # folding an immediately-preceding ASCII sign into the raised
                # exponent ("K-1" -> "K⁻¹", "10-5" -> "10⁻⁵"): renderers split
                # negative exponents across spans, and the flagged suffix proves
                # the exponent (with its sign) is raised.
                start = len(txt) - len(stxt)
                if start > 0 and txt[start - 1] in "-−":
                    start -= 1
                new_txt = txt[:start] + txt[start:].translate(_SUP_CHAR_TRANS)
                break
        if new_txt is None:
            out.append(w)
        else:
            out.append((*w[:4], new_txt, *w[5:]))
    return out


def apply_superscripts_to_page_words(
    page: Any,
    words: list[Any],
    page_dict: dict[str, Any] | None = None,
) -> list[Any]:
    """Convenience wrapper: build the page map (reusing ``page_dict`` when the
    caller already fetched one) and re-encode ``words`` in a single call."""
    if not words:
        return words
    sup_map = build_superscript_span_map(page=page, page_dict=page_dict)
    if not sup_map:
        return words
    return reencode_words_with_superscripts(words, sup_map)


__all__ = [
    "apply_superscripts_to_page_words",
    "build_superscript_span_map",
    "reencode_words_with_superscripts",
]
