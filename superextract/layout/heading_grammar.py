"""Self-supervised document heading-style clustering from semantic section anchors."""

from __future__ import annotations

import re
from typing import Any, Sequence

_SEMANTIC_ANCHOR_RE = re.compile(
    r"^(?:"
    r"(?:\d+(?:\.\d+){0,2}\.?\s+[A-Z][A-Za-z0-9\-/&(),:\s]{2,80})"
    r"|(?:[IVX]{1,4}\.\s+[A-Z][A-Za-z0-9\-/&(),:\s]{2,80})"
    r"|(?:abstract|introduction|background|materials?\s+and\s+methods?|methods?|experimental(?:\s+section)?|"
    r"methodology|results?(?:\s+and\s+discussion)?|discussion|conclusions?|references|acknowledg(?:e)?ments?|"
    r"funding|data\s+availability|author\s+contributions|supporting\s+information|associated\s+content|"
    r"author\s+information|conflicts?\s+of\s+interest|competing\s+interests|supplementary\s+(?:information|material)|"
    r"abbreviations|nomenclature|ethics\s+statement)"
    r")$",
    re.IGNORECASE,
)
_SUBSECTION_NUM_RE = re.compile(r"^\d+\.\d+(?:\.\d+)?\.?\s+")
_DECORATIVE_BULLET_RE = re.compile(r"^[\u25A0\u25AA\u25CF\u25C6\u2022\u00A7\u25B8\u25B6\u25FC■▪•◆§]+\s*")
_PUBLISHER_BADGE_RE = re.compile(
    r"^(?:OPEN(?:\s+ACCESS)?|ACCESS|ARTICLE|PAPER|LETTER|COMMUNICATION|REVIEW|ORIGINAL\s+RESEARCH|RESEARCH\s+ARTICLE)$",
    re.IGNORECASE,
)


def _block_dom_color(blk: Any) -> int:
    meta = getattr(blk, "metadata", None) or {}
    raw_sp = meta.get("raw_spans") or ()
    if not raw_sp:
        return 0
    counts: dict[int, int] = {}
    for sp in raw_sp:
        txt = str(sp.get("text", "") or "").strip()
        if not txt:
            continue
        col = int(sp.get("color", 0) or 0)
        counts[col] = counts.get(col, 0) + len(txt)
    return max(counts, key=lambda c: counts[c]) if counts else 0


def _block_style_signature(blk: Any) -> tuple[str, float, bool] | None:
    fam = str(getattr(blk, "dom_font", "") or "").strip()
    if not fam:
        return None
    sz = round(float(getattr(blk, "dom_size", 0.0) or 0.0), 1)
    if sz <= 0.0:
        return None
    is_bold = bool(getattr(blk, "is_bold", False))
    return (fam, sz, is_bold)


def learn_document_heading_styles(
    pass1_data: Sequence[tuple[int, float, float, list[Any], list[Any], bool]],
    body_font_size: float,
    body_font_family: str,
) -> dict[tuple[str, float, bool], int]:
    """Learn heading style signatures from semantic section anchors + chromatic ink contrast."""
    style_votes: dict[tuple[str, float, bool], list[int]] = {}
    body_fam = str(body_font_family or "").strip()

    # Estimate dominant body text color across non-OCR pages
    color_counts: dict[int, int] = {}
    for _, _, _, blocks, _, needs_ocr in pass1_data:
        if needs_ocr:
            continue
        for blk in blocks:
            txt_len = len(str(getattr(blk, "text", "") or "").strip())
            if txt_len >= 40:
                c = _block_dom_color(blk)
                color_counts[c] = color_counts.get(c, 0) + txt_len
    body_color = max(color_counts, key=lambda c: color_counts[c]) if color_counts else 0

    for page_idx, p_width, p_height, blocks, _, needs_ocr in pass1_data:
        if needs_ocr:
            continue
        for blk in blocks:
            meta = getattr(blk, "metadata", {}) or {}
            if meta.get("is_vertical"):
                continue
            bx0, by0, bx1, by1 = blk.bbox
            if by1 < 0.07 * p_height or by0 > 0.92 * p_height:
                continue
            lines = getattr(blk, "lines", ()) or ()
            if len(lines) > 2:
                continue
            txt = " ".join(str(getattr(blk, "text", "") or "").split()).strip()
            txt_clean = _DECORATIVE_BULLET_RE.sub("", txt).strip()
            if (
                not txt_clean
                or len(txt_clean) > 95
                or len(txt_clean.split()) > 12
                or txt_clean.endswith(".")
                or _PUBLISHER_BADGE_RE.match(txt_clean)
            ):
                continue
            if not _SEMANTIC_ANCHOR_RE.match(txt_clean):
                continue

            sig = _block_style_signature(blk)
            if sig is None:
                continue
            fam, sz, is_bold = sig
            is_italic = bool(getattr(blk, "is_italic", False))
            is_colored = _block_dom_color(blk) != body_color
            # Never learn plain unbolded, uncolored body font as a heading style
            if (
                fam == body_fam
                and abs(sz - body_font_size) <= 0.6
                and not is_bold
                and not is_colored
            ):
                continue

            level = 3 if (_SUBSECTION_NUM_RE.match(txt_clean) or (is_italic and not is_bold and sz <= body_font_size + 0.5)) else 2
            style_votes.setdefault(sig, []).append(level)
            style_votes.setdefault(sig, []).append(level)

    learned: dict[tuple[str, float, bool], int] = {}
    for sig, levels in style_votes.items():
        if not levels:
            continue
        # Majority vote on level (prefer level 2 on tie)
        cnt2 = sum(1 for lv in levels if lv == 2)
        cnt3 = sum(1 for lv in levels if lv == 3)
        learned[sig] = 3 if cnt3 > cnt2 else 2
    return learned


__all__ = ["learn_document_heading_styles"]
