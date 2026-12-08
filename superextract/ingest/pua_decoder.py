"""Universal font-agnostic PUA ligature & legacy math-symbol auto-decoder.

Handles two pervasive PDF text-layer corruptions without any publisher-specific rules:
1. Embedded subset fonts that map standard ligatures (``fi``, ``fl``, ``ff``, ``ffi``, ``ffl``)
   to Unicode Private Use Area codepoints (``U+E000``–``U+F8FF``).
2. Legacy math-symbol font encodings that map ``=``, ``-``, ``+``, ``->`` to Latin-1
   characters (``¼``, ``À``, ``þ``, ``Æ``) in mathematical operator contexts.
"""

from __future__ import annotations

import re
from collections import Counter, defaultdict
from typing import Any, Sequence

from .cmap_audit import (
    _encoding_text,
    _font_object,
    _parse_differences,
    _parse_tounicode,
    _strip_subset,
)

_UNIT_BASE_NEXT_RE = re.compile(
    r"^(?:mol|m|g|l|L|A|V|W|S|F|s|Hz|bar|Pa|Gy|Sv|kat|rad|sr|eV|J|K|N|C|T|H|Wb|lx|lm)\b"
)
_SYMBOL_FONT_GLYPHS: dict[str, str] = {
    "mu": "µ",
    "mu1": "µ",
    "micro": "µ",
    "Omega": "Ω",
    "ohm": "Ω",
    "Delta": "Δ",
    "alpha": "α",
    "beta": "β",
    "gamma": "γ",
    "delta": "δ",
    "epsilon": "ε",
    "theta": "θ",
    "lambda": "λ",
    "sigma": "σ",
    "tau": "τ",
    "phi": "φ",
    "omega": "ω",
    "plusminus": "±",
    "multiply": "×",
    "minus": "−",
}
_FONT_GREEK_SPEC_RE = re.compile(r"(?:symbol|advps|mtsymbol|standardsym)", re.IGNORECASE)
_GLYPH_NAME_TO_TEXT: dict[str, str] = {
    "fi": "fi",
    "f_i": "fi",
    "fl": "fl",
    "f_l": "fl",
    "ff": "ff",
    "f_f": "ff",
    "ffi": "ffi",
    "f_f_i": "ffi",
    "ffl": "ffl",
    "f_f_l": "ffl",
    "hyphen": "-",
    "sfthyphen": "-",
    "minus": "-",
    "equal": "=",
    "plus": "+",
    "plusminus": "±",
    "multiply": "×",
    "arrowright": "→",
    "degree": "°",
    "mu": "µ",
}

_STD_LIGATURE_TRANS = str.maketrans(
    {
        "\ufb00": "ff",
        "\ufb01": "fi",
        "\ufb02": "fl",
        "\ufb03": "ffi",
        "\ufb04": "ffl",
    }
)

_LIGATURE_CANDIDATES: tuple[str, ...] = ("fi", "fl", "ff", "ffi", "ffl", "-")
_PUA_CHAR_RE = re.compile(r"[\uE000-\uF8FF]")
_PUA_WORD_RE = re.compile(r"[A-Za-z]*[\uE000-\uF8FF][A-Za-z\uE000-\uF8FF]*")

# Domain-agnostic English/scientific morpheme & n-gram cues for ligature disambiguation.
_MORPHEME_BONUS: dict[str, tuple[re.Pattern[str], float]] = {
    "fi": (
        re.compile(
            r"(?:identi|puri|modi|ampli|quanti|speci|signi|verifi|classi|simpli|magni|solidi|"
            r"rati|certi|noti|satis|arti|pro|con|de|in|re|af|ef|of|suf)fi"
            r"|^fi(?:rst|lm|nd|nal|x|ber|bre|eld|gure|ll|lter|ne|nite|rm|t|ve|xed)"
            r"|fi(?:cation|le|ling|lm|nd|nite|ed|es|c\b|ciency|cient|g\b|gure|lter|nal|rst|x)",
            re.IGNORECASE,
        ),
        4.5,
    ),
    "fl": (
        re.compile(
            r"(?:re|in|de|con|ef|af|super|out|over|under|air|back)fl"
            r"|^fl(?:ow|ux|uid|uor|at|ex|uct|ame|ash|ight|ip|oat|oor|uxes)"
            r"|fl(?:ow|ux|uid|uor|ect|ex|uence|uct|ame|ash|at)",
            re.IGNORECASE,
        ),
        4.5,
    ),
    "ff": (
        re.compile(
            r"(?:di|e|a|bu|o|su|co|coe|tri|sca)ff"
            r"|ff(?:ect|er|usion|use|inity|icient|iciency|ord|set|s\b|ed\b|ing\b|ic\b)",
            re.IGNORECASE,
        ),
        4.5,
    ),
    "ffi": (
        re.compile(
            r"(?:coe|su|e|a|o|di)ffi"
            r"|ffi(?:cient|ciency|ce|cial|nity|x)",
            re.IGNORECASE,
        ),
        5.5,
    ),
    "ffl": (
        re.compile(
            r"(?:ba|ri|scu|shu|mu|wa)ffl"
            r"|ffl(?:e|ed|ing|es)",
            re.IGNORECASE,
        ),
        5.5,
    ),
}

# Impossible or ultra-rare English letter transitions around ligatures.
_BAD_CLUSTER_RE = re.compile(
    r"(?:[jqxzv]f[ifl]|f[ifl]{2,}|[aeiou]{4,}|(?:^|[^a-z])(?:ff|ffi|ffl)[a-z]|"
    r"(?:fi|fl)(?:q|x|z|j)|[bcdfghjklmnpqrstvwxyz]{5,})",
    re.IGNORECASE,
)

# Common English trigrams containing f-ligatures for tie-breaking.
_GOOD_TRIGRAMS: dict[str, tuple[str, ...]] = {
    "fi": ("fic", "fil", "fin", "fir", "fis", "fit", "fix", "afi", "efi", "ifi", "ofi", "ufi", "nfi", "rfi", "tfi"),
    "fl": ("fla", "fle", "fli", "flo", "flu", "fly", "afl", "efl", "ifl", "ofl", "ufl", "nfl", "rfl"),
    "ff": ("ffa", "ffe", "ffi", "ffo", "ffu", "aff", "eff", "iff", "off", "uff"),
    "ffi": ("ffi", "ffc", "eff", "uff", "aff", "off"),
    "ffl": ("ffl", "aff", "eff", "iff", "uff"),
}

_MATH_FONT_RE = re.compile(r"(?:advp|mtsy|math|symbol|cmsy|cmmi)", re.IGNORECASE)
_EQ_QUARTER_CTX_RE = re.compile(
    r"(?:[A-Za-z0-9)\]]\s*¼\s*[-+−]?\d|^[A-Za-z][A-Za-z0-9_]{0,8}\s*¼|\bpH\s*¼)",
    re.IGNORECASE,
)
_FRACTION_QUARTER_CTX_RE = re.compile(r"\d¼")
_OP_CHAR_CTX_RE = re.compile(r"[A-Za-z0-9)\]]\s*[ÀþÆ]\s*[-+−]?\d")
_PROSE_ACCENT_RE = re.compile(r"\bÀ\s+(?:la|l'|un|une|des|le|les)\b")


def _score_ligature_word(word: str, cand: str) -> float:
    """Score a candidate ligature substitution inside a single word context."""
    score = 0.0
    if cand == "-":
        # Hyphen only makes sense between two >=2-char alphabetic halves.
        parts = word.split("-")
        if len(parts) == 2 and len(parts[0]) >= 2 and len(parts[1]) >= 2:
            return 1.0
        return -5.0

    pat, bonus = _MORPHEME_BONUS[cand]
    if pat.search(word):
        score += bonus

    low = word.lower()
    for tri in _GOOD_TRIGRAMS.get(cand, ()):
        if tri in low:
            score += 1.2

    if _BAD_CLUSTER_RE.search(low):
        score -= 6.0

    # Penalize double-f followed by another vowel-less consonant cluster
    if cand in {"ff", "ffi", "ffl"} and low.startswith(cand):
        score -= 5.0

    return score


def _extract_deterministic_font_pua(doc: Any) -> dict[tuple[str, str], str]:
    """Inspect embedded font /Encoding /Differences & /ToUnicode for PUA and symbol-font glyphs."""
    mapping: dict[tuple[str, str], str] = {}
    if doc is None or not hasattr(doc, "get_page_fonts"):
        return mapping

    seen_xrefs: set[int] = set()
    for p_idx in range(len(doc)):
        try:
            fonts = doc.get_page_fonts(p_idx, full=True) or []
        except Exception:
            continue
        for entry in fonts:
            xref = int(entry[0])
            if xref in seen_xrefs:
                continue
            seen_xrefs.add(xref)
            base_font = _strip_subset(str(entry[3] or ""))
            obj = _font_object(doc, xref)
            if not obj:
                continue
            names = _parse_differences(_encoding_text(doc, obj))
            m_touni = re.search(r"/ToUnicode\s+(\d+)\s+0\s+R", obj)
            tounicode: dict[int, str] = {}
            if m_touni:
                try:
                    raw = doc.xref_stream(int(m_touni.group(1))) or b""
                    tounicode = _parse_tounicode(raw)
                except Exception:
                    tounicode = {}
            if not names:
                continue
            for code, gname in names.items():
                uni = tounicode.get(code, "")
                if len(uni) == 1 and 0xE000 <= ord(uni) <= 0xF8FF:
                    target = _GLYPH_NAME_TO_TEXT.get(gname)
                    if target:
                        mapping[(base_font, uni)] = target
                elif (
                    _FONT_GREEK_SPEC_RE.search(base_font)
                    and 32 <= code <= 126
                    and gname in _SYMBOL_FONT_GLYPHS
                ):
                    ch_ascii = uni if (len(uni) == 1 and ord(uni) < 128) else chr(code)
                    mapping[(base_font, ch_ascii)] = _SYMBOL_FONT_GLYPHS[gname]
    return mapping


def build_document_pua_map(
    doc: Any = None,
    page_dicts: Sequence[dict[str, Any]] | None = None,
) -> dict[tuple[str, str], str]:
    """Build a ``(base_font, char) -> replacement`` map across the document.

    Combines deterministic PDF ``/Encoding /Differences`` introspection with
    document-wide contextual ligature scoring and font-scoped legacy math repair.
    """
    pua_map = _extract_deterministic_font_pua(doc)
    dicts = list(page_dicts or [])
    if not dicts and doc is not None and hasattr(doc, "__len__"):
        dicts = []
        for p_idx in range(len(doc)):
            try:
                dicts.append(doc[p_idx].get_text("dict") or {})
            except Exception:
                continue

    if not dicts:
        return pua_map

    # Collect PUA word contexts, legacy math-symbol contexts, and minority symbol-font contexts.
    pua_contexts: dict[tuple[str, str], list[str]] = defaultdict(list)
    quarter_eq_hits: Counter[str] = Counter()
    quarter_frac_hits: Counter[str] = Counter()
    op_hits: dict[tuple[str, str], int] = Counter()
    prose_accent_hits: Counter[str] = Counter()
    font_char_totals: Counter[str] = Counter()
    font_has_long_word: set[str] = set()
    sym_mu_hits: Counter[str] = Counter()
    sym_ohm_hits: Counter[str] = Counter()

    for pdict in dicts:
        for blk in pdict.get("blocks", []):
            if blk.get("type", 0) != 0:
                continue
            for ln in blk.get("lines", []):
                line_parts: list[tuple[str, str]] = []
                for sp in ln.get("spans", []):
                    txt = str(sp.get("text", "") or "")
                    if not txt:
                        continue
                    bf = _strip_subset(str(sp.get("font", "") or ""))
                    font_char_totals[bf] += len(txt.strip())
                    if re.search(r"[A-Za-z]{3,}", txt):
                        font_has_long_word.add(bf)
                    line_parts.append((bf, txt))
                    if "À" in txt and _PROSE_ACCENT_RE.search(txt):
                        prose_accent_hits[bf] += 1
                    if "¼" in txt and _FRACTION_QUARTER_CTX_RE.search(txt):
                        quarter_frac_hits[bf] += 1

                for idx_p, (bf, txt) in enumerate(line_parts):
                    s_txt = txt.strip()
                    if s_txt in {"m", "W"} and idx_p + 1 < len(line_parts):
                        nxt_bf, nxt_txt = line_parts[idx_p + 1]
                        nxt_s = nxt_txt.lstrip()
                        if nxt_bf != bf and s_txt == "m" and _UNIT_BASE_NEXT_RE.match(nxt_s):
                            sym_mu_hits[bf] += 1
                        elif nxt_bf != bf and s_txt == "W" and re.match(r"^(?:cm|mm|m|·|\)|$)", nxt_s):
                            sym_ohm_hits[bf] += 1
                full_line = "".join(t for _, t in line_parts)
                if _PUA_CHAR_RE.search(full_line):
                    char_fonts: list[str] = [
                        bf for bf, txt in line_parts for _ in txt
                    ]
                    for m in _PUA_WORD_RE.finditer(full_line):
                        w = m.group(0)
                        for rel_i, ch in enumerate(w):
                            if 0xE000 <= ord(ch) <= 0xF8FF:
                                bf = char_fonts[m.start() + rel_i]
                                if (bf, ch) not in pua_map:
                                    pua_contexts[(bf, ch)].append(w)
                if "¼" in full_line and _EQ_QUARTER_CTX_RE.search(full_line):
                    for bf, txt in line_parts:
                        if "¼" in txt:
                            quarter_eq_hits[bf] += 1
                if any(c in full_line for c in ("À", "þ", "Æ")) and _OP_CHAR_CTX_RE.search(full_line):
                    for bf, txt in line_parts:
                        for c in ("À", "þ", "Æ"):
                            if c in txt:
                                op_hits[(bf, c)] += 1

    # Layer 2: Contextual ligature resolution per (base_font, pua_char).
    for (bf, ch), words in pua_contexts.items():
        if len(words) < 1:
            continue
        scores: dict[str, float] = {}
        for cand in _LIGATURE_CANDIDATES:
            total = sum(_score_ligature_word(w.replace(ch, cand), cand) for w in words)
            scores[cand] = total
        ranked = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)
        best_cand, best_score = ranked[0]
        second_score = ranked[1][1] if len(ranked) > 1 else -999.0
        margin = best_score - second_score
        if (len(words) >= 2 and best_score >= 2.0 and margin >= 2.0) or (
            len(words) == 1 and best_score >= 4.5 and margin >= 3.5
        ):
            pua_map[(bf, ch)] = best_cand

    # Layer 3: Font-scoped legacy math symbol repair.
    verified_math_fonts: set[str] = set()
    for bf, hits in quarter_eq_hits.items():
        if hits >= 1 and quarter_frac_hits.get(bf, 0) == 0:
            pua_map[(bf, "¼")] = "="
            verified_math_fonts.add(bf)
    for (bf, ch), hits in op_hits.items():
        if ch == "À" and prose_accent_hits.get(bf, 0) > 0:
            continue
        if bf in verified_math_fonts or _MATH_FONT_RE.search(bf) or hits >= 2:
            if ch == "À":
                pua_map[(bf, "À")] = "-"
            elif ch == "þ":
                pua_map[(bf, "þ")] = "+"
            elif ch == "Æ":
                pua_map[(bf, "Æ")] = "→"

    # Layer 4: Minority symbol-font Greek-disguised-as-ASCII micro-prefix & ohm decoding.
    total_doc_chars = max(1, sum(font_char_totals.values()))
    dom_font = font_char_totals.most_common(1)[0][0] if font_char_totals else ""
    for bf, hits in sym_mu_hits.items():
        if (
            hits >= 1
            and bf != dom_font
            and bf not in font_has_long_word
            and (font_char_totals[bf] / total_doc_chars) < 0.03
        ):
            pua_map[(bf, "m")] = "µ"
    for bf, hits in sym_ohm_hits.items():
        if (
            hits >= 1
            and bf != dom_font
            and bf not in font_has_long_word
            and (font_char_totals[bf] / total_doc_chars) < 0.03
        ):
            pua_map[(bf, "W")] = "Ω"

    return pua_map


def decode_pua_and_math_text(
    text: str,
    font_name: str = "",
    pua_map: dict[tuple[str, str], str] | None = None,
) -> str:
    """Decode standard Unicode ligatures and font-scoped PUA/legacy math symbols."""
    if not text:
        return text
    out = text.translate(_STD_LIGATURE_TRANS)
    if pua_map:
        bf = _strip_subset(font_name)
        for (map_bf, ch), repl in pua_map.items():
            if ch not in out:
                continue
            if ord(ch) < 128:
                if bf and map_bf == bf:
                    out = out.replace(ch, repl)
            elif map_bf == bf or not map_bf or not bf:
                out = out.replace(ch, repl)
    return out


def decode_words_with_symbol_spans(
    words: Sequence[tuple[Any, ...]],
    page_dict: dict[str, Any] | None,
    pua_map: dict[tuple[str, str], str] | None,
) -> list[tuple[Any, ...]]:
    """Apply font-exact ASCII symbol-font replacements (e.g. ``m -> µ``) onto ``page.get_text('words')``."""
    if not words or not page_dict or not pua_map:
        return list(words)
    ascii_entries = {(bf, ch): repl for (bf, ch), repl in pua_map.items() if len(ch) == 1 and ord(ch) < 128}
    if not ascii_entries:
        return list(words)

    sym_rects: list[tuple[tuple[float, float, float, float], str, str]] = []
    for blk in page_dict.get("blocks", []):
        if blk.get("type", 0) != 0:
            continue
        for ln in blk.get("lines", []):
            for sp in ln.get("spans", []):
                bf = _strip_subset(str(sp.get("font", "") or ""))
                txt = str(sp.get("text", "") or "").strip()
                bb = sp.get("bbox")
                if not txt or not bb or len(bb) < 4:
                    continue
                for (m_bf, ch), repl in ascii_entries.items():
                    if m_bf == bf and ch in txt:
                        sym_rects.append(((float(bb[0]), float(bb[1]), float(bb[2]), float(bb[3])), ch, repl))

    if not sym_rects:
        return list(words)

    out: list[tuple[Any, ...]] = []
    for w in words:
        if len(w) < 5:
            out.append(w)
            continue
        wx0, wy0, wx1, wy1, wtxt = float(w[0]), float(w[1]), float(w[2]), float(w[3]), str(w[4])
        new_txt = wtxt
        for sb, ch, repl in sym_rects:
            if min(wx1, sb[2]) > max(wx0, sb[0]) - 0.5 and min(wy1, sb[3]) > max(wy0, sb[1]) - 0.5 and ch in new_txt:
                new_txt = new_txt.replace(ch, repl)
        if new_txt != wtxt:
            out.append((w[0], w[1], w[2], w[3], new_txt, *w[5:]))
        else:
            out.append(w)
    return out


def decode_table_with_symbol_spans(
    table: Any,
    page_dict: dict[str, Any] | None,
    pua_map: dict[tuple[str, str], str] | None,
) -> None:
    """Apply font-exact ASCII symbol-font replacements (e.g. ``m -> µ``) onto ``TableNode`` cells/rows."""
    if table is None or not page_dict or not pua_map:
        return
    ascii_entries = {(bf, ch): repl for (bf, ch), repl in pua_map.items() if len(ch) == 1 and ord(ch) < 128}
    if not ascii_entries:
        return

    tb = getattr(table, "bbox", None)
    sym_hits: list[tuple[tuple[float, float, float, float], str, str, str]] = []
    for blk in page_dict.get("blocks", []):
        if blk.get("type", 0) != 0:
            continue
        for ln in blk.get("lines", []):
            spans = ln.get("spans", [])
            line_txt = "".join(str(s.get("text", "") or "") for s in spans)
            for idx_s, sp in enumerate(spans):
                bf = _strip_subset(str(sp.get("font", "") or ""))
                txt = str(sp.get("text", "") or "").strip()
                bb = sp.get("bbox")
                if not txt or not bb or len(bb) < 4:
                    continue
                if tb is not None:
                    if bb[2] < tb[0] - 4.0 or bb[0] > tb[2] + 4.0 or bb[3] < tb[1] - 4.0 or bb[1] > tb[3] + 4.0:
                        continue
                for (m_bf, ch), repl in ascii_entries.items():
                    if m_bf == bf and ch in txt:
                        # Capture immediate following context (e.g. "m" + "A)" -> "mA" -> "µA")
                        nxt_txt = "".join(str(s.get("text", "") or "") for s in spans[idx_s + 1 : idx_s + 2]).lstrip()
                        ctx_raw = (txt + nxt_txt[:3]).strip()
                        ctx_rep = (txt.replace(ch, repl) + nxt_txt[:3]).strip()
                        sym_hits.append(
                            ((float(bb[0]), float(bb[1]), float(bb[2]), float(bb[3])), ch, ctx_raw, ctx_rep)
                        )
    if not sym_hits:
        return

    # 1. Update spatially overlapping TableCellNodes
    changed_cells: set[tuple[int, int]] = set()
    for cell in getattr(table, "cells", []) or []:
        cb = getattr(cell, "bbox", None)
        ctxt = str(getattr(cell, "text", "") or "")
        if not ctxt:
            continue
        new_ctxt = ctxt
        for sb, ch, ctx_raw, ctx_rep in sym_hits:
            if cb is not None and (min(cb[2], sb[2]) < max(cb[0], sb[0]) - 2.0 or min(cb[3], sb[3]) < max(cb[1], sb[1]) - 2.0):
                continue
            if ctx_raw and ctx_raw in new_ctxt:
                new_ctxt = new_ctxt.replace(ctx_raw, ctx_rep)
        if new_ctxt != ctxt:
            cell.text = new_ctxt
            changed_cells.add((cell.row, cell.col))
            if 0 <= cell.row < len(table.rows) and 0 <= cell.col < len(table.rows[cell.row]):
                table.rows[cell.row][cell.col] = new_ctxt

    # 2. Fallback for tables with sparse/missing cell bboxes: match exact ctx_raw in rows/col_headers
    has_cell_bboxes = any(getattr(c, "bbox", None) is not None for c in getattr(table, "cells", []) or [])
    if not has_cell_bboxes:
        for r_idx, row in enumerate(getattr(table, "rows", []) or []):
            for c_idx, val in enumerate(row):
                if (r_idx, c_idx) in changed_cells or not val:
                    continue
                sval = str(val)
                for _, _, ctx_raw, ctx_rep in sym_hits:
                    if ctx_raw and len(ctx_raw) >= 2 and ctx_raw in sval:
                        sval = sval.replace(ctx_raw, ctx_rep)
                if sval != val:
                    row[c_idx] = sval
                    changed_cells.add((r_idx, c_idx))
    if getattr(table, "col_headers", None):
        changed_cols = {c for _, c in changed_cells}
        new_hdrs: list[str] = []
        for c_idx, h in enumerate(table.col_headers):
            sh = str(h or "")
            if (not has_cell_bboxes) or (c_idx in changed_cols):
                for _, _, ctx_raw, ctx_rep in sym_hits:
                    if ctx_raw and len(ctx_raw) >= 2 and ctx_raw in sh:
                        sh = sh.replace(ctx_raw, ctx_rep)
            new_hdrs.append(sh)
        table.col_headers = new_hdrs


__all__ = [
    "build_document_pua_map",
    "decode_pua_and_math_text",
    "decode_table_with_symbol_spans",
    "decode_words_with_symbol_spans",
]
