"""Fast, zero-OCR PDF font /Encoding /Differences & Symbol/PUA unit recovery."""

from __future__ import annotations

import re
from typing import Any

# Empty unit parentheses/brackets like "ESR ( )", "tank ( )", "R [ ]"
_EMPTY_UNIT_PARENS_RE = re.compile(r"\(\s*\)|\[\s*\]")
_PUA_CHAR_RE = re.compile(r"[\uE000-\uF8FF\uFFFD]")

# Standard Symbol / Wingdings / PUA character codes -> Unicode scientific symbols
_PUA_SYMBOL_MAP: dict[str, str] = {
    "\uf057": "Ω",
    "\uf06d": "µ",
    "\uf0b0": "°",
    "\uf0c5": "Å",
    "\uf061": "α",
    "\uf062": "β",
    "\uf067": "γ",
    "\uf064": "δ",
    "\uf065": "ε",
    "\uf068": "η",
    "\uf071": "θ",
    "\uf06b": "κ",
    "\uf06c": "λ",
    "\uf06e": "ν",
    "\uf070": "π",
    "\uf072": "ρ",
    "\uf073": "σ",
    "\uf074": "τ",
    "\uf066": "φ",
    "\uf063": "χ",
    "\uf079": "ψ",
    "\uf077": "ω",
    "\uf044": "Δ",
    "\uf046": "Φ",
    "\uf047": "Γ",
    "\uf04c": "Λ",
    "\uf050": "Π",
    "\uf051": "Θ",
    "\uf053": "Σ",
    "\uf059": "Ψ",
    "\uf0b1": "±",
    "\uf0b4": "×",
    "\uf0d7": "·",
    "\uf02d": "-",
    "\uf0b3": "≥",
    "\uf0a3": "≤",
    "\uf0bb": "≈",
    "\uf0b9": "≠",
    "\uf0a5": "∞",
}

# Symbol font ASCII codepoints when extracted without ToUnicode CMap
_SYMBOL_FONT_ASCII_MAP: dict[str, str] = {
    "W": "Ω",
    "m": "µ",
    "D": "Δ",
    "F": "Φ",
    "G": "Γ",
    "L": "Λ",
    "P": "Π",
    "Q": "Θ",
    "S": "Σ",
    "Y": "Ψ",
    "a": "α",
    "b": "β",
    "g": "γ",
    "d": "δ",
    "e": "ε",
    "h": "η",
    "q": "θ",
    "k": "κ",
    "l": "λ",
    "n": "ν",
    "p": "π",
    "r": "ρ",
    "s": "σ",
    "t": "τ",
    "f": "φ",
    "c": "χ",
    "y": "ψ",
    "w": "ω",
}

# Adobe Glyph List (AGL) names commonly appearing in PDF /Encoding /Differences
_AGL_GLYPH_MAP: dict[str, str] = {
    "Omega": "Ω",
    "Omegagreek": "Ω",
    "ohm": "Ω",
    "mu": "µ",
    "mu1": "µ",
    "mugreek": "µ",
    "micro": "µ",
    "degree": "°",
    "Angstrom": "Å",
    "Aring": "Å",
    "alpha": "α",
    "beta": "β",
    "gamma": "γ",
    "delta": "δ",
    "epsilon": "ε",
    "zeta": "ζ",
    "eta": "η",
    "theta": "θ",
    "iota": "ι",
    "kappa": "κ",
    "lambda": "λ",
    "nu": "ν",
    "xi": "ξ",
    "pi": "π",
    "rho": "ρ",
    "sigma": "σ",
    "tau": "τ",
    "upsilon": "υ",
    "phi": "φ",
    "chi": "χ",
    "psi": "ψ",
    "omega": "ω",
    "Alpha": "Α",
    "Beta": "Β",
    "Gamma": "Γ",
    "Delta": "Δ",
    "Theta": "Θ",
    "Lambda": "Λ",
    "Pi": "Π",
    "Sigma": "Σ",
    "Phi": "Φ",
    "Psi": "Ψ",
    "plusminus": "±",
    "multiply": "×",
    "minus": "-",
    "periodcentered": "·",
    "bullet": "·",
    "percent": "%",
    "lessequal": "≤",
    "greaterequal": "≥",
    "approxequal": "≈",
    "notequal": "≠",
    "infinity": "∞",
}

_ENC_REF_RE = re.compile(r"/Encoding\s+(\d+)\s+\d+\s+R")
_DIFF_ARRAY_RE = re.compile(r"/Differences\s*\[([^\]]*)\]", re.DOTALL)
_DIFF_TOKEN_RE = re.compile(r"(\d+)|/([A-Za-z0-9_.\-]+)")
_SYMBOL_FONT_NAME_RE = re.compile(
    r"(?:^|[+\-])(?:Symbol|StandardSymL|SymbolMT|AdvPS[0-9A-Za-z]+|MTSY|CMSY|MathSymbol|SymbolPi)\b",
    re.IGNORECASE,
)
_UNIT_STEM_FOLLOW_RE = re.compile(
    r"^(?:A|V|W|m|L|l|g|s|M|mol|F|H|S|Ω|bar|Pa|N|J|K|Hz|T|C|eV)(?:[^A-Za-z]|$)"
)


def _replace_pua_chars(text: str) -> str:
    if not text or not _PUA_CHAR_RE.search(text):
        return text
    out: list[str] = []
    for ch in text:
        mapped = _PUA_SYMBOL_MAP.get(ch)
        if mapped is not None:
            out.append(mapped)
        else:
            out.append(ch)
    return "".join(out)


def _parse_differences_array(obj_text: str) -> dict[int, str]:
    """Parse a PDF /Differences [ code /glyph1 /glyph2 ... ] array into code -> Unicode."""
    m = _DIFF_ARRAY_RE.search(obj_text)
    if m is None:
        return {}
    mapping: dict[int, str] = {}
    cur_code: int | None = None
    for tok in _DIFF_TOKEN_RE.finditer(m.group(1)):
        num_str, glyph_name = tok.groups()
        if num_str is not None:
            cur_code = int(num_str)
        elif glyph_name is not None and cur_code is not None:
            uni = _AGL_GLYPH_MAP.get(glyph_name)
            if uni is not None:
                mapping[cur_code] = uni
            cur_code += 1
    return mapping


def _build_page_font_diff_maps(doc: Any, page: Any) -> dict[str, dict[int, str]]:
    """Inspect page fonts for /Encoding /Differences arrays mapping char codes to Unicode."""
    if doc is None or page is None or not hasattr(page, "get_fonts") or not hasattr(doc, "xref_object"):
        return {}
    try:
        fonts = page.get_fonts(full=True)
    except Exception:
        return {}

    font_maps: dict[str, dict[int, str]] = {}
    for entry in fonts:
        if not entry:
            continue
        xref = entry[0]
        basefont = str(entry[3] if len(entry) > 3 else "")
        font_name = str(entry[4] if len(entry) > 4 else "")
        try:
            font_obj = doc.xref_object(xref)
        except Exception:
            continue
        if not font_obj:
            continue

        diff_map: dict[int, str] = {}
        if "/Differences" in font_obj:
            diff_map = _parse_differences_array(font_obj)
        else:
            m_enc = _ENC_REF_RE.search(font_obj)
            if m_enc is not None:
                try:
                    enc_obj = doc.xref_object(int(m_enc.group(1)))
                except Exception:
                    enc_obj = ""
                if enc_obj and "/Differences" in enc_obj:
                    diff_map = _parse_differences_array(enc_obj)

        if diff_map:
            for key in (font_name, basefont, basefont.split("+", 1)[-1]):
                if key:
                    font_maps[key] = diff_map
    return font_maps


def _header_needs_recovery(text: str) -> bool:
    return bool(
        text
        and (
            _EMPTY_UNIT_PARENS_RE.search(text)
            or _PUA_CHAR_RE.search(text)
            or re.search(r"[\(\[/\s](?:m[AVWmLg]|\bW(?:\s*[·•\-]|\s*$))", text)
        )
    )


def _table_needs_recovery(table: Any) -> bool:
    h_rows = max(1, int(getattr(table, "header_rows", 1) or 1))
    rows = getattr(table, "rows", None) or []
    for r in rows[:h_rows]:
        for cell in r:
            if _header_needs_recovery(str(cell or "")):
                return True
    for h in getattr(table, "col_headers", None) or []:
        if _header_needs_recovery(str(h or "")):
            return True
    for c in getattr(table, "cells", None) or []:
        if (getattr(c, "is_header", False) or int(getattr(c, "row", 0)) < h_rows) and _header_needs_recovery(
            str(getattr(c, "text", "") or "")
        ):
            return True
    return False


def _estimate_header_cell_bbox(table: Any, row_idx: int, col_idx: int) -> tuple[float, float, float, float] | None:
    for c in getattr(table, "cells", None) or []:
        if getattr(c, "row", None) == row_idx and getattr(c, "col", None) == col_idx and getattr(c, "bbox", None):
            b = c.bbox
            if len(b) == 4:
                return (float(b[0]), float(b[1]), float(b[2]), float(b[3]))
    tb = getattr(table, "bbox", None)
    rows = getattr(table, "rows", None) or []
    if not tb or len(tb) != 4 or not rows:
        return None
    n_rows = len(rows)
    n_cols = max((len(r) for r in rows), default=0)
    if n_rows <= 0 or n_cols <= 0:
        return None
    x0, y0, x1, y1 = float(tb[0]), float(tb[1]), float(tb[2]), float(tb[3])
    cw = (x1 - x0) / n_cols
    rh = (y1 - y0) / n_rows
    return (x0 + col_idx * cw, y0 + row_idx * rh, x0 + (col_idx + 1) * cw, y0 + (row_idx + 1) * rh)


def _recover_symbol_from_page_clip(
    page: Any,
    clip_bbox: tuple[float, float, float, float] | None,
    font_maps: dict[str, dict[int, str]],
) -> str | None:
    if page is None or clip_bbox is None or not hasattr(page, "get_text"):
        return None
    try:
        rawdict = page.get_text("rawdict", clip=clip_bbox)
    except Exception:
        return None
    if not isinstance(rawdict, dict):
        return None

    recovered: list[str] = []
    for block in rawdict.get("blocks", ()):
        for line in block.get("lines", ()):
            for span in line.get("spans", ()):
                font_name = str(span.get("font") or "")
                diff_map = (
                    font_maps.get(font_name)
                    or font_maps.get(font_name.split("+", 1)[-1])
                    or {}
                )
                is_sym_font = bool(_SYMBOL_FONT_NAME_RE.search(font_name))
                chars = span.get("chars")
                if chars:
                    for ch_info in chars:
                        ch = str(ch_info.get("c") or "")
                        if not ch:
                            continue
                        if ch in _PUA_SYMBOL_MAP:
                            recovered.append(_PUA_SYMBOL_MAP[ch])
                            continue
                        code = ord(ch)
                        if code in diff_map:
                            recovered.append(diff_map[code])
                            continue
                        if is_sym_font and ch in _SYMBOL_FONT_ASCII_MAP:
                            recovered.append(_SYMBOL_FONT_ASCII_MAP[ch])
                else:
                    span_txt = str(span.get("text") or "")
                    for ch in span_txt:
                        if ch in _PUA_SYMBOL_MAP:
                            recovered.append(_PUA_SYMBOL_MAP[ch])
                        elif ord(ch) in diff_map:
                            recovered.append(diff_map[ord(ch)])
                        elif is_sym_font and ch in _SYMBOL_FONT_ASCII_MAP:
                            recovered.append(_SYMBOL_FONT_ASCII_MAP[ch])

    if not recovered:
        # Also detect font-switch unit prefixes like "m" (AdvPS/Symbol) immediately before "A)" / "V" / "m"
        for block in rawdict.get("blocks", ()):
            for line in block.get("lines", ()):
                spans = line.get("spans", ())
                for idx_sp, span in enumerate(spans):
                    font_name = str(span.get("font") or "")
                    if not _SYMBOL_FONT_NAME_RE.search(font_name):
                        continue
                    chars = span.get("chars")
                    stxt = "".join(str(c.get("c") or "") for c in chars) if chars else str(span.get("text") or "")
                    if stxt not in {"m", "W"}:
                        continue
                    right_txt = ""
                    for r_sp in spans[idx_sp + 1 :]:
                        r_chars = r_sp.get("chars")
                        rt = "".join(str(c.get("c") or "") for c in r_chars) if r_chars else str(r_sp.get("text") or "")
                        if rt.strip():
                            right_txt = rt.lstrip()
                            break
                    if right_txt and _UNIT_STEM_FOLLOW_RE.match(right_txt):
                        recovered.append("µ" if stxt == "m" else "Ω")
        if not recovered:
            return None
    # Deduplicate adjacent identical symbols while preserving order
    deduped: list[str] = []
    for sym in recovered:
        if not deduped or deduped[-1] != sym:
            deduped.append(sym)
    return "".join(deduped)


def _apply_symbol_to_header(text: str, sym: str | None) -> str:
    updated = _replace_pua_chars(text)
    if sym:
        if "\ufffd" in updated:
            updated = updated.replace("\ufffd", sym)
        if re.search(r"\(\s*\)", updated):
            updated = re.sub(r"\(\s*\)", f"({sym})", updated, count=1)
        elif re.search(r"\[\s*\]", updated):
            updated = re.sub(r"\[\s*\]", f"[{sym}]", updated, count=1)
        elif sym == "µ":
            updated = re.sub(
                r"([\(\[/\s])m(?=(?:A|V|W|m|L|l|g|s|M|mol|F|H|S|Ω|bar|Pa|N|J|K|Hz|T|C|eV)(?:[^A-Za-z]|$))",
                r"\1µ",
                updated,
                count=1,
            )
        elif sym == "Ω":
            updated = re.sub(
                r"([\(\[/\s])W(?=(?:\s*[·•\-]|\s*[\)\]]|\s*$))",
                r"\1Ω",
                updated,
                count=1,
            )
    return updated


def recover_missing_unit_symbols_on_page(
    doc: Any,
    page: Any,
    table_nodes: list[Any],
) -> int:
    """Recover missing unit symbols (Ω, µ, °, Å, Greek) in table headers on one page.

    Fast (<1ms) zero-OCR recovery that gates on headers containing empty unit
    parentheses/brackets (``( )``, ``[ ]``) or PUA/replacement glyphs, then
    inspects PDF font ``/Encoding`` ``/Differences`` arrays and Symbol/PUA codes
    and updates ``rows``, ``col_headers``, and ``cells`` in place.

    Returns the number of header entries updated.
    """
    if not table_nodes:
        return 0
    flagged = [t for t in table_nodes if _table_needs_recovery(t)]
    if not flagged:
        return 0

    font_maps = _build_page_font_diff_maps(doc, page)
    updates = 0

    for table in flagged:
        h_rows = max(1, int(getattr(table, "header_rows", 1) or 1))
        rows = getattr(table, "rows", None) or []
        col_headers = getattr(table, "col_headers", None)
        n_cols = max((len(r) for r in rows), default=len(col_headers or []))

        col_sym_cache: dict[int, str | None] = {}

        for r_idx in range(min(h_rows, len(rows))):
            row = rows[r_idx]
            for c_idx in range(len(row)):
                cell_txt = str(row[c_idx] or "")
                if not _header_needs_recovery(cell_txt):
                    continue
                sym = col_sym_cache.get(c_idx)
                if c_idx not in col_sym_cache:
                    bbox = _estimate_header_cell_bbox(table, r_idx, c_idx)
                    sym = _recover_symbol_from_page_clip(page, bbox, font_maps)
                    col_sym_cache[c_idx] = sym
                new_txt = _apply_symbol_to_header(cell_txt, sym)
                if new_txt != cell_txt:
                    row[c_idx] = new_txt
                    updates += 1

        if isinstance(col_headers, list) and len(col_headers) == n_cols:
            for c_idx, h_txt in enumerate(col_headers):
                s_txt = str(h_txt or "")
                if not _header_needs_recovery(s_txt):
                    continue
                sym = col_sym_cache.get(c_idx)
                if c_idx not in col_sym_cache:
                    bbox = _estimate_header_cell_bbox(table, 0, c_idx)
                    sym = _recover_symbol_from_page_clip(page, bbox, font_maps)
                    col_sym_cache[c_idx] = sym
                new_txt = _apply_symbol_to_header(s_txt, sym)
                if new_txt != s_txt:
                    col_headers[c_idx] = new_txt
                    updates += 1

        for c in getattr(table, "cells", None) or []:
            if not (getattr(c, "is_header", False) or int(getattr(c, "row", 0)) < h_rows):
                continue
            c_txt = str(getattr(c, "text", "") or "")
            if not _header_needs_recovery(c_txt):
                continue
            c_idx = int(getattr(c, "col", 0))
            r_idx = int(getattr(c, "row", 0))
            sym = col_sym_cache.get(c_idx)
            if c_idx not in col_sym_cache:
                bbox = _estimate_header_cell_bbox(table, r_idx, c_idx)
                sym = _recover_symbol_from_page_clip(page, bbox, font_maps)
                col_sym_cache[c_idx] = sym
            new_txt = _apply_symbol_to_header(c_txt, sym)
            if new_txt != c_txt:
                c.text = new_txt
                updates += 1

    return updates
