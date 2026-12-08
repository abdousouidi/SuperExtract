"""Risk-gated quality scoring and batched visual crop digit-integrity verifier for DocumentGraph."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import json
import math
import re
import shutil
import subprocess
import tempfile
from functools import lru_cache
from pathlib import Path
from typing import Any

from ..graph.model import DocumentGraph, GraphNode, MeasurementRecord, PageGraphSummary

_VALID_VERIFY_MODES = frozenset({"off", "auto", "all"})
_ORIG_SUBPROCESS_RUN = subprocess.run
_SUP_TO_ASCII = str.maketrans("⁻⁺⁰¹²³⁴⁵⁶⁷⁸⁹", "-+0123456789")
_SCI_RAW_RE = re.compile(r"(?:10\s*[\^×x*·⁻⁺⁰¹²³⁴⁵⁶⁷⁸⁹]|[eE][+-]?\d+)")

# Ordered OCR numeric token patterns (most specific first)
_OCR_PAREN_UNC_SCI_RE = re.compile(
    r"\(\s*(?P<a>[+-]?\s*\d+(?:[.,]\d+)?)\s*(?:±|\+/-)\s*(?P<u>\d+(?:[.,]\d+)?)\s*\)"
    r"\s*[×xX·*]\s*10(?:\s*[*^°]\s*(?P<e1>[+-]?\d+)|%(?P<e1p>[+-]?\d+)|(?P<e2>[⁻⁺]?[⁰¹²³⁴⁵⁶⁷⁸⁹]+))"
)
_OCR_SCI_RE = re.compile(
    r"(?<![0-9A-Za-z.])(?P<mant>[+-]?\s*\d+(?:[.,]\d+)?)"
    r"\s*[×xX·*]\s*10(?:\s*[*^°]\s*(?P<e1>[+-]?\d+)|%(?P<e1p>[+-]?\d+)|(?P<e2>[⁻⁺]?[⁰¹²³⁴⁵⁶⁷⁸⁹]+)|\s*(?P<e3>[+-]\d+))(?![0-9])"
)
_OCR_POW10_RE = re.compile(
    r"(?<![0-9A-Za-z.])(?P<sign>[+-])?\s*10(?:\s*[*^°]\s*(?P<e1>[+-]?\d+)|%(?P<e1p>[+-]?\d+)|(?P<e2>[⁻⁺]?[⁰¹²³⁴⁵⁶⁷⁸⁹]+))(?![0-9])"
)
_OCR_ENOT_RE = re.compile(
    r"(?<![0-9A-Za-z.])(?P<mant>[+-]?\s*\d+(?:[.,]\d+)?)[eE](?P<exp>[+-]?\d+)(?![0-9A-Za-z])"
)
_OCR_CODATA_RE = re.compile(
    r"(?<![0-9A-Za-z.])(?P<mant>[+-]?\s*\d+(?:[.,]\d+)?)\((?P<unc>\d{1,3})\)(?![0-9])"
)
_OCR_RANGE_RE = re.compile(
    r"(?<![0-9A-Za-z.])(?P<lo>[+-]?\s*\d+(?:[.,]\d+)?)\s*[-–—]\s*(?P<hi>[+-]?\d+(?:[.,]\d+)?)(?![0-9])"
)
_OCR_NUM_RE = re.compile(
    r"(?<![0-9A-Za-z.])(?P<num>(?:[+-]\s*)?(?:[1-9]\d{0,2}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?|\d+,\d+))"
)
_THOUSANDS_ONLY_RE = re.compile(r"^[+-]?[1-9]\d{0,2}(?:,\d{3})+$")
_CODATA_RAW_UNC_RE = re.compile(r"\((\d{1,3})\)")
_EMPTY_UNIT_PARENS_RE = re.compile(r"(?:\(\s*\)|\[\s*\])")


def _compute_text_quality(text: str) -> tuple[float, float]:
    """Return ``(printable_ratio, garbage_ratio)`` for a block of text."""
    if not text:
        return 1.0, 0.0
    n = len(text)
    printable = 0
    garbage = 0
    for ch in text:
        code = ord(ch)
        if ch.isprintable() or ch in "\n\r\t":
            printable += 1
        if code == 0xFFFD or (0xE000 <= code <= 0xF8FF) or (code < 32 and ch not in "\n\r\t"):
            garbage += 1
    return printable / n, garbage / n


def _normalize_verify_mode(verify_numbers: bool | str) -> str:
    if isinstance(verify_numbers, bool):
        return "all" if verify_numbers else "off"
    mode = str(verify_numbers).strip().lower()
    if mode not in _VALID_VERIFY_MODES:
        raise ValueError(
            f"Invalid verify_numbers mode: {verify_numbers!r}. "
            "Expected one of 'off', 'auto', 'all', or bool."
        )
    return mode


def _parse_num_str(raw: str) -> tuple[float, bool] | None:
    """Parse an OCR number string preserving sign and decimal presence."""
    cleaned = re.sub(r"\s+", "", raw).replace("\u2212", "-")
    if cleaned.startswith(("–", "—")):
        cleaned = "-" + cleaned[1:]
    has_decimal = "." in cleaned
    if "." in cleaned:
        cleaned = cleaned.replace(",", "")
    elif "," in cleaned:
        if _THOUSANDS_ONLY_RE.fullmatch(cleaned):
            cleaned = cleaned.replace(",", "")
        else:
            cleaned = cleaned.replace(",", ".")
            has_decimal = True
    try:
        return float(cleaned), has_decimal
    except ValueError:
        return None


def _parse_ocr_exp(raw_exp: str) -> int | None:
    cleaned = raw_exp.strip().translate(_SUP_TO_ASCII).replace("\u2212", "-")
    try:
        return int(cleaned)
    except ValueError:
        return None


def _parse_ocr_numeric_tokens(text: str) -> list[dict[str, Any]]:
    """Parse numeric tokens from OCR output preserving leading sign, decimals, and exponents."""
    if not text:
        return []
    # Normalize Unicode minus and leading en/em-dash negative signs (while keeping range dashes intact)
    norm = text.replace("\u2212", "-")
    norm = re.sub(r"(?:^|(?<=[\s=(±+\[/:,]))[–—](?=\s*\d)", "-", norm)

    tokens: list[dict[str, Any]] = []
    occupied: list[tuple[int, int]] = []

    def _is_free(s: int, e: int) -> bool:
        return all(e <= os or s >= oe for os, oe in occupied)

    def _emit(
        s: int,
        e: int,
        *,
        raw: str,
        value: float,
        mantissa: float,
        has_decimal: bool,
        exponent: int | None = None,
        uncertainty_digits: str | None = None,
    ) -> None:
        sign = -1 if value < 0 else (1 if value > 0 else 0)
        tokens.append(
            {
                "start": s,
                "end": e,
                "raw": raw,
                "value": value,
                "sign": sign,
                "mantissa": mantissa,
                "has_decimal": has_decimal,
                "exponent": exponent,
                "uncertainty_digits": uncertainty_digits,
            }
        )

    # 1. Parenthesized scientific uncertainty: (1.5 ± 0.1) × 10⁻³
    for m in _OCR_PAREN_UNC_SCI_RE.finditer(norm):
        s, e = m.start(), m.end()
        if not _is_free(s, e):
            continue
        a_p = _parse_num_str(m.group("a"))
        u_p = _parse_num_str(m.group("u"))
        exp = _parse_ocr_exp(m.group("e1") or m.group("e1p") or m.group("e2") or "")
        if a_p is None or u_p is None or exp is None:
            continue
        occupied.append((s, e))
        _emit(s, e, raw=m.group(0), value=a_p[0] * (10.0 ** exp), mantissa=a_p[0], has_decimal=a_p[1], exponent=exp)
        _emit(s, e, raw=m.group(0), value=u_p[0] * (10.0 ** exp), mantissa=u_p[0], has_decimal=u_p[1], exponent=exp)

    # 2. Scientific notation: 3.4 × 10⁻⁵, 3.4 x 10*-5, 3.4 x 10-5, 3.4 x 10°5, 3.4 x 10%-5
    for m in _OCR_SCI_RE.finditer(norm):
        s, e = m.start(), m.end()
        if not _is_free(s, e):
            continue
        mant_p = _parse_num_str(m.group("mant"))
        exp = _parse_ocr_exp(m.group("e1") or m.group("e1p") or m.group("e2") or m.group("e3") or "")
        if mant_p is None or exp is None:
            continue
        occupied.append((s, e))
        _emit(s, e, raw=m.group(0), value=mant_p[0] * (10.0 ** exp), mantissa=mant_p[0], has_decimal=mant_p[1], exponent=exp)

    # 3. Standalone power of 10: 10⁻⁵, -10^4
    for m in _OCR_POW10_RE.finditer(norm):
        s, e = m.start(), m.end()
        if not _is_free(s, e):
            continue
        exp = _parse_ocr_exp(m.group("e1") or m.group("e1p") or m.group("e2") or "")
        if exp is None:
            continue
        sign_mul = -1.0 if m.group("sign") == "-" else 1.0
        occupied.append((s, e))
        _emit(s, e, raw=m.group(0), value=sign_mul * (10.0 ** exp), mantissa=sign_mul, has_decimal=False, exponent=exp)

    # 4. E-notation: 3.4e-5
    for m in _OCR_ENOT_RE.finditer(norm):
        s, e = m.start(), m.end()
        if not _is_free(s, e):
            continue
        mant_p = _parse_num_str(m.group("mant"))
        exp = _parse_ocr_exp(m.group("exp"))
        if mant_p is None or exp is None:
            continue
        occupied.append((s, e))
        _emit(s, e, raw=m.group(0), value=mant_p[0] * (10.0 ** exp), mantissa=mant_p[0], has_decimal=mant_p[1], exponent=exp)

    # 5. CODATA uncertainty: 12.5(3)
    for m in _OCR_CODATA_RE.finditer(norm):
        s, e = m.start(), m.end()
        if not _is_free(s, e):
            continue
        mant_p = _parse_num_str(m.group("mant"))
        if mant_p is None:
            continue
        occupied.append((s, e))
        _emit(s, e, raw=m.group(0), value=mant_p[0], mantissa=mant_p[0], has_decimal=mant_p[1], uncertainty_digits=m.group("unc"))

    # 6. Numeric ranges: 10-20, 10–20, -20--5 (do not turn hyphen separator into negative sign)
    for m in _OCR_RANGE_RE.finditer(norm):
        s, e = m.start(), m.end()
        if not _is_free(s, e):
            continue
        lo_p = _parse_num_str(m.group("lo"))
        hi_p = _parse_num_str(m.group("hi"))
        if lo_p is None or hi_p is None:
            continue
        occupied.append((s, e))
        _emit(s, e, raw=m.group("lo"), value=lo_p[0], mantissa=lo_p[0], has_decimal=lo_p[1])
        _emit(s, e, raw=m.group("hi"), value=hi_p[0], mantissa=hi_p[0], has_decimal=hi_p[1])

    # 7. Standard signed/unsigned numbers
    for m in _OCR_NUM_RE.finditer(norm):
        s, e = m.start(), m.end()
        if not _is_free(s, e):
            continue
        num_p = _parse_num_str(m.group("num"))
        if num_p is None:
            continue
        occupied.append((s, e))
        _emit(s, e, raw=m.group("num"), value=num_p[0], mantissa=num_p[0], has_decimal=num_p[1])

    tokens.sort(key=lambda t: t["start"])
    return tokens


def _is_high_risk(
    m: MeasurementRecord,
    node: GraphNode | None,
    ps: PageGraphSummary | None,
    *,
    node_confidence: float | None = None,
) -> tuple[bool, str]:
    """Identify measurements at elevated risk of PDF CMap, sign, or exponent corruption."""
    if m.value < 0 or (m.range_min is not None and m.range_min < 0) or m.raw.lstrip().startswith(("+", "-", "\u2212")):
        return True, "signed_or_negative"
    if (
        _SCI_RAW_RE.search(m.raw) is not None
        or (m.value != 0.0 and (abs(m.value) < 1e-3 or abs(m.value) >= 1e5))
    ):
        return True, "scientific_notation"
    if m.uncertainty is not None:
        return True, "uncertainty"
    eff_conf = node.confidence if node is not None else node_confidence
    if eff_conf is not None and eff_conf < 0.92:
        return True, "low_node_confidence"
    if ps is not None and ps.garbage_ratio > 0.01:
        return True, "page_garbage_ratio"
    if m.si_base_value is None:
        return True, "missing_si_base"
    return False, "clean"


def _expected_sci_exponent(m: MeasurementRecord) -> int | None:
    """Extract explicit scientific exponent from ``m.raw`` if present."""
    if _SCI_RAW_RE.search(m.raw) is None or m.value == 0.0:
        return None
    m_pow = re.search(
        r"10(?:\s*\^\s*\{?([+-]?\d+)\}?|([⁻⁺]?[⁰¹²³⁴⁵⁶⁷⁸⁹]+))",
        m.raw,
    )
    if m_pow is not None:
        return _parse_ocr_exp(m_pow.group(1) or m_pow.group(2) or "")
    m_e = re.search(r"[eE]([+-]?\d+)", m.raw)
    if m_e is not None:
        return _parse_ocr_exp(m_e.group(1))
    return None


def _token_matches_value(
    tok: dict[str, Any],
    target_val: float,
    *,
    expected_exp: int | None = None,
    expected_codata_unc: str | None = None,
) -> bool:
    ocr_val = float(tok["value"])
    if target_val != 0.0:
        if (ocr_val < 0.0) != (target_val < 0.0):
            return False
    else:
        if abs(ocr_val) > 1e-6:
            return False

    if expected_exp is not None and tok.get("exponent") is not None:
        if int(tok["exponent"]) != expected_exp:
            return False

    if expected_codata_unc is not None and tok.get("uncertainty_digits") is not None:
        if tok["uncertainty_digits"] != expected_codata_unc:
            return False

    if target_val == 0.0:
        return abs(ocr_val) <= 1e-6
    tol = (
        1e-3 * abs(target_val)
        if abs(target_val) < 1e-3
        else max(1e-6, 1e-3 * abs(target_val))
    )
    return abs(ocr_val - target_val) <= tol


def _match_ocr_to_measurement(
    m: MeasurementRecord,
    ocr_tokens: list[dict[str, Any]],
) -> bool:
    """Return True if parsed OCR tokens faithfully match ``m`` (value, sign, decimals, exponent)."""
    if not ocr_tokens:
        return False

    expected_exp = _expected_sci_exponent(m)
    m_codata = _CODATA_RAW_UNC_RE.search(m.raw) if m.uncertainty is not None else None
    expected_codata_unc = m_codata.group(1) if m_codata is not None else None

    if m.range_min is not None and m.range_max is not None:
        lo_ok = any(_token_matches_value(t, m.range_min) for t in ocr_tokens)
        hi_ok = any(_token_matches_value(t, m.range_max) for t in ocr_tokens)
        if lo_ok and hi_ok:
            return True
        # Also allow midpoint direct match if text actually printed midpoint
        return any(_token_matches_value(t, m.value) for t in ocr_tokens)

    if any(
        _token_matches_value(
            t,
            m.value,
            expected_exp=expected_exp,
            expected_codata_unc=expected_codata_unc,
        )
        for t in ocr_tokens
    ):
        return True

    # Tesseract often misreads the superscript degree glyph '°' in e.g. '14.07°' or '-0.31°'
    # as a trailing '0' or '9' digit ('14.079', '14.070', '-0.319'). Accept ONLY when m.unit == '°'
    # and stripping that single trailing 0/9 matches both exact digit count and signed value.
    if m.unit == "°" and expected_exp is None and m.uncertainty is None:
        exp_digits = re.sub(r"\D", "", m.raw)
        if len(exp_digits) >= 2 and ("." in m.raw or "," in m.raw or len(exp_digits) >= 2):
            for t in ocr_tokens:
                if t.get("exponent") is not None:
                    continue
                raw_ocr = str(t.get("raw", "")).strip()
                if not raw_ocr.endswith(("0", "9")) or len(raw_ocr) < 2:
                    continue
                stripped = raw_ocr[:-1]
                if not stripped or stripped[-1] == ".":
                    continue
                ocr_digits = re.sub(r"\D", "", raw_ocr)
                if len(ocr_digits) != len(exp_digits) + 1:
                    continue
                parsed = _parse_num_str(stripped)
                if parsed is None:
                    continue
                cand_val, _ = parsed
                if _token_matches_value({"value": cand_val}, m.value):
                    return True

    return False


def _parse_tsv_word_rows(tsv_text: str) -> list[tuple[int, int, int, int, int, int, str, float]]:
    """Parse Tesseract TSV word rows as ``(blk, par, ln, left, top, height, word, conf)``."""
    rows: list[tuple[int, int, int, int, int, int, str, float]] = []
    lines = tsv_text.splitlines()
    if len(lines) <= 1:
        return rows
    for line in lines[1:]:
        cols = line.split("\t")
        if len(cols) < 12:
            continue
        word = cols[11].strip()
        if not word:
            continue
        try:
            blk = int(cols[2])
            par = int(cols[3])
            ln = int(cols[4])
            left = int(cols[6])
            top = int(cols[7])
            height = int(cols[9])
            conf = float(cols[10])
        except ValueError:
            continue
        rows.append((blk, par, ln, left, top, height, word, conf))
    return rows


def _run_tesseract_tsv_single(
    crop_src: Any,
    psm: str,
    *,
    dpi: int = 350,
    tmp_path: Path | None = None,
    tag: str = "crop",
    prefer_capi: bool = True,
) -> tuple[str, list[tuple[str, float]]]:
    """Run Tesseract TSV on one crop image/path via in-process C-API or CLI fallback."""
    tsv_out: str | None = None
    if prefer_capi and subprocess.run is _ORIG_SUBPROCESS_RUN and not isinstance(crop_src, (str, Path)):
        from ._tesseract_capi import run_tsv_in_process

        tsv_out = run_tsv_in_process(crop_src, psm=int(psm), dpi=dpi)

    if tsv_out is None:
        if isinstance(crop_src, (str, Path)):
            crop_png = Path(crop_src)
        elif tmp_path is not None:
            crop_png = tmp_path / f"{tag}.png"
            if not crop_png.exists():
                crop_src.save(str(crop_png))
        else:
            return "", []
        try:
            proc = subprocess.run(
                ["tesseract", str(crop_png), "stdout", "--psm", psm, "-c", "tessedit_do_invert=0", "tsv"],
                capture_output=True,
                text=True,
                timeout=10,
                check=False,
            )
            if proc.returncode != 0 or not proc.stdout:
                return "", []
            tsv_out = proc.stdout
        except Exception:
            return "", []

    rows = _parse_tsv_word_rows(tsv_out)
    rows.sort(key=lambda item: (item[0], item[1], item[2], item[3]))
    words = [(item[6], item[7]) for item in rows]
    return " ".join(w for w, _c in words), words


def _mean_word_conf(words: list[tuple[str, float]]) -> float:
    valid = [c for _w, c in words if c >= 0.0]
    return (sum(valid) / len(valid)) if valid else -1.0


def _run_single_crop_tesseract_best_with_conf(
    crop_src: Any,
    target: MeasurementRecord | None = None,
    *,
    dpi: int = 350,
    tmp_path: Path | None = None,
    tag: str = "crop",
    prefer_capi: bool = True,
) -> tuple[str, list[dict[str, Any]], float]:
    """Run ``--psm 6`` then ``--psm 7`` via TSV, returning ``(best_text, parsed_tokens, conf_0_1)``."""
    candidates: list[tuple[str, list[dict[str, Any]], float]] = []
    for psm in ("6", "7"):
        txt, words = _run_tesseract_tsv_single(
            crop_src, psm, dpi=dpi, tmp_path=tmp_path, tag=tag, prefer_capi=prefer_capi
        )
        mean_c = _mean_word_conf(words)
        conf_0_1 = max(0.0, min(1.0, mean_c / 100.0)) if mean_c >= 0.0 else -1.0
        parsed = _parse_ocr_numeric_tokens(txt) if txt else []
        if target is not None and parsed and _match_ocr_to_measurement(target, parsed):
            return txt, parsed, conf_0_1
        if target is None and parsed:
            return txt, parsed, conf_0_1
        if parsed:
            candidates.append((txt, parsed, mean_c))
    if not candidates:
        return "", [], -1.0
    best_txt, best_parsed, best_c = max(candidates, key=lambda item: item[2])
    best_c_0_1 = max(0.0, min(1.0, best_c / 100.0)) if best_c >= 0.0 else -1.0
    return best_txt, best_parsed, best_c_0_1


def _run_single_crop_tesseract_best(
    crop_src: Any,
    target: MeasurementRecord | None = None,
    *,
    dpi: int = 350,
    tmp_path: Path | None = None,
    tag: str = "crop",
    prefer_capi: bool = True,
) -> tuple[str, list[dict[str, Any]]]:
    """Run ``--psm 6`` then ``--psm 7`` via TSV, returning ``(best_text, parsed_tokens)``."""
    txt, parsed, _ = _run_single_crop_tesseract_best_with_conf(
        crop_src,
        target,
        dpi=dpi,
        tmp_path=tmp_path,
        tag=tag,
        prefer_capi=prefer_capi,
    )
    return txt, parsed


def _run_single_crop_tesseract(crop_png: Path) -> str:
    """Fallback single-crop Tesseract OCR using ``--psm 6`` then ``--psm 7`` TSV consensus."""
    txt, _ = _run_single_crop_tesseract_best(crop_png)
    return txt


def _readings_agree_on_conflict(
    tokens_a: list[dict[str, Any]],
    tokens_b: list[dict[str, Any]],
    *,
    expected_exp: int | None = None,
) -> bool:
    """Return True if two conflicting OCR scales agree on the same corrupted numeric reading."""
    if not tokens_a or not tokens_b:
        return False
    for ta in tokens_a:
        va = float(ta["value"])
        ma = float(ta["mantissa"])
        sa = int(ta["sign"])
        ea = ta.get("exponent")
        ua = ta.get("uncertainty_digits")
        for tb in tokens_b:
            vb = float(tb["value"])
            mb = float(tb["mantissa"])
            sb = int(tb["sign"])
            eb = tb.get("exponent")
            ub = tb.get("uncertainty_digits")
            if sa != sb:
                continue
            if (ua is not None or ub is not None) and ua != ub:
                continue
            if expected_exp is not None:
                # Require at least one scale to resolve a concrete scientific exponent (so pure
                # illegible superscripts on both scales remain 'unverified' rather than false mismatches).
                if ea is None and eb is None:
                    continue
                if ea is not None and eb is not None:
                    if ea != eb:
                        continue
                    tol = 1e-3 * abs(va) if abs(va) < 1e-3 else max(1e-6, 1e-3 * abs(va))
                    if abs(va - vb) <= tol:
                        return True
                    continue
                # One scale resolved exponent cleanly and the other confirmed the same mantissa
                tol_m = max(1e-6, 1e-3 * abs(ma))
                if abs(ma - mb) <= tol_m:
                    return True
                continue
            if (ea is not None or eb is not None) and ea != eb:
                continue
            tol = 1e-3 * abs(va) if abs(va) < 1e-3 else max(1e-6, 1e-3 * abs(va))
            if abs(va - vb) <= tol:
                return True
            if ta.get("has_decimal") or tb.get("has_decimal"):
                da = re.sub(r"\D", "", str(ta.get("raw", "")))
                db = re.sub(r"\D", "", str(tb.get("raw", "")))
                if len(da) >= 2 and da == db:
                    return True
    return False


def _parse_tsv_by_bands_with_conf(
    tsv_text: str, bands: list[tuple[int, int]]
) -> dict[int, tuple[str, float]]:
    """Map Tesseract TSV word rows back to crop vertical bands with normalized ``[0, 1]`` confidence."""
    band_words: dict[int, list[tuple[int, int, int, int, str, float]]] = {
        i: [] for i in range(len(bands))
    }
    for blk, par, ln, left, top, height, word, conf in _parse_tsv_word_rows(tsv_text):
        cy = top + height / 2.0
        for b_idx, (y0, y1) in enumerate(bands):
            if (y0 - 8) <= cy <= (y1 + 8):
                band_words[b_idx].append((blk, par, ln, left, word, conf))
                break

    out: dict[int, tuple[str, float]] = {}
    for b_idx, words in band_words.items():
        words.sort(key=lambda item: (item[0], item[1], item[2], item[3]))
        text = " ".join(w[4] for w in words)
        valid_confs = [w[5] for w in words if w[5] >= 0.0]
        mean_c = max(0.0, min(1.0, (sum(valid_confs) / len(valid_confs)) / 100.0)) if valid_confs else -1.0
        out[b_idx] = (text, mean_c)
    return out


def _parse_tsv_by_bands(
    tsv_text: str, bands: list[tuple[int, int]]
) -> dict[int, str]:
    """Map Tesseract TSV word rows back to crop vertical bands ``[(y0, y1), ...]``."""
    return {
        b_idx: txt
        for b_idx, (txt, _conf) in _parse_tsv_by_bands_with_conf(tsv_text, bands).items()
    }


def _extract_tight_crop_rects(
    m: MeasurementRecord,
    node: GraphNode | None,
) -> list[BBox]:
    """Return one or more tight crop rects, splitting wrapped multi-line prose spans per line."""
    if m.bbox is None:
        return []
    bx0, by0, bx1, by1 = (float(v) for v in m.bbox)
    bw = bx1 - bx0
    bh = by1 - by0
    if bw < 2.5 or bh < 2.0 or (bh > 4.0 * max(bw, 1.0) and bh > 25.0):
        return []
    if node is not None and node.kind == "equation" and bh > 45.0:
        return []
    # Detect wrapped multi-line prose bounding box and split per line via SpanNodes.
    if (
        (by1 - by0) > 18.0
        and (bx1 - bx0) > 100.0
        and node is not None
        and node.spans
        and m.end > m.start
    ):
        matched_spans = [
            sp
            for sp in node.spans
            if sp.char_end > m.start and sp.char_start < m.end and sp.bbox is not None
        ]
        if matched_spans:
            line_groups: list[list[BBox]] = []
            for sp in sorted(matched_spans, key=lambda s: (0.5 * (s.bbox[1] + s.bbox[3]), s.bbox[0])):
                scy = 0.5 * (sp.bbox[1] + sp.bbox[3])
                if not line_groups:
                    line_groups.append([sp.bbox])
                else:
                    prev_cy = 0.5 * (line_groups[-1][0][1] + line_groups[-1][0][3])
                    if abs(scy - prev_cy) <= 6.5:
                        line_groups[-1].append(sp.bbox)
                    else:
                        line_groups.append([sp.bbox])
            if len(line_groups) >= 2:
                return [
                    (
                        min(b[0] for b in grp),
                        min(b[1] for b in grp),
                        max(b[2] for b in grp),
                        max(b[3] for b in grp),
                    )
                    for grp in line_groups
                ]
    return [(bx0, by0, bx1, by1)]


def _render_measurement_crop(
    page_obj: Any,
    m: MeasurementRecord,
    node: GraphNode | None,
    *,
    dpi: int,
) -> Any | None:
    """Render one crisp grayscale padded Image crop for ``m`` (stitching wrapped lines side-by-side)."""
    from PIL import Image, ImageOps
    import pymupdf

    p_rect = page_obj.rect
    pad_x = 3.5
    pad_y = 3.5
    rects = _extract_tight_crop_rects(m, node)
    if not rects:
        return None

    parts: list[Image.Image] = []
    for rx0, ry0, rx1, ry1 in rects:
        x0 = max(p_rect.x0, rx0 - pad_x)
        y0 = max(p_rect.y0, ry0 - pad_y)
        x1 = min(p_rect.x1, rx1 + pad_x)
        y1 = min(p_rect.y1, ry1 + pad_y)
        if x1 <= x0 or y1 <= y0:
            continue
        pix = page_obj.get_pixmap(clip=pymupdf.Rect(x0, y0, x1, y1), dpi=dpi, alpha=False)
        im = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)
        parts.append(ImageOps.grayscale(im))

    if not parts:
        return None
    if len(parts) == 1:
        img = parts[0]
    else:
        gap = 8
        tot_w = sum(im.width for im in parts) + gap * (len(parts) - 1)
        max_h = max(im.height for im in parts)
        img = Image.new("L", (tot_w, max_h), color=255)
        cx = 0
        for im in parts:
            # Align stitched wrapped lines on their bottom baseline
            img.paste(im, (cx, max_h - im.height))
            cx += im.width + gap

    if img.height < 80:
        img = img.resize((img.width * 2, img.height * 2), Image.Resampling.BICUBIC)
    return ImageOps.expand(img, border=16, fill=255)


def _verify_page_crops_batched(
    page_obj: Any,
    targets: list[tuple[int, MeasurementRecord]],
    tmp_path: Path,
    *,
    page_num: int,
    dpi: int,
    max_workers: int,
    node_map: dict[str, GraphNode] | None = None,
    prefer_capi: bool = True,
    telemetry_out: dict[int, tuple[float, bool]] | None = None,
) -> dict[int, str]:
    """Verify target measurements on one page via stacked contact-sheet TSV + multi-scale fallback."""
    from PIL import Image

    crops: list[tuple[int, Image.Image]] = []

    for m_idx, m in targets:
        parent_node = node_map.get(m.node_id) if node_map else None
        padded = _render_measurement_crop(page_obj, m, parent_node, dpi=dpi)
        if padded is None:
            continue
        crops.append((m_idx, padded))

    if not crops:
        return {}

    target_map = {m_idx: m for m_idx, m in targets}
    ocr_texts: dict[int, str] = {}
    fallback_jobs: list[tuple[int, Image.Image]] = []

    if len(crops) == 1:
        fallback_jobs = [(crops[0][0], crops[0][1])]
    else:
        # Build vertically stacked contact sheet with clean white separator bands
        band_sep = 24
        sheet_w = max(img.width for _, img in crops) + 48
        sheet_h = sum(img.height + band_sep for _, img in crops) + band_sep
        sheet = Image.new("L", (sheet_w, sheet_h), color=255)

        bands: list[tuple[int, int]] = []
        y_cursor = band_sep
        for _m_idx, img in crops:
            sheet.paste(img, (24, y_cursor))
            bands.append((y_cursor, y_cursor + img.height))
            y_cursor += img.height + band_sep

        tsv_mapped: dict[int, tuple[str, float]] = {}
        tsv_stdout: str | None = None
        if prefer_capi and subprocess.run is _ORIG_SUBPROCESS_RUN:
            from ._tesseract_capi import run_tsv_in_process

            tsv_stdout = run_tsv_in_process(sheet, psm=6, dpi=dpi)
        if tsv_stdout is None:
            sheet_path = tmp_path / f"sheet_p{page_num}.png"
            sheet.save(str(sheet_path))
            try:
                proc = subprocess.run(
                    ["tesseract", str(sheet_path), "stdout", "--psm", "6", "-c", "tessedit_do_invert=0", "tsv"],
                    capture_output=True,
                    text=True,
                    timeout=25,
                    check=False,
                )
                if proc.returncode == 0 and proc.stdout:
                    tsv_stdout = proc.stdout
            except Exception:
                tsv_stdout = None
        if tsv_stdout:
            tsv_mapped = _parse_tsv_by_bands_with_conf(tsv_stdout, bands)

        for b_idx, (m_idx, img) in enumerate(crops):
            band_txt, band_conf = tsv_mapped.get(b_idx, ("", -1.0))
            parsed = _parse_ocr_numeric_tokens(band_txt) if band_txt else []
            m_obj = target_map.get(m_idx)
            needs_sci_retry = (
                m_obj is not None
                and _expected_sci_exponent(m_obj) is not None
                and not any(t.get("exponent") is not None for t in parsed)
            )
            disagrees_on_sheet = (
                m_obj is not None and not _match_ocr_to_measurement(m_obj, parsed)
            )
            if parsed and not needs_sci_retry and not disagrees_on_sheet:
                ocr_texts[m_idx] = band_txt
                if telemetry_out is not None:
                    telemetry_out[m_idx] = (band_conf, False)
            else:
                fallback_jobs.append((m_idx, img))

    if not fallback_jobs:
        return ocr_texts

    wave1_results: dict[int, tuple[str, list[dict[str, Any]], float]] = {}
    if prefer_capi and subprocess.run is _ORIG_SUBPROCESS_RUN:
        for m_idx, crop_img in fallback_jobs:
            try:
                wave1_results[m_idx] = _run_single_crop_tesseract_best_with_conf(
                    crop_img,
                    target_map.get(m_idx),
                    dpi=dpi,
                    tmp_path=tmp_path,
                    tag=f"p{page_num}_c{m_idx}",
                    prefer_capi=True,
                )
            except Exception:
                wave1_results[m_idx] = ("", [], -1.0)
    else:
        workers = max(1, min(max_workers, len(fallback_jobs)))
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = {
                m_idx: pool.submit(
                    _run_single_crop_tesseract_best_with_conf,
                    crop_img,
                    target_map.get(m_idx),
                    dpi=dpi,
                    tmp_path=tmp_path,
                    tag=f"p{page_num}_c{m_idx}",
                    prefer_capi=prefer_capi,
                )
                for m_idx, crop_img in fallback_jobs
            }
            for m_idx, fut in futures.items():
                try:
                    wave1_results[m_idx] = fut.result()
                except Exception:
                    wave1_results[m_idx] = ("", [], -1.0)

    # Multi-scale confirmation for conflicts: render hi-res crops serially on main thread (PyMuPDF safety),
    # then run Tesseract checks concurrently.
    confirm_dpi = max(500, int(round(dpi * 1.45)))
    conflict_jobs: list[tuple[int, str, list[dict[str, Any]], float, Image.Image]] = []
    for m_idx, (txt, parsed, w1_conf) in wave1_results.items():
        m_obj = target_map.get(m_idx)
        if not parsed or m_obj is None or _match_ocr_to_measurement(m_obj, parsed):
            ocr_texts[m_idx] = txt
            if telemetry_out is not None:
                telemetry_out[m_idx] = (w1_conf, False)
            continue
        parent_node = node_map.get(m_obj.node_id) if node_map else None
        hi_img = _render_measurement_crop(page_obj, m_obj, parent_node, dpi=confirm_dpi)
        if hi_img is None:
            ocr_texts[m_idx] = txt
            if telemetry_out is not None:
                telemetry_out[m_idx] = (w1_conf, False)
            continue
        conflict_jobs.append((m_idx, txt, parsed, w1_conf, hi_img))

    if conflict_jobs:
        hi_results: dict[int, tuple[str, list[dict[str, Any]], float]] = {}
        if prefer_capi and subprocess.run is _ORIG_SUBPROCESS_RUN:
            for m_idx, _txt, _parsed, _w1_conf, hi_img in conflict_jobs:
                try:
                    hi_results[m_idx] = _run_single_crop_tesseract_best_with_conf(
                        hi_img,
                        target_map.get(m_idx),
                        dpi=confirm_dpi,
                        tmp_path=tmp_path,
                        tag=f"p{page_num}_c{m_idx}_hi",
                        prefer_capi=True,
                    )
                except Exception:
                    hi_results[m_idx] = ("", [], -1.0)
        else:
            c_workers = max(1, min(max_workers, len(conflict_jobs)))
            with ThreadPoolExecutor(max_workers=c_workers) as pool:
                hi_futures = {
                    m_idx: pool.submit(
                        _run_single_crop_tesseract_best_with_conf,
                        hi_img,
                        target_map.get(m_idx),
                        dpi=confirm_dpi,
                        tmp_path=tmp_path,
                        tag=f"p{page_num}_c{m_idx}_hi",
                        prefer_capi=prefer_capi,
                    )
                    for m_idx, _txt, _parsed, _w1_conf, hi_img in conflict_jobs
                }
                for m_idx, fut in hi_futures.items():
                    try:
                        hi_results[m_idx] = fut.result()
                    except Exception:
                        hi_results[m_idx] = ("", [], -1.0)

        for m_idx, txt, parsed, w1_conf, _hi_path in conflict_jobs:
            m_obj = target_map[m_idx]
            hi_txt, hi_parsed, hi_conf = hi_results.get(m_idx, ("", [], -1.0))
            if hi_parsed and _match_ocr_to_measurement(m_obj, hi_parsed):
                ocr_texts[m_idx] = hi_txt
                if telemetry_out is not None:
                    telemetry_out[m_idx] = (hi_conf if hi_conf >= 0.0 else w1_conf, True)
            elif _readings_agree_on_conflict(
                parsed,
                hi_parsed,
                expected_exp=_expected_sci_exponent(m_obj),
            ):
                # Prefer high-resolution confirmation text when it resolves an exponent or decimal missed at base DPI
                hi_has_exp = any(t.get("exponent") is not None for t in hi_parsed)
                w1_has_exp = any(t.get("exponent") is not None for t in parsed)
                hi_has_dec = any(t.get("has_decimal") for t in hi_parsed)
                w1_has_dec = any(t.get("has_decimal") for t in parsed)
                use_hi = (hi_has_exp and not w1_has_exp) or (hi_has_dec and not w1_has_dec)
                ocr_texts[m_idx] = hi_txt if use_hi else txt
                if telemetry_out is not None:
                    best_c = max(c for c in (w1_conf, hi_conf) if c >= 0.0) if (w1_conf >= 0.0 or hi_conf >= 0.0) else -1.0
                    telemetry_out[m_idx] = (best_c, True)
            else:
                # Two scales disagreed with each other (garbled font/serif noise) -> mark unverified
                ocr_texts[m_idx] = ""
                if telemetry_out is not None:
                    telemetry_out[m_idx] = (-1.0, False)

    return ocr_texts


_ORIG_VERIFY_PAGE_CROPS_BATCHED = _verify_page_crops_batched


def _ocr_cache_key(
    page_num: int, m: MeasurementRecord
) -> tuple[int, tuple[float, float, float, float]] | None:
    if m.bbox is None:
        return None
    x0, y0, x1, y1 = m.bbox
    return (int(page_num), (round(x0, 1), round(y0, 1), round(x1, 1), round(y1, 1)))


def _attach_ocr_visual_hypotheses(
    m: MeasurementRecord,
    ocr_tokens: list[dict[str, Any]],
    ocr_raw: str,
    *,
    ocr_conf: float | None = None,
) -> None:
    """Attach up to 2 deduplicated ``ocr_visual`` candidate hypotheses on mismatch."""
    from ..graph.contracts_v2 import ValueHypothesis
    from .hypotheses import _parse_exponents

    unit_str = str(m.unit or "")
    si_dim = _parse_exponents(unit_str)
    kept = [h for h in (m.hypotheses or []) if getattr(h, "origin", "") != "ocr_visual"]
    added: list[ValueHypothesis] = []
    seen_vals: list[float] = []
    raw_clean = ocr_raw.strip()
    log_p_geo = (
        round(-0.15 - 0.6 * (1.0 - max(0.0, min(1.0, float(ocr_conf)))), 4)
        if ocr_conf is not None and ocr_conf >= 0.0
        else -0.25
    )
    for tok in ocr_tokens:
        try:
            cand_val = float(tok["value"])
        except (TypeError, ValueError, KeyError):
            continue
        if not math.isfinite(cand_val):
            continue
        if abs(cand_val - float(m.value)) <= 1e-9 * max(1.0, abs(float(m.value))):
            continue
        if any(abs(cand_val - prev) <= 1e-9 * max(1.0, abs(prev)) for prev in seen_vals):
            continue
        seen_vals.append(cand_val)
        added.append(
            ValueHypothesis(
                value=cand_val,
                unit=unit_str,
                si_dim=si_dim,
                origin="ocr_visual",
                log_p_geo=log_p_geo,
                log_p_phys=0.0,
                raw_text=raw_clean,
            )
        )
        if len(added) >= 2:
            break
    if added or len(kept) != len(m.hypotheses or []):
        m.hypotheses = [*kept, *added]


_CONTAM_LABEL_PREFIXES = frozenset(
    {
        "am", "at", "type", "stage", "phase", "step", "level", "group",
        "mode", "model", "case", "set", "class", "grade", "tier", "zone",
        "band", "peak", "line", "channel", "layer", "sample", "device",
        "cell", "test", "run", "no", "num", "id", "fig", "figure",
        "table", "tab", "pm", "co", "no2", "so2", "ch", "c", "t", "s",
        "p", "n",
    }
)


def _is_contaminated_table_property(prop_s: str) -> bool:
    """Detect column-chaining property contamination such as 'Thickness 50' or 'χ 4.00'."""
    toks = [t for t in str(prop_s or "").split() if t]
    if len(toks) < 2:
        return False
    last_tok = toks[-1].strip(",;:")
    if not re.fullmatch(r"[-+−]?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?", last_tok):
        return False
    prev_tok = toks[-2].strip("()[]{}:.,;").lower()
    if prev_tok in _CONTAM_LABEL_PREFIXES:
        return False
    return True


def calibrate_and_verify_graph(
    graph: DocumentGraph,
    pdf_path: str | Path | None = None,
    *,
    verify_numbers: bool | str = "off",
    dpi: int = 350,
    max_workers: int = 4,
    emit_ocr_hypotheses: bool = False,
    ocr_cache: dict[tuple[int, tuple[float, float, float, float]], str] | None = None,
    use_capi: str = "auto",
    apply_calibration_map: bool = True,
) -> DocumentGraph:
    """Compute node/measurement quality scores and optionally run risk-gated visual crop verification.

    Args:
        graph: The :class:`DocumentGraph` to score and verify.
        pdf_path: Path to source PDF (falls back to ``graph.source_path``).
        verify_numbers: Verification mode — ``"off"`` (default, ``False``),
            ``"auto"`` (risk-gated: verifies only negative, scientific, uncertain,
            or low-confidence measurements), or ``"all"`` (``True``).
        dpi: Render DPI for visual crop images.
        max_workers: Thread pool concurrency for single-crop fallbacks.
    """
    mode = _normalize_verify_mode(verify_numbers)
    page_summary_map = {ps.page: ps for ps in graph.page_summaries}
    node_map: dict[str, GraphNode] = {n.node_id: n for n in graph.nodes}
    node_conf_map: dict[str, float] = {}

    # 1. Compute heuristic quality score for each GraphNode and TableNode
    for node in graph.nodes:
        ps = page_summary_map.get(node.page)
        if ps is not None:
            garbage_ratio = ps.garbage_ratio
        else:
            _, garbage_ratio = _compute_text_quality(node.text)
        quality_factor = max(0.05, 1.0 - min(1.0, 2.0 * garbage_ratio))
        base_conf = max(0.05, min(1.0, float(node.confidence)))
        node.confidence = round(max(0.05, min(1.0, base_conf * quality_factor)), 4)
        node_conf_map[node.node_id] = node.confidence
        if node.table is not None:
            node.table.confidence = node.confidence

    for tbl in graph.tables:
        if tbl.node_id in node_conf_map:
            tbl.confidence = node_conf_map[tbl.node_id]
        else:
            tbl.confidence = round(max(0.05, min(1.0, float(tbl.confidence))), 4)
            node_conf_map[tbl.node_id] = tbl.confidence

    # 2. Compute 7-signal structural & provenance trust score for each MeasurementRecord
    cmap_pages = set((graph.metadata.get("cmap_repair") or {}).get("pages_repaired") or [])
    table_map = {t.node_id: t for t in graph.tables}
    alarmed_table_ids: set[str] = {
        str(al["table_id"])
        for al in ((graph.metadata.get("conservation_audit") or {}).get("alarms") or [])
        if al.get("table_id")
    }

    # Resolve source PDF path early so live bbox grounding can inspect native text clips.
    resolved_pdf: Path | None = None
    if pdf_path is not None:
        cand = Path(pdf_path)
        if cand.is_file():
            resolved_pdf = cand
    elif graph.source_path:
        cand = Path(graph.source_path)
        if cand.is_file() and cand.suffix.lower() == ".pdf":
            resolved_pdf = cand

    # Build prose (unit, value) index for prose<->table cross-confirmation
    prose_val_index: dict[str, list[float]] = {}
    for m in graph.measurements:
        if m.source == "prose" and m.unit:
            prose_val_index.setdefault(m.unit.replace("μ", "µ").lower(), []).append(float(m.value))

    # Fast live PDF bbox grounding check (no OCR): verify printed numeric token inside padded bbox
    bbox_grounded_map: dict[int, bool] = {}
    if resolved_pdf is not None and any(m.bbox is not None and m.page >= 1 for m in graph.measurements):
        try:
            import pymupdf

            with pymupdf.open(str(resolved_pdf)) as pdf_doc:
                n_pages = len(pdf_doc)
                for idx, m in enumerate(graph.measurements):
                    if m.bbox is None or m.page < 1 or m.page > n_pages:
                        continue
                    pg = pdf_doc[m.page - 1]
                    clip = pymupdf.Rect(
                        max(0.0, float(m.bbox[0]) - 4.0),
                        max(0.0, float(m.bbox[1]) - 4.0),
                        min(float(pg.rect.width), float(m.bbox[2]) + 4.0),
                        min(float(pg.rect.height), float(m.bbox[3]) + 4.0),
                    )
                    clip_txt = (pg.get_text("text", clip=clip) or "").replace("\u2212", "-").replace("–", "-")
                    num_m = re.search(r"[-+]?\d+(?:[.,]\d+)?", str(m.raw or "").replace("\u2212", "-"))
                    tok = num_m.group(0) if num_m else str(m.value)
                    bbox_grounded_map[idx] = tok in clip_txt or f"{m.value:g}" in clip_txt
        except Exception:
            pass

    # CVG (cell-level visual grounding, deterministic): for measurements the
    # clip-text check could not ground, verify the bbox actually contains INK
    # (rendered raster, one pixmap per page). An empty bbox region means the
    # measurement points at the wrong location — a binding-inversion residue.
    ink_fraction_map: dict[int, float] = {}
    if resolved_pdf is not None:
        try:
            import pymupdf as _pm

            _INK_DPI = 100
            with _pm.open(str(resolved_pdf)) as _idoc:
                _ink_pix_cache: dict[int, tuple[int, int, bytes, int]] = {}
                for idx, m in enumerate(graph.measurements):
                    if m.bbox is None or m.page < 1 or m.page > len(_idoc):
                        continue
                    if bbox_grounded_map.get(idx) is True:
                        continue
                    if m.page not in _ink_pix_cache:
                        _ipix = _idoc[m.page - 1].get_pixmap(
                            dpi=_INK_DPI, colorspace=_pm.csGRAY, alpha=False
                        )
                        _ink_pix_cache[m.page] = (
                            _ipix.width,
                            _ipix.height,
                            _ipix.samples,
                            _ipix.stride,
                        )
                    _w, _h, _samples, _stride = _ink_pix_cache[m.page]
                    _scale = _INK_DPI / 72.0
                    _bx0 = max(0, int(float(m.bbox[0]) * _scale))
                    _by0 = max(0, int(float(m.bbox[1]) * _scale))
                    _bx1 = min(_w, int(float(m.bbox[2]) * _scale))
                    _by1 = min(_h, int(float(m.bbox[3]) * _scale))
                    if _bx1 <= _bx0 or _by1 <= _by0:
                        ink_fraction_map[idx] = 0.0
                        continue
                    _ink = 0
                    _area = 0
                    for _yy in range(_by0, _by1):
                        _row = _samples[_yy * _stride : _yy * _stride + _w]
                        _seg = _row[_bx0:_bx1]
                        _ink += sum(1 for _p in _seg if _p < 200)
                        _area += _bx1 - _bx0
                    ink_fraction_map[idx] = _ink / max(1, _area)
        except Exception:  # noqa: BLE001 - grounding must never break calibration
            ink_fraction_map = {}

    struct_bind_factor: dict[int, float] = {}
    for idx, m in enumerate(graph.measurements):
        flags: list[str] = list(getattr(m, "review_flags", None) or [])
        # Range-midpoint honesty: the emitted value is an interpolation not
        # present verbatim in the source. Declare it — half-width becomes the
        # uncertainty and a review flag routes it to selective-automation
        # gating instead of silently passing as a directly stated value.
        if (
            getattr(m, "range_min", None) is not None
            and getattr(m, "range_max", None) is not None
            and m.uncertainty is None
        ):
            try:
                r_lo = float(m.range_min)
                r_hi = float(m.range_max)
                if r_hi >= r_lo:
                    m.uncertainty = round(0.5 * (r_hi - r_lo), 10)
                    if "range_midpoint" not in flags:
                        flags.append("range_midpoint")
            except (TypeError, ValueError):
                pass
        # Range midpoints are interpolations, not directly stated values: they
        # must never auto-pass selective-automation acceptance (any source).
        if "range_midpoint" in flags:
            m.auto_accept = False
        base = node_conf_map.get(m.node_id, float(m.confidence))
        p_digit = base * 0.90
        p_struct = 1.0
        p_bind = 1.0
        has_si = m.si_base_value is not None and m.dimension is not None
        prop_s = str(m.property_name or "").strip()
        ent_s = str(m.entity or "").strip()
        has_prop = bool(prop_s)
        has_ent = bool(ent_s)
        is_table = m.source in {"table_cell", "table_header_inherited"}
        parent_node = node_map.get(m.node_id)

        if has_si:
            p_digit += 0.04
        else:
            p_digit -= 0.08
            if "missing_si" not in flags:
                flags.append("missing_si")
        if has_prop:
            p_digit += 0.03
        else:
            p_bind *= 0.90
        if has_ent:
            p_digit += 0.01
        if m.bbox is not None:
            p_digit += 0.02
        else:
            p_digit -= 0.15
            if "missing_bbox" not in flags:
                flags.append("missing_bbox")
        if is_table and has_si:
            p_digit += 0.02
        if not is_table and not has_prop and not has_ent:
            p_bind *= 0.88
        if not is_table and not has_prop and len(str(m.unit or "").strip()) <= 1:
            p_bind *= 0.90
        if parent_node is not None and parent_node.kind in {"caption", "equation"} and not has_prop:
            p_bind *= 0.92
        if m.page in cmap_pages:
            p_digit -= 0.06
            if "cmap_repaired" not in flags:
                flags.append("cmap_repaired")

        # Additional 7-signal calibration for table measurements & live bbox grounding
        if idx in bbox_grounded_map and not bbox_grounded_map[idx]:
            p_digit -= 0.25
            if "bbox_token_missing" not in flags:
                flags.append("bbox_token_missing")

        # CVG: an empty bbox region means the measurement points at nothing —
        # the binding-inversion residue. Deterministic raster check, penalty
        # plus auto-accept suppression.
        _ink_frac = ink_fraction_map.get(idx)
        if _ink_frac is not None and _ink_frac < 0.004:
            p_digit *= 0.70
            if "bbox_ink_missing" not in flags:
                flags.append("bbox_ink_missing")
            m.auto_accept = False

        if is_table:
            tbl_obj = table_map.get(m.node_id)
            sb_tag = (tbl_obj.source_backend or "").lower() if tbl_obj is not None else ""
            if tbl_obj is not None and (
                int(tbl_obj.header_rows or 1) > 1
                or any(
                    k in sb_tag
                    for k in (
                        "booktabs",
                        "slanet",
                        "caption_rescue",
                        "apex_booktabs",
                        "apex_tessellation",
                        "apex_borderless",
                        "apex_outer_box",
                        "vgrid",
                        "tess",
                    )
                )
            ):
                p_bind *= 0.86
            else:
                p_bind *= 0.92
            is_caption_or_heading_ent = (
                ent_s.lower().startswith("table ")
                or (bool(tbl_obj := table_map.get(m.node_id)) and bool(tbl_obj.caption) and ent_s == str(tbl_obj.caption).strip())
                or bool(re.match(r"^\d+(?:\.\d+)+\s+[A-Z]", ent_s))
            )
            is_numeric_only_ent = bool(
                ent_s and re.fullmatch(r"[\(\[\s\d.,±+\-–—−/%<>]+[\)\]]?", ent_s)
            )
            is_fallback_ent = (
                "fallback_entity" in flags
                or not ent_s
                or ent_s.lower() in {"sample", "calibration"}
                or is_caption_or_heading_ent
                or is_numeric_only_ent
            )
            if is_fallback_ent:
                p_bind *= 0.50
                if "fallback_entity" not in flags:
                    flags.append("fallback_entity")
                if "weak_entity" not in flags:
                    flags.append("weak_entity")
                if is_caption_or_heading_ent or is_numeric_only_ent:
                    m.auto_accept = False
            if (
                not prop_s
                or re.fullmatch(r"col_\d+", prop_s)
                or (len(prop_s) == 1 and prop_s.isalpha())
            ):
                p_bind *= 0.68
                if "weak_property" not in flags:
                    flags.append("weak_property")
            if _is_contaminated_table_property(prop_s):
                p_bind *= 0.45
                if "contaminated_property" not in flags:
                    flags.append("contaminated_property")
                m.auto_accept = False
            tbl_obj = table_map.get(m.node_id)
            if tbl_obj is not None:
                if (
                    (
                        any(k in sb_tag for k in ("caption_rescue", "apex_borderless"))
                        and tbl_obj.header_rows <= 1
                    )
                    or float(tbl_obj.confidence) < 0.80
                ):
                    p_struct *= 0.80
                    if "fragile_table_structure" not in flags:
                        flags.append("fragile_table_structure")
                elif "tess" in sb_tag and tbl_obj.header_rows <= 1:
                    p_struct *= 0.88
                    if "unruled_shaded_structure" not in flags:
                        flags.append("unruled_shaded_structure")
                if tbl_obj.header_rows > 1 and any(
                    str(h or "").strip().startswith(":") for h in (tbl_obj.col_headers or [])
                ):
                    p_struct *= 0.88
                    if "spanning_header_ambiguity" not in flags:
                        flags.append("spanning_header_ambiguity")
            has_empty_unit_header = bool(_EMPTY_UNIT_PARENS_RE.search(prop_s))
            if not has_empty_unit_header and tbl_obj is not None:
                hdr_n = max(1, min(int(tbl_obj.header_rows or 1), len(tbl_obj.rows))) if tbl_obj.rows else 0
                hdr_candidates = list(tbl_obj.col_headers or []) + [
                    str(c or "") for r in (tbl_obj.rows or [])[:hdr_n] for c in r
                ]
                prop_low = prop_s.lower()
                for hc in hdr_candidates:
                    if not hc or not _EMPTY_UNIT_PARENS_RE.search(hc):
                        continue
                    hc_base = hc.split("(")[0].split("[")[0].strip().lower()
                    if not prop_low or prop_low in hc.lower() or (hc_base and hc_base == prop_low):
                        has_empty_unit_header = True
                        break
            if has_empty_unit_header:
                p_struct *= 0.78
                if "empty_unit_header" not in flags:
                    flags.append("empty_unit_header")
                m.auto_accept = False
            if m.node_id and m.node_id in alarmed_table_ids:
                p_struct *= 0.70
                if "table_conservation_alarm" not in flags:
                    flags.append("table_conservation_alarm")
                m.auto_accept = False
            u_key = str(m.unit or "").replace("μ", "µ").lower()
            if "cross_corroborated" in flags or (
                u_key in prose_val_index
                and any(
                    abs(pv - float(m.value)) <= max(1e-6, 0.01 * abs(float(m.value)))
                    for pv in prose_val_index[u_key]
                )
            ):
                p_bind = min(0.97, p_bind * 1.06)

        p_digit = max(0.05, min(1.0, p_digit))
        sb_factor = max(0.05, min(1.0, p_struct * p_bind))
        struct_bind_factor[idx] = sb_factor
        m.review_flags = flags
        m.confidence = round(max(0.05, min(1.0, p_digit * sb_factor)), 4)

    # 3. Determine verification targets by mode & risk gate
    checked = 0
    verified = 0
    mismatched = 0
    skipped = 0

    targets_by_page: dict[int, list[tuple[int, MeasurementRecord]]] = {}
    if mode == "off":
        for m in graph.measurements:
            m.verified_by_ocr = None
            m.verification_status = "unverified"
    else:
        for idx, m in enumerate(graph.measurements):
            ps = page_summary_map.get(m.page)
            if ps is not None and ps.ocr_triggered:
                m.verified_by_ocr = None
                m.verification_status = "skipped"
                skipped += 1
                continue
            if mode == "auto":
                risky, _reason = _is_high_risk(
                    m,
                    node_map.get(m.node_id),
                    ps,
                    node_confidence=node_conf_map.get(m.node_id),
                )
                if not risky:
                    m.verified_by_ocr = None
                    m.verification_status = "skipped"
                    skipped += 1
                    continue
            if m.bbox is None or m.page < 1:
                m.verified_by_ocr = None
                m.verification_status = "unverified"
                continue
            targets_by_page.setdefault(m.page, []).append((idx, m))

    # 4. Run batched visual crop verification when targets exist

    ocr_telemetry_by_page: dict[int, dict[int, tuple[float, bool]]] = {}
    if targets_by_page:
        if resolved_pdf is None or shutil.which("tesseract") is None:
            for page_targets in targets_by_page.values():
                for _idx, m in page_targets:
                    m.verified_by_ocr = None
                    m.verification_status = "unverified"
            if shutil.which("tesseract") is None:
                graph.warnings.append("Visual digit verification skipped: tesseract binary not found.")
        else:
            try:
                uncached_by_page: dict[int, list[tuple[int, MeasurementRecord]]] = {}
                ocr_texts_by_page: dict[int, dict[int, str]] = {}
                for page_num, page_targets in sorted(targets_by_page.items()):
                    cached_page: dict[int, str] = {}
                    uncached_page: list[tuple[int, MeasurementRecord]] = []
                    for m_idx, m in page_targets:
                        ckey = _ocr_cache_key(page_num, m) if ocr_cache is not None else None
                        if ckey is not None and ckey in ocr_cache:
                            cached_page[m_idx] = ocr_cache[ckey]
                        else:
                            uncached_page.append((m_idx, m))
                    ocr_texts_by_page[page_num] = cached_page
                    if uncached_page:
                        uncached_by_page[page_num] = uncached_page

                if uncached_by_page:
                    import pymupdf
                    from ._tesseract_capi import is_capi_loaded

                    total_uncached = sum(len(v) for v in uncached_by_page.values())
                    capi_mode = str(use_capi).strip().lower()
                    if capi_mode == "off":
                        prefer_capi = False
                    elif capi_mode == "on":
                        prefer_capi = True
                    else:
                        prefer_capi = is_capi_loaded() or (total_uncached >= 6)

                    doc = pymupdf.open(str(resolved_pdf))
                    try:
                        with tempfile.TemporaryDirectory(prefix="superextract_verify_") as tmpdir:
                            tmp_path = Path(tmpdir)
                            for page_num, uncached_targets in sorted(uncached_by_page.items()):
                                if page_num < 1 or page_num > len(doc):
                                    continue
                                page_obj = doc[page_num - 1]
                                page_tel: dict[int, tuple[float, bool]] = {}
                                if _verify_page_crops_batched is _ORIG_VERIFY_PAGE_CROPS_BATCHED:
                                    fetched = _verify_page_crops_batched(
                                        page_obj,
                                        uncached_targets,
                                        tmp_path,
                                        page_num=page_num,
                                        dpi=dpi,
                                        max_workers=max_workers,
                                        node_map=node_map,
                                        prefer_capi=prefer_capi,
                                        telemetry_out=page_tel,
                                    )
                                else:
                                    fetched = _verify_page_crops_batched(
                                        page_obj,
                                        uncached_targets,
                                        tmp_path,
                                        page_num=page_num,
                                        dpi=dpi,
                                        max_workers=max_workers,
                                        node_map=node_map,
                                        prefer_capi=prefer_capi,
                                    )
                                ocr_texts_by_page[page_num].update(fetched)
                                if page_tel:
                                    ocr_telemetry_by_page[page_num] = page_tel
                                if ocr_cache is not None:
                                    for m_idx, m in uncached_targets:
                                        ckey = _ocr_cache_key(page_num, m)
                                        if ckey is not None and m_idx in fetched:
                                            ocr_cache[ckey] = fetched[m_idx]
                    finally:
                        doc.close()

                for page_num, page_targets in sorted(targets_by_page.items()):
                    ocr_texts = ocr_texts_by_page.get(page_num, {})
                    page_tel = ocr_telemetry_by_page.get(page_num, {})
                    for m_idx, m in page_targets:
                        ocr_raw = ocr_texts.get(m_idx, "")
                        ocr_conf, multi_scale = page_tel.get(m_idx, (-1.0, False))
                        ocr_tokens = _parse_ocr_numeric_tokens(ocr_raw)
                        if not ocr_tokens:
                            m.verified_by_ocr = None
                            m.verification_status = "unverified"
                            continue
                        checked += 1
                        sb_factor = struct_bind_factor.get(m_idx, 1.0)
                        if _match_ocr_to_measurement(m, ocr_tokens):
                            m.verified_by_ocr = True
                            m.verification_status = "verified"
                            ocr_cap = 0.995 if "cross_corroborated" in m.review_flags else 0.97
                            if ocr_conf >= 0.80:
                                p_digit_ocr = min(ocr_cap, max(m.confidence / max(0.05, sb_factor) * 1.04, 0.94))
                            elif ocr_conf >= 0.50:
                                p_digit_ocr = min(ocr_cap, m.confidence / max(0.05, sb_factor) * 1.02)
                            elif ocr_conf >= 0.0:
                                p_digit_ocr = min(min(0.96, ocr_cap), m.confidence / max(0.05, sb_factor) * 1.005)
                            else:
                                p_digit_ocr = min(ocr_cap, m.confidence / max(0.05, sb_factor) * 1.02)
                            m.confidence = round(max(0.05, min(0.995, p_digit_ocr * sb_factor)), 4)
                            verified += 1
                        else:
                            m.verified_by_ocr = False
                            m.verification_status = "mismatch"
                            m.auto_accept = False
                            if ocr_conf >= 0.70 and multi_scale:
                                m.confidence = round(max(0.05, m.confidence * 0.35), 4)
                            elif ocr_conf >= 0.70:
                                m.confidence = round(max(0.05, m.confidence * 0.45), 4)
                            elif 0.0 <= ocr_conf < 0.45:
                                m.confidence = round(max(0.05, m.confidence * 0.65), 4)
                            else:
                                m.confidence = round(max(0.05, m.confidence * 0.55), 4)
                            mismatched += 1
                            if emit_ocr_hypotheses:
                                _attach_ocr_visual_hypotheses(
                                    m,
                                    ocr_tokens,
                                    ocr_raw,
                                    ocr_conf=ocr_conf if ocr_conf >= 0.0 else None,
                                )
                            parsed_vals = [t["value"] for t in ocr_tokens]
                            graph.warnings.append(
                                f"Numeric verification mismatch on page {m.page} for '{m.raw}' "
                                f"(expected {m.value}): visual OCR read {parsed_vals} from {ocr_raw.strip()!r}."
                            )
            except Exception as exc:
                graph.warnings.append(f"Visual digit verification skipped: {exc}")

    # 5. Update per-page mean quality_score / confidence and record verification_stats
    for ps in graph.page_summaries:
        page_nodes = [n.confidence for n in graph.nodes if n.page == ps.page]
        page_meas = [m.confidence for m in graph.measurements if m.page == ps.page]
        all_scores = page_nodes + page_meas
        if all_scores:
            ps.mean_confidence = round(sum(all_scores) / len(all_scores), 4)
        else:
            ps.mean_confidence = round(max(0.05, min(1.0, 1.0 - min(1.0, 2.0 * ps.garbage_ratio))), 4)

    graph.metadata["verification_stats"] = {
        "mode": mode,
        "total": len(graph.measurements),
        "checked": checked,
        "verified": verified,
        "mismatched": mismatched,
        "skipped": skipped,
    }
    if bbox_grounded_map:
        graph.metadata["calibration_summary"] = {
            "bbox_checked": len(bbox_grounded_map),
            "bbox_grounded": sum(1 for v in bbox_grounded_map.values() if v),
            "bbox_grounded_rate": round(
                sum(1 for v in bbox_grounded_map.values() if v) / len(bbox_grounded_map), 4
            ),
        }
    if apply_calibration_map:
        _apply_calibration_map(graph)
    else:
        graph.metadata["calibration_map"] = {"applied": False, "reason": "disabled"}
    return graph


@lru_cache(maxsize=1)
def _load_calibration_map() -> dict[str, Any] | None:
    """Fitted monotone confidence map (benchmarks/fit_calibration_map.py).

    Fitted on INSPECTED corpora only; validated out-of-sample by the next
    zero-touch holdout per the AGENTS.md §5 gate.
    """
    path = Path(__file__).resolve().parent / "calibration_map.json"
    try:
        data = json.loads(path.read_text())
        knots = data.get("knots") or []
        if len(knots) >= 2:
            return data
    except Exception:  # noqa: BLE001 - missing/corrupt map = uncalibrated run
        pass
    return None


def _apply_calibration_map(graph: Any) -> None:
    """Apply the fitted monotone confidence map (idempotent per measurement)."""
    fit = _load_calibration_map()
    if fit is None:
        return
    knots = [(float(x), float(y)) for x, y in fit["knots"]]
    applied = 0
    for m in graph.measurements:
        flags = list(getattr(m, "review_flags", None) or [])
        if "conf_calibrated" in flags:
            continue
        c = float(getattr(m, "confidence", 0.0) or 0.0)
        if c <= 0.0:
            continue
        # monotone piecewise-linear interpolation over the fitted knots
        if c <= knots[0][0]:
            p = knots[0][1]
        elif c >= knots[-1][0]:
            p = knots[-1][1]
        else:
            p = c
            for i in range(len(knots) - 1):
                x0, y0 = knots[i]
                x1, y1 = knots[i + 1]
                if x0 <= c <= x1:
                    p = y0 if x1 == x0 else y0 + (c - x0) / (x1 - x0) * (y1 - y0)
                    break
        m.confidence = round(max(0.05, min(1.0, p)), 4)
        if "conf_calibrated" not in flags:
            flags.append("conf_calibrated")
        m.review_flags = flags
        applied += 1
    if applied:
        graph.metadata["calibration_map"] = {
            "applied": True,
            "n_knots": len(knots),
            "fitted_at": fit.get("fitted_at"),
            "fitted_on": fit.get("n_pairs"),
        }


__all__ = ["calibrate_and_verify_graph"]
