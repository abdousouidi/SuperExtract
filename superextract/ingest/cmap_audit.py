"""Low-level ``/ToUnicode`` CMap and ``/Encoding /Differences`` parsing.

A PDF font may carry two independent statements about what a byte code means:
the glyph *name* in ``/Encoding /Differences`` (``hyphen``, ``five``) and the
Unicode target in ``/ToUnicode``.  When the producer writes both, they must
agree.  A mismatch is an exact, zero-false-positive signal that the CMap is
corrupt.  When no names exist this module still hands back the parsed
``/ToUnicode`` mapping so the shape and Rosetta detectors can work.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

# Glyph names that can silently change a number.  Deliberately narrow: the
# audit never rewrites letters, ligatures, or symbols outside this set.
_AGL: dict[str, str] = {
    "zero": "0", "one": "1", "two": "2", "three": "3", "four": "4",
    "five": "5", "six": "6", "seven": "7", "eight": "8", "nine": "9",
    "period": ".", "comma": ",", "hyphen": "-", "minus": "\u2212",
    "plus": "+", "space": " ", "slash": "/", "colon": ":",
    "plusminus": "\u00b1", "multiply": "\u00d7", "divide": "\u00f7",
    "percent": "%", "degree": "\u00b0", "mu": "\u00b5",
    "endash": "\u2013", "emdash": "\u2014",
}

# Shape classes collapse typographic variants that carry the same value.
_DASH_FAMILY = ("-", "\u2212", "\u2013", "\u2014")
_CLASSES = tuple("0123456789") + (".", "+", "-", " ")

_SUBSET_PREFIX_RE = re.compile(r"^[A-Z]{6}\+")
_DIFF_RE = re.compile(r"/Differences\s*\[(.*?)\]", re.S)
_DIFF_TOKEN_RE = re.compile(r"(\d+)|/([^\s/\[\]]+)")
_BFCHAR_RE = re.compile(r"<([0-9A-Fa-f]+)>\s*<([0-9A-Fa-f]+)>")
_BFRANGE_RE = re.compile(r"<([0-9A-Fa-f]+)>\s*<([0-9A-Fa-f]+)>\s*<([0-9A-Fa-f]+)>")
_INT_TOKEN_RE = re.compile(r"(?<!\d)(\d+)(?!\d)")

_CONFIDENCE_FLOOR = 0.95
_MAX_FINGERPRINTS = 256
_OPERATOR_MARGIN = 0.25
_OPERATOR_MAX_DISTANCE = 0.22


def _strip_subset(name: str) -> str:
    return _SUBSET_PREFIX_RE.sub("", name or "")


def _shape_class(symbol: str) -> str:
    return "-" if symbol in _DASH_FAMILY else symbol


def _decode_utf16(hex_text: str) -> str:
    """Decode a UTF-16BE hex string, including ligatures and surrogate pairs."""
    try:
        raw = bytes.fromhex(hex_text)
    except ValueError:
        return ""
    if not raw:
        return ""
    try:
        return raw.decode("utf-16-be", errors="replace")
    except (UnicodeDecodeError, ValueError):
        return ""


def _parse_differences(text: str) -> dict[int, str]:
    match = _DIFF_RE.search(text)
    if not match:
        return {}
    names: dict[int, str] = {}
    code = 0
    for number, name in _DIFF_TOKEN_RE.findall(match.group(1)):
        if number:
            code = int(number)
        else:
            names[code] = name
            code += 1
    return names


def _parse_tounicode(raw: bytes) -> dict[int, str]:
    text = re.sub(r"%[^\r\n]*", "", raw.decode("latin1"))
    mapping: dict[int, str] = {}
    for block in re.finditer(r"beginbfchar(.*?)endbfchar", text, re.S):
        for source, destination in _BFCHAR_RE.findall(block.group(1)):
            mapping[int(source, 16)] = _decode_utf16(destination)
    for block in re.finditer(r"beginbfrange(.*?)endbfrange", text, re.S):
        # CMap records are whitespace-delimited and arrays may span lines.
        # Consume complete entries so destinations cannot become source codes.
        entries = re.finditer(
            r"<([0-9A-Fa-f]+)>\s*<([0-9A-Fa-f]+)>\s*(?:<([0-9A-Fa-f]+)>|\[[^\]]*\])",
            block.group(1),
        )
        for entry in entries:
            low, high, destination = entry.groups()
            if destination is None:
                continue
            low_i, high_i = int(low, 16), int(high, 16)
            decoded = _decode_utf16(destination)
            if high_i < low_i or not decoded:
                continue
            if low_i == high_i:
                mapping[low_i] = decoded
                continue
            if len(decoded) != 1:
                continue
            base = ord(decoded)
            for offset in range(high_i - low_i + 1):
                if base + offset > 0x10FFFF:
                    break
                mapping[low_i + offset] = chr(base + offset)
    return mapping


@dataclass(frozen=True)
class NameMismatch:
    code: int
    name: str
    expected: str
    observed: str


@dataclass(frozen=True)
class FontAudit:
    base_font: str
    xref: int
    used_codes: tuple[int, ...]
    mismatches: tuple[NameMismatch, ...]
    # ``(code, observed, expected)`` for an ASCII digit block whose CMap
    # destinations are a permutation of 0-9 instead of the canonical order.
    # This is structural evidence, independent of any glyph rendering.
    digit_rotation: tuple[tuple[int, str, str], ...] = ()

    @property
    def suspect(self) -> bool:
        return bool(self.mismatches)


def _font_object(doc, xref: int) -> str:
    try:
        return doc.xref_object(xref) or ""
    except Exception:
        return ""


def _encoding_text(doc, obj: str) -> str:
    match = re.search(r"/Encoding\s+(\d+)\s+0\s+R", obj)
    if match:
        return _font_object(doc, int(match.group(1)))
    return obj if "/Differences" in obj else ""


def audit_fonts(doc) -> list[FontAudit]:
    """Cross-check every page font's ``/ToUnicode`` against its glyph names."""
    seen: set[int] = set()
    audits: list[FontAudit] = []
    for page_index in range(len(doc)):
        try:
            fonts = doc.get_page_fonts(page_index, full=True)
        except Exception:
            continue
        for entry in fonts:
            xref = int(entry[0])
            if xref in seen:
                continue
            seen.add(xref)
            obj = _font_object(doc, xref)
            if not obj:
                continue
            base_font = _strip_subset(str(entry[3] or ""))
            match = re.search(r"/ToUnicode\s+(\d+)\s+0\s+R", obj)
            if not match:
                continue
            try:
                raw = doc.xref_stream(int(match.group(1))) or b""
            except Exception:
                continue
            tounicode = _parse_tounicode(raw)
            if not tounicode:
                continue
            first = re.search(r"/FirstChar\s+(\d+)", obj)
            last = re.search(r"/LastChar\s+(\d+)", obj)
            if first and last and int(last.group(1)) >= int(first.group(1)):
                used = tuple(
                    code
                    for code in range(int(first.group(1)), int(last.group(1)) + 1)
                    if code in tounicode
                )
            else:
                used = tuple(sorted(tounicode))
            names = _parse_differences(_encoding_text(doc, obj))
            mismatches: list[NameMismatch] = []
            for code in used:
                name = names.get(code)
                if not name:
                    continue
                expected = _AGL.get(name)
                observed = tounicode.get(code, "")
                if expected is None or len(observed) != 1:
                    continue
                if observed != expected and _shape_class(observed) != _shape_class(expected):
                    mismatches.append(NameMismatch(code, name, expected, observed))
            rotation: tuple[tuple[int, str, str], ...] = ()
            digit_codes = range(0x30, 0x3A)
            if not any(code in names for code in digit_codes) and all(
                code in tounicode for code in digit_codes
            ):
                observed_digits = tuple(tounicode[code] for code in digit_codes)
                canonical = tuple(str(code - 0x30) for code in digit_codes)
                if (
                    all(len(value) == 1 and value.isdigit() for value in observed_digits)
                    and len(set(observed_digits)) == 10
                    and observed_digits != canonical
                ):
                    rotation = tuple(
                        (code, observed_digits[code - 0x30], canonical[code - 0x30])
                        for code in digit_codes
                        if observed_digits[code - 0x30] != canonical[code - 0x30]
                    )
            audits.append(
                FontAudit(
                    base_font=base_font,
                    xref=xref,
                    used_codes=used,
                    mismatches=tuple(mismatches),
                    digit_rotation=rotation,
                )
            )
    return audits


