"""Apply a :class:`~.cmap_decrypt.CmapRepairPlan` to a PDF's ``/ToUnicode``.

The plan says *which glyph is wrong*, but a glyph is identified by GID while a
``/ToUnicode`` CMap is keyed by character *code*.  Bridging the two needs one
extra step, and it is the step that makes the repair safe:

* when ``/Encoding /Differences`` names the code, only the exact source code
  recorded by the audit may be patched (``period`` for ``.``, not the
  neighbouring ``space`` that also decodes to ``' '``);
* otherwise only codes inside ``FirstChar..LastChar`` are eligible, and a repair
  is applied only if that leaves exactly one candidate.

The stream is patched surgically: only the targeted destinations change.  The
original ``begincodespacerange`` widths, multi-character ligature destinations,
comments and every untouched ``bfchar``/``bfrange`` entry survive byte-for-byte.
Rewriting the stream instead of the extracted spans means every consumer --
``get_text("dict")``, table cells, markdown -- sees corrected text while bboxes,
origins and provenance stay identical.
"""

from __future__ import annotations

import re
from collections import defaultdict
from typing import Any

from .cmap_audit import (
    _AGL,
    _BFCHAR_RE,
    _BFRANGE_RE,
    _encoding_text,
    _parse_differences,
    _parse_tounicode,
    _shape_class,
)
from .cmap_decrypt import CmapRepairPlan, GlyphRepair

_TOUNICODE_RE = re.compile(r"/ToUnicode\s+(\d+)\s+0\s+R")
_FIRST_CHAR_RE = re.compile(r"/FirstChar\s+(\d+)")
_LAST_CHAR_RE = re.compile(r"/LastChar\s+(\d+)")
_BLOCK_RE = re.compile(
    r"(?P<char_count>\d+)\s+beginbfchar(?P<char>.*?)endbfchar"
    r"|(?P<range_count>\d+)\s+beginbfrange(?P<range>.*?)endbfrange",
    re.S,
)
_BFRANGE_ARRAY_RE = re.compile(
    r"<([0-9A-Fa-f]+)>\s*<([0-9A-Fa-f]+)>\s*\[(.*?)\]", re.S
)

_CMAP_HEAD = (
    "/CIDInit /ProcSet findresource begin",
    "12 dict begin",
    "begincmap",
    "/CIDSystemInfo << /Registry (Adobe) /Ordering (UCS) /Supplement 0 >> def",
    "/CMapName /Adobe-Identity-UCS def",
    "/CMapType 2 def",
    "1 begincodespacerange",
    "<0000> <FFFF>",
    "endcodespacerange",
)
_CMAP_TAIL = (
    "endcmap",
    "CMapName currentdict /CMap defineresource pop",
    "end",
    "end",
)
_CHUNK = 100


def emit_cmap(mapping: dict[int, str]) -> bytes:
    """Serialize a code -> symbol map as a deterministic ``bfchar`` CMap.

    Kept for callers that build a CMap from scratch.  Repairs use the surgical
    path below so an existing stream keeps its codespaces and ligatures.
    """
    lines = list(_CMAP_HEAD)
    items = sorted((code, symbol) for code, symbol in mapping.items() if len(symbol) == 1)
    for start in range(0, len(items), _CHUNK):
        chunk = items[start : start + _CHUNK]
        lines.append(f"{len(chunk)} beginbfchar")
        lines.extend(f"<{code:04X}> <{_utf16_hex(symbol)}>" for code, symbol in chunk)
        lines.append("endbfchar")
    lines.extend(_CMAP_TAIL)
    return "\n".join(lines).encode("latin1")


def _utf16_hex(symbol: str) -> str:
    return symbol.encode("utf-16-be").hex().upper()


def _chunk_entries(kind: str, entries: list[str]) -> list[str]:
    lines: list[str] = []
    for start in range(0, len(entries), _CHUNK):
        chunk = entries[start : start + _CHUNK]
        lines.append(f"{len(chunk)} begin{kind}")
        lines.extend(chunk)
        lines.append(f"end{kind}")
    return lines


def _patch_bfchar_block(
    count: str, content: str, targets: dict[int, str], applied: set[int]
) -> str | None:
    def replace(match: re.Match[str]) -> str:
        code = int(match.group(1), 16)
        new_symbol = targets.get(code)
        if new_symbol is None:
            return match.group(0)
        applied.add(code)
        return f"<{match.group(1)}> <{_utf16_hex(new_symbol)}>"

    patched = _BFCHAR_RE.sub(replace, content)
    return f"{count} beginbfchar{patched}endbfchar" if patched != content else None


def _range_line(low: int, high: int, destination: int, width: int, dest_width: int) -> str:
    return (
        f"<{low:0{width}X}> <{high:0{width}X}> "
        f"<{destination:0{dest_width}X}>"
    )


def _patch_bfrange_block(
    content: str, targets: dict[int, str], applied: set[int]
) -> str | None:
    if "[" in content or "]" in content:
        # Array destinations (``<lo> <hi> [<dst> ...]``) are not triples; keep
        # the whole block byte-for-byte instead of mistaking an array element
        # for a source range.
        return None
    ranges: list[str] = []
    chars: list[str] = []
    other: list[str] = []
    touched = False
    for line in content.splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        matches = list(_BFRANGE_RE.finditer(stripped))
        if not matches:
            if stripped.startswith("%"):
                other.append(stripped)
                continue
            # Array destinations and other non-incrementing forms cannot be
            # split safely; leave the whole block untouched.
            return None
        if len(matches) != 1:
            # Multiple entries on one line are unusual and unsafe to split.
            if any(
                int(match.group(1), 16) <= code <= int(match.group(2), 16)
                for match in matches
                for code in targets
            ):
                return None
            ranges.append(stripped)
            continue
        match = matches[0]
        low = int(match.group(1), 16)
        high = int(match.group(2), 16)
        destination_hex = match.group(3)
        destination = int(destination_hex, 16)
        hits = [code for code in targets if low <= code <= high]
        if not hits:
            ranges.append(stripped)
            continue
        if len(destination_hex) > 4:
            # A multi-character (ligature) destination cannot be incremented
            # safely; leave that range exactly as the producer wrote it.
            ranges.append(stripped)
            continue
        touched = True
        width = len(match.group(1))
        dest_width = len(destination_hex)
        start: int | None = None
        for code in range(low, high + 1):
            if code in targets:
                if start is not None:
                    ranges.append(
                        _range_line(
                            start, code - 1, destination + (start - low), width, dest_width
                        )
                    )
                    start = None
                chars.append(f"<{code:0{width}X}> <{_utf16_hex(targets[code])}>")
                applied.add(code)
            elif start is None:
                start = code
        if start is not None:
            ranges.append(
                _range_line(start, high, destination + (start - low), width, dest_width)
            )
    if not touched:
        return None
    lines = other + _chunk_entries("bfrange", ranges) + _chunk_entries("bfchar", chars)
    return "\n" + "\n".join(lines) + "\n"


def _target_widths(
    text: str, targets: dict[int, str]
) -> dict[int, set[int]] | None:
    """Return the source-code hex widths each target code appears with.

    Array-form ranges (``<lo> <hi> [<dst> ...]``) are width-bearing entries
    too.  Any other non-comment range content is unparseable, so width
    uniqueness cannot be proven and the patch must be declined.
    """
    widths: dict[int, set[int]] = defaultdict(set)
    for block in _BLOCK_RE.finditer(text):
        if block.group("char") is not None:
            for source, _ in _BFCHAR_RE.findall(block.group("char")):
                code = int(source, 16)
                if code in targets:
                    widths[code].add(len(source))
            continue
        for raw_line in block.group("range").splitlines():
            line = raw_line.split("%", 1)[0].strip()
            if not line:
                continue
            array = _BFRANGE_ARRAY_RE.fullmatch(line)
            if array is not None:
                low, high = array.group(1), array.group(2)
            else:
                triple = _BFRANGE_RE.fullmatch(line)
                if triple is None:
                    return None
                low, high = triple.group(1), triple.group(2)
            low_i, high_i = int(low, 16), int(high, 16)
            for code in targets:
                if low_i <= code <= high_i:
                    widths[code].add(len(low))
    return widths


def patch_cmap_stream(raw: bytes, targets: dict[int, str]) -> tuple[bytes, set[int]] | None:
    """Patch only ``targets`` inside an existing CMap stream.

    A target whose code appears with more than one source byte width is
    ambiguous (``<35>`` and ``<0035>`` are different codes that collapse to the
    same integer), so it is declined rather than patching both entries.

    Returns ``(new_bytes, applied_codes)`` or ``None`` when no target occurs.
    """
    text = raw.decode("latin1", errors="replace")
    widths = _target_widths(text, targets)
    if widths is None:
        return None
    ambiguous = {code for code, seen in widths.items() if len(seen) > 1}
    if ambiguous:
        targets = {code: symbol for code, symbol in targets.items() if code not in ambiguous}
        if not targets:
            return None
    applied: set[int] = set()
    parts: list[str] = []
    position = 0
    for block in _BLOCK_RE.finditer(text):
        parts.append(text[position : block.start()])
        is_char = block.group("char") is not None
        content = block.group("char") if is_char else block.group("range")
        block_applied: set[int] = set()
        if is_char:
            replacement = _patch_bfchar_block(
                block.group("char_count"), content, targets, block_applied
            )
        else:
            replacement = _patch_bfrange_block(content, targets, block_applied)
        if replacement is not None:
            applied |= block_applied
            parts.append(replacement)
        else:
            parts.append(block.group(0))
        position = block.end()
    parts.append(text[position:])
    if not applied:
        return None
    return "".join(parts).encode("latin1"), applied


def _select_codes(
    mapping: dict[int, str],
    old: str,
    new: str,
    names: dict[int, str],
    first: int | None,
    last: int | None,
) -> list[int]:
    """Return the codes that may be patched for one ``old -> new`` repair."""
    codes = [code for code, symbol in mapping.items() if symbol == old]
    if not codes:
        return []
    target = _shape_class(new)
    named = [
        code
        for code in codes
        if code in names and _shape_class(_AGL.get(names[code], "")) == target
    ]
    if named:
        return named
    if first is not None and last is not None and last >= first:
        ranged = [code for code in codes if first <= code <= last]
        if ranged:
            return ranged
    return codes


def _page_font_xrefs(doc) -> list[tuple[str, int]]:
    seen: set[int] = set()
    fonts: list[tuple[str, int]] = []
    for page_index in range(len(doc)):
        try:
            entries = doc.get_page_fonts(page_index, full=True)
        except Exception:
            continue
        for entry in entries:
            xref = int(entry[0])
            if xref in seen:
                continue
            seen.add(xref)
            fonts.append((str(entry[3] or ""), xref))
    return fonts


_CLONE_KEYS = ("UseCMap", "CMapName", "CIDSystemInfo", "WMode")


def _clone_stream(doc, source_xref: int) -> int | None:
    """Copy an indirect stream and its non-stream dictionary entries.

    ``/UseCMap`` is the important one: dropping it silently discards every
    inherited mapping, so a cloned ``/ToUnicode`` stream must carry the same
    inheritance as its source.
    """
    try:
        raw = doc.xref_stream(source_xref) or b""
        clone_xref = doc.get_new_xref()
        doc.update_object(clone_xref, "<<>>")
        doc.update_stream(clone_xref, raw)
        for key in _CLONE_KEYS:
            kind, value = doc.xref_get_key(source_xref, key)
            if kind == "null":
                continue
            doc.xref_set_key(clone_xref, key, value)
        return clone_xref
    except Exception:
        return None


def _repair_code(
    repair: GlyphRepair,
    mapping: dict[int, str],
    names: dict[int, str],
    first: int | None,
    last: int | None,
) -> int | None:
    if repair.code is not None:
        return repair.code if mapping.get(repair.code) == repair.old else None
    codes = _select_codes(mapping, repair.old, repair.new, names, first, last)
    return codes[0] if len(codes) == 1 else None


def patch_tounicode_streams(doc, plan: CmapRepairPlan) -> int:
    """Copy-on-write repair of corrupted ``/ToUnicode`` destinations.

    The original stream is never mutated: each repaired font receives a
    private clone, including inherited dictionary entries such as ``/UseCMap``,
    and only that font's ``/ToUnicode`` reference is rebound.
    """
    if not plan.has_repairs():
        return 0
    wanted: dict[int, list[GlyphRepair]] = defaultdict(list)
    for repair in plan.repairs:
        wanted[repair.font_xref].append(repair)
    if not wanted:
        return 0

    patched = 0
    applied_repairs: set[int] = set()
    for _, xref in _page_font_xrefs(doc):
        repairs = wanted.get(xref)
        if not repairs:
            continue
        try:
            obj = doc.xref_object(xref) or ""
        except Exception:
            continue
        match = _TOUNICODE_RE.search(obj)
        if not match:
            continue
        tu_xref = int(match.group(1))
        try:
            raw = doc.xref_stream(tu_xref) or b""
        except Exception:
            continue
        mapping = _parse_tounicode(raw)
        if not mapping:
            continue
        first_match = _FIRST_CHAR_RE.search(obj)
        last_match = _LAST_CHAR_RE.search(obj)
        first = int(first_match.group(1)) if first_match else None
        last = int(last_match.group(1)) if last_match else None
        names = _parse_differences(_encoding_text(doc, obj))
        targets: dict[int, str] = {}
        chosen: list[tuple[GlyphRepair, int]] = []
        for repair in repairs:
            code = _repair_code(repair, mapping, names, first, last)
            if code is None:
                continue
            if code in targets and targets[code] != repair.new:
                continue
            targets[code] = repair.new
            chosen.append((repair, code))
        if not targets:
            continue
        result = patch_cmap_stream(raw, targets)
        if result is None:
            continue
        new_raw, applied_codes = result
        clone_xref = _clone_stream(doc, tu_xref)
        if clone_xref is None:
            continue
        try:
            doc.update_stream(clone_xref, new_raw)
            doc.xref_set_key(xref, "ToUnicode", f"{clone_xref} 0 R")
        except Exception:
            continue
        patched += len(applied_codes)
        for repair, code in chosen:
            if code in applied_codes:
                applied_repairs.add(id(repair))

    plan.rewritten_codes = patched
    plan.rewritten_chars = sum(
        repair.occurrences for repair in plan.repairs if id(repair) in applied_repairs
    )
    return patched


def repaired_bytes(doc, plan: CmapRepairPlan) -> bytes | None:
    """Patch ``doc`` and return a fresh PDF byte string, or ``None`` if clean."""
    if patch_tounicode_streams(doc, plan) <= 0:
        return None
    return doc.tobytes()


def describe_repairs(plan: CmapRepairPlan) -> list[dict[str, Any]]:
    return [repair.as_dict() for repair in plan.repairs]
