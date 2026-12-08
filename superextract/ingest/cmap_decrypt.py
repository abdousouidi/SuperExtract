"""Corrupted-``/ToUnicode`` CMap detection and repair planning.

Three independent signals recover the glyphs behind a broken CMap:

1. ``/Encoding /Differences`` glyph names cross-checked against ``/ToUnicode``.
2. A tight bitmap fingerprint of each suspect ``(font, GID)`` against
   :mod:`glyph_fingerprint`'s canonical prototypes.
3. Page-number footers.  Front matter means the offset must be modelled:
   ``printed_page = pdf_page_index - offset``, never ``index + 1``.  A footer
   disagreement alone is not evidence of corruption; it also needs a
   structural anomaly (an ASCII digit block permuted away from ``0-9``).

Every repair is scoped to one exact PDF font resource plus one source code.
Applying the plan is :mod:`cmap_repair`'s job.
"""

from __future__ import annotations

import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from typing import Any, Sequence

from .cmap_audit import (
    _DASH_FAMILY,
    _shape_class,
    _strip_subset,
    FontAudit,
    audit_fonts,
)
from .glyph_fingerprint import (
    OPERATORS,
    SPACE,
    GlyphSignature,
    canonical_prototypes,
    describe_glyph,
    solve_assignment,
    symbol_distance,
)

_CLASSES = tuple("0123456789") + (".", "+", "-", " ")
_INT_TOKEN_RE = re.compile(r"(?<!\d)(\d+)(?!\d)")

_CONFIDENCE_FLOOR = 0.95
_MAX_FINGERPRINTS = 256
_OPERATOR_MARGIN = 0.25
_OPERATOR_MAX_DISTANCE = 0.22
_FOOTER_BAND = 0.90
_FOOTER_CONSISTENCY = 0.80


@dataclass(frozen=True)
class TraceChar:
    symbol: str
    font: str
    font_xref: int
    gid: int
    bbox: tuple[float, float, float, float]
    numeric: bool


@dataclass(frozen=True)
class GlyphSample:
    font: str
    font_xref: int
    gid: int
    symbol: str
    count: int
    page: int
    bbox: tuple[float, float, float, float]
    numeric: bool


@dataclass(frozen=True)
class GlyphRepair:
    font: str
    font_xref: int
    gid: int
    code: int | None
    old: str
    new: str
    confidence: float
    evidence: str
    occurrences: int
    page: int

    def as_dict(self) -> dict[str, Any]:
        return {
            "font": self.font, "font_xref": self.font_xref, "gid": self.gid,
            "code": self.code, "old": self.old, "new": self.new,
            "confidence": round(self.confidence, 4),
            "evidence": self.evidence, "occurrences": self.occurrences,
            "page": self.page,
        }


@dataclass
class CmapRepairPlan:
    repairs: tuple[GlyphRepair, ...] = ()
    fonts_audited: int = 0
    suspect_fonts: tuple[str, ...] = ()
    glyphs_fingerprinted: int = 0
    rosetta_votes: int = 0
    page_offset: int = 0
    rewritten_codes: int = 0
    rewritten_chars: int = 0

    def has_repairs(self) -> bool:
        return bool(self.repairs)

    def audit(self) -> dict[str, Any]:
        return {
            "enabled": True, "fonts_audited": self.fonts_audited,
            "suspect_fonts": list(self.suspect_fonts),
            "glyphs_fingerprinted": self.glyphs_fingerprinted,
            "rosetta_votes": self.rosetta_votes, "page_offset": self.page_offset,
            "rewritten_codes": self.rewritten_codes,
            "rewritten_chars": self.rewritten_chars,
            "repairs": [repair.as_dict() for repair in self.repairs],
        }


def _page_font_xrefs(page) -> dict[str, int | None]:
    """Map stripped font names to one xref, or ``None`` when ambiguous."""
    try:
        entries = page.get_fonts(full=True)
    except Exception:
        return {}
    grouped: dict[str, set[int]] = defaultdict(set)
    for entry in entries:
        grouped[_strip_subset(str(entry[3] or ""))].add(int(entry[0]))
    return {
        name: (next(iter(xrefs)) if len(xrefs) == 1 else None)
        for name, xrefs in grouped.items()
    }


def _trace_chars(page) -> list[TraceChar]:
    chars: list[TraceChar] = []
    try:
        spans = page.get_texttrace()
    except Exception:
        return chars
    font_xrefs = _page_font_xrefs(page)
    for span in spans:
        font = _strip_subset(str(span.get("font", "") or ""))
        font_xref = font_xrefs.get(font)
        if font_xref is None:
            # Without a single resource identity the glyph cannot be repaired
            # safely; drop it rather than let two fonts share a name.
            continue
        for char in span.get("chars", ()):
            codepoint = int(char[0])
            if codepoint <= 0 or codepoint == 0xFFFD:
                continue
            symbol = chr(codepoint)
            if symbol.isspace() and symbol != " ":
                symbol = " "
            bbox = tuple(float(value) for value in char[3])
            chars.append(TraceChar(symbol, font, font_xref, int(char[1]), bbox, False))
    return chars


def _mark_numeric(chars: list[TraceChar]) -> list[TraceChar]:
    """Mark operator glyphs that sit inside a numeric token."""
    marked: list[TraceChar] = []
    for index, char in enumerate(chars):
        numeric = char.symbol.isdigit()
        if char.symbol in ".+- ":
            before = chars[index - 1].symbol if index > 0 else ""
            after = chars[index + 1].symbol if index + 1 < len(chars) else ""
            numeric = before.isdigit() or after.isdigit()
            if char.symbol == " ":
                numeric = before.isdigit() and after.isdigit()
        marked.append(
            TraceChar(char.symbol, char.font, char.font_xref, char.gid, char.bbox, numeric)
        )
    return marked


def collect_glyphs(
    doc,
) -> tuple[dict[tuple[int, int], GlyphSample], list[list[TraceChar]], list[float]]:
    """Pool unique ``(font_xref, GID)`` samples, per-page streams, heights."""
    counts: Counter[tuple[int, int]] = Counter()
    samples: dict[tuple[int, int], GlyphSample] = {}
    pages: list[list[TraceChar]] = []
    heights: list[float] = []
    for page_index in range(len(doc)):
        try:
            page = doc[page_index]
            chars = _mark_numeric(_trace_chars(page))
            heights.append(float(page.rect.height or 0.0))
        except Exception:
            pages.append([])
            heights.append(0.0)
            continue
        pages.append(chars)
        for char in chars:
            key = (char.font_xref, char.gid)
            counts[key] += 1
            previous = samples.get(key)
            if previous is None or (char.numeric and not previous.numeric):
                samples[key] = GlyphSample(
                    font=char.font,
                    font_xref=char.font_xref,
                    gid=char.gid,
                    symbol=char.symbol,
                    count=counts[key],
                    page=page_index + 1,
                    bbox=char.bbox,
                    numeric=char.numeric,
                )
    for key, count in counts.items():
        sample = samples[key]
        if sample.count != count:
            samples[key] = GlyphSample(
                sample.font,
                sample.font_xref,
                sample.gid,
                sample.symbol,
                count,
                sample.page,
                sample.bbox,
                sample.numeric,
            )
    return samples, pages, heights


def _footer_tokens(
    pages: Sequence[Sequence[TraceChar]],
    heights: Sequence[float],
) -> list[tuple[int, int, str]]:
    """Locate the lone bottom-band integer on each page."""
    found: list[tuple[int, int, str]] = []
    for page_index, chars in enumerate(pages):
        if not chars:
            continue
        text = "".join(char.symbol for char in chars)
        tokens = [
            (match.start(), match.group(1)) for match in _INT_TOKEN_RE.finditer(text)
        ]
        height = heights[page_index] if page_index < len(heights) else 0.0
        if height <= 0.0:
            height = max((char.bbox[3] for char in chars), default=0.0)
        footer = [
            (position, value)
            for position, value in tokens
            if chars[position].bbox[1] > height * _FOOTER_BAND
        ]
        if len(footer) == 1:
            found.append((page_index, footer[0][0], footer[0][1]))
    return found


def estimate_page_offset(
    pages: Sequence[Sequence[TraceChar]],
    heights: Sequence[float] | None = None,
) -> int:
    """Return ``offset`` such that ``printed = pdf_page_index + 1 - offset``.

    Token length grows only when the printed value crosses 9, 99, ..., so the
    first observed transition pins the offset without trusting any digit.
    """
    footers = _footer_tokens(pages, heights or [])
    if not footers:
        return 0
    offset = footers[0][0]
    previous_length = len(footers[0][2])
    for page_index, _, token in footers[1:]:
        length = len(token)
        if length > previous_length:
            offset = page_index + 1 - 10 ** (length - 1)
            break
        previous_length = length
    offset = max(0, offset)
    consistent = sum(
        1 for page_index, _, token in footers
        if page_index + 1 - offset >= 1
        and len(token) == len(str(page_index + 1 - offset))
    )
    if consistent < max(1, int(_FOOTER_CONSISTENCY * len(footers))):
        return max(0, footers[0][0])
    return offset


def _vote_digits(
    votes: dict[tuple[int, int], Counter[str]],
    chars: Sequence[TraceChar],
    expected: str,
) -> bool:
    if len(chars) != len(expected) or any(not char.symbol.isdigit() for char in chars):
        return False
    for char, digit in zip(chars, expected):
        votes[(char.font_xref, char.gid)][digit] += 1
    return True


def rosetta_votes(
    pages: Sequence[Sequence[TraceChar]],
    heights: Sequence[float] | None = None,
) -> dict[tuple[int, int], Counter[str]]:
    """Vote digit GIDs from monotonic runs and offset-corrected footers."""
    votes: dict[tuple[int, int], Counter[str]] = defaultdict(Counter)
    offset = estimate_page_offset(pages, heights)
    found = _footer_tokens(pages, heights or [])
    footers = {index: (position, token) for index, position, token in found}
    for page_index, chars in enumerate(pages):
        if not chars:
            continue
        text = "".join(char.symbol for char in chars)
        tokens = [(match.start(), match.group(1)) for match in _INT_TOKEN_RE.finditer(text)]
        run: list[tuple[int, str]] = []
        for position, value in tokens:
            if run and int(value) == int(run[-1][1]) + 1:
                gap = text[run[-1][0] + len(run[-1][1]) : position]
                run = run + [(position, value)] if gap.strip(" .)]},;:") == "" else [(position, value)]
            else:
                run = [(position, value)]
            if len(run) >= 3:
                for run_position, expected in run[-3:]:
                    _vote_digits(
                        votes, chars[run_position : run_position + len(expected)], expected
                    )
        footer = footers.get(page_index)
        printed = page_index + 1 - offset
        if footer is None or printed < 1 or len(footer[1]) != len(str(printed)):
            continue
        position, token = footer
        _vote_digits(votes, chars[position : position + len(token)], str(printed))
    return {key: counter for key, counter in votes.items() if counter}


def _candidate_keys(
    audits: Sequence[FontAudit],
    samples: dict[tuple[int, int], GlyphSample],
    use_encoding_names: bool,
    use_glyph_shape: bool,
) -> dict[tuple[int, int], dict[str, Any]]:
    candidates: dict[tuple[int, int], dict[str, Any]] = {}
    if use_encoding_names:
        for audit in audits:
            for mismatch in audit.mismatches:
                for key, sample in samples.items():
                    if sample.font_xref != audit.xref or sample.symbol != mismatch.observed:
                        continue
                    candidate = candidates.get(key)
                    if candidate is None:
                        candidates[key] = {
                            "expected": mismatch.expected, "code": mismatch.code,
                            "evidence": "encoding-name", "observed": mismatch.observed,
                        }
                    elif (
                        candidate["expected"] != mismatch.expected
                        or candidate["code"] != mismatch.code
                    ):
                        # Two codes claim the same glyph with different
                        # outcomes; there is no safe single repair.
                        candidate["expected"] = None
                        candidate["code"] = None
    if use_glyph_shape:
        for key, sample in samples.items():
            if sample.symbol in "0123456789" or not sample.numeric:
                continue
            if sample.symbol in OPERATORS or sample.symbol == SPACE:
                candidates.setdefault(
                    key,
                    {
                        "expected": None, "code": None,
                        "evidence": "glyph-shape", "observed": sample.symbol,
                    },
                )
    return candidates


def _class_distance(signature: GlyphSignature, symbol: str, prototypes) -> float:
    if symbol == "-":
        distances = [symbol_distance(signature, variant, prototypes) for variant in _DASH_FAMILY]
        finite = [value for value in distances if value < float("inf")]
        return min(finite) if finite else float("inf")
    return symbol_distance(signature, symbol, prototypes)


def _class_distances(signature: GlyphSignature, prototypes) -> list[tuple[float, str]]:
    scored = [(_class_distance(signature, symbol, prototypes), symbol) for symbol in _CLASSES]
    return sorted((distance, symbol) for distance, symbol in scored if distance < float("inf"))


def _rosetta_assignments(
    votes: dict[tuple[int, int], Counter[str]],
    samples: dict[tuple[int, int], GlyphSample],
    signatures: dict[tuple[int, int], GlyphSignature],
    prototypes,
) -> dict[tuple[int, int], tuple[str, float]]:
    """Solve one-to-one digit assignments per exact font resource."""
    by_font: dict[int, list[tuple[int, int]]] = defaultdict(list)
    for key, counter in votes.items():
        sample = samples.get(key)
        if sample is None or not sample.symbol.isdigit() or not counter:
            continue
        total = sum(counter.values())
        if counter.most_common(1)[0][1] / total < 0.75:
            continue
        by_font[sample.font_xref].append(key)

    assignments: dict[tuple[int, int], tuple[str, float]] = {}
    for keys in by_font.values():
        if len(keys) < 3:
            continue
        keys = sorted(keys)
        matrix: list[list[float]] = []
        for key in keys:
            counter = votes[key]
            signature = signatures.get(key)
            row: list[float] = []
            for digit in "0123456789":
                cost = -10.0 * counter.get(digit, 0)
                if signature is not None:
                    distance = symbol_distance(signature, digit, prototypes)
                    if distance < float("inf"):
                        cost += 0.5 * distance
                row.append(cost)
            matrix.append(row)
        assignment = solve_assignment(matrix)
        for row, column in enumerate(assignment):
            if column < 0 or column > 9:
                continue
            digit = "0123456789"[column]
            key = keys[row]
            if votes[key].get(digit, 0) < 1:
                continue
            confidence = 0.98 if votes[key].get(digit, 0) >= 2 else 0.96
            assignments[key] = (digit, confidence)
    return assignments


def _decide(
    sample: GlyphSample,
    candidate: dict[str, Any],
    signature: GlyphSignature | None,
    prototypes,
) -> tuple[str, float, str] | None:
    observed = sample.symbol
    evidence = str(candidate["evidence"])

    if signature is not None:
        scored = _class_distances(signature, prototypes)
        best_distance, best_symbol = scored[0] if scored else (float("inf"), "")
        runner_up = scored[1][0] if len(scored) > 1 else float("inf")
    else:
        best_distance, best_symbol, runner_up = float("inf"), "", float("inf")

    if evidence == "encoding-name":
        expected = candidate.get("expected")
        if not expected or candidate.get("code") is None or expected == observed:
            return None
        if signature is None:
            # Without a rendered glyph the name alone cannot tell which GID of
            # a duplicated target is the corrupted one (e.g. a real space and
            # a period that both decode to ' '), so shape is mandatory here.
            return None
        distance = _class_distance(signature, _shape_class(expected), prototypes)
        if distance > best_distance + 0.12:
            return None
        confidence = 0.99 if distance <= 0.40 else 0.96
        return expected, confidence, "encoding-name"

    if evidence == "glyph-shape":
        if signature is None:
            return None
        if best_symbol in ("", observed) or best_symbol not in _CLASSES:
            return None
        if best_distance > _OPERATOR_MAX_DISTANCE:
            return None
        if runner_up - best_distance < _OPERATOR_MARGIN:
            return None
        return best_symbol, 0.97, "glyph-shape"
    return None


def _structural_repairs(
    audits: Sequence[FontAudit],
    samples: dict[tuple[int, int], GlyphSample],
    assignments: dict[tuple[int, int], tuple[str, float]],
) -> list[GlyphRepair]:
    """Turn a permuted ASCII digit block plus agreeing votes into repairs."""
    repairs: list[GlyphRepair] = []
    for audit in audits:
        for code, observed, expected in audit.digit_rotation:
            keys = [
                key
                for key, sample in samples.items()
                if sample.font_xref == audit.xref and sample.symbol == observed
            ]
            if len(keys) != 1:
                continue
            key = keys[0]
            assignment = assignments.get(key)
            if assignment is None or assignment[0] != expected:
                continue
            sample = samples[key]
            repairs.append(
                GlyphRepair(
                    font=audit.base_font,
                    font_xref=audit.xref,
                    gid=sample.gid,
                    code=code,
                    old=observed,
                    new=expected,
                    confidence=assignment[1],
                    evidence="rosetta",
                    occurrences=sample.count,
                    page=sample.page,
                )
            )
    return repairs


def plan_cmap_repair(
    doc,
    *,
    use_encoding_names: bool = True,
    use_glyph_shape: bool = True,
    use_rosetta: bool = True,
    max_fingerprints: int = _MAX_FINGERPRINTS,
) -> CmapRepairPlan:
    """Detect corrupted CMaps and return a code-scoped repair plan.

    The document is never mutated; :mod:`cmap_repair` applies the plan.
    """
    audits = audit_fonts(doc)
    samples, pages, heights = collect_glyphs(doc)
    offset = estimate_page_offset(pages, heights) if use_rosetta else 0
    votes = rosetta_votes(pages, heights) if use_rosetta else {}
    candidates = _candidate_keys(audits, samples, use_encoding_names, use_glyph_shape)

    prototypes = canonical_prototypes()
    signatures: dict[tuple[int, int], GlyphSignature] = {}
    fingerprinted = 0
    for key in sorted(candidates)[:max_fingerprints]:
        if not use_glyph_shape:
            break
        sample = samples[key]
        try:
            signature = describe_glyph(doc[sample.page - 1], sample.bbox)
        except Exception:
            signature = None
        if signature is not None:
            signatures[key] = signature
            fingerprinted += 1

    assignments = (
        _rosetta_assignments(votes, samples, signatures, prototypes) if use_rosetta else {}
    )

    repairs: list[GlyphRepair] = []
    seen_codes: set[tuple[int, int]] = set()
    for key in sorted(candidates)[:max_fingerprints]:
        sample = samples[key]
        decision = _decide(sample, candidates[key], signatures.get(key), prototypes)
        if decision is None:
            continue
        new_symbol, confidence, evidence = decision
        if new_symbol == sample.symbol or confidence < _CONFIDENCE_FLOOR:
            continue
        code = candidates[key].get("code")
        if code is not None:
            if (sample.font_xref, code) in seen_codes:
                continue
            seen_codes.add((sample.font_xref, code))
        repairs.append(
            GlyphRepair(
                font=sample.font,
                font_xref=sample.font_xref,
                gid=sample.gid,
                code=code,
                old=sample.symbol,
                new=new_symbol,
                confidence=confidence,
                evidence=evidence,
                occurrences=sample.count,
                page=sample.page,
            )
        )

    if use_rosetta:
        for repair in _structural_repairs(audits, samples, assignments):
            if (repair.font_xref, repair.code) in seen_codes:
                continue
            seen_codes.add((repair.font_xref, repair.code))
            repairs.append(repair)

    return CmapRepairPlan(
        repairs=tuple(repairs),
        fonts_audited=len(audits),
        suspect_fonts=tuple(sorted({audit.base_font for audit in audits if audit.suspect})),
        glyphs_fingerprinted=fingerprinted,
        rosetta_votes=sum(sum(counter.values()) for counter in votes.values()),
        page_offset=offset,
    )
