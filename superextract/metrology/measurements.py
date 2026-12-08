"""Domain-agnostic syntactic relational MeasurementRecord extractor with PDF provenance."""

from __future__ import annotations

import re
from typing import Any, Callable

from ..graph.model import (
    BBox,
    BindingAnchor,
    DocumentGraph,
    GraphEdge,
    MeasurementBinding,
    MeasurementRecord,
    TableNode,
    union_bboxes,
)
from ..normalize.si import (
    extract_header_unit,
    extract_si_quantities,
    normalize_unicode,
    parse_recognized_unit,
    parse_table_cell_with_unit,
)

# Closed syntactic English word classes (domain-agnostic; no physics/domain vocabulary).
_AUX_VERBS = frozenset({"is", "are", "was", "were", "be", "been", "being", "has", "have", "had"})
_PASSIVE_PARTICIPLES = frozenset(
    {
        "measured", "calibrated", "fixed", "held", "recorded", "determined",
        "observed", "found", "reported", "obtained", "estimated", "calculated",
        "evaluated", "maintained", "kept", "set", "applied", "recorded",
    }
)
_DETERMINERS = frozenset(
    {
        "a", "an", "the", "this", "that", "these", "those", "its", "their",
        "our", "my", "your", "his", "her", "each", "every", "all", "both",
        "some", "any", "such", "no",
    }
)
_PRONOUNS = frozenset({"we", "they", "it", "i", "you", "one", "he", "she"})
_PREPOSITIONS = frozenset(
    {
        "of", "in", "on", "at", "to", "for", "with", "by", "from", "under",
        "during", "over", "between", "into", "through", "after", "before",
        "across", "within", "without", "upon", "around", "near", "about",
        "against", "above", "below", "per",
    }
)
_CONJUNCTIONS = frozenset(
    {
        "and", "or", "but", "nor", "while", "whereas", "although", "though",
        "since", "when", "where", "which", "that", "as", "yet", "so", "than",
    }
)
_REPORTING_VERBS = frozenset(
    {
        "is", "are", "was", "were", "be", "been", "being",
        "has", "have", "had",
        "exhibit", "exhibits", "exhibited", "exhibiting",
        "show", "shows", "showed", "shown", "showing",
        "yield", "yields", "yielded", "yielding",
        "achieve", "achieves", "achieved", "achieving",
        "display", "displays", "displayed", "displaying",
        "reach", "reaches", "reached", "reaching",
        "measure", "measures", "measured", "measuring",
        "deliver", "delivers", "delivered", "delivering",
        "retain", "retains", "retained", "retaining",
        "demonstrate", "demonstrates", "demonstrated", "demonstrating",
        "attain", "attains", "attained", "attaining",
        "record", "records", "recorded", "recording",
        "settle", "settles", "settled",
        "peak", "peaked",
        "remain", "remains", "remained",
        "give", "gives", "gave",
        "produce", "produces", "produced", "producing",
        "maintain", "maintains", "maintained", "maintaining",
        "hold", "holds", "held",
        "fix", "fixed",
        "calibrate", "calibrated",
        "determine", "determines", "determined",
        "observe", "observes", "observed",
        "find", "finds", "found",
        "report", "reports", "reported",
        "obtain", "obtains", "obtained",
        "estimate", "estimates", "estimated",
        "calculate", "calculates", "calculated",
        "evaluate", "evaluates", "evaluated",
        "vary", "varies", "varied",
        "range", "ranges", "ranged",
        "drop", "drops", "dropped",
        "rise", "rises", "rose",
        "increase", "increases", "increased",
        "decrease", "decreases", "decreased",
        "stabilize", "stabilizes", "stabilized",
        "exceed", "exceeds", "exceeded",
        "approach", "approaches", "approached",
        "average", "averages", "averaged",
        "apply", "applies", "applied",
        "reduce", "reduces", "reduced", "reducing",
        "constrain", "constrains", "constrained", "constraining",
        "limit", "limits", "limited", "limiting",
        "span", "spans", "spanned", "spanning",
        "operate", "operates", "operated", "operating",
        "regulate", "regulates", "regulated", "regulating",
        "require", "requires", "required", "requiring",
        "consume", "consumes", "consumed", "consuming",
        "support", "supports", "supported", "supporting",
        "sustain", "sustains", "sustained", "sustaining",
        "confirm", "confirms", "confirmed",
        "indicate", "indicates", "indicated",
        "reveal", "reveals", "revealed",
        "establish", "establishes", "established",
        "verify", "verifies", "verified",
    }
)
_PARTICIPIAL_OR_PROC_MODIFIERS = frozenset(
    {
        "applied", "measured", "recorded", "observed", "calculated",
        "estimated", "reported", "obtained", "determined", "nominal",
        "typical", "average", "mean", "median", "maximum", "minimum",
        "max", "min", "peak", "oral", "annual", "continuous",
        "initial", "final", "total", "net", "gross",
        "overall", "constant", "steady", "standard", "reference",
        "controlled", "primary", "secondary", "effective", "apparent",
        "relative", "local", "global", "internal", "external", "ambient",
    }
)
_QUANTIFIER_ADVERBS = frozenset(
    {
        "approximately", "about", "around", "roughly", "nearly", "almost",
        "nominally", "typically", "only", "just", "over", "under", "above",
        "below",
    }
)
_PURE_ADJ_SUFFIXES = ("al", "ic", "ive", "ous", "ble", "ary", "ory")

# Dimension fallback map (formula keys from si.py; snake_case names from units.py auto-convert)
_FORMULA_PROPERTY_FALLBACK: dict[str, str] = {
    "Θ": "temperature",
    "L": "length",
    "L²": "area",
    "L³": "volume",
    "T": "time",
    "T⁻¹": "frequency",
    "L·T⁻¹": "velocity",
    "L·T⁻²": "acceleration",
    "M": "mass",
    "N": "amount",
    "M·L·T⁻²": "force",
    "M·L⁻¹·T⁻²": "pressure",
    "M·L²·T⁻²": "energy",
    "M·L²·T⁻³": "power",
    "I": "current",
    "I·T": "charge",
    "M·L²·T⁻³·I⁻¹": "voltage",
    "M·L²·T⁻³·I⁻²": "resistance",
    "M⁻¹·L⁻²·T⁴·I²": "capacitance",
    "M·T⁻²·I⁻¹": "magnetic flux density",
    "M·L⁻³": "concentration",
    "M·T⁻³": "irradiance",
    "M·L²·T⁻²·N⁻¹": "molar energy",
    "M·L·T⁻³·Θ⁻¹": "thermal conductivity",
}

_SENTENCE_SPLIT_RE = re.compile(r"(?<!\d)(?<=[.!?])\s+(?=[A-Z0-9\(])|\n{2,}")
_WORD_TOKEN_RE = re.compile(r"[A-Za-z0-9\u0370-\u03FF_/-]+(?:'s)?")

_COMPLEMENTIZER_THAT_RE = re.compile(
    r"\b(?:demonstrated|showed|shown|determined|found|observed|reported|"
    r"confirmed|indicated|revealed|proved|established|verified|noted|"
    r"concluded|suggested|implied)\s+that\s+",
    re.IGNORECASE,
)
_INLINE_CITATION_RE = re.compile(r"\s*\[[^\]]{1,80}\]")
_TRAILING_UNCLOSED_CITATION_RE = re.compile(r"\s*\[[^\]]*$")
_PREV_QTY_RE = re.compile(
    r"(?<![A-Za-z0-9_/\-])\d+(?:[.,]\d+)?(?:\(\d+\))?"
    r"(?:\s*[×x*]\s*10[⁻⁺\-−]?\d+)?"
    r"(?:\s+[A-Za-zµ°%ΩÅ⁰¹²³⁴⁵⁶⁷⁸⁹⁻⁺][A-Za-z0-9µ°/·.*^\-⁰¹²³⁴⁵⁶⁷⁸⁹⁻⁺ΩÅ]*|\s*[%°])\s+"
)

# Passive or active verb group: e.g. "was measured", "has been calibrated", "exhibited"
_VERB_LIST_ALT = "|".join(sorted(_REPORTING_VERBS | {"with"}, key=len, reverse=True))
_ACTIVE_OR_PASSIVE_VERB_ALT = (
    r"(?:(?:was|were|is|are|has\s+been|have\s+been|had\s+been)\s+(?:"
    + "|".join(sorted(_PASSIVE_PARTICIPLES, key=len, reverse=True))
    + r")|"
    + _VERB_LIST_ALT
    + r")"
)

# Syntactic family regexes
# Family 3a: "<PropertyNP> (<SYM>) = " or ": "
_FAM3_PAREN_SYM_RE = re.compile(
    r"^(?:.*?(?:,|;|\bwhile\b|\bwhereas\b)\s+)?(?P<prefix>.*?)\s*\((?P<sym>[^()]{1,24})\)\s*(?:=|≈|~|:)\s*$"
)
# Family 3b/4b: "<EntityNP> (<PropertyNP>: " or "<PropertyNP> = " / ": "
_FAM3_ASSIGN_RE = re.compile(
    r"^(?P<lhs>.+?)\s*(?:=|≈|~|:)\s*$"
)
# Family 2a: "<PropertyNP> of <EntityNP> <Verb/=> "
_FAM2_GENITIVE_RE = re.compile(
    r"^(?P<prop>.+?)\s+of\s+(?P<ent>.+?)\s+"
    r"(?:(?:was|were|is|are)\s+(?:measured(?:\s+to\s+be)?|determined|found|observed)|"
    r"was|were|is|are|reached|settled(?:\s+at)?|peaked(?:\s+at)?|"
    r"averaged|remained|stood(?:\s+at)?|equals?)\s*(?:at|to|around|about|near|approximately|roughly)?\s*$",
    re.IGNORECASE,
)
# Family 2b: "<EntityNP>'s <PropertyNP> <Verb> "
_FAM2_POSSESSIVE_RE = re.compile(
    r"^(?P<ent>.+?)'s\s+(?P<prop>.+?)\s+"
    r"(?:was|were|is|are|reached|measured|averaged|settled(?:\s+at)?|peaked(?:\s+at)?)\s*"
    r"(?:at|to|around|about|near|approximately|roughly)?\s*$",
    re.IGNORECASE,
)
# Family 1 / Family 4: "[<EntityNP> <Verb|with>] [det] <PropertyNP> of "
_FAM1_VERB_OF_RE = re.compile(
    rf"^(?:(?:(?P<subj>.+?)\s+)?(?P<verb>{_ACTIVE_OR_PASSIVE_VERB_ALT})\s+)?"
    rf"(?:(?:a|an|the|this|its|their|our)\s+)?(?P<prop>[^,.;:()]+?)\s+of\s+"
    rf"(?:(?:about|approximately|around|roughly|nearly)\s+)?$",
    re.IGNORECASE,
)
# Family 1c transitive-to/at: "[<EntityNP>] <Verb> <ObjNP> (to|at|by|...) <VAL>"
_FAM1_TRANS_TO_RE = re.compile(
    rf"^(?:(?P<subj>.+?)\s+)?(?P<verb>{_ACTIVE_OR_PASSIVE_VERB_ALT})\s+"
    rf"(?:(?:a|an|the|its|their|our)\s+)?(?P<obj>[^,.;:()]+?)\s+"
    rf"(?:to|at|by|near|around|above|below)\s+"
    rf"(?:(?:about|approximately|around|roughly|nearly)\s+)?$",
    re.IGNORECASE,
)
# Family 1/5 intransitive predicate: "<NP> <Verb> [at|to|...] "
_FAM1_PREDICATE_RE = re.compile(
    rf"^(?P<subj_prop>.+?)\s+(?P<verb>{_ACTIVE_OR_PASSIVE_VERB_ALT})\s+"
    rf"(?:(?:to\s+be|at|to|near|around|about|approximately|roughly|nearly|a|an|the)\s+)*$",
    re.IGNORECASE,
)
_LEAD_FOR_IN_RE = re.compile(
    r"^(?:for|in|on)\s+(?:the\s+)?(?P<ent>[^,;]+?)\s*,\s*",
    re.IGNORECASE,
)
_CONDITION_RE = re.compile(
    r"\b(?P<prep>at|under|in|after|during|with|for)\s+(?P<body>(?:(?!(?<!\d)\.(?!\d))[^;\n])+)",
    re.IGNORECASE,
)
_NON_COND_BODY_RE = re.compile(
    r"^(?:fig|figure|table|section|sec|eq|equation|ref|chapter|appendix|"
    r"this\s+(?:study|work|paper)|our\s+(?:study|work)|agreement|contrast|"
    r"particular|general|addition|summary|total|order)\b",
    re.IGNORECASE,
)
_TRAILING_CLAUSE_BREAK_RE = re.compile(
    r"(?:(?<!\d),(?!\d)|;|\s+\b(?:while|whereas|although|though|which|where)\b"
    r"|\s+\b(?:held|kept|measured|calibrated|recorded|operated)\s+(?:at|under|in)\b"
    r"|\s+and\s+(?:[a-z]+\s+){0,2}(?:"
    + "|".join(sorted(_REPORTING_VERBS, key=len, reverse=True))
    + r")\b)",
    re.IGNORECASE,
)

# Table header regexes
_TABLE_UNIT_COL_RE = re.compile(r"^(?:unit|units)$", re.IGNORECASE)
_TABLE_COND_COL_RE = re.compile(
    r"^(?:temp|temperature|test\s+temp(?:erature)?|ambient(?:\s+temp(?:erature)?)?|"
    r"humidity|relative\s+humidity|pressure\s+condition|pressure|heat\s+flux|scan\s+rate|"
    r"frequency|wavelength|potential|current\s+density|concentration|dose|time|duration|"
    r"cycle|loading|speed|rate|ph|condition|test\s+condition)$",
    re.IGNORECASE,
)
_TRANSPOSED_COL0_HDR_RE = re.compile(
    r"^(?:propert(?:y|ies)|parameters?|metrics?|characteristics?|quantit(?:y|ies)|features?)$",
    re.IGNORECASE,
)
_HEADER_COND_CUE_RE = re.compile(
    r"^(?:before|after|initial|final|forward|reverse|dark|light|wet|dry|control|"
    r"treated|untreated|exp|calc|sim|theo|room|ambient|air|vacuum|n2|ar|"
    r"flat|planar|textured|curved|annealed|as-deposited|pristine|"
    r"h|l|low|high|min|max|mean|avg|median|std|sd|baseline|post|pre|"
    r"t\s*=.*|p\s*=.*|ph\s*\d.*)$",
    re.IGNORECASE,
)


def _is_header_condition_token(sub_txt: str) -> bool:
    """Return True if a sub-header token represents an experimental condition/regime rather than a sub-property."""
    s = " ".join(str(sub_txt or "").split()).strip()
    if not s:
        return False
    if _HEADER_COND_CUE_RE.fullmatch(s):
        return True
    if extract_si_quantities(s):
        return True
    return False
_HEADER_UNIT_SUFFIX_RE = re.compile(
    r"\s*(?:\[[^\[\]]+\]|\([^()]+\)|/\s*[^\s]+|,\s*[^\s,]+)\s*$"
)
_NUMERIC_LIKE_RE = re.compile(r"^[-+−]?\d+(?:[.,]\d+)?")


def _isolate_sentence(text: str, start: int, end: int) -> tuple[str, int, int]:
    """Return ``(sentence_text, rel_start, rel_end)`` containing ``[start, end)``."""
    s_start = 0
    for m in _SENTENCE_SPLIT_RE.finditer(text):
        if m.end() <= start:
            s_start = m.end()
        elif m.start() >= end:
            return text[s_start : m.start()], start - s_start, end - s_start
    return text[s_start:], start - s_start, end - s_start


def _isolate_local_clause(sent: str, rel_s: int, rel_e: int) -> tuple[str, int, int, str]:
    """Return ``(clause, c_rel_s, c_rel_e, prefix_before_clause)`` inside ``sent``."""
    n = len(sent)
    paren_depth = 0
    split_points: list[int] = [0]
    i = 0
    while i < n:
        ch = sent[i]
        if ch == "(":
            paren_depth += 1
        elif ch == ")" and paren_depth > 0:
            paren_depth -= 1
        elif paren_depth == 0:
            if ch in ";":
                split_points.append(i + 1)
            elif ch == "," and not (i > 0 and i + 1 < n and sent[i - 1].isdigit() and sent[i + 1].isdigit()):
                split_points.append(i + 1)
            elif sent[i:].startswith((" while ", " whereas ")):
                split_points.append(i + 1)
        i += 1
    split_points.append(n)

    for idx in range(len(split_points) - 1):
        cs = split_points[idx]
        ce = split_points[idx + 1]
        if cs <= rel_s <= rel_e <= ce:
            # Further split on coordinating " and " when the segment before/after contains a verb
            seg = sent[cs:ce]
            sub_s = rel_s - cs
            sub_e = rel_e - cs
            for am in re.finditer(r"\s+\band\b\s+", seg, flags=re.IGNORECASE):
                left = seg[: am.start()]
                right = seg[am.end() :]
                left_has_verb = any(w.lower() in _REPORTING_VERBS for w in re.findall(r"[A-Za-z]+", left))
                right_has_verb = any(w.lower() in _REPORTING_VERBS for w in re.findall(r"[A-Za-z]+", right))
                if left_has_verb and right_has_verb:
                    if sub_e <= am.start():
                        seg = left
                        break
                    if sub_s >= am.end():
                        cs += am.end()
                        sub_s -= am.end()
                        sub_e -= am.end()
                        seg = seg[am.end() :]
                        break
            trimmed = seg.lstrip(" ,;")
            lead_diff = len(seg) - len(trimmed)
            return trimmed, max(0, sub_s - lead_diff), max(0, sub_e - lead_diff), sent[: cs + lead_diff]
    return sent, rel_s, rel_e, ""


def _clean_np(raw: str, *, strip_proc_adj: bool = False) -> str | None:
    """Trim determiners, leading prepositions/conjunctions, and stray punctuation from an NP."""
    if not raw:
        return None
    s = raw.strip(" \t\r\n,;:-()[]")
    if not s:
        return None
    tokens = s.split()
    while tokens and (
        tokens[0].lower() in _DETERMINERS
        or tokens[0].lower() in _CONJUNCTIONS
        or tokens[0].lower() in _PREPOSITIONS
        or (strip_proc_adj and tokens[0].lower() in _PARTICIPIAL_OR_PROC_MODIFIERS)
    ):
        tokens.pop(0)
    while tokens and (
        tokens[-1].lower() in _DETERMINERS
        or tokens[-1].lower() in _PREPOSITIONS
        or tokens[-1].lower() in _CONJUNCTIONS
    ):
        tokens.pop()
    if not tokens:
        return None
    if len(tokens) == 1 and tokens[0].lower() in (
        _REPORTING_VERBS - {"yield", "range", "drop", "rise", "average", "increase", "decrease", "peak"}
    ):
        return None
    joined = " ".join(tokens).strip(" ,;:-[]")
    if not joined or joined.lower() in _PRONOUNS:
        return None
    return joined


def _strip_inline_citations(text: str) -> str:
    """Remove bracketed inline citation markers and truncated trailing fragments."""
    cleaned = _INLINE_CITATION_RE.sub("", text)
    return _TRAILING_UNCLOSED_CITATION_RE.sub("", cleaned)


def _strip_complementizer_prefix(text: str) -> str:
    """Slice after reporting-verb complementizer prefixes such as 'showed that ...'."""
    last = None
    for m in _COMPLEMENTIZER_THAT_RE.finditer(text):
        last = m
    if last is not None and last.end() < len(text):
        return text[last.end() :]
    return text


def _is_identifier_or_proper_prefix(tok: str) -> bool:
    """Return True if ``tok`` is an alphanumeric/mixed-case identifier or proper modifier."""
    if not tok or tok.lower() in _PARTICIPIAL_OR_PROC_MODIFIERS:
        return False
    if tok.lower().endswith(_PURE_ADJ_SUFFIXES) and not ("-" in tok or any(c.isdigit() for c in tok)):
        return False
    if any(c.isdigit() for c in tok):
        return True
    if "-" in tok and any(c.isupper() for c in tok):
        return True
    if sum(1 for c in tok if c.isupper()) >= 2:
        return True
    return tok[0].isupper()


def _strip_trailing_condition_pps(text: str) -> str:
    """Remove trailing prepositional condition tails such as 'copper at 300 K' -> 'copper'."""
    m = re.search(r"\s+\b(?:at|under|in|during|after)\b\s+.+$", text, flags=re.IGNORECASE)
    if m is not None and m.start() > 0:
        return text[: m.start()].strip()
    return text


def _split_modifier_head_np(np_str: str) -> tuple[str | None, str | None]:
    """Split a compound subject NP like 'Substrate thickness' or 'SiC-NW thermal conductivity'."""
    cleaned_stripped = _clean_np(np_str, strip_proc_adj=True)
    cleaned_full = _clean_np(np_str, strip_proc_adj=False)
    if cleaned_stripped and len(cleaned_stripped.split()) >= 2:
        cleaned = cleaned_stripped
    elif cleaned_full and len(cleaned_full.split()) >= 2:
        cleaned = cleaned_full
    else:
        cleaned = cleaned_stripped or cleaned_full
    if not cleaned:
        return None, None
    toks = cleaned.split()
    if len(toks) == 1:
        return None, toks[0]

    # Split at the rightmost identifier/proper-prefix followed exclusively by lowercase head words
    # (e.g. 'SiC-NW thermal conductivity' -> ('SiC-NW', 'thermal conductivity'),
    #  'Interfacial SiC-Au thermal conductance' -> ('Interfacial SiC-Au', 'thermal conductance'),
    #  'FlashAttn-3 inference latency' -> ('FlashAttn-3', 'inference latency')).
    for k in range(len(toks) - 2, -1, -1):
        if _is_identifier_or_proper_prefix(toks[k]) and all(
            t and t[0].islower() for t in toks[k + 1 :]
        ):
            # Guard 2-token capitalized pure adjectives like 'Optical loss' -> single modifier
            if (
                k == 0
                and len(toks) == 2
                and toks[0].lower().endswith(_PURE_ADJ_SUFFIXES)
                and toks[0].lower() not in {"optical", "anode", "cathode"}
            ):
                continue
            ent = _clean_np(" ".join(toks[: k + 1]), strip_proc_adj=False)
            head = " ".join(toks[k + 1 :])
            if ent and head:
                return ent, head

    # Preserve compound 'adjective + head' (e.g. 'electrolyte ionic conductivity')
    if (
        len(toks) >= 3
        and toks[-2].lower().endswith(_PURE_ADJ_SUFFIXES)
        and toks[-2].lower() not in {"optical", "anode", "cathode"}
    ):
        ent = _clean_np(" ".join(toks[:-2]), strip_proc_adj=False)
        head = " ".join(toks[-2:])
        if ent and head:
            return ent, head

    head = toks[-1]
    mods = toks[:-1]
    # Keep adjective modifiers like 'thermal conductivity' or 'gravitational acceleration'
    # attached to the property when single lowercase/sentence-start pure adjective
    if len(mods) == 1 and mods[0].lower().endswith(_PURE_ADJ_SUFFIXES) and mods[0].lower() not in {"optical", "anode", "cathode"}:
        return None, cleaned
    # Keep entity when all remaining modifiers are valid (avoid dropping 'Primary standard')
    ent = _clean_np(" ".join(mods), strip_proc_adj=False)
    if ent and len(mods) == 1 and ent.lower().endswith(_PURE_ADJ_SUFFIXES) and not ent[0].isupper():
        return None, cleaned
    return ent, head


def _clean_condition_match(prep: str, body: str) -> str | None:
    body = _strip_inline_citations(body).strip()
    if not body or _NON_COND_BODY_RE.match(body):
        return None
    brk = _TRAILING_CLAUSE_BREAK_RE.search(body)
    if brk is not None:
        body = body[: brk.start()].strip()
    body = body.strip(" ,;:.)([]")
    if not body:
        return None
    if prep == "with" and (
        re.search(r"\bof\s+[-−]?\d", body)
        or re.match(r"^(?:a|an|the)\s+[-−]?\d", body, re.IGNORECASE)
    ):
        return None
    return f"{prep} {body}"


def _extract_condition_from_sentence(
    clause: str, c_rel_s: int, c_rel_e: int, prefix_before_clause: str
) -> str | None:
    """Extract a prepositional condition phrase within the local clause or leading sentence prep."""
    after = _strip_inline_citations(clause[c_rel_e:])
    for cm in _CONDITION_RE.finditer(after):
        cond = _clean_condition_match(cm.group("prep").lower(), cm.group("body"))
        if cond is not None:
            return cond

    # Check if quantity is inside a prep phrase followed by a trailing condition in the same clause
    for cm in _CONDITION_RE.finditer(clause):
        if cm.start() <= c_rel_s < cm.end():
            tail = _strip_inline_citations(clause[c_rel_e : cm.end()]).strip()
            for sub in _CONDITION_RE.finditer(tail):
                cond = _clean_condition_match(sub.group("prep").lower(), sub.group("body"))
                if cond is not None:
                    return cond

    # Check sentence-initial leading condition before a comma (e.g. "At 300 K, silicon exhibited...")
    if prefix_before_clause:
        lead = _strip_inline_citations(prefix_before_clause).strip().rstrip(",").strip()
        if "," in prefix_before_clause and not re.search(r"\b(?:" + _VERB_LIST_ALT + r")\b", lead, re.IGNORECASE):
            m_lc = _CONDITION_RE.match(lead)
            if m_lc is not None and m_lc.group("prep").lower() in {"at", "under", "after", "during"}:
                cond = _clean_condition_match(m_lc.group("prep").lower(), m_lc.group("body"))
                if cond is not None:
                    return cond
    return None


def _dimension_to_property(dimension: str | None) -> str | None:
    if not dimension:
        return None
    if dimension in _FORMULA_PROPERTY_FALLBACK:
        return _FORMULA_PROPERTY_FALLBACK[dimension]
    if dimension in {"1", "dimensionless"}:
        return None
    if "_" in dimension or dimension.islower():
        return dimension.replace("_", " ")
    return None


def _sanitize_prose_property(prop_name: str | None) -> str | None:
    """Trim sentence boundaries and reject runaway multi-clause prose in ``property_name``."""
    if not prop_name:
        return None
    parts = [p.strip(" ,.;:()[]{}") for p in re.split(r"(?:\)\.\s+|\.\s+|;\s+|[?!]\s+)", prop_name)]
    cleaned = next((p for p in reversed(parts) if p), "")
    if not cleaned or len(cleaned) > 72 or len(cleaned.split()) > 10:
        return None
    return cleaned


def _extract_prose_context(
    text: str,
    q_start: int,
    q_end: int,
    *,
    dimension: str | None = None,
    fallback_entity: str | None = None,
) -> tuple[str | None, str | None, str | None]:
    """Extract ``(entity, property_name, condition)`` purely from English scientific syntax."""
    sent, rel_s, rel_e = _isolate_sentence(text, q_start, q_end)
    # Collapse PDF single line wraps 1-to-1 so character indices remain valid.
    sent = re.sub(r"[\r\n\t]", " ", sent)
    clause, c_rel_s, c_rel_e, prefix_before_clause = _isolate_local_clause(sent, rel_s, rel_e)
    before = _strip_complementizer_prefix(clause[:c_rel_s])
    after = clause[c_rel_e:]

    # If `before` contains an earlier numeric measurement followed by a verb/prep (e.g.
    # "... calibrated at 1.25 m with stage repeatability of" or "... 23.5 °C held at"),
    # isolate the syntactic span AFTER that earlier number+unit+boundary so it cannot bleed in.
    m_prev_num = None
    for pm in _PREV_QTY_RE.finditer(before):
        m_prev_num = pm
    if m_prev_num is not None:
        tail_before = before[m_prev_num.end() :]
        if re.match(
            r"^(?:with|held|kept|measured|at|under|for|and|in|across|against|spanning|after|during|over)\b",
            tail_before,
            re.IGNORECASE,
        ):
            before_subj_hint = before[: m_prev_num.start()]
            before = tail_before
        else:
            before_subj_hint = ""
    else:
        before_subj_hint = ""

    entity: str | None = None
    prop_name: str | None = None

    # Check lead "For <Entity>," / "In <Entity>," in earlier clause (ignore section/method locatives like "In recombinant panels,")
    lead_entity: str | None = None
    m_lead = _LEAD_FOR_IN_RE.match(sent)
    if m_lead is not None and m_lead.end() <= rel_s:
        lead_cand = _clean_np(m_lead.group("ent"))
        if lead_cand and not re.search(r"\b(?:panels|assays|experiments|runs|studies|sections)\b", lead_cand, re.IGNORECASE):
            lead_entity = lead_cand

    # 1. Family 3: Parenthetical symbol / equation assignment: "<PropertyNP> (<SYM>) = <VAL>"
    m_sym = _FAM3_PAREN_SYM_RE.match(before)
    if m_sym is not None:
        prefix = m_sym.group("prefix").strip()
        sym = m_sym.group("sym").strip()
        m_v = re.match(
            rf"^(?P<ent>.+?)\s+(?:{_ACTIVE_OR_PASSIVE_VERB_ALT})\s+(?:(?:a|an|the)\s+)?(?P<prop>.+)$",
            prefix,
            flags=re.IGNORECASE,
        )
        if m_v is not None:
            entity = _clean_np(m_v.group("ent"))
            prop_name = _clean_np(m_v.group("prop")) or sym
        else:
            prop_name = _clean_np(prefix) or sym

    # Check inline parenthetical assignment: "<EntityNP> (<PropertyNP>: <VAL>"
    if prop_name is None and "(" in before and ")" not in before[before.rfind("(") :]:
        lp = before.rfind("(")
        ent_cand = _clean_np(before[:lp])
        inner = before[lp + 1 :].strip()
        m_in = _FAM3_ASSIGN_RE.match(inner)
        if m_in is not None:
            prop_name = _clean_np(m_in.group("lhs"))
            if ent_cand:
                entity = ent_cand

    # 2. Family 2: Genitive / possessive: "<PropertyNP> of <EntityNP> was <VAL>"
    if prop_name is None:
        m_gen = _FAM2_GENITIVE_RE.match(before)
        if m_gen is not None:
            prop_name = _clean_np(m_gen.group("prop"))
            ent_raw = _strip_trailing_condition_pps(m_gen.group("ent"))
            entity = _clean_np(ent_raw)

    if prop_name is None:
        m_poss = _FAM2_POSSESSIVE_RE.match(before)
        if m_poss is not None:
            prop_name = _clean_np(m_poss.group("prop"))
            entity = _clean_np(m_poss.group("ent"))

    # 3. Family 3c/4b: Direct assignment "<PropertyNP> = <VAL>" or "<PropertyNP>: <VAL>"
    if prop_name is None:
        m_asgn = _FAM3_ASSIGN_RE.match(before)
        if m_asgn is not None:
            lhs = m_asgn.group("lhs").strip()
            m_v = re.match(
                rf"^(?P<ent>.+?)\s+(?:{_ACTIVE_OR_PASSIVE_VERB_ALT})\s+(?:(?:a|an|the)\s+)?(?P<prop>.+)$",
                lhs,
                flags=re.IGNORECASE,
            )
            if m_v is not None:
                entity = _clean_np(m_v.group("ent"))
                prop_name = _clean_np(m_v.group("prop"))
            else:
                prop_name = _clean_np(lhs) or lhs

    # 4. Family 1 & 4: "[<EntityNP> <Verb|with>] [det] <PropertyNP> of <VAL>"
    if prop_name is None:
        m_vo = _FAM1_VERB_OF_RE.match(before)
        if m_vo is not None:
            prop_cand = _clean_np(m_vo.group("prop"))
            if m_vo.group("subj"):
                subj_raw = _strip_trailing_condition_pps(m_vo.group("subj"))
                subj_clean = _clean_np(subj_raw)
                if subj_clean:
                    entity = subj_clean
            if prop_cand:
                prop_cand = re.sub(
                    r"^(?:up\s+to|at|under|in|to|with|against|across|for|and)\s+(?:(?:a|an|the)\s+)?",
                    "",
                    prop_cand,
                    flags=re.IGNORECASE,
                ).strip()
                # Peel nested PP / coordinated NP (e.g. "... in healthy volunteers at an oral dose")
                nested = re.match(
                    r"^(?P<outer>.+?)\s+(?:at|under|with|against|and)\s+(?:(?:a|an|the)\s+)?(?P<inner>[^,.;:()]+)$",
                    prop_cand,
                    flags=re.IGNORECASE,
                )
                if nested is not None:
                    inner_clean = _clean_np(nested.group("inner"))
                    if inner_clean and not inner_clean[0].isdigit():
                        prop_cand = inner_clean
                prop_cand = _clean_np(prop_cand) or prop_cand
                if entity is None and prop_cand and len(prop_cand.split()) >= 2:
                    ent_split, head_split = _split_modifier_head_np(prop_cand)
                    if ent_split and head_split:
                        entity = ent_split
                        prop_name = head_split
                    else:
                        prop_name = prop_cand
                else:
                    prop_name = _clean_np(prop_cand)

    # 4b. Family 1c transitive-to/at: "[<EntityNP>] <Verb> <ObjNP> to|at|... <VAL>"
    if prop_name is None:
        m_tr = _FAM1_TRANS_TO_RE.match(before)
        if m_tr is not None:
            obj_raw = m_tr.group("obj")
            ent_o, prop_o = _split_modifier_head_np(obj_raw)
            if ent_o and prop_o:
                entity = ent_o
                prop_name = prop_o
            else:
                prop_name = _clean_np(obj_raw)
            if entity is None and m_tr.group("subj"):
                subj_clean = _clean_np(_strip_trailing_condition_pps(m_tr.group("subj")))
                if subj_clean:
                    entity = subj_clean

    # 5. Immediate post-unit noun phrase when preceding context doesn't directly terminate at a verb
    has_indef_premod = bool(re.search(r"\b(?:a|an)\s+$", before, re.IGNORECASE))
    m_pred = _FAM1_PREDICATE_RE.match(before)
    pred_has_only_entity = False
    if m_pred is not None:
        _pred_toks = (_clean_np(m_pred.group("subj_prop"), strip_proc_adj=True) or "").split()
        pred_has_only_entity = len(_pred_toks) == 1
    if prop_name is None and after and (m_pred is None or has_indef_premod or pred_has_only_entity):
        post_words: list[str] = []
        leading_gap = after[: len(after) - len(after.lstrip(" \t"))]
        if not any(ch in leading_gap for ch in ",;:.!?()[]{}"):
            pos_cursor = len(leading_gap)
            for wm in _WORD_TOKEN_RE.finditer(after[:50]):
                gap = after[pos_cursor : wm.start()]
                if any(ch in gap for ch in ",;:.!?()[]{}"):
                    break
                tok = wm.group(0)
                if not tok or tok[0].isdigit():
                    break
                tl = tok.lower()
                if (
                    tl in _DETERMINERS
                    or tl in _PREPOSITIONS
                    or tl in _CONJUNCTIONS
                    or tl in _REPORTING_VERBS
                    or tl in _PRONOUNS
                ):
                    break
                if tl == "ambient" and dimension == "Θ" and not post_words:
                    prop_name = "temperature"
                    break
                post_words.append(tok)
                pos_cursor = wm.end()
                if len(post_words) >= 3:
                    break
            if prop_name is None and post_words:
                prop_name = " ".join(post_words)

    # 6. Family 1/5 Intransitive Predicate: "<SubjectPropertyNP> <Verb> [at|to] <VAL>"
    if prop_name is None and m_pred is not None:
        subj_prop = m_pred.group("subj_prop")
        ent_s, prop_s = _split_modifier_head_np(subj_prop)
        if prop_s:
            prop_name = prop_s
        if ent_s and entity is None:
            entity = ent_s

    # Extract entity from subject before verb when post-unit NP set prop_name
    if entity is None and m_pred is not None:
        ent_cand = _clean_np(m_pred.group("subj_prop"), strip_proc_adj=True)
        if ent_cand and ent_cand.lower() != (prop_name or "").lower():
            entity = ent_cand

    if entity is None and before_subj_hint:
        hint_clean = _strip_complementizer_prefix(before_subj_hint)
        # Check transitive-to object entity inside earlier slice only if it truly ends at a transitive prep without numbers
        hint_prefix = re.sub(r"\b(?:to|at|by|near|around|above|below)\s*$", "", hint_clean.strip(), flags=re.IGNORECASE)
        m_hint_tr = (
            _FAM1_TRANS_TO_RE.match(hint_prefix.rstrip() + " to ")
            if (hint_prefix and not re.search(r"\d", hint_prefix))
            else None
        )
        if m_hint_tr is not None:
            ent_ht, _ = _split_modifier_head_np(m_hint_tr.group("obj"))
            if ent_ht:
                entity = ent_ht
        if entity is None:
            m_hint = re.match(
                rf"^(?P<ent>.+?)\s+(?:{_ACTIVE_OR_PASSIVE_VERB_ALT})\b",
                hint_clean,
                flags=re.IGNORECASE,
            )
            if m_hint is not None:
                ent_h, _ = _split_modifier_head_np(m_hint.group("ent"))
                entity = ent_h or _clean_np(m_hint.group("ent"), strip_proc_adj=True)

    if entity is None and lead_entity is not None:
        entity = lead_entity
    if entity is None and prefix_before_clause:
        prev_clean = _strip_complementizer_prefix(prefix_before_clause)
        prev_stripped = re.sub(r"\s+\d+.*$", "", prev_clean).strip()
        prev_tr_base = re.sub(r"\b(?:to|at|by|near|around|above|below)\s*$", "", prev_stripped, flags=re.IGNORECASE).strip()
        m_prev_tr = (
            _FAM1_TRANS_TO_RE.match(prev_tr_base + " to ")
            if (prev_tr_base and prev_tr_base != prev_stripped and not re.search(r"\b(?:of|with)\b", prev_tr_base, re.IGNORECASE))
            else None
        )
        if m_prev_tr is not None:
            ent_pt, _ = _split_modifier_head_np(m_prev_tr.group("obj"))
            if ent_pt:
                entity = ent_pt
        if entity is None:
            m_prev_v = re.match(
                rf"^\s*(?P<ent>[^,;]+?)\s+(?:{_ACTIVE_OR_PASSIVE_VERB_ALT})\b",
                prev_clean,
                flags=re.IGNORECASE,
            )
            if m_prev_v is not None:
                ent_p, _ = _split_modifier_head_np(m_prev_v.group("ent"))
                entity = ent_p or _clean_np(m_prev_v.group("ent"), strip_proc_adj=True)
    if entity is None:
        entity = fallback_entity or "sample"

    prop_name = _sanitize_prose_property(prop_name)
    if prop_name is None:
        prop_name = _dimension_to_property(dimension)

    condition = _extract_condition_from_sentence(clause, c_rel_s, c_rel_e, prefix_before_clause)
    return entity, prop_name, condition


_INLINE_UNIT_PARENS_RE = re.compile(r"\s*[\(\[]([^()\[\]]+)[\)\]]")
_SCRAMBLED_SUB_RE = re.compile(
    r"^([A-Za-z]{1,3})\s+(max|min|1/2|eff|rot|dip|trough|ss|lattice|[ABX])\b",
    re.IGNORECASE,
)
_ASCII_TO_SUB = str.maketrans("0123456789", "₀₁₂₃₄₅₆₇₈₉")


def _strip_citation_superscripts(label: str) -> str:
    """Strip trailing 1-2 digit citation numbers glued onto multi-letter words (e.g. X-ray11 -> X-ray)."""
    return re.sub(r"\b([A-Za-z](?:[a-z]{3,}|-[A-Za-z]{3,}))(\d{1,2})\b", r"\1", label)


def _clean_table_entity(label: str) -> str:
    """Normalize table entity labels (citation superscripts and Roman-numeral formula subscripts)."""
    cleaned = _strip_citation_superscripts(" ".join(str(label or "").split()).strip())
    return re.sub(
        r"\b([IVX]+[–\-][IVX]+[–\-][IVX]+)([2-9])\b",
        lambda m: m.group(1) + m.group(2).translate(_ASCII_TO_SUB),
        cleaned,
    )


def _strip_header_unit(header: str) -> str:
    """Strip recognized unit clauses anywhere in a header and normalize split subscripts."""
    cleaned = normalize_unicode(header).strip().replace("˚A", "Å").replace("°A", "Å")
    if not cleaned:
        return ""
    cleaned = re.sub(r"\)[a-f*†‡§#]+$", ")", cleaned)
    cleaned = re.sub(r",?\s*mean\s*\(\s*SD\s*\)$", "", cleaned, flags=re.IGNORECASE).strip()
    cleaned = re.sub(r",?\s*n\s*\(%\)$", "", cleaned, flags=re.IGNORECASE).strip()
    stripped = cleaned
    m_suf = _HEADER_UNIT_SUFFIX_RE.search(stripped)
    if m_suf is not None:
        suf = m_suf.group(0).strip()
        if suf.startswith(("/", ",")):
            rhs = suf[1:].strip()
            if parse_recognized_unit(rhs) is not None:
                stripped = stripped[: m_suf.start()].strip()
        else:
            stripped = stripped[: m_suf.start()].strip()

    def _drop_if_unit(m: re.Match[str]) -> str:
        inner = m.group(1).strip()
        if parse_recognized_unit(inner) is not None:
            return ""
        return m.group(0)

    stripped = _INLINE_UNIT_PARENS_RE.sub(_drop_if_unit, stripped)
    stripped = re.sub(r"\b(wt|vol|mol|at)%(\s*:|\s*$)", r"\1\2", stripped, flags=re.IGNORECASE)
    stripped = re.sub(r"([A-Za-z][A-Za-z0-9_]*)%(\s*:|\s*$)", r"\1\2", stripped)
    if "," in stripped:
        parts = [p.strip() for p in stripped.split(",") if p.strip()]
        kept_parts = [parts[0]] + [p for p in parts[1:] if parse_recognized_unit(p) is None]
        stripped = ", ".join(kept_parts)
    stripped = " ".join(stripped.split()).strip(" ,;:")
    stripped = re.sub(r"(?<=[A-Za-z0-9_])%$", "", stripped).strip()
    stripped = re.sub(r"\bE\s*latt\s*ice\b", "Elattice", stripped, flags=re.IGNORECASE)
    stripped = _SCRAMBLED_SUB_RE.sub(lambda m: f"{m.group(1)}{m.group(2)}", stripped)
    return stripped or cleaned


def _norm_sym_key(sym: str) -> str:
    return re.sub(r"[\s_{}()\[\]]+", "", normalize_unicode(sym)).lower()


_SYM_IN_UNIT_RE = re.compile(
    r"(?P<desc>[A-Za-z0-9\-\s]{3,45}?)\s*\(\s*(?P<sym>[A-Za-zΔδεαβγτμ][A-Za-z0-9_\s]{0,12}?)"
    r"(?:\s*=\s*(?:[^()]|\([^()]*\)){1,32})?\s*\)\s*(?:is\s+given\s+|are\s+given\s+|are\s+|is\s+)?in\s+"
    r"(?P<unit>[A-Za-zµμ°Å%Ω/\-·*^⁰¹²³⁴⁵⁶⁷⁸⁹0-9]{1,20})",
    re.IGNORECASE,
)
_UNITS_OF_SYM_RE = re.compile(
    r"\bunits?\s+of\s+(?P<sym>[A-Za-zΔτ][A-Za-z0-9_\(\)]{0,16})\s+(?:is|are)\s+(?:in\s+)?"
    r"(?P<unit>[A-Za-zµμ°Å%Ω/\-·*^⁰¹²³⁴⁵⁶⁷⁸⁹0-9×\s]{1,24})",
    re.IGNORECASE,
)
_TABLE_DEFAULT_UNIT_RE = re.compile(
    r"\b(?:all\s+values\s+(?:are\s+)?in|units?\s*:)\s*([A-Za-zµμ°Å%Ω/\-·*^⁰¹²³⁴⁵⁶⁷⁸⁹0-9]{1,20})",
    re.IGNORECASE,
)


def _extract_scope_symbol_maps(
    caption: str | None,
    footnotes: Sequence[dict[str, Any]] | None,
) -> tuple[dict[str, str], dict[str, str], dict[str, str], str | None]:
    """Extract ``(symbol_to_unit, symbol_to_prop, marker_to_text, table_default_unit)``."""
    sym_to_unit: dict[str, str] = {}
    sym_to_prop: dict[str, str] = {}
    marker_to_text: dict[str, str] = {}
    table_default_unit: str | None = None

    texts: list[str] = []
    if caption:
        texts.append(normalize_unicode(caption))
    for fn in footnotes or []:
        mk = str(fn.get("marker") or "").strip().lower()
        ft = normalize_unicode(str(fn.get("text") or "")).strip()
        if mk and ft:
            marker_to_text[mk] = ft
        if ft:
            texts.append(ft)

    for txt in texts:
        for m in _SYM_IN_UNIT_RE.finditer(txt):
            raw_unit = m.group("unit").strip(".,;: ")
            canon_u = parse_recognized_unit(raw_unit)
            if canon_u is None:
                continue
            key = _norm_sym_key(m.group("sym"))
            if key and key not in sym_to_unit:
                sym_to_unit[key] = canon_u
            desc = " ".join(m.group("desc").split()).strip(" ,;:-")
            desc = re.sub(r"^(?:the|a|an|and|calculated)\s+", "", desc, flags=re.IGNORECASE).strip()
            if desc and key and key not in sym_to_prop:
                sym_to_prop[key] = desc
        for m in _UNITS_OF_SYM_RE.finditer(txt):
            raw_unit = m.group("unit").strip(".,;: ")
            canon_u = parse_recognized_unit(raw_unit)
            if canon_u is None:
                continue
            key = _norm_sym_key(m.group("sym"))
            if key and key not in sym_to_unit:
                sym_to_unit[key] = canon_u
        if table_default_unit is None:
            m_def = _TABLE_DEFAULT_UNIT_RE.search(txt)
            if m_def is not None:
                table_default_unit = parse_recognized_unit(m_def.group(1).strip(".,;: "))

    return sym_to_unit, sym_to_prop, marker_to_text, table_default_unit


_GENERIC_ENTITY_SUPERHEADERS = frozenset(
    {"sample", "samples", "material", "materials", "specimen", "specimens", "group", "groups"}
)


def _split_header_entity_condition(label: str) -> tuple[str, str | None]:
    """Split a composite spanning header like ``'Ticagrelor: H'`` into ``(entity, condition)``."""
    s = " ".join(str(label or "").split()).strip()
    if ":" not in s:
        return s, None
    left, right = s.split(":", 1)
    left_s = left.strip()
    right_s = right.replace(": ", " ").strip()
    if left_s and right_s:
        if left_s.lower() in _GENERIC_ENTITY_SUPERHEADERS:
            return right_s, None
        return left_s, right_s
    return s, None


def _cell_bbox(
    table: TableNode,
    cell_map: dict[tuple[int, int], Any],
    r_idx: int,
    c_idx: int,
    n_rows: int,
    n_cols: int,
) -> BBox:
    """Return exact cell bbox or interpolate inside ``table.bbox`` (never None)."""
    cell = cell_map.get((r_idx, c_idx))
    if cell is not None and cell.bbox is not None:
        return cell.bbox
    t_bbox = table.bbox or (0.0, 0.0, 500.0, 200.0)
    x0, y0, x1, y1 = t_bbox
    nr = max(n_rows, 1)
    nc = max(n_cols, 1)
    cw = (x1 - x0) / nc
    rh = (y1 - y0) / nr
    return (
        round(x0 + c_idx * cw, 2),
        round(y0 + r_idx * rh, 2),
        round(x0 + (c_idx + 1) * cw, 2),
        round(y0 + (r_idx + 1) * rh, 2),
    )


def _cell_page(
    table: TableNode,
    cell_map: dict[tuple[int, int], Any],
    r_idx: int,
    c_idx: int,
) -> int:
    """Return cell-level page number when preserved across multi-page stitching, else ``table.page``."""
    cell = cell_map.get((r_idx, c_idx))
    if cell is not None and getattr(cell, "page", None) is not None:
        return max(1, int(cell.page))
    return max(1, int(table.page or 1))


def _resolve_table_headers(table: TableNode) -> tuple[list[str], int]:
    """Resolve effective column headers and body start row, supporting multi-row headers."""
    rows = table.rows
    n_rows = len(rows)
    n_cols = max((len(r) for r in rows), default=0)
    hdr_rows = max(1, min(int(table.header_rows or 1), n_rows))

    if hdr_rows + 1 < n_rows:
        declared = [str(cell).strip() for row in rows[:hdr_rows] for cell in row
                    if cell is not None and str(cell).strip()]
        footnote = len(declared) == 1 and (
            len(declared[0]) > 60 or re.match(r"^(?:\([a-z]\)|\[[a-z]\]|[*†‡])\s+\S", declared[0])
        )
        if not declared or footnote:
            labels = [str(cell or "").strip() for cell in rows[hdr_rows]]
            present = [label for label in labels if label]
            if len(present) >= 2 and all(
                len(label) <= 45 and any(c.isalpha() for c in label)
                and not _NUMERIC_LIKE_RE.fullmatch(label) and not extract_si_quantities(label)
                for label in present
            ):
                return labels + [""] * (n_cols - len(labels)), hdr_rows + 1

    if hdr_rows == 1 and n_rows >= 3:
        row0 = ["" if c is None else str(c).strip() for c in rows[0]]
        row1 = ["" if c is None else str(c).strip() for c in rows[1]]
        present1 = [c for c in row1 if c]
        if (
            not any(extract_header_unit(c) is not None for c in row0 if c)
            and sum(1 for c in present1 if extract_header_unit(c) is not None) >= 2
            and all(
                len(c) <= 45
                and not _NUMERIC_LIKE_RE.fullmatch(c)
                and not (extract_header_unit(c) is None and extract_si_quantities(c))
                for c in present1
            )
        ):
            from .scope_binding import join_header_parts

            merged_2row: list[str] = []
            for c_idx in range(n_cols):
                p0 = row0[c_idx] if c_idx < len(row0) else ""
                p1 = row1[c_idx] if c_idx < len(row1) else ""
                parts = [p for p in (p0, p1) if p]
                merged_2row.append(join_header_parts(parts))
            return merged_2row, 2

    if table.col_headers and len(table.col_headers) == n_cols:
        return [("" if c is None else str(c).strip()) for c in table.col_headers], hdr_rows

    if hdr_rows == 1:
        header = ["" if c is None else str(c).strip() for c in rows[0]]
        if len(header) < n_cols:
            header.extend([""] * (n_cols - len(header)))
        return header, 1

    # Merge multi-row headers column-by-column
    from .scope_binding import join_header_parts

    merged: list[str] = []
    for c_idx in range(n_cols):
        parts: list[str] = []
        for r_idx in range(hdr_rows):
            row = rows[r_idx]
            val = "" if c_idx >= len(row) or row[c_idx] is None else str(row[c_idx]).strip()
            if val and (not parts or val != parts[-1]):
                parts.append(val)
        merged.append(join_header_parts(parts))
    return merged, hdr_rows


def _read_table_measurements(
    table: TableNode,
    *,
    decimal_comma: str = "auto",
    fallback_entity: str | None = None,
) -> list[MeasurementRecord]:
    """Extract relational MeasurementRecords from a TableNode (Patterns A, B, C & multi-row headers)."""
    if table.source_backend == "vector_plot_digitizer":
        return []
    rows = table.rows
    if not rows or len(rows) < 2:
        return []

    n_rows = len(rows)
    n_cols = max((len(r) for r in rows), default=0)
    if n_cols == 0:
        return []

    header, body_start = _resolve_table_headers(table)
    if body_start >= n_rows:
        return []

    cell_map = {(c.row, c.col): c for c in table.cells}
    page = max(1, int(table.page or 1))

    sym_to_unit, sym_to_prop, marker_to_text, table_default_unit = _extract_scope_symbol_maps(
        table.caption, table.metadata.get("footnotes")
    )
    for k, v in (table.metadata.get("prose_symbol_units") or {}).items():
        sym_to_unit.setdefault(k, v)
    for k, v in (table.metadata.get("prose_symbol_props") or {}).items():
        sym_to_prop.setdefault(k, v)

    # Detect Pattern B (adjacent Value + Unit columns) and Pattern A (unit in header)
    header_units: dict[int, str] = {}
    header_props: dict[int, str] = {}
    value_to_unit_col: dict[int, int] = {}
    unit_cols: set[int] = set()
    cond_col_idx: int | None = None

    for c_idx, h_cell in enumerate(header):
        if _TABLE_UNIT_COL_RE.fullmatch(h_cell) and c_idx > 0:
            value_to_unit_col[c_idx - 1] = c_idx
            unit_cols.add(c_idx)
            continue
        unit = extract_header_unit(h_cell)
        prop = _strip_header_unit(h_cell)
        # Check trailing footnote marker on header (e.g. "a(˚A)d" -> marker "d")
        m_hdr_fn = re.search(r"[)\]]\s*([a-f*†‡§#]+)$", normalize_unicode(h_cell).strip())
        if m_hdr_fn is not None:
            mk = m_hdr_fn.group(1).lower()
            fn_def = marker_to_text.get(mk)
            if fn_def:
                short_def = fn_def.split(".")[0].strip()
                if short_def and short_def.lower() not in prop.lower():
                    prop = f"{prop} ({short_def})" if prop else short_def
        if unit is None:
            sym_key = _norm_sym_key(prop)
            if sym_key in sym_to_unit:
                unit = sym_to_unit[sym_key]
            elif table_default_unit is not None:
                unit = table_default_unit
            if sym_key in sym_to_prop and len(prop) <= 6:
                prop = f"{prop} ({sym_to_prop[sym_key]})"
        header_props[c_idx] = prop
        if unit is not None:
            header_units[c_idx] = unit
        if cond_col_idx is None and _TABLE_COND_COL_RE.fullmatch(prop):
            cond_col_idx = c_idx

    if unit_cols == {1} and n_cols >= 3:
        col0_vals = [str(r[0] or "").strip() for r in rows[body_start:] if r and str(r[0] or "").strip()]
        if col0_vals and not any(_NUMERIC_LIKE_RE.fullmatch(v) for v in col0_vals):
            right_cols = [c for c in range(2, n_cols) if c not in unit_cols and c not in header_units]
            if right_cols and any(
                c < len(r) and _NUMERIC_LIKE_RE.fullmatch(str(r[c] or "").strip())
                for r in rows[body_start:]
                for c in right_cols
            ):
                value_to_unit_col = {c: 1 for c in right_cols}

    records: list[MeasurementRecord] = []
    from .scope_binding import compile_scope

    scope = compile_scope(table, body_start)
    coordinate_start = next((i for i, label in enumerate(header) if _NUMERIC_LIKE_RE.fullmatch(
        label.rstrip("%").strip()
    )), n_cols)
    has_row_quantities = (
        0 < coordinate_start < n_cols - 1
        and all(_NUMERIC_LIKE_RE.fullmatch(label.rstrip("%").strip()) for label in header[coordinate_start:])
    )

    def emit(row: int, col: int, record: MeasurementRecord, *, column_property: bool) -> None:
        record.source_row = row
        record.source_col = col
        record.column_property = column_property
        records.append(record)

    table_wide_col0_unit = (
        header_units.get(0)
        if (0 in header_units and not any(c > 0 for c in header_units) and not value_to_unit_col)
        else None
    )
    active_section_prop: str | None = _strip_header_unit(header[0]) if (header and header[0]) else None
    active_section_unit: str | None = extract_header_unit(header[0]) if (header and header[0] and not any(h for h in header[1:])) else None

    # Identify leading stub columns (index/ID + categorical descriptor columns before measurement columns)
    body_slice = rows[body_start:]
    stub_cols: list[int] = []
    if n_cols >= 2:
        col0_empty_run = sum(
            1
            for r in body_slice
            if not (r and str(r[0] or "").strip())
            and sum(1 for c in r[1:] if str(c or "").strip()) >= 2
        )
        col0_has_rowspan = n_cols >= 3 and col0_empty_run >= 2 and any(r and str(r[0] or "").strip() for r in body_slice)
        for sc in range(min(3, n_cols - 1)):
            if sc in unit_cols or sc == cond_col_idx:
                break
            sh = str(header[sc] if sc < len(header) else "").strip()
            sc_vals = [str(r[sc] or "").strip() for r in body_slice if sc < len(r) and str(r[sc] or "").strip()]
            is_idx_hdr = bool(re.search(r"\b(?:no\.?|site|entry|id|#|sample|case|run|architecture|method|solvent|catalyst)\b", sh, re.IGNORECASE))
            if sc == 0:
                if sc not in header_units or is_idx_hdr or col0_has_rowspan:
                    stub_cols.append(0)
                else:
                    break
            else:
                if sc in header_units:
                    break
                if re.search(r"\bconditions?\b", sh, re.IGNORECASE):
                    break
                if sc_vals:
                    si_hits = sum(1 for v in sc_vals if extract_si_quantities(v))
                    if (si_hits / len(sc_vals)) >= 0.30:
                        break
                dec_cnt = sum(1 for v in sc_vals if re.fullmatch(r"[+\-−]?\d+\.\d+", v))
                if sc_vals and (dec_cnt / len(sc_vals)) >= 0.45 and not is_idx_hdr:
                    break
                # A vertically-merged continuation column is SPARSE (empty
                # cells under filled group headers). A fully-populated text
                # column is a data column (e.g. clinical "median (IQR) unit"
                # cells that defeat the SI-hit gate) and must keep its own
                # column-header binding, not be absorbed into the row entity.
                col_empty = sum(
                    1
                    for r in body_slice
                    if sc < len(r) and not str(r[sc] or "").strip() and sum(1 for c in r if str(c or "").strip())
                )
                if not is_idx_hdr and col_empty < 2:
                    break
                stub_cols.append(sc)
    last_stub_vals: dict[int, str] = {}

    # Detect transposed property-row tables (col 0 carries property + unit across body rows)
    col0_unit_rows = sum(
        1
        for r in body_slice
        if r and r[0] and extract_header_unit(str(r[0]).strip()) is not None
    )
    non_empty_col0_rows = sum(1 for r in body_slice if r and str(r[0] or "").strip())
    col0_hdr_prop = _strip_header_unit(header[0]) if header and header[0] else ""
    non_empty_entity_hdrs = sum(1 for h in header[1:] if str(h or "").strip())
    is_transposed_prop_table = (
        not value_to_unit_col
        and n_cols >= 3
        and non_empty_entity_hdrs >= 2
        and (
            col0_unit_rows >= 2
            or (non_empty_col0_rows >= 2 and col0_unit_rows / non_empty_col0_rows >= 0.40)
            or (_TRANSPOSED_COL0_HDR_RE.fullmatch(col0_hdr_prop) is not None and col0_unit_rows >= 1)
        )
    )
    transposed_cond_col: int | None = None
    if is_transposed_prop_table:
        for c_i in range(1, n_cols):
            hp = header_props.get(c_i, "")
            if c_i in header_units and _TABLE_COND_COL_RE.fullmatch(hp):
                transposed_cond_col = c_i
                break
    active_row_prop: str | None = None
    active_row_unit: str | None = None

    for r_idx, row in enumerate(rows[body_start:], start=body_start):
        if not row:
            continue
        col0 = "" if row[0] is None else str(row[0]).strip()
        row_property_anchor = None
        row_property_unit = None
        if has_row_quantities and len(row) > coordinate_start:
            row_units = [(i, unit) for i in range(coordinate_start)
                         if (unit := extract_header_unit(str(row[i] or "")))]
            if len(row_units) == 1:
                prop_col, row_property_unit = row_units[0]
                row_property_anchor = BindingAnchor(
                    r_idx, prop_col, _cell_page(table, cell_map, r_idx, prop_col),
                    _cell_bbox(table, cell_map, r_idx, prop_col, n_rows, n_cols),
                    str(row[prop_col]).strip(),
                )
        if col0 and not any(str(c or "").strip() for c in row[1:]):
            last_stub_vals.clear()
            sec_u = extract_header_unit(col0)
            sec_p = _strip_header_unit(col0)
            if sec_p:
                active_section_prop = sec_p
            if sec_u is not None:
                active_section_unit = sec_u
            continue

        # Update vertical forward-fill stub values (for vertically merged col-0/col-1 cells)
        for sc in stub_cols:
            sv = "" if sc >= len(row) or row[sc] is None else str(row[sc]).strip()
            if sv:
                if sc == 0 and last_stub_vals.get(0) != sv:
                    for deeper in list(last_stub_vals.keys()):
                        if deeper > 0:
                            last_stub_vals.pop(deeper, None)
                last_stub_vals[sc] = sv

        eff_col0 = col0 or last_stub_vals.get(0, "")
        col0_row_unit = extract_header_unit(col0) if (col0 and 0 not in header_units and not header_units and not value_to_unit_col) else None
        col0_is_entity = bool(eff_col0) and (not _NUMERIC_LIKE_RE.match(eff_col0) or 0 in stub_cols) and (0 not in header_units or table_wide_col0_unit is not None)

        # Pattern B row handling: e.g. ["Parameter", "Measured Value", "Unit"]
        if value_to_unit_col:
            for val_col, u_col in value_to_unit_col.items():
                if val_col >= len(row) or u_col >= len(row):
                    continue
                val_raw = "" if row[val_col] is None else str(row[val_col]).strip()
                unit_raw = "" if row[u_col] is None else str(row[u_col]).strip()
                canon_unit = parse_recognized_unit(unit_raw)
                if not val_raw or canon_unit is None:
                    continue
                cell_page = _cell_page(table, cell_map, r_idx, val_col)
                qty = parse_table_cell_with_unit(
                    val_raw,
                    canon_unit,
                    page=cell_page,
                    decimal_comma=decimal_comma,
                )
                if qty is None:
                    if re.search(r"\b(?:table|fig(?:ure)?|ref|eq)\b", val_raw, re.IGNORECASE):
                        continue
                    inline_qs = extract_si_quantities(f"{val_raw} {canon_unit}", page=cell_page)
                    if not inline_qs:
                        continue
                    qty = inline_qs[0]
                prop_name = col0 if (val_col > 0 and col0) else (header_props.get(val_col) or "value")
                ent = table.caption or fallback_entity or "calibration"
                b_val = _cell_bbox(table, cell_map, r_idx, val_col, n_rows, n_cols)
                b_unit = _cell_bbox(table, cell_map, r_idx, u_col, n_rows, n_cols)
                bbox = b_val if val_col > u_col else (union_bboxes([b_val, b_unit]) or b_val)
                emit(r_idx, val_col,
                    MeasurementRecord(
                        raw=f"{val_raw} {unit_raw}".strip(),
                        value=qty.value,
                        unit=qty.unit,
                        canonical=qty.canonical,
                        page=cell_page,
                        bbox=bbox,
                        node_id=table.node_id,
                        entity=None,
                        property_name=prop_name,
                        condition=None,
                        uncertainty=qty.uncertainty,
                        range_min=qty.range_min,
                        range_max=qty.range_max,
                        si_base_value=qty.si_base_value,
                        si_base_unit=qty.si_base_unit,
                        dimension=qty.dimension,
                        source="table_header_inherited",
                        confidence=table.confidence,
                        start=0,
                        end=len(val_raw),
                    ),
                    column_property=val_col == 0,
                )
            continue

        # Transposed property-row table (col0 carries property + unit, header cols carry entities/conditions)
        if col0_row_unit is not None or is_transposed_prop_table:
            if col0:
                u_c0 = extract_header_unit(col0)
                p_c0 = _strip_header_unit(col0)
                if u_c0 is not None:
                    active_row_unit = u_c0
                    active_row_prop = p_c0 or col0
                elif is_transposed_prop_table:
                    active_row_prop = p_c0 or col0
                    active_row_unit = None
            eff_row_unit = col0_row_unit if col0_row_unit is not None else active_row_unit
            row_prop = (active_row_prop or _strip_header_unit(col0)) if is_transposed_prop_table else _strip_header_unit(col0)
            if is_transposed_prop_table and row_prop and eff_row_unit is not None:
                t_row_cond: str | None = None
                if transposed_cond_col is not None and transposed_cond_col < len(row):
                    tc_raw = "" if row[transposed_cond_col] is None else str(row[transposed_cond_col]).strip()
                    if tc_raw:
                        tc_prop = header_props.get(transposed_cond_col) or "condition"
                        tc_unit = header_units.get(transposed_cond_col)
                        if tc_unit:
                            tc_qty = parse_table_cell_with_unit(
                                tc_raw, tc_unit, page=_cell_page(table, cell_map, r_idx, transposed_cond_col), decimal_comma=decimal_comma
                            )
                            t_row_cond = f"{tc_prop} = {tc_qty.canonical}" if tc_qty is not None else f"{tc_prop} = {tc_raw} {tc_unit}"
                        else:
                            t_row_cond = f"{tc_prop} = {tc_raw}"
                for c_idx in range(1, len(row)):
                    if c_idx == transposed_cond_col:
                        continue
                    cell_raw = "" if row[c_idx] is None else str(row[c_idx]).strip()
                    if not cell_raw:
                        continue
                    bbox = _cell_bbox(table, cell_map, r_idx, c_idx, n_rows, n_cols)
                    cell_page = _cell_page(table, cell_map, r_idx, c_idx)
                    raw_hdr = header[c_idx] if c_idx < len(header) and header[c_idx] else (table.caption or fallback_entity or "sample")
                    ent, col_cond = _split_header_entity_condition(raw_hdr)
                    eff_cond = f"{t_row_cond}; {col_cond}" if (t_row_cond and col_cond) else (t_row_cond or col_cond)
                    qty = parse_table_cell_with_unit(
                        cell_raw,
                        eff_row_unit,
                        page=cell_page,
                        decimal_comma=decimal_comma,
                    )
                    if qty is not None:
                        emit(r_idx, c_idx,
                            MeasurementRecord(
                                raw=cell_raw,
                                value=qty.value,
                                unit=qty.unit,
                                canonical=qty.canonical,
                                page=cell_page,
                                bbox=bbox,
                                node_id=table.node_id,
                                entity=None,
                                property_name=row_prop,
                                condition=None,
                                uncertainty=qty.uncertainty,
                                range_min=qty.range_min,
                                range_max=qty.range_max,
                                si_base_value=qty.si_base_value,
                                si_base_unit=qty.si_base_unit,
                                dimension=qty.dimension,
                                source="table_header_inherited",
                                confidence=table.confidence,
                                start=0,
                                end=len(cell_raw),
                            ),
                            column_property=False,
                        )
                        continue
                    for iq in extract_si_quantities(cell_raw, page=cell_page, source="table_cell"):
                        emit(r_idx, c_idx,
                            MeasurementRecord(
                                raw=iq.raw,
                                value=iq.value,
                                unit=iq.unit,
                                canonical=iq.canonical,
                                page=cell_page,
                                bbox=bbox,
                                node_id=table.node_id,
                                entity=None,
                                property_name=row_prop,
                                condition=None,
                                uncertainty=iq.uncertainty,
                                range_min=iq.range_min,
                                range_max=iq.range_max,
                                si_base_value=iq.si_base_value,
                                si_base_unit=iq.si_base_unit,
                                dimension=iq.dimension,
                                source="table_cell",
                                confidence=table.confidence,
                                start=iq.start,
                                end=iq.end,
                            ),
                            column_property=False,
                        )
                continue
            elif col0_row_unit is not None:
                for c_idx in range(1, len(row)):
                    cell_raw = "" if row[c_idx] is None else str(row[c_idx]).strip()
                    if not cell_raw:
                        continue
                    bbox = _cell_bbox(table, cell_map, r_idx, c_idx, n_rows, n_cols)
                    cell_page = _cell_page(table, cell_map, r_idx, c_idx)
                    raw_hdr = header[c_idx] if c_idx < len(header) and header[c_idx] else (table.caption or fallback_entity or "sample")
                    ent, col_cond = _split_header_entity_condition(raw_hdr)
                    qty = parse_table_cell_with_unit(
                        cell_raw,
                        col0_row_unit,
                        page=cell_page,
                        decimal_comma=decimal_comma,
                    )
                    if qty is not None:
                        emit(r_idx, c_idx,
                            MeasurementRecord(
                                raw=cell_raw,
                                value=qty.value,
                                unit=qty.unit,
                                canonical=qty.canonical,
                                page=cell_page,
                                bbox=bbox,
                                node_id=table.node_id,
                                entity=None,
                                property_name=row_prop,
                                condition=None,
                                uncertainty=qty.uncertainty,
                                range_min=qty.range_min,
                                range_max=qty.range_max,
                                si_base_value=qty.si_base_value,
                                si_base_unit=qty.si_base_unit,
                                dimension=qty.dimension,
                                source="table_header_inherited",
                                confidence=table.confidence,
                                start=0,
                                end=len(cell_raw),
                            ),
                            column_property=False,
                        )
                        continue
                    for iq in extract_si_quantities(cell_raw, page=cell_page, source="table_cell"):
                        emit(r_idx, c_idx,
                            MeasurementRecord(
                                raw=iq.raw,
                                value=iq.value,
                                unit=iq.unit,
                                canonical=iq.canonical,
                                page=cell_page,
                                bbox=bbox,
                                node_id=table.node_id,
                                entity=None,
                                property_name=row_prop,
                                condition=None,
                                uncertainty=iq.uncertainty,
                                range_min=iq.range_min,
                                range_max=iq.range_max,
                                si_base_value=iq.si_base_value,
                                si_base_unit=iq.si_base_unit,
                                dimension=iq.dimension,
                                source="table_cell",
                                confidence=table.confidence,
                                start=iq.start,
                                end=iq.end,
                            ),
                            column_property=False,
                        )
                continue

        # Standard Pattern A & Pattern C row handling
        stub_parts: list[str] = []
        for sc in stub_cols:
            sv = ("" if sc >= len(row) or row[sc] is None else str(row[sc]).strip()) or last_stub_vals.get(sc, "")
            if sv:
                cleaned_sv = _clean_table_entity(sv)
                if cleaned_sv and cleaned_sv not in stub_parts:
                    stub_parts.append(cleaned_sv)
        if stub_parts:
            row_entity = "; ".join(stub_parts)
            used_fallback_entity = False
        elif col0_is_entity:
            row_entity = _clean_table_entity(eff_col0)
            used_fallback_entity = False
        else:
            row_entity = table.caption or fallback_entity or "sample"
            used_fallback_entity = True

        row_condition: str | None = None
        if cond_col_idx is not None and cond_col_idx < len(row):
            c_raw = "" if row[cond_col_idx] is None else str(row[cond_col_idx]).strip()
            if c_raw:
                cond_page = _cell_page(table, cell_map, r_idx, cond_col_idx)
                c_prop = header_props.get(cond_col_idx) or "Temp"
                c_unit = header_units.get(cond_col_idx)
                if c_unit is not None:
                    c_qty = parse_table_cell_with_unit(
                        c_raw, c_unit, page=cond_page, decimal_comma=decimal_comma
                    )
                    if c_qty is not None:
                        row_condition = f"{c_prop} = {c_qty.canonical}"
                    else:
                        row_condition = f"{c_prop} = {c_raw} {c_unit}"
                else:
                    inline_c = extract_si_quantities(c_raw, page=cond_page)
                    if inline_c:
                        row_condition = f"{c_prop} = {inline_c[0].canonical}"
                    else:
                        row_condition = f"{c_prop} = {c_raw}"

        start_col = 1 if col0_is_entity else 0
        for c_idx in range(start_col, len(row)):
            if c_idx in unit_cols:
                continue
            if c_idx in stub_cols and c_idx not in header_units:
                continue
            cell_raw = "" if row[c_idx] is None else str(row[c_idx]).strip()
            if not cell_raw:
                continue
            raw_hdr_c = header[c_idx] if c_idx < len(header) else ""
            hdr_ent, hdr_cond = _split_header_entity_condition(raw_hdr_c) if raw_hdr_c else ("", None)
            uses_column_property = False
            if table_wide_col0_unit is not None and col0_is_entity:
                prop_name = _strip_header_unit(col0)
                cell_entity = _clean_table_entity(hdr_ent) if hdr_ent else row_entity
                cond_for_cell = _strip_citation_superscripts(hdr_cond) if hdr_cond else (_strip_citation_superscripts(raw_hdr_c) if raw_hdr_c else row_condition)
                col_unit: str | None = table_wide_col0_unit
            elif active_section_unit == "%" and col0_is_entity and (
                re.fullmatch(r"\(\s*\d+(?:\.\d+)?\s*\)", cell_raw)
                or re.fullmatch(r"\d+\s*\(\s*\d+(?:\.\d+)?\s*\)", cell_raw)
            ):
                prop_name = active_section_prop or _strip_header_unit(col0)
                cell_entity = _strip_header_unit(col0)
                cond_for_cell = hdr_cond or row_condition
                col_unit = "%"
            else:
                uses_column_property = True
                prop_name = header_props.get(c_idx) or f"col_{c_idx}"
                cell_entity = row_entity
                cond_for_cell = row_condition if c_idx != cond_col_idx else None
                col_unit = header_units.get(c_idx)
                if table.header_rows > 1 and ":" in raw_hdr_c:
                    raw_left, raw_right = raw_hdr_c.split(":", 1)
                    rl_s, rr_s = raw_left.strip(), raw_right.strip()
                    if (
                        rl_s
                        and rr_s
                        and extract_header_unit(rl_s) is not None
                        and extract_header_unit(rr_s) is None
                    ):
                        base_p = _strip_header_unit(rl_s)
                        if _is_header_condition_token(rr_s):
                            prop_name = base_p
                            sub_cond = _strip_citation_superscripts(rr_s)
                            if sub_cond:
                                cond_for_cell = f"{sub_cond}; {cond_for_cell}" if cond_for_cell else sub_cond
                        else:
                            prop_name = f"{base_p}: {rr_s}" if base_p else rr_s

            bbox = _cell_bbox(table, cell_map, r_idx, c_idx, n_rows, n_cols)
            cell_page = _cell_page(table, cell_map, r_idx, c_idx)

            row_binding = None
            if col_unit is None and row_property_anchor and c_idx >= coordinate_start:
                col_unit = row_property_unit
                prop_name = _strip_header_unit(row_property_anchor.text)
                uses_column_property = False
                row_binding = MeasurementBinding(row_header=row_property_anchor)

            if col_unit is not None:
                qty = parse_table_cell_with_unit(
                    cell_raw,
                    col_unit,
                    page=cell_page,
                    decimal_comma=decimal_comma,
                )
                if qty is not None:
                    emit(r_idx, c_idx,
                        MeasurementRecord(
                            raw=cell_raw,
                            value=qty.value,
                            unit=qty.unit,
                            canonical=qty.canonical,
                            page=cell_page,
                            bbox=bbox,
                            node_id=table.node_id,
                            entity=None,
                            property_name=prop_name,
                            binding=row_binding,
                            condition=None,
                            uncertainty=qty.uncertainty,
                            range_min=qty.range_min,
                            range_max=qty.range_max,
                            si_base_value=qty.si_base_value,
                            si_base_unit=qty.si_base_unit,
                            dimension=qty.dimension,
                            source="table_header_inherited",
                            confidence=table.confidence,
                            start=0,
                            end=len(cell_raw),
                            review_flags=["fallback_entity"] if used_fallback_entity else [],
                        ),
                        column_property=uses_column_property,
                    )
                    continue

            inline_qs = extract_si_quantities(cell_raw, page=cell_page, source="table_cell")
            for iq in inline_qs:
                emit(r_idx, c_idx,
                    MeasurementRecord(
                        raw=iq.raw,
                        value=iq.value,
                        unit=iq.unit,
                        canonical=iq.canonical,
                        page=cell_page,
                        bbox=bbox,
                        node_id=table.node_id,
                        entity=None,
                        property_name=prop_name,
                        condition=None,
                        uncertainty=iq.uncertainty,
                        range_min=iq.range_min,
                        range_max=iq.range_max,
                        si_base_value=iq.si_base_value,
                        si_base_unit=iq.si_base_unit,
                        dimension=iq.dimension,
                        source="table_cell",
                        confidence=table.confidence,
                        start=iq.start,
                        end=iq.end,
                        review_flags=["fallback_entity"] if used_fallback_entity else [],
                    ),
                    column_property=uses_column_property,
                )

    return records


def _extract_table_measurements(table: TableNode, *, decimal_comma: str = "auto", fallback_entity: str | None = None) -> list[MeasurementRecord]:
    """Compatibility entry point using the same unified binder as the pipeline."""
    from .schema_engine import bind_graph
    records = _read_table_measurements(table, decimal_comma=decimal_comma, fallback_entity=fallback_entity)
    graph = DocumentGraph(source_path="", tables=[table], measurements=records)
    bind_graph(graph)
    return records


def extract_graph_measurements(
    graph: DocumentGraph,
    *,
    decimal_comma: str = "auto",
    prose_enricher: Callable[[str, list[MeasurementRecord]], list[MeasurementRecord]] | None = None,
    binding_mode: str = "on",
) -> list[MeasurementRecord]:
    """Extract relational MeasurementRecords from all prose and table nodes in ``graph``."""
    records: list[MeasurementRecord] = []
    active_section: str | None = None

    page_default_bbox: dict[int, BBox] = {
        ps.page: (0.0, 0.0, float(ps.width or 612.0), float(ps.height or 792.0))
        for ps in graph.page_summaries
    }
    visited_table_ids: set[str] = set()

    for node in graph.sorted_nodes():
        page = max(1, int(node.page or 1))
        if node.kind == "heading" and node.text.strip():
            active_section = node.text.lstrip("#").strip()

        if node.kind == "table":
            if node.table is not None:
                visited_table_ids.add(node.table.node_id)
                tbl_records = _read_table_measurements(
                    node.table,
                    decimal_comma=decimal_comma,
                    fallback_entity=active_section,
                )
                records.extend(tbl_records)
            continue

        if not node.text:
            continue

        quantities = extract_si_quantities(node.text, page=page, source="prose")
        node_records: list[MeasurementRecord] = []
        for q in quantities:
            # Figure panel labels such as "Fig. 5 A" are not currents.
            if q.unit == "A" and re.search(r"\bfig(?:ure)?\.?\s*$", node.text[:q.start], re.IGNORECASE):
                continue
            bbox = (
                node.locate_char_span_bbox(q.start, q.end)
                or node.bbox
                or page_default_bbox.get(page, (0.0, 0.0, 612.0, 792.0))
            )
            entity, prop_name, condition = _extract_prose_context(
                node.text,
                q.start,
                q.end,
                dimension=q.dimension,
                fallback_entity=active_section,
            )
            node_records.append(
                MeasurementRecord(
                    raw=q.raw,
                    value=q.value,
                    unit=q.unit,
                    canonical=q.canonical,
                    page=page,
                    bbox=bbox,
                    node_id=node.node_id,
                    entity=entity,
                    property_name=prop_name,
                    condition=condition,
                    uncertainty=q.uncertainty,
                    range_min=q.range_min,
                    range_max=q.range_max,
                    si_base_value=q.si_base_value,
                    si_base_unit=q.si_base_unit,
                    dimension=q.dimension,
                    source="prose",
                    confidence=node.confidence,
                    start=q.start,
                    end=q.end,
                )
            )
        if prose_enricher is not None and node_records:
            node_records = prose_enricher(node.text, node_records)
        records.extend(node_records)

    for tbl in graph.tables:
        if tbl.node_id not in visited_table_ids:
            visited_table_ids.add(tbl.node_id)
            records.extend(
                _read_table_measurements(
                    tbl,
                    decimal_comma=decimal_comma,
                    fallback_entity=active_section,
                )
            )

    graph.measurements = records

    # Link measurement provenance cleanly without duplicate edges
    existing_measured_edges = {
        (e.source_id, e.target_id, e.relation)
        for e in graph.edges
        if e.relation == "measured_in"
    }
    table_caption_map = {t.node_id: t.caption_node_id for t in graph.tables if t.caption_node_id}
    counts_by_page: dict[int, int] = {}
    for m in records:
        counts_by_page[m.page] = counts_by_page.get(m.page, 0) + 1
        if m.node_id:
            target = table_caption_map.get(m.node_id, m.node_id)
            key = (m.node_id, target, "measured_in")
            if key not in existing_measured_edges:
                existing_measured_edges.add(key)
                graph.edges.append(
                    GraphEdge(
                        source_id=m.node_id,
                        target_id=target,
                        relation="measured_in",
                        confidence=m.confidence,
                    )
                )

    for ps in graph.page_summaries:
        ps.measurement_count = counts_by_page.get(ps.page, 0)

    graph.metadata["measurement_count"] = len(records)
    from .schema_engine import bind_graph

    bind_graph(graph, mode=binding_mode)
    return records


__all__ = ["extract_graph_measurements"]
