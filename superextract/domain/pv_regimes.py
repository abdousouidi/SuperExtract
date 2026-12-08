"""Regime classification and explicit device-stack notation parsing."""

from __future__ import annotations

import re
from dataclasses import dataclass

from ..graph.model import DocumentGraph, GraphNode, TableNode
from .pv_units import clean_name, norm, normalise_property, output_key

LITERATURE_CUES = (
    "literature",
    "comparison",
    "compared with",
    "previous stud",
    "state of the art",
    "state-of-the-art",
    "reported values",
    "benchmark",
)
SWEEP_CUES = (
    "sweep",
    "swept",
    "vary",
    "varied",
    "varying",
    "as a function",
    "versus",
    " vs ",
    "dependence",
    "range of",
    "series of",
    "parameter grid",
)
OPTIMIZED_CUES = (
    "optimized",
    "optimised",
    "champion",
    "best performing",
    "best-performing",
    "record efficiency",
    "maximum efficiency",
    "highest efficiency",
    "optimal device",
)

_REGIME_ORDER = ("BASELINE", "SWEEP_GRID", "OPTIMIZED", "LITERATURE_REF")
_STACK_SPLIT_RE = re.compile(r"\s*(?:/|→|->|\|)\s*")
_STACK_STOPWORDS = frozenset(
    {
        "and",
        "or",
        "the",
        "with",
        "without",
        "device",
        "cell",
        "layer",
        "film",
        "thin",
        "sample",
        "structure",
        "stack",
        "was",
        "were",
        "is",
        "are",
        "be",
        "consists",
        "consisted",
        "composed",
        "made",
        "up",
        "of",
    }
)


@dataclass(frozen=True)
class StackNotation:
    """An explicit front-to-back stack string found in the document."""

    tokens: tuple[str, ...]
    node_id: str
    page: int
    regime: str
    text: str


def classify_regime_text(text: str | None, default: str = "BASELINE") -> str:
    """Classify one text span into a scenario regime using explicit wording only."""
    s = f" {norm(text)} "
    if not s.strip():
        return default
    if any(cue in s for cue in LITERATURE_CUES):
        return "LITERATURE_REF"
    if any(cue in s for cue in SWEEP_CUES):
        return "SWEEP_GRID"
    if any(cue in s for cue in OPTIMIZED_CUES):
        return "OPTIMIZED"
    return default


def row_regime(cells: list[str], default: str = "BASELINE") -> str:
    """Classify a table row from a leading regime label, if present."""
    for cell in cells[:2]:
        s = norm(cell)
        if not s:
            continue
        if s in {"baseline", "control", "reference device", "pristine"}:
            return "BASELINE"
        if s in {"optimized", "optimised", "champion", "best"}:
            return "OPTIMIZED"
        if s in {"literature", "reference", "reported", "ref", "refs"}:
            return "LITERATURE_REF"
        if s in {"sweep", "swept", "series", "grid"}:
            return "SWEEP_GRID"
    return default


def build_regime_map(graph: DocumentGraph) -> dict[str, str]:
    """Map every node and table id to its regime, propagating section headings."""
    regimes: dict[str, str] = {}
    context = "BASELINE"
    for node in graph.sorted_nodes():
        if node.kind == "heading":
            context = classify_regime_text(node.text, default="BASELINE")
            regimes[node.node_id] = context
            continue
        own = classify_regime_text(node.text, default=context)
        regimes[node.node_id] = own
        if node.kind == "table" and node.table is not None:
            table = node.table
            table_text = " ".join(
                [table.caption or "", table.node_id or "", node.text or ""]
            )
            regimes[table.node_id] = classify_regime_text(table_text, default=own)
    for table in graph.tables:
        if table.node_id not in regimes:
            regimes[table.node_id] = classify_regime_text(table.caption, default="BASELINE")
    return regimes


def _valid_stack_token(token: str) -> bool:
    s = clean_name(token)
    if not s or len(s) > 48:
        return False
    words = s.split()
    if not words or len(words) > 4:
        return False
    if any(word.lower() in _STACK_STOPWORDS for word in words):
        return False
    if output_key(s) is not None or normalise_property(s) is not None:
        return False
    if re.fullmatch(r"[\d.,%]+", s):
        return False
    if not re.search(r"[A-Za-z]", s):
        return False
    return True


def _stack_parts(span: str) -> list[str]:
    """Split a notation span and trim prose before the first material token."""
    parts = [clean_name(part) for part in _STACK_SPLIT_RE.split(span)]
    if len(parts) < 3:
        return []
    words = parts[0].split()
    while len(words) > 1 and words[0].lower() in _STACK_STOPWORDS:
        words.pop(0)
    if len(words) > 3:
        words = words[-3:]
    parts[0] = clean_name(" ".join(words))
    return parts


def parse_stack_notation(graph: DocumentGraph) -> StackNotation | None:
    """Find the first explicit ``FTO / TiO2 / MAPbI3 / Spiro / Au`` stack string."""
    candidates: list[tuple[str, str, int, str, str]] = []
    for node in graph.sorted_nodes():
        texts = [node.text or ""]
        if node.kind == "table" and node.table is not None:
            texts.append(node.table.caption or "")
        for text in texts:
            for match in re.finditer(r"[^.;\n]{3,240}", text):
                span = match.group(0)
                parts = _stack_parts(span)
                if len(parts) < 3:
                    continue
                if not all(_valid_stack_token(part) for part in parts):
                    continue
                candidates.append(
                    (node.node_id, node.kind, node.page, span.strip(), node.text or "")
                )
                break
    if not candidates:
        return None
    node_id, _kind, page, span, node_text = candidates[0]
    return StackNotation(
        tokens=tuple(_stack_parts(span)),
        node_id=node_id,
        page=page,
        regime=classify_regime_text(node_text, default="BASELINE"),
        text=span,
    )


def table_caption_regime(table: TableNode, default: str = "BASELINE") -> str:
    """Classify a table from its caption and leading rows."""
    text = " ".join([table.caption or "", " ".join(" ".join(r) for r in table.rows[:2])])
    return classify_regime_text(text, default=default)


def regime_rank(regime: str) -> int:
    """Deterministic ordering for scenario emission."""
    try:
        return _REGIME_ORDER.index(regime)
    except ValueError:
        return len(_REGIME_ORDER)


__all__ = [
    "StackNotation",
    "build_regime_map",
    "classify_regime_text",
    "parse_stack_notation",
    "regime_rank",
    "row_regime",
    "table_caption_regime",
]
