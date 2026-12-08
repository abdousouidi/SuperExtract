"""Extraction of interface defect rows and prose into typed interface evidence."""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from ..graph.model import DocumentGraph, MeasurementRecord
from .pv_units import (
    INTERFACE_ENTITY_RE,
    INTERFACE_EVIDENCE_PROPS,
    INTERFACE_PROPS,
    _layer_token_matches,
    clean_name,
    dense_grid,
    is_interface_entity,
    make_record,
    norm,
    normalise_property,
    parse_cell,
    split_interface_pair,
    unit_from_header,
)

_INTERFACE_PROPS = frozenset(
    {"N_it", "sigma", "sigma_n", "sigma_p", "N_t", "v_th", "bandgap", "defect_energy"}
)
_PAIR_RE = re.compile(
    r"([A-Za-z][A-Za-z0-9().+\-]{0,40})\s*/\s*([A-Za-z][A-Za-z0-9().+\-]{0,40})"
)
_PROSE_PROP_RE = re.compile(
    r"(N[_\s-]?it|D[_\s-]?it|sigma[_\s-]?[np]?|defect energy|E[_\s-]?t)"
    r"\s*(?:=|:|of|was|is|are)?\s*"
    r"([-+]?\d+(?:[.,]\d+)?(?:\s*[×xX*]\s*10\s*\^?\s*[-+]?\d+)?)"
    r"\s*([A-Za-zµμ°Ω%][A-Za-z0-9µμ°Ω%^²³⁻¹·/\.\-\s]{0,20})",
    re.IGNORECASE,
)


@dataclass
class InterfaceEvidence:
    """One interface measurement row before resolution against the device stack."""

    left: str
    right: str
    regime: str
    params: dict[str, MeasurementRecord] = field(default_factory=dict)
    node_id: str = ""
    page: int = 1
    bbox: tuple[float, float, float, float] | None = None


def _pair_from_text(text: str) -> tuple[str, str] | None:
    match = _PAIR_RE.search(str(text or ""))
    if not match:
        return None
    left, right = clean_name(match.group(1)), clean_name(match.group(2))
    if not left or not right:
        return None
    if norm(left) in {"jsc", "voc", "ff", "pce"} or norm(right) in {"jsc", "voc", "ff", "pce"}:
        return None
    return left, right


def _interface_label(text: str) -> str | None:
    match = re.search(r"\b(IDL\s*\d+)\b", str(text or ""), re.IGNORECASE)
    return clean_name(match.group(1)) if match else None


def _interface_columns(headers: list[str]) -> dict[int, str]:
    columns: dict[int, str] = {}
    for index, header in enumerate(headers):
        prop = normalise_property(header)
        if prop in _INTERFACE_PROPS:
            columns[index] = prop
    return columns


def _table_interfaces(graph: DocumentGraph, regime_map: dict[str, str]) -> list[InterfaceEvidence]:
    evidence: list[InterfaceEvidence] = []
    for table in graph.tables:
        grid = dense_grid(table)
        if not grid:
            continue
        header_rows = max(1, min(int(table.header_rows or 1), len(grid)))
        headers = [
            " ".join(grid[r][c] for r in range(header_rows)).strip()
            for c in range(len(grid[0]))
        ]
        columns = _interface_columns(headers)
        caption_pair = _pair_from_text(table.caption or "")
        table_regime = regime_map.get(table.node_id, "BASELINE")
        if not columns and caption_pair is None:
            continue
        for row_index in range(header_rows, len(grid)):
            row = grid[row_index]
            pair = None
            for cell in row:
                pair = _pair_from_text(cell)
                if pair is not None:
                    break
            if pair is None:
                pair = caption_pair
            if pair is None:
                label = next(
                    (item for item in (_interface_label(cell) for cell in row) if item),
                    _interface_label(table.caption or ""),
                )
                pair = (label, "") if label else None
            if pair is None:
                continue
            params: dict[str, MeasurementRecord] = {}
            for col, prop in columns.items():
                if col >= len(row):
                    continue
                parsed = parse_cell(row[col], unit_from_header(headers[col]))
                if parsed is None:
                    continue
                raw, value, unit = parsed
                params[prop] = make_record(
                    raw=raw,
                    value=value,
                    unit=unit,
                    entity=f"{pair[0]}/{pair[1]}",
                    prop=prop,
                    page=table.page,
                    bbox=table.bbox,
                    node_id=table.node_id,
                    start=row_index,
                    confidence=table.confidence,
                    regime=table_regime,
                )
            if params:
                evidence.append(
                    InterfaceEvidence(
                        left=pair[0],
                        right=pair[1],
                        regime=table_regime,
                        params=params,
                        node_id=table.node_id,
                        page=table.page,
                        bbox=table.bbox,
                    )
                )
    return evidence


def _prose_interfaces(graph: DocumentGraph, regime_map: dict[str, str]) -> list[InterfaceEvidence]:
    evidence: list[InterfaceEvidence] = []
    for node in graph.sorted_nodes():
        text = node.text or ""
        if not text or node.kind == "table":
            continue
        pair = _pair_from_text(text)
        if pair is None and "interface" in norm(text):
            match = re.search(
                r"interface\s+(?:between\s+)?([A-Za-z][A-Za-z0-9().+\-]{0,40})"
                r"\s+and\s+([A-Za-z][A-Za-z0-9().+\-]{0,40})",
                text,
                re.IGNORECASE,
            )
            if match:
                pair = clean_name(match.group(1)), clean_name(match.group(2))
        if pair is None:
            label = _interface_label(text)
            pair = (label, "") if label else None
        if pair is None:
            continue
        params: dict[str, MeasurementRecord] = {}
        for match in _PROSE_PROP_RE.finditer(text):
            prop = normalise_property(match.group(1))
            if prop not in _INTERFACE_PROPS:
                continue
            parsed = parse_cell(f"{match.group(2)} {match.group(3)}".strip())
            if parsed is None:
                continue
            raw, value, unit = parsed
            params[prop] = make_record(
                raw=raw,
                value=value,
                unit=unit,
                entity=f"{pair[0]}/{pair[1]}",
                prop=prop,
                page=node.page,
                bbox=node.bbox,
                node_id=node.node_id,
                start=match.start(),
                confidence=node.confidence,
                regime=regime_map.get(node.node_id, "BASELINE"),
                source="prose",
            )
        if params:
            evidence.append(
                InterfaceEvidence(
                    left=pair[0],
                    right=pair[1],
                    regime=regime_map.get(node.node_id, "BASELINE"),
                    params=params,
                    node_id=node.node_id,
                    page=node.page,
                    bbox=node.bbox,
                )
            )
    return evidence


@dataclass
class InterfaceContext:
    """Document-level layer vs interface disambiguation context."""

    interface_table_ids: set[str] = field(default_factory=set)
    prose_texts: dict[str, str] = field(default_factory=dict)
    bulk_entities: set[str] = field(default_factory=set)
    interface_entities: set[str] = field(default_factory=set)
    known_layers: list[str] = field(default_factory=list)


def _sentence_mentions_interface(text: str, entity: str, start: int | None) -> bool:
    sentences = [m for m in re.finditer(r"[^\n.!?]+(?:[.!?]+|$)", text) if m.group(0).strip()]
    if len(sentences) <= 1:
        return bool(INTERFACE_ENTITY_RE.search(norm(text)))
    ent_low = clean_name(entity).lower()
    matched = [
        m.group(0)
        for m in sentences
        if (ent_low and ent_low in m.group(0).lower())
        or (start is not None and m.start() <= start < m.end())
    ]
    return any(INTERFACE_ENTITY_RE.search(norm(sent)) for sent in matched)


def build_interface_context(
    graph: DocumentGraph,
    records: list[MeasurementRecord],
    explicit_tokens: tuple[str, ...] | None,
) -> InterfaceContext:
    """Classify base bulk layers, real interfaces, and slash-named bulk blends."""
    interface_table_ids: set[str] = set()
    for table in graph.tables:
        grid = dense_grid(table)
        header_rows = max(1, min(int(table.header_rows or 1), len(grid))) if grid else 0
        headers = (
            [
                " ".join(grid[r][c] for r in range(header_rows)).strip()
                for c in range(len(grid[0]))
            ]
            if grid and grid[0]
            else []
        )
        props = [normalise_property(h) for h in headers]
        if (
            "N_it" in props
            or any(INTERFACE_ENTITY_RE.search(norm(h)) for h in headers)
            or INTERFACE_ENTITY_RE.search(norm(table.caption))
        ):
            interface_table_ids.add(table.node_id)

    prose_texts = {
        node.node_id: node.text
        for node in graph.nodes
        if node.kind != "table" and node.text and INTERFACE_ENTITY_RE.search(norm(node.text))
    }

    parsed = [
        (
            rec,
            clean_name(rec.entity),
            normalise_property(rec.property_name, dimension=rec.dimension, unit=rec.unit),
        )
        for rec in records
    ]
    base_bulk: set[str] = {
        ent
        for rec, ent, prop in parsed
        if ent
        and prop is not None
        and prop not in INTERFACE_PROPS
        and rec.node_id not in interface_table_ids
        and "/" not in ent
        and not INTERFACE_ENTITY_RE.search(norm(ent))
    }
    base_known = list(base_bulk) + (list(explicit_tokens) if explicit_tokens else [])

    bulk_entities = set(base_bulk)
    interface_entities: set[str] = set()
    for rec, ent, prop in parsed:
        if not ent or prop is None:
            continue
        if (
            prop == "N_it"
            or rec.node_id in interface_table_ids
            or INTERFACE_ENTITY_RE.search(norm(ent))
            or (
                "/" in ent
                and prop in INTERFACE_EVIDENCE_PROPS
                and (
                    split_interface_pair(ent, base_known) is not None
                    or (
                        rec.node_id in prose_texts
                        and _sentence_mentions_interface(prose_texts[rec.node_id], ent, rec.start)
                    )
                )
            )
        ):
            interface_entities.add(norm(ent))

    for rec, ent, prop in parsed:
        if not ent or prop is None or prop in INTERFACE_PROPS:
            continue
        if "/" in ent and norm(ent) not in interface_entities:
            bulk_entities.add(ent)

    known_layers = list(bulk_entities) + (list(explicit_tokens) if explicit_tokens else [])
    return InterfaceContext(
        interface_table_ids=interface_table_ids,
        prose_texts=prose_texts,
        bulk_entities=bulk_entities,
        interface_entities=interface_entities,
        known_layers=known_layers,
    )


def is_interface_record(
    record: MeasurementRecord,
    prop: str | None,
    ctx: InterfaceContext | None = None,
) -> bool:
    """Return True when a grounded measurement belongs on an interface rather than a layer."""
    if prop not in INTERFACE_EVIDENCE_PROPS:
        return False
    if ctx is None:
        return is_interface_entity(record.entity, prop)
    if record.node_id in ctx.interface_table_ids:
        return True
    if is_interface_entity(
        record.entity,
        prop,
        bulk_entities=ctx.bulk_entities,
        known_layers=ctx.known_layers,
        interface_entities=ctx.interface_entities,
    ):
        return True
    if "/" in str(record.entity or "") and record.node_id in ctx.prose_texts:
        ent = clean_name(record.entity)
        return not any(_layer_token_matches(ent, b) for b in ctx.bulk_entities) and _sentence_mentions_interface(
            ctx.prose_texts[record.node_id], ent, record.start
        )
    return False


def record_interface_evidence(
    records: list[MeasurementRecord],
    ctx: InterfaceContext,
    regime_map: dict[str, str],
) -> list[InterfaceEvidence]:
    """Convert grounded interface ``MeasurementRecord``s into ``InterfaceEvidence``."""
    grouped: dict[tuple[str, str, str, str], InterfaceEvidence] = {}
    for record in records:
        prop = normalise_property(record.property_name, dimension=record.dimension, unit=record.unit)
        if not is_interface_record(record, prop, ctx) or prop not in INTERFACE_EVIDENCE_PROPS:
            continue
        ent = clean_name(record.entity)
        pair = split_interface_pair(ent, ctx.known_layers)
        if pair is None and "/" in ent:
            parts = [clean_name(p) for p in ent.split("/") if clean_name(p)]
            if len(parts) >= 2:
                pair = parts[0], "/".join(parts[1:])
        if pair is None:
            label = _interface_label(ent)
            pair = (label, "") if label else _pair_from_text(ctx.prose_texts.get(record.node_id, ""))
        if pair is None:
            continue
        regime = record.regime or regime_map.get(record.node_id, "BASELINE")
        key = (pair[0], pair[1], regime, record.node_id)
        item = grouped.setdefault(
            key,
            InterfaceEvidence(
                left=pair[0],
                right=pair[1],
                regime=regime,
                node_id=record.node_id,
                page=record.page,
                bbox=record.bbox,
            ),
        )
        item.params.setdefault(prop, record)
    return list(grouped.values())


def extract_interface_evidence(
    graph: DocumentGraph, regime_map: dict[str, str]
) -> list[InterfaceEvidence]:
    """Collect interface rows and prose, preserving regime and provenance."""
    return [*_table_interfaces(graph, regime_map), *_prose_interfaces(graph, regime_map)]


__all__ = [
    "InterfaceContext",
    "InterfaceEvidence",
    "build_interface_context",
    "extract_interface_evidence",
    "is_interface_record",
    "record_interface_evidence",
]
