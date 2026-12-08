"""Bounded native-evidence repairs for the Apex table path."""

from __future__ import annotations

from bisect import bisect_left, bisect_right
from collections import Counter, defaultdict
from dataclasses import dataclass, field, replace
from decimal import Decimal, InvalidOperation
from math import isfinite
from typing import Any, Sequence

from ..metrology.scope_binding import compile_scope, is_non_data_header, scope_header_unit
from ..normalize.si import extract_header_unit, normalize_unicode, parse_recognized_unit, parse_table_cell_with_unit
from .model import BBox, BindingAnchor, DocumentGraph, MeasurementBinding, MeasurementRecord, TableCellNode, TableNode

_PAGE_LIMIT = 4096
_DOCUMENT_LIMIT = 16384
_CELL_LIMIT = 1024
_QUERY_LIMIT = 256
_MARGIN = 0.75


@dataclass(slots=True)
class ObservationCapture:
    """Hold references to existing text packets, within a fixed document budget."""

    pages: dict[int, Sequence[tuple[Any, ...]] | None] = field(default_factory=dict)
    remaining: int = _DOCUMENT_LIMIT

    def retain(self, page: int, words: Sequence[tuple[Any, ...]]) -> None:
        if len(words) > min(_PAGE_LIMIT, self.remaining):
            self.pages[page] = None
        else:
            self.pages[page] = words
            self.remaining -= len(words)


@dataclass(frozen=True, slots=True)
class NativeSpan:
    ordinal: int
    text: str
    box: BBox

    @property
    def y(self) -> float:
        return (self.box[1] + self.box[3]) / 2


def _normalized(text: str) -> str:
    return " ".join(normalize_unicode(text).replace("−", "-").split())


def _scalar(text: str) -> bool:
    try:
        return Decimal(text.replace("- ", "-").replace("+ ", "+")).is_finite()
    except InvalidOperation:
        return False


def _overlap(a: BBox, b: BBox) -> bool:
    return min(a[2], b[2]) > max(a[0], b[0]) and min(a[3], b[3]) > max(a[1], b[1])


@dataclass(slots=True)
class PageLedger:
    spans: list[NativeSpan]
    ys: list[float]
    figures: list[BBox]
    neighbors: list[BBox]

    @classmethod
    def build(cls, words: Sequence[tuple[Any, ...]], figures: list[BBox], neighbors: list[BBox]) -> PageLedger:
        spans = [
            NativeSpan(i, str(w[4]), (float(w[0]), float(w[1]), float(w[2]), float(w[3])))
            for i, w in enumerate(words)
        ]
        spans.sort(key=lambda s: (s.y, s.ordinal))
        return cls(spans, [s.y for s in spans], figures, neighbors)

    def protection(self, box: BBox) -> str | None:
        if any(_overlap(box, region) for region in self.figures):
            return "protected_figure"
        if any(_overlap(box, region) for region in self.neighbors):
            return "protected_neighbor"
        return None

    def cell_spans(self, box: BBox | None) -> tuple[NativeSpan, ...]:
        if box is None or self.protection(box):
            return ()
        lo = bisect_left(self.ys, box[1])
        hi = bisect_right(self.ys, box[3])
        if hi - lo > _QUERY_LIMIT:
            return ()
        hits = []
        for i in range(lo, hi):
            span = self.spans[i]
            x = (span.box[0] + span.box[2]) / 2
            if (
                box[0] <= x <= box[2]
                and span.box[0] >= box[0] - _MARGIN
                and span.box[2] <= box[2] + _MARGIN
                and span.box[1] >= box[1] - _MARGIN
                and span.box[3] <= box[3] + _MARGIN
                and not self.protection(span.box)
            ):
                hits.append(span)
        hits.sort(key=lambda s: (round(s.y / 3), s.box[0], s.ordinal))
        return tuple(hits)

    def edge_spans(self, cell: BBox, table: BBox) -> tuple[NativeSpan, ...]:
        """Extend only the outer face of a reserved cell slot, by half a line."""
        width = min(6.0, (cell[3] - cell[1]) / 2)
        x0 = cell[0] - width if abs(cell[0] - table[0]) <= _MARGIN else cell[0]
        x1 = cell[2] + width if abs(cell[2] - table[2]) <= _MARGIN else cell[2]
        return tuple(sorted(self.cell_spans((x0, cell[1], x1, cell[3])), key=lambda s: s.box[0]))


def _reading(spans: tuple[NativeSpan, ...]) -> str:
    return _normalized(" ".join(s.text for s in spans))


def _native_match(text: str, spans: tuple[NativeSpan, ...]) -> bool:
    # PDF extraction may wrap a cell or attach a superscript without a space.
    return bool(spans and _reading(spans).replace(" ", "") == _normalized(text).replace(" ", ""))


def _native_caption_match(text: str, spans: tuple[NativeSpan, ...]) -> bool:
    if _native_match(text, spans):
        return True
    # The graph joins discretionary end-of-line hyphens. Match that
    # normalization only across a verified native line break.
    dehyphenated = []
    for index, span in enumerate(spans):
        label = span.text
        if label.endswith("-") and index + 1 < len(spans):
            following = spans[index + 1]
            if following.y - span.y > (span.box[3] - span.box[1]) / 2 and following.text[:1].islower():
                label = label[:-1]
        dehyphenated.append(replace(span, text=label))
    return _native_match(text, tuple(dehyphenated))


def _measurement_key(r: MeasurementRecord) -> tuple[Any, ...]:
    # Compare the immutable reader contract; roles are projected after recovery.
    # bbox stays at slot 1 for the reserved-cell displacement check below.
    return (r.page, tuple(r.bbox) if r.bbox is not None else None, r.raw, r.value, r.unit, r.canonical,
            r.property_name, r.start, r.end, r.uncertainty, r.range_min, r.range_max)


def preserves_measurements(before: Sequence[MeasurementRecord], after: Sequence[MeasurementRecord]) -> bool:
    counts = Counter(map(_measurement_key, after))
    return all(counts[key] >= n for key, n in Counter(map(_measurement_key, before)).items())


def _slash_header(text: str) -> tuple[str, str] | None:
    label, sep, tail = text.partition("/")
    if not sep or not label.strip() or extract_header_unit(text) is not None:
        return None
    unit = parse_recognized_unit(tail.strip())
    return (label.strip(), unit) if unit else None


@dataclass(slots=True)
class Proposal:
    operation: str
    table: TableNode
    decode_table: TableNode
    restored: frozenset[tuple[int, int]] = frozenset()
    header_anchors: dict[int, BindingAnchor] = field(default_factory=dict)


def _restore_header_span(table: TableNode, ledger: PageLedger, parts: dict[tuple[int, int], tuple[str, str]]) -> Proposal | None:
    from ..metrology.measurements import _resolve_table_headers

    headers, _ = _resolve_table_headers(table)
    anchors: dict[int, BindingAnchor] = {}
    decode_cells = []
    for cell in table.cells:
        parsed = parts.get((cell.row, cell.col))
        if (parsed and cell.col < len(headers) and cell.colspan == 1 and cell.col not in anchors
                and headers[cell.col].endswith(cell.text) and _native_match(cell.text, ledger.cell_spans(cell.bbox))):
            label, unit = parsed
            projected = f"{label} ({unit})"
            headers[cell.col] = headers[cell.col].removesuffix(cell.text) + projected
            anchors[cell.col] = BindingAnchor(cell.row, cell.col, cell.page or table.page, cell.bbox, cell.text)
            cell = replace(cell, text=projected)
        decode_cells.append(cell)
    if not anchors:
        return None
    decode_rows = [list(row) for row in table.rows]
    for cell in decode_cells:
        anchor = anchors.get(cell.col)
        if anchor and cell.row == anchor.row:
            decode_rows[cell.row][cell.col] = cell.text
    return Proposal("restore_header_span", table, replace(table, cells=decode_cells, rows=decode_rows, col_headers=headers),
                    header_anchors=anchors)


def _side_slots(table: TableNode) -> list[TableCellNode]:
    if table.header_rows != 1 or len(table.rows) < 4 or len(table.rows[0]) < 3:
        return []
    width = len(table.rows[0])
    if not all(len(row) == width for row in table.rows):
        return []
    for col in (width - 1, 0):
        if any(row[col].strip() for row in table.rows):
            continue
        cells = sorted((c for c in table.cells if c.col == col and c.bbox and c.colspan == c.rowspan == 1), key=lambda c: c.row)
        if [c.row for c in cells] == list(range(len(table.rows))):
            return cells
    return []


def _reopen_side(table: TableNode, ledger: PageLedger, slots: list[TableCellNode]) -> tuple[Proposal | None, str]:
    for cell in slots:
        if cell.bbox and (protection := ledger.protection(cell.bbox)):
            return None, protection
    readings = [_reading(ledger.cell_spans(c.bbox)) for c in slots]
    if not all(readings):
        return None, "side_evidence_incomplete"
    header, *body = readings
    headers = table.rows[0]
    col = slots[0].col
    count = headers.count(header)
    numbered = (
        col == len(headers) - 1 and header.isdecimal() and headers[-2].isdecimal()
        and headers[-3].isdecimal() and int(header) - 1 == int(headers[-2]) == int(headers[-3]) + 1
    )
    if not ((count >= 2 and all(v in {"+", "-"} for v in body)) or (numbered and all(_scalar(v) for v in body))):
        return None, "side_schema_unproven"
    rows = [list(row) for row in table.rows]
    for ri, reading in enumerate(readings):
        rows[ri][col] = reading
    cells = [replace(c, text=readings[c.row]) if c.col == col else c for c in table.cells]
    edited = replace(table, rows=rows, cells=cells, col_headers=list(rows[0]))
    return Proposal("reopen_side_boundary", edited, edited, frozenset((c.row, c.col) for c in slots[1:])), "proposed"


def _panel_row(table: TableNode) -> int | None:
    if not table.rows or table.header_rows != 1 or len(table.rows[0]) < 2:
        return None
    return next((r for r in range(2, len(table.rows) - 1) if table.rows[r] == table.rows[0]), None)


def _reset_panel(table: TableNode, ledger: PageLedger, row: int) -> Proposal | None:
    headers = [c for c in table.cells if c.row == row and c.text.strip()]
    if len(headers) < 2 or all(c.is_header for c in headers) or any(
        not _native_match(c.text, ledger.cell_spans(c.bbox)) for c in headers
    ):
        return None
    edited = replace(table, cells=[replace(c, is_header=True) if c.row == row else c for c in table.cells])
    return Proposal("insert_panel_reset", edited, edited)


def _anchor_reading(record: MeasurementRecord, anchor: BindingAnchor) -> None:
    binding = record.binding or MeasurementBinding()
    native = tuple(anchor if (b.row, b.col, b.page) == (anchor.row, anchor.col, anchor.page) else b
                   for b in binding.header)
    record.binding = replace(binding, header=tuple(dict.fromkeys((*native, anchor))))


def _implicit_spanning_header(
    table: TableNode, cells: dict[tuple[int, int], TableCellNode], ledger: PageLedger,
) -> tuple[BindingAnchor, int, int] | None:
    """Recover a centered parent from a sparse intervening header band."""
    body_start = table.header_rows
    if len(table.rows) < body_start + 3 or len(table.rows[0]) < 4:
        return None
    band = table.rows[body_start]
    populated = [i for i, text in enumerate(band) if i and text.strip()]
    if len(populated) != 1 or not band[0].strip():
        return None
    col = populated[0]
    parent = cells.get((body_start, col))
    width = len(table.rows[0])
    left, right = cells.get((body_start - 1, 1)), cells.get((body_start - 1, width - 1))
    if not (parent and parent.bbox and left and left.bbox and right and right.bbox):
        return None
    if not scope_header_unit(parent.text) or not _native_match(parent.text, ledger.cell_spans(parent.bbox)):
        return None
    if any(not text.strip() or is_non_data_header(text) for text in table.rows[0][1:]):
        return None
    expected = (left.bbox[0] + left.bbox[2] + right.bbox[0] + right.bbox[2]) / 4
    center = (parent.bbox[0] + parent.bbox[2]) / 2
    half_pitch = (right.bbox[0] - left.bbox[0]) / (2 * (width - 2))
    if abs(center - expected) > half_pitch:
        return None
    anchor = BindingAnchor(body_start, col, table.page, parent.bbox, parent.text)
    return anchor, 1, width


def _split_exponent(raw: str, unit: str) -> tuple[str, str] | None:
    unsigned = "".join(raw.split())
    # Plain typography such as 3299–1 is a range candidate. Only a printed
    # superscript supplies the physical exponent in this repair.
    for minus in ("–", "−", "⁻"):
        value, sep, power = unsigned.rpartition(minus)
        if not sep or not power or any(c not in "⁰¹²³⁴⁵⁶⁷⁸⁹" for c in power):
            continue
        if not _scalar(value) or not unit.isalpha():
            continue
        if powered := parse_recognized_unit(unit + "⁻" + power):
            return value, powered
    return None


def _source_header(cell: TableCellNode | None, ledger: PageLedger) -> bool:
    return bool(cell and cell.bbox and _native_match(cell.text, ledger.cell_spans(cell.bbox)))


def _scoped_recovery(
    table: TableNode, ledger: PageLedger, caption: BindingAnchor | None, decimal_comma: str,
) -> tuple[list[MeasurementRecord], dict[int, tuple[int, ...]]]:
    assert table.bbox is not None
    cells = {(c.row, c.col): c for c in table.cells}
    spanning = _implicit_spanning_header(table, cells, ledger)
    scope = compile_scope(table, table.header_rows, caption=caption, spanning=(spanning,) if spanning else ())
    recovered: dict[int, tuple[int, ...]] = {}
    records: list[MeasurementRecord] = []
    headers = table.rows[0]
    non_data = {i for i, text in enumerate(headers) if is_non_data_header(text)}
    for row, values in enumerate(table.rows[table.header_rows:], table.header_rows):
        if spanning and row == spanning[0].row:
            continue
        for col, raw in enumerate(values):
            cell = cells.get((row, col))
            if not raw.strip() or col in non_data or cell is None or cell.bbox is None:
                continue
            declaration = scope.unit_at(row, col)
            if declaration is None:
                continue
            unit, anchors, condition = declaration
            leaf = anchors[-1]
            if not _source_header(cells.get((leaf.row, leaf.col)), ledger):
                continue
            value = raw
            spans = ledger.cell_spans(cell.bbox)
            if split := _split_exponent(raw, unit):
                value, unit = split
                if not _native_match(raw, spans):
                    spans = ledger.edge_spans(cell.bbox, table.bbox)
            elif not (spanning or anchors[0].row < 0 or len(anchors) > 1):
                continue
            if not _native_match(raw, spans) or any(s.ordinal in recovered for s in spans):
                continue
            quantity = parse_table_cell_with_unit(value, unit, page=table.page, decimal_comma=decimal_comma)
            if quantity is None or not isfinite(quantity.value):
                continue
            if col and values[0] and not _scalar(values[0]) and (spanning or len(anchors) > 1 and anchors[0].row >= 0):
                entity = values[0]
            elif split:
                descriptors = [text for i, text in enumerate(values) if i != col and i not in non_data and text and not _scalar(text)]
                entity = descriptors[0] if len(descriptors) == 1 else None
            else:
                entity = caption.text if caption else None
            if not entity:
                continue
            property_name = leaf.text
            if split:
                for opening, closing in (("(", ")"), ("[", "]")):
                    label, found, _ = property_name.rpartition(opening)
                    if found and property_name.endswith(closing):
                        property_name = label.strip()
                        break
            flags = ["native_recovery_pending_verification"]
            if quantity.range_min is not None:
                flags.append("range_midpoint")
            if split:
                flags.append("split_unit_reassembled")
            records.append(MeasurementRecord(
                raw=raw, value=quantity.value, unit=unit, canonical=quantity.canonical,
                page=table.page, bbox=_span_box(spans), node_id=table.node_id,
                entity=None, property_name=property_name, condition=None,
                source_row=row, source_col=col,
                uncertainty=quantity.uncertainty, range_min=quantity.range_min, range_max=quantity.range_max,
                si_base_value=quantity.si_base_value, si_base_unit=quantity.si_base_unit, dimension=quantity.dimension,
                source=quantity.source, confidence=table.confidence, end=len(raw), auto_accept=False,
                binding=MeasurementBinding(anchors), review_flags=flags,
            ))
            for span in spans:
                recovered[span.ordinal] = (row, col)
    return records, recovered


def _span_box(spans: tuple[NativeSpan, ...]) -> BBox:
    return (min(s.box[0] for s in spans), min(s.box[1] for s in spans),
            max(s.box[2] for s in spans), max(s.box[3] for s in spans))


def _review_proposal(
    original: TableNode, proposal: Proposal, ledger: PageLedger, incumbent: list[MeasurementRecord], decimal_comma: str,
) -> tuple[list[MeasurementRecord], dict[int, tuple[int, ...]], str]:
    from ..metrology.measurements import _read_table_measurements

    table = proposal.table
    if any(
        text and table.rows[row][col] != text
        for row, values in enumerate(original.rows)
        for col, text in enumerate(values)
    ):
        return [], {}, "incumbent_cell_displaced"
    by_box = {c.bbox: c for c in table.cells if c.bbox and c.row >= table.header_rows}
    known = Counter(map(_measurement_key, incumbent))
    displaced = known.copy()
    additions: list[MeasurementRecord] = []
    recovered: dict[int, tuple[int, ...]] = {}
    for r in _read_table_measurements(proposal.decode_table, decimal_comma=decimal_comma):
        cell = by_box.get(r.bbox)
        anchor = proposal.header_anchors.get(cell.col) if cell else None
        if anchor:
            _anchor_reading(r, anchor)
        key = _measurement_key(r)
        if displaced[key]:
            displaced[key] -= 1
            continue
        if proposal.header_anchors and anchor is None:
            continue
        if cell is None or r.page != table.page or not r.unit or not isfinite(r.value):
            continue
        if r.binding and r.binding.unresolved_fields:
            continue
        spans = ledger.cell_spans(cell.bbox)
        if not _native_match(r.raw, spans) or any(s.ordinal in recovered for s in spans):
            continue
        # Separate scope evidence from the value-cell witness.
        if anchor is None and proposal.operation == "reopen_side_boundary":
            # A reopened slot conserves geometry/text but cannot establish a unit
            # through a bare, ordinal header (e.g. a correlation matrix).
            continue
        for span in spans:
            recovered[span.ordinal] = (cell.row, cell.col)
        r.auto_accept = False
        r.review_flags.append("native_recovery_pending_verification")
        additions.append(r)
    if proposal.operation != "restore_header_span" and +displaced:
        return [], {}, "incumbent_displaced"
    if proposal.operation == "restore_header_span" and any(
        count and (cell := by_box.get(key[1])) and cell.col in proposal.header_anchors
        for key, count in displaced.items()
    ):
        return [], {}, "incumbent_displaced"
    if not additions and not proposal.restored:
        return [], {}, "no_grounded_gain"
    return additions, recovered, "committed"


def _anti_join(
    table: TableNode, ledger: PageLedger, measurements: Sequence[MeasurementRecord]
) -> list[dict[str, Any]]:
    grounded = {m.bbox for m in measurements if m.bbox}
    headers = table.col_headers or table.rows[0]
    disposition: dict[int, tuple[str, int, int]] = {}
    conflicts: set[int] = set()
    for c in table.cells:
        spans = ledger.cell_spans(c.bbox)
        text = _normalized(c.text)
        if not _native_match(text, spans):
            continue
        header = headers[c.col] if c.col < len(headers) else ""
        if c.is_header or c.row < table.header_rows or is_non_data_header(header):
            label = "non_data"
        elif c.bbox in grounded or _span_box(spans) in grounded or text in {"+", "-"}:
            label = "value_cell"
        elif c.col == 0 and not scope_header_unit(header):
            label = "non_data"
        elif _scalar(text) or (text.startswith(("<", ">", "≤", "≥")) and _scalar(text[1:].strip())):
            label = "unresolved"
        else:
            label = "non_data"
        for s in spans:
            if disposition.setdefault(s.ordinal, (label, c.row, c.col)) != (label, c.row, c.col):
                conflicts.add(s.ordinal)

    assert table.bbox is not None
    box = table.bbox
    unresolved = []
    for s in ledger.spans:
        x = (s.box[0] + s.box[2]) / 2
        if not (box[0] <= x <= box[2] and box[1] <= s.y <= box[3]):
            continue
        if ledger.protection(s.box) is not None:
            continue
        claim = disposition.get(s.ordinal)
        if s.ordinal in conflicts or claim is None or claim[0] == "unresolved":
            unresolved.append({"span_id": s.ordinal, "text": s.text, "bbox": s.box,
                               "reason": "ambiguous_cell" if s.ordinal in conflicts else
                                         ("unbound_value_cell" if claim else "no_final_cell")})
    return unresolved


def apply_conservation_repair(graph: DocumentGraph, capture: ObservationCapture, *, decimal_comma: str) -> None:
    """Construct proposals off-graph and commit only evidence-conserving edits."""
    intervals: list[dict[str, Any]] = []
    audit: dict[str, Any] = {"intervals": intervals, "recovered_cells": 0, "recovered_measurements": 0}
    graph.metadata["conservation_repair"] = audit
    tables_by_page: dict[int, list[TableNode]] = defaultdict(list)
    for table in graph.tables:
        tables_by_page[table.page].append(table)
    tables = list(graph.tables)
    measurements = list(graph.measurements)
    nodes = list(graph.nodes)
    captions = {n.node_id: n for n in nodes if n.kind == "caption"}
    committed = False
    alarmed = {
        a["table_id"] for a in graph.metadata.get("conservation_audit", {}).get("alarms", ())
        if a.get("table_id") and a["code"] in {"SILENT_MEASUREMENT_DROP", "STACKED_TWIN_HEADER"}
    }
    for index, table in enumerate(tables):
        if table.bbox is None or not table.rows or table.page not in capture.pages:
            continue
        if table.source_backend == "vector_plot_digitizer" or table.stitched_pages:
            continue
        parts = {(c.row, c.col): part for c in table.cells if c.row < table.header_rows and
                 (part := _slash_header(c.text)) is not None}
        slots = _side_slots(table)
        panel = _panel_row(table)
        if not (parts or slots or panel is not None or table.node_id in alarmed):
            continue
        entry: dict[str, Any] = {"page": table.page, "table_id": table.node_id}
        intervals.append(entry)
        words = capture.pages[table.page]
        if words is None or len(table.cells) > _CELL_LIMIT:
            entry["status"] = "evidence_budget_exceeded"
            continue
        ledger = PageLedger.build(
            words, [f.bbox for f in graph.figure_regions if f.page == table.page],
            [t.bbox for t in tables_by_page[table.page] if t is not table and t.bbox is not None],
        )
        incumbent = [r for r in measurements if r.node_id == table.node_id]
        status = "no_grounded_proposal"
        proposals: list[Proposal] = []
        if slots:
            proposal, status = _reopen_side(table, ledger, slots)
            if proposal is not None:
                proposals.append(proposal)
        if panel is not None and (proposal := _reset_panel(table, ledger, panel)):
            proposals.append(proposal)
        if parts and (proposal := _restore_header_span(table, ledger, parts)):
            proposals.append(proposal)
        for proposal in proposals:
            additions, recovered, status = _review_proposal(table, proposal, ledger, incumbent, decimal_comma)
            if status == "committed":
                tables[index] = proposal.table
                if proposal.table is not table:
                    nodes = [replace(n, table=proposal.table, text=proposal.table.to_markdown(), bbox=proposal.table.bbox)
                             if n.kind == "table" and n.table is table else n for n in nodes]
                measurements.extend(additions)
                audit["recovered_measurements"] += len(additions)
                audit["recovered_cells"] += len(proposal.restored)
                entry["operation"] = proposal.operation
                entry["value_spans"] = recovered
                entry["restored_cells"] = sorted(proposal.restored)
                committed = True
                break
        if table.node_id in alarmed:
            entry["non_measurement_columns"] = [
                i for i, header in enumerate(table.col_headers or table.rows[0])
                if is_non_data_header(header)
            ]
        if status != "committed" and not incumbent and table.node_id in alarmed:
            source = captions.get(table.caption_node_id or "")
            anchor = None
            if source and source.page == table.page and source.bbox and _native_caption_match(
                source.text, ledger.cell_spans(source.bbox)
            ):
                anchor = BindingAnchor(-1, -1, source.page, source.bbox, source.text)
            additions, recovered = _scoped_recovery(table, ledger, anchor, decimal_comma)
            if additions:
                measurements.extend(additions)
                audit["recovered_measurements"] += len(additions)
                entry["operation"] = "restore_native_scope"
                entry["value_spans"] = recovered
                status = "committed"
                committed = True
        entry["status"] = status
        entry["unresolved"] = _anti_join(tables[index], ledger, [r for r in measurements if r.node_id == table.node_id])
    if committed:
        graph.tables, graph.nodes, graph.measurements = tables, nodes, measurements
    capture.pages.clear()
