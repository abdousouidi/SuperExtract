"""Compile source-cell scopes and bind existing numeric table observations."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum, auto
from typing import Callable

from ..graph.model import BindingAnchor, MeasurementBinding, MeasurementRecord, TableNode
from ..normalize.si import convert_to_si_base, extract_header_unit, extract_si_quantities, parse_recognized_unit

_MAX_BRANCHES = 4


class Op(Enum):
    ENTER_TABLE = auto()
    ENTER_PANEL = auto()
    PUSH_HEADER = auto()
    BIND_ROW = auto()
    EXIT_PANEL = auto()


@dataclass(frozen=True, slots=True)
class _Source:
    anchor: BindingAnchor
    revised: bool
    colspan: int


@dataclass(frozen=True, slots=True)
class _Event:
    op: Op
    slot: int = 0
    choices: tuple[_Source, ...] = ()
    reopen_header: bool = False


@dataclass(eq=False, frozen=True, slots=True)
class _Stack:
    parent: _Stack | None
    source: _Source


@dataclass(frozen=True, slots=True)
class _Header:
    anchors: tuple[BindingAnchor, ...]
    projected: str
    qualified: bool
    revised: bool
    unit: str | None


@dataclass(slots=True)
class _Column:
    paths: tuple[_Header, ...]
    overflow: bool
    compatible: dict[tuple[str, str | None], int] = field(default_factory=dict)

    def mask(self, unit: str, base_unit: str | None) -> int:
        key = (unit, base_unit)
        cached = self.compatible.get(key)
        if cached is not None:
            return cached
        mask = 0
        for index, path in enumerate(self.paths):
            expected = path.unit
            if not expected or expected == unit:
                mask |= 1 << index
                continue
            converted = _base_unit(expected)
            if converted is not None and converted == base_unit:
                mask |= 1 << index
        self.compatible[key] = mask
        return mask


def _base_unit(unit: str) -> str | None:
    converted = convert_to_si_base(1.0, unit)
    return converted[1] if converted else None


def _clean(text: str | None) -> str:
    return " ".join((text or "").split())


def is_non_data_header(label: str) -> bool:
    return _clean(label).casefold().rstrip(".") in {
        "ref", "refs", "reference", "references", "citation", "citations",
        "id", "index", "row number", "sample id",
    }


def _unit_atom(text: str) -> str | None:
    # Metrological percentages can contain layout spaces or abbreviation dots.
    compact = "".join(text.split()).replace(".", "")
    if compact in {"wt%", "vol%", "mol%", "at%"}:
        return compact
    return parse_recognized_unit(text.strip())


def _annotation_clauses(text: str) -> tuple[str, ...]:
    clauses: list[str] = []
    for opening, closing in (("(", ")"), ("[", "]")):
        for fragment in text.split(opening)[1:]:
            inner, sep, _ = fragment.partition(closing)
            if sep:
                clauses.append(inner.strip())
    return tuple(clauses)


def scope_header_unit(text: str) -> str | None:
    return extract_header_unit(text) or next(
        (u for s in reversed(_annotation_clauses(text)) if (u := _unit_atom(s))), None
    )


def _dimensionless(label: str) -> bool:
    return label.casefold() in {"dimensionless", "unitless"} or any(
        s.casefold() in {"dimensionless", "unitless", "1", "–", "—"}
        for s in _annotation_clauses(label)
    )


def _caption_declaration(text: str) -> tuple[str, str | None] | None:
    annotations = _annotation_clauses(text)
    units = {u for s in annotations if (u := _unit_atom(s))}
    tail = text
    for annotation in annotations:
        if annotation.isdecimal():
            tail = tail.replace(f"[{annotation}]", " ")
    units.update(u for s in tail.split(",")[1:] if (u := _unit_atom(s.strip().rstrip("."))))
    if len(units) != 1:
        return None
    conditions = {
        value.strip() for s in annotations
        if (parts := s.partition("="))[0].strip().casefold() in {"condition", "conditions"}
        and parts[1] and (value := parts[2]).strip()
    }
    # A numeric mention cannot supply a table unit. Other units in the
    # surrounding text make an unqualified caption scope unsafe.
    context = tail
    for clause in annotations:
        if clause.partition("=")[2].strip() in conditions:
            context = context.replace(f"({clause})", "").replace(f"[{clause}]", "")
    if len(conditions) > 1 or {q.unit for q in extract_si_quantities(context)} - units:
        return None
    return next(iter(units)), next(iter(conditions), None)


def join_header_parts(parts: list[str]) -> str:
    """Render a column's path the same way as the table projection."""
    if len(parts) <= 1:
        return parts[0] if parts else ""
    delimiter = " " if parts[-1].startswith(("(", "[")) else ": "
    return ": ".join(parts[:-1]) + delimiter + parts[-1]


def _qualifier(label: str) -> tuple[str, str] | None:
    """Separate a printed assignment qualifier from its header name."""
    for opening, closing in ((" (", ")"), (" [", "]")):
        if not label.endswith(closing):
            continue
        title, sep, tail = label.rpartition(opening)
        key, equals, value = tail[:-1].partition("=")
        if sep and title and equals and key.strip() and value.strip():
            return title, opening[-1] + tail
    return None


def _header(stack: _Stack) -> _Header:
    parts: list[str] = []
    sources: list[_Source] = []
    current: _Stack | None = stack
    while current is not None:
        sources.append(current.source)
        current = current.parent
    sources.reverse()
    qualified = False
    unit = None
    for source in sources:
        label = _clean(source.anchor.text)
        declared = extract_header_unit(label)
        if declared:
            unit = declared
        qualifier = _qualifier(label) if declared is None else None
        if qualifier is not None:
            title, clause = qualifier
            label = f"{title}: {clause}"
            qualified = True
        if not parts or parts[-1] != label:
            parts.append(label)
    return _Header(
        tuple(s.anchor for s in sources), join_header_parts(parts), qualified,
        any(s.revised for s in sources), unit,
    )


@dataclass(frozen=True, slots=True)
class _Row:
    columns: dict[int, _Column]
    headers: tuple[_Source, ...]


@dataclass(slots=True)
class ScopeProgram:
    rows: dict[int, _Row]
    caption: tuple[BindingAnchor, str, str | None] | None = None

    def unit_at(self, row: int, col: int) -> tuple[str, tuple[BindingAnchor, ...], str | None] | None:
        scope = self.rows.get(row)
        column = scope.columns.get(col) if scope else None
        if column is None or column.overflow:
            return None
        choices = set()
        for path in column.paths:
            if any(is_non_data_header(a.text) for a in path.anchors):
                return None
            for source in reversed(path.anchors):
                if _dimensionless(source.text):
                    return None
                if unit := scope_header_unit(source.text):
                    choices.add((unit, path.anchors, None))
                    break
            else:
                if self.caption is None:
                    return None
                anchor, unit, condition = self.caption
                choices.add((unit, (anchor, *path.anchors), condition))
        return next(iter(choices)) if len(choices) == 1 else None

    def bind(
        self,
        record: MeasurementRecord,
        row: int,
        col: int,
        *,
        row_text: str,
        flat_header: str,
        clean_entity: Callable[[str], str],
        clean_property: Callable[[str], str],
        split_entity: Callable[[str], tuple[str, str | None]],
        column_property: bool = True,
    ) -> None:
        scope = self.rows.get(row)
        if scope is None:
            return
        column = scope.columns.get(col)
        row_source = scope.headers[0] if len(scope.headers) == 1 else None
        unresolved: set[str] = set()
        evidence: tuple[BindingAnchor, ...] = ()
        row_evidence = None
        if len(scope.headers) > 1 or (row_source is not None and row_source.revised):
            row_entity = clean_entity(row_text)
            row_property = clean_property(row_text) if row_text else ""
            original_entity = record.entity or ""
            uses_row_entity = bool(row_entity) and (
                original_entity == row_entity or original_entity.startswith(row_entity + "; ")
            )
            uses_row_property = bool(row_property) and record.property_name in {row_property, row_text}
            if row_source is None:
                if uses_row_entity:
                    unresolved.add("entity")
                if uses_row_property:
                    unresolved.add("property_name")
            elif uses_row_entity or uses_row_property:
                row_evidence = row_source.anchor
                if uses_row_entity:
                    record.entity = clean_entity(row_evidence.text) + original_entity[len(row_entity):]
                if uses_row_property:
                    record.property_name = clean_property(row_evidence.text)

        if column is not None and (
            column.overflow or len(column.paths) > 1
            or any(path.qualified or path.revised for path in column.paths)
        ):
            field_name = "property_name" if column_property else "entity"
            inline_base = record.si_base_unit if record.source == "table_cell" else None
            compatible = 0 if column.overflow else column.mask(record.unit, inline_base)
            values: dict[tuple[str, str, str | None], _Header] = {}
            for index, path in enumerate(column.paths):
                if not compatible & (1 << index):
                    continue
                if column_property:
                    value = path.projected if path.qualified else clean_property(path.projected)
                    condition = None
                else:
                    value, condition = split_entity(path.projected)
                    value = clean_entity(value)
                values.setdefault((path.projected, value, condition), path)
            if len(values) != 1:
                unresolved.add(field_name)
                if not column_property and record.condition:
                    unresolved.add("condition")
                evidence = tuple(dict.fromkeys(a for path in column.paths for a in path.anchors))
            else:
                (_, value, condition), path = next(iter(values.items()))
                evidence = path.anchors
                if path.revised or path.qualified or len(column.paths) > 1:
                    setattr(record, field_name, value)
                    if not column_property and record.condition in (None, split_entity(flat_header)[1]):
                        record.condition = condition

        for label in sorted(unresolved):
            setattr(record, label, None)
        if unresolved:
            record.auto_accept = False
            record.review_flags.append("scope_binding_abstained")
        if evidence or row_evidence or unresolved:
            if row_evidence is None and row_source is not None:
                row_evidence = row_source.anchor
            record.binding = MeasurementBinding(evidence, row_evidence, tuple(sorted(unresolved)))


def _compile_events(
    table: TableNode, body_start: int, caption: BindingAnchor | None,
    spanning: tuple[tuple[BindingAnchor, int, int], ...],
) -> list[_Event]:
    by_row: dict[int, list[_Source]] = {}
    row_stubs: dict[int, list[_Source]] = {}
    row_pages: dict[int, int] = {}
    for cell in table.cells:
        if not 0 <= cell.row < len(table.rows) or cell.col < 0:
            continue
        page = cell.page or table.page
        row_pages.setdefault(cell.row, page)
        is_header = cell.row < body_start or cell.is_header
        is_stub = cell.col == 0 and cell.row >= body_start
        if not (is_header or is_stub):
            continue
        row = table.rows[cell.row]
        text = _clean(cell.text)
        if not text:
            continue
        snapshot = _clean(row[cell.col] if cell.col < len(row) else "")
        source = _Source(
            BindingAnchor(cell.row, cell.col, page, cell.bbox, text),
            text != snapshot or (is_header and cell.row >= body_start),
            max(1, cell.colspan),
        )
        if is_header:
            by_row.setdefault(cell.row, []).append(source)
        if is_stub:
            # Keep the row's own source rather than forward-filling through
            # an unrelated continuation page.
            row_stubs.setdefault(cell.row, []).append(source)

    events: list[_Event] = []
    if caption is not None:
        events.append(_Event(Op.ENTER_TABLE, choices=(_Source(caption, False, 1),)))
    page = None
    last_was_header = False
    width = max((len(row) for row in table.rows), default=0)
    for row in range(len(table.rows)):
        row_page = row_pages.get(row, page or table.page)
        if row_page != page:
            if page is not None:
                events.append(_Event(Op.EXIT_PANEL))
            events.append(_Event(Op.ENTER_PANEL))
            page = row_page
            last_was_header = False
            if row == 0:
                for anchor, start, stop in spanning:
                    for column in range(start, stop):
                        events.append(_Event(Op.PUSH_HEADER, column, (_Source(anchor, False, stop - start),)))
        headers = by_row.get(row, [])
        explicit_header = row >= body_start and len(headers) >= 2 and len(headers) == sum(
            bool(_clean(cell)) for cell in table.rows[row]
        )
        if row < body_start or explicit_header:
            if explicit_header and not last_was_header:
                events.append(_Event(Op.EXIT_PANEL))
                events.append(_Event(Op.ENTER_PANEL, reopen_header=True))
            covered: dict[int, list[_Source]] = {}
            for source in headers:
                anchor = source.anchor
                for column in range(anchor.col, min(width, anchor.col + source.colspan)):
                    covered.setdefault(column, []).append(source)
            for column, choices in sorted(covered.items()):
                events.append(_Event(Op.PUSH_HEADER, column, tuple(dict.fromkeys(choices))))
            last_was_header = True
        else:
            events.append(_Event(Op.BIND_ROW, row, tuple(dict.fromkeys(row_stubs.get(row, ())))))
            last_was_header = False
    if page is not None:
        events.append(_Event(Op.EXIT_PANEL))
    return events


def compile_scope(
    table: TableNode, body_start: int, *,
    caption: BindingAnchor | None = None,
    spanning: tuple[tuple[BindingAnchor, int, int], ...] = (),
) -> ScopeProgram:
    """Execute header bytecode once, sharing stacks and compiled panel maps."""
    rows: dict[int, _Row] = {}
    stacks: dict[int, tuple[_Stack, ...]] = {}
    intern: dict[tuple[_Stack | None, _Source], _Stack] = {}
    columns: dict[int, _Column] | None = None
    in_panel = False
    root = None
    for event in _compile_events(table, body_start, caption, spanning):
        if event.op is Op.ENTER_TABLE:
            anchor = event.choices[0].anchor
            if declaration := _caption_declaration(anchor.text):
                root = (anchor, *declaration)
        elif event.op is Op.ENTER_PANEL:
            in_panel = True
            if event.reopen_header:
                stacks = {}
                columns = None
        elif event.op is Op.EXIT_PANEL:
            in_panel = False
        elif event.op is Op.PUSH_HEADER:
            assert in_panel
            prior = stacks.get(event.slot, (None,))
            branches: list[_Stack] = []
            if len(prior) * len(event.choices) <= _MAX_BRANCHES:
                for parent in prior:
                    for source in event.choices:
                        key = (parent, source)
                        stack = intern.get(key)
                        if stack is None:
                            stack = intern[key] = _Stack(parent, source)
                        branches.append(stack)
            stacks[event.slot] = tuple(branches)
            columns = None
        elif event.op is Op.BIND_ROW:
            assert in_panel
            if columns is None:
                columns = {
                    col: _Column(tuple(_header(path) for path in paths), not paths)
                    for col, paths in stacks.items()
                }
            rows[event.slot] = _Row(columns, event.choices)
    return ScopeProgram(rows, root)
