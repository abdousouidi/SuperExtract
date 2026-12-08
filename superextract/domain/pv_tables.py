"""Table-topology extraction for PV layer parameters and reported outputs."""

from __future__ import annotations

from ..graph.model import MeasurementRecord, TableNode
from .pv_regimes import row_regime
from .pv_units import (
    INTERFACE_ENTITY_RE,
    INTERFACE_PROPS,
    clean_name,
    dense_grid,
    is_interface_entity,
    make_record,
    norm,
    normalise_property,
    output_key,
    parse_cell,
    split_interface_pair,
    unit_from_header,
)


def table_layer_records(table: TableNode, regime: str) -> list[MeasurementRecord]:
    """Extract layer parameters from column- or row-oriented table topology."""
    grid = dense_grid(table)
    if not grid:
        return []
    header_rows = max(1, min(int(table.header_rows or 1), len(grid)))
    headers = [
        " ".join(grid[r][c] for r in range(header_rows)).strip()
        for c in range(len(grid[0]))
    ]
    props = [normalise_property(h) for h in headers]
    if (
        "N_it" in props
        or any(INTERFACE_ENTITY_RE.search(norm(h)) for h in headers)
        or INTERFACE_ENTITY_RE.search(norm(table.caption))
    ):
        return []
    records: list[MeasurementRecord] = []
    layer_col = next(
        (
            c
            for c, prop in enumerate(props)
            if prop is None and norm(headers[c]) not in {"", "value", "unit", "parameter", "property"}
        ),
        None,
    )
    value_cols = [c for c, prop in enumerate(props) if prop is not None]
    if layer_col is not None and value_cols:
        col_rows: list[tuple[int, str, str, list[str]]] = []
        base_bulk_rows: set[str] = set()
        slash_bulk_candidates: set[str] = set()
        known_rows: set[str] = set()
        last_layer = ""
        for r in range(header_rows, len(grid)):
            row = grid[r]
            layer_name = clean_name(row[layer_col]) or last_layer
            if not layer_name:
                continue
            last_layer = layer_name
            r_regime = row_regime(row, regime)
            col_rows.append((r, layer_name, r_regime, row))
            if "/" not in layer_name:
                known_rows.add(layer_name)
            if any(
                props[c] not in INTERFACE_PROPS
                and parse_cell(row[c], unit_from_header(headers[c])) is not None
                for c in value_cols
            ):
                if "/" not in layer_name and not INTERFACE_ENTITY_RE.search(norm(layer_name)):
                    base_bulk_rows.add(layer_name)
                    known_rows.add(layer_name)
                else:
                    slash_bulk_candidates.add(layer_name)
        bulk_rows = set(base_bulk_rows)
        for layer_name in slash_bulk_candidates:
            if not INTERFACE_ENTITY_RE.search(norm(layer_name)) and split_interface_pair(layer_name, base_bulk_rows) is None:
                bulk_rows.add(layer_name)
                known_rows.add(layer_name)
        for r, layer_name, r_regime, row in col_rows:
            for c in value_cols:
                if is_interface_entity(
                    layer_name,
                    props[c],
                    bulk_entities=bulk_rows,
                    known_layers=known_rows,
                ):
                    continue
                parsed = parse_cell(row[c], unit_from_header(headers[c]))
                if parsed is None:
                    continue
                raw, value, unit = parsed
                records.append(
                    make_record(
                        raw=raw,
                        value=value,
                        unit=unit,
                        entity=layer_name,
                        prop=props[c] or "",
                        page=table.page,
                        bbox=table.bbox,
                        node_id=table.node_id,
                        start=r,
                        confidence=table.confidence,
                        regime=r_regime,
                    )
                )

    row_candidates: list[tuple[int, str, str, tuple[str, float, str], list[str]]] = []
    base_bulk_row_entities: set[str] = set()
    slash_bulk_row_candidates: set[str] = set()
    known_row_entities: set[str] = set()
    last_layer = ""
    for r in range(header_rows, len(grid)):
        cells = [str(c or "").strip() for c in grid[r]]
        nonempty = [c for c in cells if c]
        if not nonempty:
            continue
        first = nonempty[0]
        first_prop = normalise_property(first)
        if first_prop is None and norm(first) not in {
            "device",
            "cell",
            "sample",
            "layer",
            "film",
            "results",
            "parameter",
            "value",
            "unit",
        }:
            layer_name = clean_name(first)
            last_layer = layer_name or last_layer
            search_from = 1
        else:
            layer_name = last_layer or clean_name(table.caption) or "layer"
            search_from = 0
        if not layer_name:
            continue
        prop_idx = next(
            (
                i
                for i in range(search_from, len(cells))
                if cells[i] and normalise_property(cells[i]) is not None
            ),
            None,
        )
        if prop_idx is None:
            continue
        prop = normalise_property(cells[prop_idx])
        if prop is None:
            continue
        num_idx = next(
            (i for i in range(prop_idx + 1, len(cells)) if parse_cell(cells[i]) is not None),
            None,
        )
        if num_idx is None:
            continue
        unit = cells[num_idx + 1] if num_idx + 1 < len(cells) else ""
        parsed = parse_cell(cells[num_idx], unit or None)
        if parsed is None:
            continue
        row_candidates.append((r, layer_name, prop, parsed, cells))
        if "/" not in layer_name:
            known_row_entities.add(layer_name)
        if prop not in INTERFACE_PROPS:
            if "/" not in layer_name and not INTERFACE_ENTITY_RE.search(norm(layer_name)):
                base_bulk_row_entities.add(layer_name)
                known_row_entities.add(layer_name)
            else:
                slash_bulk_row_candidates.add(layer_name)

    bulk_row_entities = set(base_bulk_row_entities)
    for layer_name in slash_bulk_row_candidates:
        if (
            not INTERFACE_ENTITY_RE.search(norm(layer_name))
            and split_interface_pair(layer_name, base_bulk_row_entities) is None
        ):
            bulk_row_entities.add(layer_name)
            known_row_entities.add(layer_name)

    for r, layer_name, prop, (raw, value, unit), cells in row_candidates:
        if is_interface_entity(
            layer_name,
            prop,
            bulk_entities=bulk_row_entities,
            known_layers=known_row_entities,
        ):
            continue
        records.append(
            make_record(
                raw=raw,
                value=value,
                unit=unit,
                entity=layer_name,
                prop=prop,
                page=table.page,
                bbox=table.bbox,
                node_id=table.node_id,
                start=r,
                confidence=table.confidence,
                regime=row_regime(cells, regime),
            )
        )
    return records


def table_output_records(table: TableNode, regime: str) -> list[MeasurementRecord]:
    """Extract reported outputs from table columns such as PCE / Voc / Jsc / FF."""
    grid = dense_grid(table)
    if not grid:
        return []
    header_rows = max(1, min(int(table.header_rows or 1), len(grid)))
    headers = [
        " ".join(grid[r][c] for r in range(header_rows)).strip()
        for c in range(len(grid[0]))
    ]
    output_cols = {c: output_key(h) for c, h in enumerate(headers) if output_key(h)}
    if not output_cols:
        return []
    records: list[MeasurementRecord] = []
    for r in range(header_rows, len(grid)):
        row = grid[r]
        entity = clean_name(row[0]) if row else table.caption
        for c, key in output_cols.items():
            if c >= len(row):
                continue
            parsed = parse_cell(row[c], unit_from_header(headers[c]))
            if parsed is None:
                continue
            raw, value, unit = parsed
            records.append(
                make_record(
                    raw=raw,
                    value=value,
                    unit=unit,
                    entity=entity or "device",
                    prop=key,
                    page=table.page,
                    bbox=table.bbox,
                    node_id=table.node_id,
                    start=r,
                    confidence=table.confidence,
                    regime=row_regime(row, regime),
                )
            )
    return records


__all__ = ["table_layer_records", "table_output_records"]
