"""Accounting conservation laws and zero-silent-failure diagnostics for DocumentGraph."""

from __future__ import annotations

import re
from typing import Any

from ..normalize.si import extract_header_unit, parse_recognized_unit
from ..metrology.scope_binding import is_non_data_header
from .model import DocumentGraph

_CAP_NUM_RE = re.compile(
    r"^\s*(?:Table|Tab\.)\s*(?:[SA]?\d+|[IVXLC]+)\b",
    re.IGNORECASE,
)
_CONTINUED_CAP_RE = re.compile(r"\b(?:continued|cont\.?)\b", re.IGNORECASE)
_CIT_BRACKET_RE = re.compile(r"^\[\d+(?:\s*[-–,]\s*\d+)*\]$")
_YEAR_RE = re.compile(r"^(?:19|20)\d{2}$")
_NUM_BODY_RE = re.compile(r"[-+−]?\d+(?:[.,]\d+)?")
_FLOAT_BODY_RE = re.compile(r"[-+−]?\d+\.\d+")


def audit_graph_conservation(graph: DocumentGraph) -> dict[str, Any]:
    """Verify structural and measurement conservation invariants across ``graph``.

    Detects and surfaces silent extraction failures in ``graph.metadata['conservation_audit']``
    and ``graph.warnings``:
    - ``UNRESOLVED_TABLE_CAPTION``: page has a Table N caption with no extracted/stitched table.
    - ``SILENT_MEASUREMENT_DROP``: numeric/unit-bearing table emitted 0 measurements.
    - ``GUTTER_PROSE_BLEED``: table mixes prose sentences in col 0 with a compact numeric grid.
    - ``CONTAMINATED_PROPERTIES``: measurements flagged with ``contaminated_property``.
    """
    alarms: list[dict[str, Any]] = []
    counts: dict[str, int] = {}
    graph.warnings[:] = [w for w in graph.warnings if not w.startswith("Conservation alarm [")]

    def _add_alarm(code: str, payload: dict[str, Any], warning_msg: str) -> None:
        counts[code] = counts.get(code, 0) + 1
        alarms.append({"code": code, **payload})
        if warning_msg not in graph.warnings:
            graph.warnings.append(warning_msg)

    pages_with_tables: set[int] = set()
    for tbl in graph.tables:
        pages_with_tables.add(tbl.page)
        for sp in tbl.stitched_pages or []:
            pages_with_tables.add(int(sp))

    # 1. UNRESOLVED_TABLE_CAPTION
    seen_cap_pages: set[int] = set()
    for node in graph.nodes:
        if node.kind not in {"caption", "paragraph"}:
            continue
        txt = " ".join(str(node.text or "").split()).strip()
        if not _CAP_NUM_RE.match(txt) or _CONTINUED_CAP_RE.search(txt):
            continue
        if node.kind == "paragraph" and not re.match(
            r"^\s*(?:Table|Tab\.)\s*(?:[SA]?\d+|[IVXLC]+)\s*(?:[:.\-\u2013\u2014]|\n|\s+[A-Z])",
            str(node.text or ""),
            re.IGNORECASE,
        ):
            continue
        if node.page not in pages_with_tables and node.page not in seen_cap_pages:
            seen_cap_pages.add(node.page)
            _add_alarm(
                "UNRESOLVED_TABLE_CAPTION",
                {"page": node.page, "caption": txt[:140]},
                f"Conservation alarm [UNRESOLVED_TABLE_CAPTION] on page {node.page}: "
                f"table caption found with no extracted table ({txt[:80]!r}).",
            )

    for vcap in graph.metadata.get("vertical_table_captions") or []:
        vp = int(vcap.get("page", 0) or 0)
        vtxt = str(vcap.get("text") or "").strip()
        if vp >= 1 and vp not in pages_with_tables and vp not in seen_cap_pages:
            seen_cap_pages.add(vp)
            _add_alarm(
                "UNRESOLVED_TABLE_CAPTION",
                {"page": vp, "caption": vtxt[:140]},
                f"Conservation alarm [UNRESOLVED_TABLE_CAPTION] on page {vp}: "
                f"vertical table caption found with no extracted table ({vtxt[:80]!r}).",
            )

    # 2. SILENT_MEASUREMENT_DROP & 3. GUTTER_PROSE_BLEED
    meas_by_table: dict[str, int] = {}
    for m in graph.measurements:
        if m.node_id:
            meas_by_table[m.node_id] = meas_by_table.get(m.node_id, 0) + 1

    for tbl in graph.tables:
        if tbl.source_backend == "vector_plot_digitizer" or not tbl.rows:
            continue
        # 3c. TRUNCATED_HEADER_TABLE: <=2 rows on a page with a Table N caption (or attached caption)
        if len(tbl.rows) <= 2 and (
            (tbl.caption and _CAP_NUM_RE.match(str(tbl.caption or "")))
            or any(
                n.kind in {"caption", "paragraph"}
                and n.page == tbl.page
                and _CAP_NUM_RE.match(str(n.text or ""))
                for n in graph.nodes
            )
        ):
            _add_alarm(
                "TRUNCATED_HEADER_TABLE",
                {"page": tbl.page, "table_id": tbl.node_id, "rows": len(tbl.rows)},
                f"Conservation alarm [TRUNCATED_HEADER_TABLE] on page {tbl.page} "
                f"({tbl.node_id}): only {len(tbl.rows)} row(s) extracted for captioned table.",
            )
        hdr_n = max(1, min(int(tbl.header_rows or 1), len(tbl.rows)))
        body_rows = tbl.rows[hdr_n:]
        if not body_rows:
            continue

        n_numeric_body = 0
        n_float_body = 0
        headers = tbl.col_headers or tbl.rows[0]
        start_col = 0 if headers and extract_header_unit(str(headers[0] or "")) else 1
        non_data_columns = {i for i, h in enumerate(headers) if is_non_data_header(str(h or ""))}
        for row in body_rows:
            for col, cell in enumerate(row):
                if col in non_data_columns or (col < start_col and len(row) > 1):
                    continue
                cs = str(cell or "").strip()
                if not cs or _CIT_BRACKET_RE.fullmatch(cs) or _YEAR_RE.fullmatch(cs):
                    continue
                if _NUM_BODY_RE.search(cs):
                    n_numeric_body += 1
                    if _FLOAT_BODY_RE.search(cs):
                        n_float_body += 1

        hdr_texts = list(tbl.col_headers or []) + [
            str(c or "") for r in tbl.rows[:hdr_n] for c in r
        ]
        if tbl.caption:
            hdr_texts.append(tbl.caption)
        has_unit_cue = any(
            extract_header_unit(ht) is not None or parse_recognized_unit(ht.strip("[]() ")) is not None
            for ht in hdr_texts
            if ht
        )
        emitted = meas_by_table.get(tbl.node_id, 0)
        if n_numeric_body >= 4 and emitted == 0 and (has_unit_cue or n_float_body >= 4):
            _add_alarm(
                "SILENT_MEASUREMENT_DROP",
                {
                    "page": tbl.page,
                    "table_id": tbl.node_id,
                    "numeric_body_cells": n_numeric_body,
                    "emitted_measurements": emitted,
                },
                f"Conservation alarm [SILENT_MEASUREMENT_DROP] on page {tbl.page} "
                f"({tbl.node_id}): {n_numeric_body} numeric body cells emitted 0 measurements.",
            )

        # Stacked-twin detection: a table whose body contains a full duplicate
        # of its own header band is almost always two logically separate
        # panels fused by the solver (adjacent borderless/booktabs panels
        # under a shared caption). Data survives fusion, but per-table
        # structure and claim binding lie. Alarm only — structural splitting
        # requires paired zero-touch evidence before changing table outputs.
        if len(body_rows) >= 3 and hdr_n >= 1:
            header_sig = "|".join(
                " ".join(str(c or "").split()).strip().lower() for c in tbl.rows[0]
            )
            if header_sig:
                twin_at: int | None = None
                for ri, row in enumerate(body_rows):
                    row_sig = "|".join(
                        " ".join(str(c or "").split()).strip().lower() for c in row
                    )
                    if row_sig == header_sig:
                        twin_at = ri + hdr_n
                        break
                if twin_at is not None:
                    _add_alarm(
                        "STACKED_TWIN_HEADER",
                        {
                            "page": tbl.page,
                            "table_id": tbl.node_id,
                            "duplicate_header_body_row": twin_at,
                            "rows_before_twin": twin_at,
                            "rows_after_twin": len(tbl.rows) - twin_at - 1,
                        },
                        f"Conservation alarm [STACKED_TWIN_HEADER] on page {tbl.page} "
                        f"({tbl.node_id}): header band repeats at body row {twin_at} "
                        f"({len(tbl.rows) - twin_at - 1} rows below); fused stacked panels.",
                    )

        max_cols = max((len(r) for r in tbl.rows), default=0)
        if len(body_rows) >= 3 and max_cols >= 3:
            prose_col0 = sum(
                1
                for r in body_rows
                if r and len(str(r[0] or "").split()) >= 7 and len(str(r[0] or "").strip()) >= 45
            )
            right_lens = [
                len(str(c or "").strip())
                for r in body_rows
                for c in r[1:]
                if str(c or "").strip()
            ]
            if prose_col0 / len(body_rows) >= 0.50 and right_lens:
                sorted_rl = sorted(right_lens)
                med_rl = sorted_rl[len(sorted_rl) // 2]
                if med_rl <= 12:
                    _add_alarm(
                        "GUTTER_PROSE_BLEED",
                        {"page": tbl.page, "table_id": tbl.node_id},
                        f"Conservation alarm [GUTTER_PROSE_BLEED] on page {tbl.page} "
                        f"({tbl.node_id}): col 0 contains prose sentences adjacent to a numeric grid.",
                    )

        # 3b. COLLAPSED_COLUMNS: multiple unit expressions in one header or >=3 numbers packed into rightmost cell
        hdr_cells = list(tbl.col_headers or (tbl.rows[0] if tbl.rows else []))
        has_multi_unit_hdr = any(
            len(re.findall(r"[\(\[][A-Za-z0-9°Ωµ/%·.\-\s]{1,18}[\)\]]", str(hc or ""))) >= 2
            for hc in hdr_cells
        )
        packed_right_rows = sum(
            1
            for r in body_rows
            if r and len(_NUM_BODY_RE.findall(str(r[-1] or ""))) >= 3
        )
        if has_multi_unit_hdr or (max_cols <= 4 and len(body_rows) >= 3 and packed_right_rows / len(body_rows) >= 0.35):
            _add_alarm(
                "COLLAPSED_COLUMNS",
                {"page": tbl.page, "table_id": tbl.node_id, "cols": max_cols},
                f"Conservation alarm [COLLAPSED_COLUMNS] on page {tbl.page} "
                f"({tbl.node_id}): multiple columns appear merged into {max_cols} column(s).",
            )

    # 4. CONTAMINATED_PROPERTIES
    contam_count = sum(
        1 for m in graph.measurements if "contaminated_property" in (m.review_flags or [])
    )
    if contam_count > 0:
        _add_alarm(
            "CONTAMINATED_PROPERTIES",
            {"count": contam_count},
            f"Conservation alarm [CONTAMINATED_PROPERTIES]: {contam_count} table measurements "
            f"have numeric tokens fused into property_name and were held from auto_accept.",
        )

    summary = {"alarms": alarms, "alarm_counts": counts}
    repair = graph.metadata.get("conservation_repair")
    if repair is not None:
        summary["observation_anti_join"] = {
            "recovered_cells": repair["recovered_cells"],
            "recovered_measurements": repair["recovered_measurements"],
            "unresolved_native_spans": sum(len(i.get("unresolved", ())) for i in repair["intervals"]),
        }
    graph.metadata["conservation_audit"] = summary
    return summary


__all__ = ["audit_graph_conservation"]
