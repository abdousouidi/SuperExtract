"""Cross-graph prose-table symbol/unit inheritance and numerical corroboration."""

from __future__ import annotations

import re
from typing import Any

from ..normalize.si import normalize_unicode, parse_recognized_unit
from .model import DocumentGraph, MeasurementRecord, TableNode

_TABLE_REF_RE = re.compile(
    r"\b(?:Table|Tab\.)\s*(?P<num>[SA]?\d+|[IVXLC]+)\b",
    re.IGNORECASE,
)
_SYM_PAREN_UNIT_RE = re.compile(
    r"(?<![A-Za-z0-9])(?P<sym>[A-Za-zΔδεαβγτμσρ][A-Za-z0-9_]{0,6})\s*"
    r"\((?P<unit>[A-Za-zµμ°Å%Ω/\-·*^⁰¹²³⁴⁵⁶⁷⁸⁹0-9]{1,20})\)",
)


def _extract_table_number(text: str | None) -> str | None:
    if not text:
        return None
    m = _TABLE_REF_RE.search(str(text))
    return m.group("num").upper() if m else None


def enrich_tables_from_citing_prose(graph: DocumentGraph) -> dict[str, Any]:
    """Propagate symbol->unit and symbol->property definitions from prose citing ``Table N``."""
    from ..metrology.measurements import _SYM_IN_UNIT_RE, _UNITS_OF_SYM_RE, _norm_sym_key

    tables_by_num: dict[str, list[TableNode]] = {}
    for tbl in graph.tables:
        num = _extract_table_number(tbl.caption)
        if num:
            tables_by_num.setdefault(num, []).append(tbl)

    if not tables_by_num:
        return {"enriched_tables": 0}

    # Also parse each table's own caption & attached footnotes for "symbol in <unit>" definitions.
    enriched_ids: set[str] = set()
    for tbl in graph.tables:
        own_texts: list[str] = []
        if tbl.caption:
            own_texts.append(normalize_unicode(tbl.caption))
        for fn in (tbl.metadata.get("footnotes") or []):
            ft = str(fn.get("text") or "").strip() if isinstance(fn, dict) else str(fn).strip()
            if ft:
                own_texts.append(normalize_unicode(ft))
        for otxt in own_texts:
            su: dict[str, str] = {}
            sp: dict[str, str] = {}
            for m in _SYM_IN_UNIT_RE.finditer(otxt):
                cu = parse_recognized_unit(m.group("unit").strip(".,;: "))
                if cu is not None:
                    k = _norm_sym_key(m.group("sym"))
                    if k:
                        su.setdefault(k, cu)
                        d = " ".join(m.group("desc").split()).strip(" ,;:-")
                        if d:
                            sp.setdefault(k, d)
            for m in _UNITS_OF_SYM_RE.finditer(otxt):
                cu = parse_recognized_unit(m.group("unit").strip(".,;: "))
                if cu is not None:
                    k = _norm_sym_key(m.group("sym"))
                    if k:
                        su.setdefault(k, cu)
            if su:
                tbl.metadata.setdefault("prose_symbol_units", {}).update(su)
                if sp:
                    tbl.metadata.setdefault("prose_symbol_props", {}).update(sp)
                enriched_ids.add(tbl.node_id)

    for node in graph.nodes:
        if node.kind not in {"paragraph", "caption"} or not node.text:
            continue
        cited_nums = {m.group("num").upper() for m in _TABLE_REF_RE.finditer(node.text)}
        if not cited_nums:
            continue
        norm_txt = normalize_unicode(node.text)

        sym_units: dict[str, str] = {}
        sym_props: dict[str, str] = {}
        for m in _SYM_IN_UNIT_RE.finditer(norm_txt):
            canon_u = parse_recognized_unit(m.group("unit").strip(".,;: "))
            if canon_u is None:
                continue
            key = _norm_sym_key(m.group("sym"))
            if key:
                sym_units.setdefault(key, canon_u)
                desc = " ".join(m.group("desc").split()).strip(" ,;:-")
                if desc:
                    sym_props.setdefault(key, desc)
        for m in _UNITS_OF_SYM_RE.finditer(norm_txt):
            canon_u = parse_recognized_unit(m.group("unit").strip(".,;: "))
            if canon_u is None:
                continue
            key = _norm_sym_key(m.group("sym"))
            if key:
                sym_units.setdefault(key, canon_u)
        for m in _SYM_PAREN_UNIT_RE.finditer(norm_txt):
            canon_u = parse_recognized_unit(m.group("unit").strip(".,;: "))
            if canon_u is None:
                continue
            key = _norm_sym_key(m.group("sym"))
            if key and len(key) <= 6:
                sym_units.setdefault(key, canon_u)

        if not sym_units:
            continue
        for num in cited_nums:
            for tbl in tables_by_num.get(num, []):
                u_map = tbl.metadata.setdefault("prose_symbol_units", {})
                p_map = tbl.metadata.setdefault("prose_symbol_props", {})
                for k, v in sym_units.items():
                    u_map.setdefault(k, v)
                for k, v in sym_props.items():
                    p_map.setdefault(k, v)
                enriched_ids.add(tbl.node_id)

    summary = {"enriched_tables": len(enriched_ids)}
    graph.metadata["prose_table_enrichment"] = summary
    return summary


def _values_rel_match(a: float, b: float, *, rel_tol: float = 0.01) -> bool:
    if a == 0.0 and b == 0.0:
        return True
    if a == 0.0 or b == 0.0:
        return False
    if (a < 0.0) != (b < 0.0):
        return False
    return abs(a - b) <= rel_tol * max(abs(a), abs(b))


def cross_corroborate_graph_measurements(graph: DocumentGraph) -> dict[str, Any]:
    """Corroborate table measurements against prose measurements using SI-scale-safe matching."""
    prose_meas: list[MeasurementRecord] = [
        m for m in graph.measurements if m.source == "prose"
    ]
    table_meas: list[MeasurementRecord] = [
        m for m in graph.measurements if str(m.source or "").startswith("table")
    ]
    if not prose_meas or not table_meas:
        summary = {"corroborated": 0, "total_table": len(table_meas)}
        graph.metadata["cross_corroboration"] = summary
        return summary

    # Index prose measurements by (si_base_unit or unit)
    by_unit: dict[str, list[MeasurementRecord]] = {}
    for pm in prose_meas:
        key = str(pm.si_base_unit or pm.unit or "").replace("μ", "µ").lower()
        if key:
            by_unit.setdefault(key, []).append(pm)

    corroborated = 0
    for tm in table_meas:
        if tm.si_base_value is not None and tm.si_base_unit:
            key = str(tm.si_base_unit).replace("μ", "µ").lower()
            t_val = float(tm.si_base_value)
            use_si = True
        else:
            key = str(tm.unit or "").replace("μ", "µ").lower()
            t_val = float(tm.value)
            use_si = False
        cands = by_unit.get(key, [])
        matched = False
        for pm in cands:
            p_val = float(pm.si_base_value) if (use_si and pm.si_base_value is not None) else float(pm.value)
            if _values_rel_match(t_val, p_val, rel_tol=0.01):
                matched = True
                break
        if matched:
            if "cross_corroborated" not in tm.review_flags:
                tm.review_flags.append("cross_corroborated")
            corroborated += 1

    summary = {"corroborated": corroborated, "total_table": len(table_meas)}
    graph.metadata["cross_corroboration"] = summary
    return summary


__all__ = [
    "cross_corroborate_graph_measurements",
    "enrich_tables_from_citing_prose",
]

