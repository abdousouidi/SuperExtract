"""Exact max-product factor-graph decoder for bounded metrology hypotheses (Phase 4.2).

CPU-only: state count per variable <= ``hypotheses.K``; coupled PV clusters are
chunked to ``<= _MAX_CLUSTER`` so exact MAP never blows up as ``5^N`` and never
drops trailing records.  Results are keyed strictly by measurement index so
measurements sharing a ``node_id`` never collide.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from itertools import product
from typing import Any

from ..domain import pv_metrics, pv_priors, pv_units
from ..graph.contracts_v2 import ValueHypothesis
from ..graph.model import DocumentGraph, MeasurementRecord
from .hypotheses import (
    build_hypotheses,
    canonical_property,
    inherit_table_footnote_conditions,
    value_in_prior_unit,
)

AM1_5G_W_M2 = 1000.0
MIN_MARGIN = 0.35
_MAX_CLUSTER = 6
_COUPLED_PRIORITY = (
    "efficiency",
    "voc",
    "jsc",
    "fill_factor",
    "bandgap",
    "thickness",
    "doping_donor",
    "N_c",
    "doping_acceptor",
    "N_v",
    "sigma_n",
    "sigma_p",
    "N_t",
    "lifetime",
)


_CROSS_DOMAIN_PROPS = frozenset(
    {
        "voc",
        "lifetime",
        "thickness",
        "efficiency",
        "mobility",
        "mobility_electron",
        "mobility_hole",
        "work_function",
        "dielectric_constant",
    }
)
_PV_CONTEXT_RE = re.compile(
    r"\b(?:solar cell|photovoltaic|scaps|perovskite|fill[ -]factor|am\s*1\.5g?|"
    r"heterojunction|short[- ]circuit current density|jsc)\b",
    re.IGNORECASE,
)


def _has_pv_context(graph: DocumentGraph) -> bool:
    """Require affirmative evidence before applying PV priors to shared properties."""
    if graph.device_scenarios or any(_PV_CONTEXT_RE.search(n.text or "") for n in graph.nodes):
        return True
    for rec in graph.measurements or ():
        if _PV_CONTEXT_RE.search(f"{rec.entity or ''} {rec.property_name or ''}"):
            return True
        canon = canonical_property(rec.property_name, rec.entity, rec.unit)
        if canon and canon not in _CROSS_DOMAIN_PROPS:
            return True
    return False


def _eta_identity_residual(voc_v: float, jsc_a2: float, ff: float, eta: float) -> float:
    """Relative residual of ``eta = Voc * Jsc * FF / 1000`` at AM1.5G."""
    if not all(v > 0.0 for v in (voc_v, jsc_a2, ff, eta)):
        return 1.0
    return abs((voc_v * jsc_a2 * ff / AM1_5G_W_M2) - eta) / max(eta, 1e-6)


@dataclass(frozen=True)
class FactorDecodeResult:
    record_id: str
    selected: ValueHypothesis | None
    margin: float
    log_p_before: float
    log_p_after: float
    index: int = -1
    hypotheses: tuple[ValueHypothesis, ...] = ()
    corroborated: bool = False


def _unary_score(hyp: ValueHypothesis) -> float:
    return float(hyp.log_p_geo + hyp.log_p_phys)


def _tuple_penalty(records: list[MeasurementRecord], hyps: list[ValueHypothesis]) -> float:
    """Multi-variable PV physics constraint penalty (0 when consistent)."""
    by_prop: dict[str, list[float]] = {}
    for rec, hyp in zip(records, hyps):
        canon = canonical_property(rec.property_name, rec.entity, rec.unit)
        if not canon:
            continue
        pv_val = value_in_prior_unit(hyp.value, hyp.unit, canon)
        if pv_val is not None:
            by_prop.setdefault(canon, []).append(pv_val)

    penalty = 0.0
    etas = by_prop.get("efficiency", [])
    vocs = by_prop.get("voc", [])
    jscs = by_prop.get("jsc", [])
    ffs = by_prop.get("fill_factor", [])

    if etas and vocs and jscs and ffs:
        for eta in etas:
            for voc in vocs:
                for jsc in jscs:
                    for ff in ffs:
                        res = _eta_identity_residual(voc, jsc, ff, eta)
                        if res > 0.03:
                            penalty += min(8.0, 5.0 * res)

    bandgaps = [eg for eg in by_prop.get("bandgap", []) if eg > 0.0]
    if bandgaps:
        # SQ photon limits apply to the absorber bandgap (narrowest gap in [0.5, 2.5] eV),
        # never to wide-gap ETL/HTL window layers (e.g., SnO2 3.6 eV, CdS 2.4 eV).
        absorber_gaps = [eg for eg in bandgaps if 0.5 <= eg <= 2.5]
        eg = min(absorber_gaps) if absorber_gaps else min(bandgaps)
        sq_jsc = pv_priors.jsc_sq_a_m2(eg)
        sq_eta = pv_priors.eta_sq(eg)
        for voc in vocs:
            if voc > eg * 1.05:
                penalty += min(6.0, 3.0 * (voc - eg) / max(eg, 0.1))
        for jsc in jscs:
            if jsc > sq_jsc * 1.05:
                penalty += min(6.0, 2.0 * (jsc - sq_jsc) / max(sq_jsc, 1e-6))
        for eta in etas:
            if eta > sq_eta * 1.05:
                penalty += min(6.0, 2.0 * (eta - sq_eta) / max(sq_eta, 1e-6))
        voc_ref = vocs[0] if vocs and vocs[0] > 0.0 else min(eg, 1.5)
        ff_bound = pv_priors.ideal_fill_factor(voc_ref, pv_priors.CELL_TEMPERATURE_K)
        if ff_bound > 0.0:
            for ff in ffs:
                if ff > ff_bound * 1.05:
                    penalty += min(4.0, 2.0 * (ff - ff_bound) / ff_bound)
        for thick in by_prop.get("thickness", []):
            if thick > 0.0:
                bl_jsc = pv_metrics.beer_lambert_max_jsc(eg, thick)
                for jsc in jscs:
                    if bl_jsc > 0.0 and jsc > bl_jsc * 1.15:
                        penalty += min(4.0, 1.5 * (jsc - bl_jsc) / bl_jsc)

    for doping_key, dos_key in (("doping_donor", "N_c"), ("doping_acceptor", "N_v")):
        for dop in by_prop.get(doping_key, []):
            for dos in by_prop.get(dos_key, []):
                if dop > dos * 1.2 > 0.0:
                    penalty += min(5.0, 1.5 * math.log10(dop / dos))

    taus = by_prop.get("lifetime", [])
    nts = by_prop.get("N_t", [])
    sigmas = by_prop.get("sigma_n", []) + by_prop.get("sigma_p", []) + by_prop.get("sigma", [])
    v_th = (by_prop.get("v_th") or [1e5])[0]
    if taus and nts and sigmas:
        for sig in sigmas:
            for nt in nts:
                expected_tau = pv_metrics.srh_lifetime(sig, nt, v_th)
                if expected_tau is None or expected_tau <= 0.0:
                    continue
                for tau in taus:
                    if tau > 0.0:
                        dev = abs(math.log10(tau / expected_tau))
                        if dev > 2.0:
                            penalty += min(4.0, 0.8 * (dev - 2.0))

    return penalty


def factor_decode_record(
    record: MeasurementRecord, *, tables: tuple[Any, ...] = (), index: int = -1
) -> FactorDecodeResult:
    """Decode one standalone measurement with strict margin and physical improvement."""
    hyps = build_hypotheses(record, tables=tables)
    if not hyps:
        return FactorDecodeResult(record.node_id, None, 0.0, 0.0, 0.0, index=index)
    raw_h = hyps[0]
    raw_score = _unary_score(raw_h)
    best_h = max(hyps, key=_unary_score)
    margin = _unary_score(best_h) - raw_score
    improves = best_h.log_p_phys > raw_h.log_p_phys
    selected = best_h if (best_h.origin != "raw" and margin >= MIN_MARGIN and improves) else None
    return FactorDecodeResult(
        record_id=record.node_id,
        selected=selected,
        margin=float(margin),
        log_p_before=float(raw_h.log_p_phys),
        log_p_after=float(selected.log_p_phys if selected is not None else raw_h.log_p_phys),
        index=index,
        hypotheses=tuple(hyps),
    )


def _active_coupled_indices(chunk: list[tuple[int, MeasurementRecord]]) -> set[int]:
    """Return positions in ``chunk`` that actually participate in a multi-variable factor."""
    props_present = {canonical_property(rec.property_name, rec.entity, rec.unit) for _, rec in chunk}
    coupled: set[str] = set()
    if {"efficiency", "voc", "jsc", "fill_factor"} <= props_present:
        coupled.update({"efficiency", "voc", "jsc", "fill_factor"})
    if "bandgap" in props_present and (
        props_present & {"voc", "jsc", "efficiency", "fill_factor", "thickness"}
    ):
        coupled.add("bandgap")
        coupled.update(props_present & {"voc", "jsc", "efficiency", "fill_factor", "thickness"})
    if {"doping_donor", "N_c"} <= props_present:
        coupled.update({"doping_donor", "N_c"})
    if {"doping_acceptor", "N_v"} <= props_present:
        coupled.update({"doping_acceptor", "N_v"})
    if "lifetime" in props_present and "N_t" in props_present and (
        props_present & {"sigma", "sigma_n", "sigma_p"}
    ):
        coupled.update({"lifetime", "N_t", "v_th"})
        coupled.update(props_present & {"sigma", "sigma_n", "sigma_p"})
    return {
        pos
        for pos, (_, rec) in enumerate(chunk)
        if canonical_property(rec.property_name, rec.entity, rec.unit) in coupled
    }


def _decode_pv_chunk(chunk: list[tuple[int, MeasurementRecord]]) -> dict[int, FactorDecodeResult]:
    active_pos = _active_coupled_indices(chunk)
    if len(active_pos) < 2:
        return {
            idx: factor_decode_record(rec, index=idx)
            for idx, rec in chunk
        }

    out: dict[int, FactorDecodeResult] = {}
    coupled_chunk: list[tuple[int, MeasurementRecord]] = []
    for pos, (idx, rec) in enumerate(chunk):
        if pos in active_pos:
            coupled_chunk.append((idx, rec))
        else:
            out[idx] = factor_decode_record(rec, index=idx)

    records = [rec for _, rec in coupled_chunk]
    hyps_list = [build_hypotheses(rec) for rec in records]
    raw_combo = [hyps[0] for hyps in hyps_list]
    raw_penalty = _tuple_penalty(records, raw_combo)

    best_combo = list(raw_combo)
    best_score = sum(_unary_score(h) for h in raw_combo) - raw_penalty
    best_penalty = raw_penalty

    for combo in product(*hyps_list):
        combo_list = list(combo)
        pen = _tuple_penalty(records, combo_list)
        score = sum(_unary_score(h) for h in combo_list) - pen
        if score > best_score:
            best_score = score
            best_combo = combo_list
            best_penalty = pen

    for pos, (idx, rec) in enumerate(coupled_chunk):
        cand = best_combo[pos]
        raw_h = raw_combo[pos]
        if cand.origin == "raw":
            out[idx] = FactorDecodeResult(
                record_id=rec.node_id,
                selected=None,
                margin=0.0,
                log_p_before=float(raw_h.log_p_phys),
                log_p_after=float(raw_h.log_p_phys),
                index=idx,
                hypotheses=tuple(hyps_list[pos]),
                corroborated=(raw_penalty == 0.0 and len(coupled_chunk) >= 2),
            )
            continue

        # Marginal contribution of flipping ONLY this variable back to raw.
        reverted = list(best_combo)
        reverted[pos] = raw_h
        reverted_penalty = _tuple_penalty(records, reverted)
        reverted_score = sum(_unary_score(h) for h in reverted) - reverted_penalty
        marginal_gain = best_score - reverted_score
        improves = (cand.log_p_phys > raw_h.log_p_phys) or (best_penalty < reverted_penalty)
        # Never corrupt an already in-bounds bandgap via decimal_drop.
        if canonical_property(rec.property_name, rec.entity, rec.unit) == "bandgap" and raw_h.log_p_phys > 0.0:
            improves = False
        selected = cand if (marginal_gain >= MIN_MARGIN and improves) else None
        out[idx] = FactorDecodeResult(
            record_id=rec.node_id,
            selected=selected,
            margin=float(marginal_gain),
            log_p_before=float(raw_h.log_p_phys),
            log_p_after=float(cand.log_p_phys if selected is not None else raw_h.log_p_phys),
            index=idx,
            hypotheses=tuple(hyps_list[pos]),
            corroborated=(selected is not None and best_penalty <= 0.1),
        )
    return out


def _priority_key(item: tuple[int, MeasurementRecord]) -> tuple[int, int]:
    canon = canonical_property(item[1].property_name, item[1].entity, item[1].unit)
    prio = _COUPLED_PRIORITY.index(canon) if canon in _COUPLED_PRIORITY else len(_COUPLED_PRIORITY)
    return (prio, item[0])


def decode_graph_measurements(
    graph: DocumentGraph, *, max_cluster: int = _MAX_CLUSTER
) -> dict[int, FactorDecodeResult]:
    """Exact max-product decode over all measurements, keyed by measurement index."""
    records = list(graph.measurements or [])
    results: dict[int, FactorDecodeResult] = {}
    groups: dict[tuple[str, int, str | None, str | None], list[tuple[int, MeasurementRecord]]] = {}

    pv_context = _has_pv_context(graph)
    for idx, rec in enumerate(records):
        canon = canonical_property(rec.property_name, rec.entity, rec.unit)
        if not canon or (not pv_context and canon in _CROSS_DOMAIN_PROPS):
            results[idx] = (
                FactorDecodeResult(rec.node_id, None, 0.0, 0.0, 0.0, index=idx)
                if canon
                else factor_decode_record(rec, index=idx)
            )
            continue
        if rec.scenario_id:
            key: tuple[str, int, str | None, str | None] = (
                "",
                rec.page,
                rec.regime,
                rec.scenario_id,
            )
        else:
            key = (rec.entity or "", rec.page, rec.regime, None)
        groups.setdefault(key, []).append((idx, rec))

    cap = max(1, int(max_cluster))
    for items in groups.values():
        ordered = sorted(items, key=_priority_key)
        for start in range(0, len(ordered), cap):
            chunk = ordered[start : start + cap]
            if len(chunk) == 1:
                idx, rec = chunk[0]
                results[idx] = factor_decode_record(rec, index=idx)
            else:
                results.update(_decode_pv_chunk(chunk))

    return results


def apply_factor_decode(graph: DocumentGraph) -> dict[str, Any]:
    """Inherit cell footnotes, decode measurements, and apply only strict-margin winners."""
    inherit_table_footnote_conditions(graph)
    decoded = decode_graph_measurements(graph)
    decisions: list[dict[str, Any]] = []
    for idx, rec in enumerate(graph.measurements or []):
        res = decoded.get(idx)
        if res is None or res.selected is None:
            continue
        winner = res.selected
        old_val, old_unit = rec.value, rec.unit
        rec.invalidate_verification_for_repair()
        rec.hypotheses = list(res.hypotheses)
        si_val, si_unit, dim = pv_units.si_fields(winner.value, winner.unit)
        rec.value = float(winner.value)
        rec.unit = winner.unit
        if si_val is not None:
            rec.si_base_value = float(si_val)
            rec.si_base_unit = si_unit
            rec.dimension = dim
        rec.canonical = f"{rec.value:g} {rec.unit}".strip()
        boost = 0.08 if res.corroborated else 0.04
        rec.confidence = round(min(0.99, max(rec.confidence, 0.85) + boost), 4)
        decisions.append(
            {
                "index": idx,
                "node_id": rec.node_id,
                "property_name": rec.property_name,
                "old_value": old_val,
                "old_unit": old_unit,
                "selected_origin": winner.origin,
                "value": rec.value,
                "unit": rec.unit,
                "margin": round(res.margin, 4),
            }
        )
    summary: dict[str, Any] = {
        "records": len(graph.measurements or []),
        "applied": len(decisions),
        "decisions": decisions,
    }
    graph.metadata["factor_decode"] = summary
    return summary


__all__ = [
    "AM1_5G_W_M2",
    "FactorDecodeResult",
    "MIN_MARGIN",
    "_eta_identity_residual",
    "apply_factor_decode",
    "decode_graph_measurements",
    "factor_decode_record",
]
