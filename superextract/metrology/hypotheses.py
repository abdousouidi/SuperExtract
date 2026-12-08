"""Bounded structural hypothesis lattice for metrology corruptions (Phase 4.2).

CPU-only, no heavy deps: every hypothesis is a typed transform of the extracted
raw span and carries an auditable ``origin`` string.  Per-candidate scoring
(``log_p_geo`` and ``log_p_phys``) evaluates each candidate's own converted value
in the exact unit expected by ``pv_priors.PARAM_BOUNDS``.
"""

from __future__ import annotations

import math
import re
from typing import TYPE_CHECKING, Any

from ..domain import pv_priors, pv_units
from ..graph.contracts_v2 import Exponents, ValueHypothesis
from ..graph.model import MeasurementRecord
from ..metrology import units as unit_api
from ..utils.geometry import bbox_containment as _bbox_containment

if TYPE_CHECKING:
    from ..graph.model import DocumentGraph

K = 5
_RAW = "raw"
_EXP = "exponent_collapse"
_DROP = "decimal_drop"
_SIGN = "sign_flip"
_SCALE = "unit_scale"
_OCR_VISUAL = "ocr_visual"
_VECTOR_PLOT = "vector_plot"

_PROPERTY_ALIASES: dict[str, str] = {
    "eta": "efficiency",
    "pce": "efficiency",
    "efficiency": "efficiency",
    "power conversion efficiency": "efficiency",
    "champion efficiency": "efficiency",
    "ff": "fill_factor",
    "fill_factor": "fill_factor",
    "fill factor": "fill_factor",
    "voc": "voc",
    "v_oc": "voc",
    "open-circuit voltage": "voc",
    "open circuit voltage": "voc",
    "jsc": "jsc",
    "j_sc": "jsc",
    "short-circuit current density": "jsc",
    "short circuit current density": "jsc",
    "eg": "bandgap",
    "e_g": "bandgap",
    "bandgap": "bandgap",
    "band gap": "bandgap",
    "energy_gap": "bandgap",
    "chi": "electron_affinity",
    "electron_affinity": "electron_affinity",
    "electron affinity": "electron_affinity",
    "phi": "work_function",
    "phi_m": "work_function",
    "work_function": "work_function",
    "work function": "work_function",
    "eps": "dielectric_constant",
    "eps_r": "dielectric_constant",
    "dielectric_constant": "dielectric_constant",
    "permittivity": "dielectric_constant",
    "doping": "doping_donor",
    "n_d": "doping_donor",
    "nd": "doping_donor",
    "doping_donor": "doping_donor",
    "donor_density": "doping_donor",
    "electron_density": "doping_donor",
    "n_a": "doping_acceptor",
    "na": "doping_acceptor",
    "doping_acceptor": "doping_acceptor",
    "acceptor_density": "doping_acceptor",
    "hole_density": "doping_acceptor",
    "n_c": "N_c",
    "nc": "N_c",
    "n_v": "N_v",
    "nv": "N_v",
    "n_t": "N_t",
    "nt": "N_t",
    "defect_density": "N_t",
    "trap_density": "N_t",
    "n_it": "N_it",
    "nit": "N_it",
    "interface_defect_density": "N_it",
    "sigma_n": "sigma_n",
    "capture_cross_section_n": "sigma_n",
    "sigma_p": "sigma_p",
    "capture_cross_section_p": "sigma_p",
    "sigma": "sigma",
    "capture_cross_section": "sigma",
    "mu": "mobility",
    "mobility": "mobility",
    "mu_n": "mobility_electron",
    "mobility_electron": "mobility_electron",
    "mu_p": "mobility_hole",
    "mobility_hole": "mobility_hole",
    "tau": "lifetime",
    "lifetime": "lifetime",
    "carrier_lifetime": "lifetime",
    "thickness": "thickness",
    "layer_thickness": "thickness",
    "v_th": "v_th",
    "thermal_velocity": "v_th",
}

_POSITIVE_STRICT = frozenset(
    {
        "efficiency",
        "fill_factor",
        "voc",
        "jsc",
        "bandgap",
        "thickness",
        "sigma",
        "sigma_n",
        "sigma_p",
        "N_c",
        "N_v",
        "N_t",
        "N_it",
        "mobility",
        "mobility_electron",
        "mobility_hole",
        "lifetime",
        "v_th",
        "dielectric_constant",
        "work_function",
    }
)

_NON_NEGATIVE_STRICT = frozenset(
    {
        "doping",
        "doping_donor",
        "doping_acceptor",
        "electron_affinity",
    }
)

_DOPING_PROPS = frozenset({"doping", "doping_donor", "doping_acceptor"})

_PREFIX_SLIPS: tuple[tuple[str, str], ...] = (
    ("mV", "V"),
    ("V", "mV"),
    ("nm", "µm"),
    ("µm", "nm"),
    ("µm", "cm"),
    ("cm", "µm"),
    ("mA/cm^2", "A/cm^2"),
    ("A/cm^2", "mA/cm^2"),
    ("mA/cm²", "A/cm²"),
    ("A/cm²", "mA/cm²"),
    ("u", "µ"),
    ("µ", "u"),
)

_COLLAPSE_10_RE = re.compile(r"(?<![\d.])10([+\-\u2212]?\d{1,2})(?!\d)")
_COLLAPSE_MUL_RE = re.compile(
    r"(?<![\d.])(\d+(?:[.,]\d+)?)\s*[×x·*]\s*10\s*\^?\s*([+\-\u2212]?\d{1,2})(?!\d)"
)


_PROSE_PHRASE_ALIASES: tuple[tuple[str, str], ...] = (
    ("power conversion efficiency", "efficiency"),
    ("open-circuit voltage", "voc"),
    ("open circuit voltage", "voc"),
    ("short-circuit current density", "jsc"),
    ("short circuit current density", "jsc"),
    ("fill factor", "fill_factor"),
    ("electron affinity", "electron_affinity"),
    ("work function", "work_function"),
    ("dielectric constant", "dielectric_constant"),
    ("donor density", "doping_donor"),
    ("acceptor density", "doping_acceptor"),
    ("defect density", "N_t"),
    ("trap density", "N_t"),
    ("capture cross section", "sigma"),
    ("capture cross-section", "sigma"),
    ("carrier lifetime", "lifetime"),
    ("electron mobility", "mobility_electron"),
    ("hole mobility", "mobility_hole"),
    ("layer thickness", "thickness"),
    ("bandgap", "bandgap"),
    ("band gap", "bandgap"),
)


def _dim_compatible(canon: str, unit_dim: Exponents | None) -> bool:
    if unit_dim is None:
        return True
    expected = pv_priors.PROPERTY_SI_DIM.get(canon)
    return expected is None or tuple(expected) == tuple(unit_dim)


def _match_canonical_in_text(text: str, unit_dim: Exponents | None) -> str:
    exact = _PROPERTY_ALIASES.get(text)
    if exact and _dim_compatible(exact, unit_dim):
        return exact
    best_pos = -1
    best_canon = ""
    for phrase, canon in _PROSE_PHRASE_ALIASES:
        pos = text.rfind(phrase)
        if pos > best_pos and _dim_compatible(canon, unit_dim):
            best_pos, best_canon = pos, canon
    m_sig = list(re.finditer(r"(?:\bsigma\b|σ)", text))
    if m_sig and m_sig[-1].start() > best_pos and _dim_compatible("sigma", unit_dim):
        best_pos, best_canon = m_sig[-1].start(), "sigma"
    for sym_re, sym_canon in (
        (r"\b(?:voc|v_oc)\b", "voc"),
        (r"\b(?:jsc|j_sc)\b", "jsc"),
        (r"\bpce\b", "efficiency"),
        (r"\bff\b", "fill_factor"),
    ):
        matches = list(re.finditer(sym_re, text))
        if matches and matches[-1].start() > best_pos and _dim_compatible(sym_canon, unit_dim):
            best_pos, best_canon = matches[-1].start(), sym_canon
    return best_canon


def canonical_property(
    name: str | None, entity: str | None = None, unit: str | None = None
) -> str:
    """Map property aliases and prose PV phrases to ``pv_priors.PARAM_BOUNDS`` keys."""
    key = " ".join(str(name or "").strip().lower().split())
    if not key:
        return ""
    unit_dim = (0, 0, 0, 0, 0, 0, 0) if unit else None
    if unit and unit.strip().lower() not in {"1", "a.u."}:
        parsed = unit_api.parse_compound_unit(_normalize_unit_text(unit))
        if parsed is None:
            return ""
        unit_dim = parsed.exponents
    matched = _match_canonical_in_text(key, unit_dim)
    if matched:
        return matched
    if entity:
        combined = " ".join(f"{entity} {key}".strip().lower().split())
        return _match_canonical_in_text(combined, unit_dim)
    return ""


def _normalize_unit_text(unit: str) -> str:
    return (
        str(unit or "")
        .strip()
        .replace("^2", "²")
        .replace("^3", "³")
        .replace("^-1", "⁻¹")
        .replace("^-2", "⁻²")
        .replace("^-3", "⁻³")
    )


def _to_si(value: float, unit: str) -> tuple[float | None, str | None, str | None]:
    """Convert ``(value, unit)`` to SI base units via ``pv_units.si_fields``."""
    try:
        return pv_units.si_fields(float(value), str(unit or ""))
    except Exception:
        return None, None, None


def _parse_exponents(unit: str) -> Exponents:
    """Return the 7-int SI exponent tuple ``(L, M, T, I, Θ, N, J)`` for ``unit``."""
    norm = _normalize_unit_text(unit)
    try:
        parsed = unit_api.parse_compound_unit(norm)
        if parsed is not None:
            exp = tuple(int(v) for v in parsed.exponents)
            if len(exp) == 7:
                return (exp[0], exp[1], exp[2], exp[3], exp[4], exp[5], exp[6])
    except Exception:
        pass
    return (0, 0, 0, 0, 0, 0, 0)


def value_in_prior_unit(value: float, unit: str, canon_prop: str) -> float | None:
    """Convert ``(value, unit)`` into the exact unit used by ``pv_priors.PARAM_BOUNDS``."""
    try:
        val = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(val):
        return None
    u = str(unit or "").strip()
    u_low = u.lower()
    if canon_prop in {"bandgap", "electron_affinity", "work_function"}:
        if u_low == "ev" or not u:
            return val
        si_val, si_unit, _ = _to_si(val, u)
        if si_val is not None and si_unit == "J":
            return float(si_val) / pv_priors.ELEMENTARY_CHARGE
        return None
    if canon_prop in {"efficiency", "fill_factor"}:
        if u == "%":
            return val / 100.0
        if u_low in {"", "1", "a.u."}:
            return val
        return None
    if canon_prop == "voc":
        if u_low == "v" or not u:
            return val
        if u_low == "mv":
            return val / 1000.0
        si_val, si_unit, _ = _to_si(val, u)
        return float(si_val) if si_val is not None and si_unit == "V" else None
    if canon_prop == "jsc":
        si_val, si_unit, dim = _to_si(val, u or "A/m²")
        if si_val is not None and (dim == "current_density" or si_unit in {"A·m⁻²", "A/m²"}):
            return float(si_val)
        return None
    if canon_prop == "dielectric_constant":
        return val
    si_val, _si_unit, _dim = _to_si(val, u)
    return float(si_val) if si_val is not None else val


def log_p_geo(record: MeasurementRecord, origin: str, value: float, unit: str) -> float:
    """Geometric log-likelihood of one candidate hypothesis (higher is better)."""
    verified = bool(
        getattr(record, "verified_by_ocr", None) is True
        or getattr(record, "verification_status", "") == "verified"
    )
    if origin == _RAW:
        return 0.0
    if origin == _VECTOR_PLOT:
        cost = 0.20
    elif origin == _OCR_VISUAL:
        cost = 0.25 if getattr(record, "verification_status", "") == "mismatch" else 0.55
    elif origin == _SCALE:
        # Prefix slips on compound/length units (mA/cm^2 <-> A/cm^2, nm <-> um)
        # are cheaper than a 3-digit decimal drop, whereas V <-> mV keeps a
        # slightly higher prior so 112 V -> 1.12 V (decimal_drop) beats 112 mV.
        cost = 0.76 if {record.unit.strip().lower(), unit.strip().lower()} == {"v", "mv"} else 0.62
    else:
        denom = max(abs(float(record.value)), 1e-30)
        numer = max(abs(float(value)), 1e-30)
        cost = 0.50 + 0.10 * min(6.0, abs(math.log10(numer / denom)))
    if verified:
        cost += 2.5
    return -cost


def log_p_phys(
    record: MeasurementRecord,
    value: float,
    unit: str,
    si_dim: Exponents | None = None,
) -> float:
    """Physical log-likelihood evaluated on the candidate's own converted value/dim."""
    canon = canonical_property(record.property_name, record.entity, unit)
    if not canon:
        return 0.0

    score = 0.5
    expected_dim = pv_priors.PROPERTY_SI_DIM.get(canon)
    cand_dim = si_dim if si_dim is not None else _parse_exponents(unit)
    if expected_dim is not None and any(cand_dim):
        if tuple(cand_dim) == tuple(expected_dim):
            score += 0.6
        else:
            score -= 2.2

    pv_val = value_in_prior_unit(value, unit, canon)
    if pv_val is None:
        return score - 3.5

    if canon in _POSITIVE_STRICT and pv_val <= 0.0:
        return score - 12.0
    if canon in _NON_NEGATIVE_STRICT and pv_val < 0.0:
        return score - 12.0

    bounds = pv_priors.PARAM_BOUNDS.get(canon)
    if bounds is not None:
        lo, hi = bounds
        if (lo > 0.0 and pv_val < lo) or pv_val > hi:
            pen = pv_priors.prior_penalty(pv_val, canon, role=record.entity)
            score -= 1.8 + 2.5 * pen

    if canon in _DOPING_PROPS and 0.0 < pv_val < 1e14:
        # Intrinsic/vacuum doping (< 1e8 cm^-3) strongly indicates an exponent collapse
        # like "1017 cm^-3" (1.017e9 m^-3) vs real "1e17 cm^-3" (1e23 m^-3).
        score -= 1.8 + 0.5 * math.log10(1e14 / pv_val)

    return score


def _exponent_collapse_values(text: str) -> list[float]:
    """Recover collapsed superscript powers (``1017``, ``10−14``, ``1.5 × 1016``)."""
    out: list[float] = []
    raw_text = str(text or "")
    for match in _COLLAPSE_MUL_RE.finditer(raw_text):
        exp = int(match.group(2).replace("\u2212", "-"))
        if exp == 0 or abs(exp) > 35:
            continue
        mant = float(match.group(1).replace(",", "."))
        try:
            val = mant * (10.0**exp)
        except OverflowError:
            continue
        if math.isfinite(val):
            out.append(val)
    for match in _COLLAPSE_10_RE.finditer(raw_text):
        exp = int(match.group(1).replace("\u2212", "-"))
        if exp == 0 or abs(exp) > 35:
            continue
        try:
            val = float(f"1e{exp}")
        except (ValueError, OverflowError):
            continue
        if math.isfinite(val):
            out.append(val)
    deduped: list[float] = []
    for val in out:
        if val != 0.0 and not any(abs(val - prev) <= 1e-9 * max(1.0, abs(val)) for prev in deduped):
            deduped.append(val)
    return deduped[:2]


def _sign_flip_values(record: MeasurementRecord) -> list[float]:
    """Generate value sign flips and scientific exponent-sign flips (``1e15 -> 1e-15``)."""
    val = float(record.value)
    if val == 0.0 or not math.isfinite(val):
        return []
    out: list[float] = [-val]
    abs_val = abs(val)
    if abs_val > 0.0:
        log_v = math.log10(abs_val)
        if abs(log_v) >= 5.0:
            exp = int(round(log_v))
            mant = val / (10.0**exp)
            if 0.1 <= abs(mant) < 10.0:
                flipped = mant * (10.0 ** (-exp))
                if math.isfinite(flipped) and flipped != 0.0:
                    out.append(flipped)
    return out


def _decimal_drop_values(record: MeasurementRecord) -> list[float]:
    val = float(record.value)
    if val <= 0.0 or not math.isfinite(val):
        return []
    return [val / 10.0, val / 100.0, val / 1000.0]


def _unit_scale_values(record: MeasurementRecord) -> list[tuple[float, str]]:
    """Propose dimension-preserving SI prefix-slip candidates keeping the numeric value."""
    unit = str(record.unit or "").strip()
    if not unit:
        return []
    orig_dim = _parse_exponents(unit)
    out: list[tuple[float, str]] = []
    seen: set[str] = {unit}
    for src, dst in _PREFIX_SLIPS:
        if src.lower() == unit.lower() and dst not in seen:
            dst_dim = _parse_exponents(dst)
            if not any(orig_dim) or dst_dim == orig_dim:
                seen.add(dst)
                out.append((float(record.value), dst))
    return out[:2]


def build_hypotheses(
    record: MeasurementRecord, *, tables: tuple[Any, ...] = ()
) -> list[ValueHypothesis]:
    """Return up to ``K`` typed hypotheses with ``raw`` first and top-scoring alternatives."""
    raw_unit = str(record.unit or "")
    raw_dim = _parse_exponents(raw_unit)
    raw_hyp = ValueHypothesis(
        value=float(record.value),
        unit=raw_unit,
        si_dim=raw_dim,
        origin=_RAW,
        log_p_geo=log_p_geo(record, _RAW, float(record.value), raw_unit),
        log_p_phys=log_p_phys(record, float(record.value), raw_unit, raw_dim),
        raw_text=str(record.raw or "").strip(),
    )

    raw_candidates: list[tuple[str, float, str, str]] = []
    default_raw = str(record.raw or "").strip()
    for val in _exponent_collapse_values(record.raw or ""):
        raw_candidates.append((_EXP, val, raw_unit, default_raw))
    for val in _decimal_drop_values(record):
        raw_candidates.append((_DROP, val, raw_unit, default_raw))
    for val in _sign_flip_values(record):
        raw_candidates.append((_SIGN, val, raw_unit, default_raw))
    for val, alt_unit in _unit_scale_values(record):
        raw_candidates.append((_SCALE, val, alt_unit, default_raw))
    for existing_h in getattr(record, "hypotheses", None) or ():
        h_origin = getattr(existing_h, "origin", "")
        if h_origin in {_OCR_VISUAL, _VECTOR_PLOT}:
            raw_candidates.append(
                (
                    h_origin,
                    float(existing_h.value),
                    str(existing_h.unit or raw_unit),
                    str(existing_h.raw_text or record.raw or "").strip(),
                )
            )

    seen: set[tuple[str, str, str]] = {(_RAW, f"{float(record.value):.12g}", raw_unit)}
    scored_alts: list[ValueHypothesis] = []
    for origin, val, unit, cand_raw_text in raw_candidates:
        if not math.isfinite(val):
            continue
        key = (origin, f"{float(val):.12g}", unit)
        if key in seen:
            continue
        seen.add(key)
        dim = _parse_exponents(unit)
        scored_alts.append(
            ValueHypothesis(
                value=float(val),
                unit=unit,
                si_dim=dim,
                origin=origin,
                log_p_geo=log_p_geo(record, origin, val, unit),
                log_p_phys=log_p_phys(record, val, unit, dim),
                raw_text=cand_raw_text,
            )
        )

    scored_alts.sort(key=lambda h: -(h.log_p_geo + h.log_p_phys))
    return [raw_hyp, *scored_alts[: max(0, K - 1)]]


def inherit_table_footnote_conditions(graph: DocumentGraph) -> None:
    """Persist each table-cell measurement's own bound footnote text onto ``record.condition``."""
    node_text_by_id = {n.node_id: " ".join(str(n.text or "").split()) for n in graph.nodes or []}
    notes_by_cell_id: dict[str, list[str]] = {}
    for edge in graph.edges or []:
        if edge.relation == "annotated_by" and ":r" in edge.source_id:
            txt = node_text_by_id.get(edge.target_id, "")
            if txt:
                notes_by_cell_id.setdefault(edge.source_id, []).append(txt)

    for table in graph.tables or []:
        cell_by_rc = {
            (cell.row, cell.col): cell
            for cell in getattr(table, "cells", []) or []
        }
        cell_notes: dict[tuple[int, int], list[str]] = {}
        for edge in table.metadata.get("footnote_edges") or []:
            row, col = edge.get("row"), edge.get("col")
            if row is None or col is None:
                continue
            rc = (int(row), int(col))
            text = str(edge.get("text") or "").strip()
            if text:
                cell_notes.setdefault(rc, []).append(text)

        for rc, cell in cell_by_rc.items():
            for cid in cell.metadata.get("cell_id") or []:
                for txt in notes_by_cell_id.get(cid, ()):
                    if txt not in cell_notes.get(rc, ()):
                        cell_notes.setdefault(rc, []).append(txt)

        if not cell_notes:
            continue

        for rec in graph.measurements or []:
            if rec.source != "table_cell":
                continue
            matched_notes: list[str] = []
            for (row, col), texts in cell_notes.items():
                cid = f"{table.node_id}:r{row}c{col}"
                cell = cell_by_rc.get((row, col))
                direct = rec.node_id == cid
                same_table_bbox = (
                    rec.page == table.page
                    and rec.bbox is not None
                    and cell is not None
                    and cell.bbox is not None
                    and _bbox_containment(rec.bbox, cell.bbox) >= 0.5
                    and (not rec.node_id or rec.node_id in {table.node_id, cid})
                )
                if direct or same_table_bbox:
                    for txt in texts:
                        if txt not in matched_notes:
                            matched_notes.append(txt)
            if matched_notes:
                existing = [p.strip() for p in str(rec.condition or "").split(";") if p.strip()]
                for txt in matched_notes:
                    if txt not in existing:
                        existing.append(txt)
                rec.condition = "; ".join(existing)


__all__ = [
    "K",
    "build_hypotheses",
    "canonical_property",
    "inherit_table_footnote_conditions",
    "log_p_geo",
    "log_p_phys",
    "value_in_prior_unit",
]
