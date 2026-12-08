"""Ranked one-parameter repair rules for device scenarios."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from typing import Any

from ..graph.contracts_v2 import DeviceScenario, LayerSpec
from ..graph.model import MeasurementRecord
from .pv_metrics import (
    area_m2,
    band_offsets,
    bandgap_ev,
    beer_lambert_max_jsc,
    current_density_a_m2,
    expected_efficiency,
    fraction,
    thickness_m,
    voltage_v,
)
from .pv_priors import ELEMENTARY_CHARGE

_STRICTLY_POSITIVE = frozenset(
    {
        "thickness",
        "bandgap",
        "electron_affinity",
        "work_function",
        "dielectric_constant",
        "mobility",
        "mobility_electron",
        "mobility_hole",
        "doping",
        "doping_acceptor",
        "doping_donor",
        "N_c",
        "N_v",
        "N_t",
        "v_th",
        "sigma",
        "sigma_n",
        "sigma_p",
        "N_it",
        "lifetime",
    }
)
_DENSITY_KEYS = frozenset({"doping", "doping_acceptor", "doping_donor", "N_c", "N_v", "N_t"})
_SIGMA_KEYS = frozenset({"sigma", "sigma_n", "sigma_p"})


@dataclass
class RepairProposal:
    """One ranked, provenance-carrying single-parameter repair proposal."""

    rank: int
    action: str
    target: str
    record_ref: str
    current_value: Any
    proposed_value: Any
    unit: str
    reason: str
    confidence: float
    provenance: dict[str, Any] = field(default_factory=dict)
    layer_name: str = ""
    param_key: str = ""
    secondary_param_key: str = ""
    output_key: str = ""
    factor: float = 1.0
    auto_apply: bool = False

    def to_dict(self) -> dict[str, Any]:
        """Serialize this proposal to a JSON-compatible dictionary."""
        return asdict(self)


def record_ref(scenario: DeviceScenario, record: MeasurementRecord, label: str) -> str:
    return f"{scenario.scenario_id}:{label}:{record.node_id or 'record'}"


def provenance(record: MeasurementRecord, scenario: DeviceScenario) -> dict[str, Any]:
    return {
        "scenario_id": scenario.scenario_id,
        "node_id": record.node_id,
        "page": record.page,
        "bbox": list(record.bbox) if record.bbox is not None else None,
        "raw": record.raw,
        "unit": record.unit,
        "source": record.source,
        "entity": record.entity,
        "property_name": record.property_name,
    }


def absorber(scenario: DeviceScenario) -> LayerSpec | None:
    absorbers = [layer for layer in scenario.layer_stack if layer.role == "ABSORBER"]
    if absorbers:
        return absorbers[0]
    candidates: list[tuple[float, LayerSpec]] = []
    for layer in scenario.layer_stack:
        record = layer.params.get("bandgap")
        if record is None:
            continue
        gap = bandgap_ev(record)
        if gap is not None and 0.5 <= gap <= 2.5:
            candidates.append((gap, layer))
    return min(candidates, key=lambda item: item[0])[1] if candidates else None


def alignment_score(stack: list[LayerSpec]) -> float:
    score = 0.0
    for left, right in zip(stack, stack[1:]):
        lchi, leg = left.params.get("electron_affinity"), left.params.get("bandgap")
        rchi, reg = right.params.get("electron_affinity"), right.params.get("bandgap")
        if not all((lchi, leg, rchi, reg)):
            continue
        values = [bandgap_ev(leg), bandgap_ev(reg)]
        chis = []
        for record in (lchi, rchi):
            chi = record.si_base_value
            if record.unit.strip().lower() == "ev":
                chis.append(float(record.value))
            elif chi is not None:
                chis.append(float(chi) / ELEMENTARY_CHARGE)
            else:
                chis.append(None)
        if any(value is None for value in values + chis):
            continue
        d_ec, d_ev = band_offsets(chis[0], values[0], chis[1], values[1])
        score += max(0.0, abs(d_ec) - 1.5) + max(0.0, abs(d_ev) - 1.5)
    return score


def output_inversion_proposals(scenario: DeviceScenario) -> list[RepairProposal]:
    records = scenario.reported_outputs
    if not all(key in records for key in ("voc", "jsc", "fill_factor", "efficiency")):
        return []
    voc_rec, jsc_rec, ff_rec, eta_rec = (
        records["voc"],
        records["jsc"],
        records["fill_factor"],
        records["efficiency"],
    )
    voc, jsc, ff, eta = (
        voltage_v(voc_rec),
        current_density_a_m2(jsc_rec),
        fraction(ff_rec),
        fraction(eta_rec),
    )
    if None in (voc, jsc, ff, eta) or min(voc, jsc, ff, eta) <= 0.0:
        return []
    expected = expected_efficiency(voc, jsc, ff)
    if abs(eta - expected) / max(eta, 1e-9) <= 0.03:
        return []
    implied = {
        "voc": eta * 1000.0 / (jsc * ff),
        "jsc": eta * 1000.0 / (voc * ff),
        "fill_factor": eta * 1000.0 / (voc * jsc),
        "efficiency": expected,
    }
    current = {"voc": voc, "jsc": jsc, "fill_factor": ff, "efficiency": eta}
    bounds = {
        "voc": (0.2, 2.0),
        "jsc": (1.0, 600.0),
        "fill_factor": (0.3, 0.98),
        "efficiency": (0.01, 0.5),
    }
    proposals: list[RepairProposal] = []
    for key, record in (
        ("voc", voc_rec),
        ("jsc", jsc_rec),
        ("fill_factor", ff_rec),
        ("efficiency", eta_rec),
    ):
        proposed = implied[key]
        if proposed <= 0.0 or not math.isfinite(proposed):
            continue
        ratio = proposed / current[key]
        if ratio <= 0.0:
            continue
        log_ratio = math.log10(ratio)
        decade = round(log_ratio)
        exact = abs(log_ratio - decade) < 0.08 and decade != 0
        lo, hi = bounds[key]
        plausible = lo <= proposed <= hi
        confidence = 0.99 if exact and plausible else (0.85 if plausible else 0.45)
        if not plausible:
            confidence *= 0.5
        display = proposed
        if record.unit.strip() == "%":
            display = proposed * 100.0
        elif key == "jsc" and "ma" in record.unit.lower():
            display = proposed / 10.0
        proposals.append(
            RepairProposal(
                rank=0,
                action="scale" if exact else "set_value",
                target=key,
                record_ref=record_ref(scenario, record, key),
                current_value=record.value,
                proposed_value=display,
                unit=record.unit,
                reason=(
                    f"{key} decimal/digit inversion: other three outputs imply "
                    f"{proposed:.6g} {record.unit}".strip()
                ),
                confidence=confidence,
                provenance=provenance(record, scenario),
                output_key=key,
                factor=10.0**decade if exact else ratio,
            )
        )
    return proposals


def thickness_scale_proposals(scenario: DeviceScenario) -> list[RepairProposal]:
    layer = absorber(scenario)
    if layer is None:
        return []
    thickness_rec = layer.params.get("thickness")
    gap_rec = layer.params.get("bandgap")
    jsc_rec = scenario.reported_outputs.get("jsc")
    if thickness_rec is None or gap_rec is None or jsc_rec is None:
        return []
    thickness = thickness_m(thickness_rec)
    gap = bandgap_ev(gap_rec)
    jsc = current_density_a_m2(jsc_rec)
    if thickness is None or gap is None or jsc is None or thickness <= 0.0:
        return []
    if jsc <= beer_lambert_max_jsc(gap, thickness) * 1.2:
        return []
    for exponent in range(1, 10):
        factor = 10.0**exponent
        if jsc <= beer_lambert_max_jsc(gap, thickness * factor) * 1.2:
            return [
                RepairProposal(
                    rank=0,
                    action="scale",
                    target="thickness",
                    record_ref=record_ref(scenario, thickness_rec, "thickness"),
                    current_value=thickness_rec.value,
                    proposed_value=thickness_rec.value * factor,
                    unit=thickness_rec.unit,
                    reason=(
                        f"Beer-Lambert absorption cannot support Jsc={jsc:.1f} A/m^2 "
                        f"at d={thickness:g} m; scale thickness by {factor:g}."
                    ),
                    confidence=0.98,
                    provenance=provenance(thickness_rec, scenario),
                    layer_name=layer.name,
                    param_key="thickness",
                    factor=factor,
                )
            ]
    return []


def sigma_exponent_proposals(scenario: DeviceScenario) -> list[RepairProposal]:
    proposals: list[RepairProposal] = []
    for layer in scenario.layer_stack:
        for key in _SIGMA_KEYS:
            record = layer.params.get(key)
            if record is None:
                continue
            value = area_m2(record)
            if value is None or value <= 1e-14:
                continue
            exponent = round(math.log10(abs(record.value))) if record.value > 0 else 0
            factor = 10.0 ** (-2 * exponent) if exponent > 0 else 1e-30
            proposals.append(
                RepairProposal(
                    rank=0,
                    action="negate_exponent",
                    target=key,
                    record_ref=record_ref(scenario, record, key),
                    current_value=record.value,
                    proposed_value=record.value * factor,
                    unit=record.unit,
                    reason=(
                        f"capture cross-section {record.value:g} {record.unit} is "
                        f"outside the physical range; exponent sign is flipped."
                    ),
                    confidence=1.0,
                    provenance=provenance(record, scenario),
                    layer_name=layer.name,
                    param_key=key,
                    factor=factor,
                    auto_apply=True,
                )
            )
    return proposals


def chi_eg_swap_proposals(scenario: DeviceScenario) -> list[RepairProposal]:
    base_score = alignment_score(scenario.layer_stack)
    if base_score <= 0.0:
        return []
    proposals: list[RepairProposal] = []
    for index, layer in enumerate(scenario.layer_stack):
        chi_rec, gap_rec = layer.params.get("electron_affinity"), layer.params.get("bandgap")
        if chi_rec is None or gap_rec is None:
            continue
        swapped = list(scenario.layer_stack)
        params = dict(layer.params)
        params["electron_affinity"], params["bandgap"] = gap_rec, chi_rec
        swapped[index] = LayerSpec(
            name=layer.name, role=layer.role, order_idx=layer.order_idx, params=params
        )
        if alignment_score(swapped) + 0.2 < base_score:
            proposals.append(
                RepairProposal(
                    rank=0,
                    action="swap",
                    target=layer.name,
                    record_ref=record_ref(scenario, chi_rec, "electron_affinity"),
                    current_value={
                        "electron_affinity": chi_rec.value,
                        "bandgap": gap_rec.value,
                    },
                    proposed_value={
                        "electron_affinity": gap_rec.value,
                        "bandgap": chi_rec.value,
                    },
                    unit="eV",
                    reason="Anderson alignment exceeds 1.5 eV; chi and Eg appear swapped.",
                    confidence=0.97,
                    provenance={
                        "scenario_id": scenario.scenario_id,
                        "records": [provenance(chi_rec, scenario), provenance(gap_rec, scenario)],
                    },
                    layer_name=layer.name,
                    param_key="electron_affinity",
                    secondary_param_key="bandgap",
                )
            )
    return proposals


def doping_exponent_proposals(scenario: DeviceScenario) -> list[RepairProposal]:
    proposals: list[RepairProposal] = []
    for layer in scenario.layer_stack:
        for key in _DENSITY_KEYS:
            record = layer.params.get(key)
            if record is None:
                continue
            text = str(record.value)
            if text.endswith(".0"):
                text = text[:-2]
            if not text.isdigit() or not text.startswith("10") or len(text) < 3:
                continue
            collapsed = int(text)
            if not 1000 <= collapsed <= 9999:
                continue
            exponent = int(text[2:])
            proposals.append(
                RepairProposal(
                    rank=0,
                    action="fix_exponent",
                    target=key,
                    record_ref=record_ref(scenario, record, key),
                    current_value=record.value,
                    proposed_value=float(10**exponent),
                    unit=record.unit,
                    reason=(
                        f"exponent collapse in {key}: {text} should be 10^{exponent} "
                        f"{record.unit}."
                    ),
                    confidence=1.0,
                    provenance=provenance(record, scenario),
                    layer_name=layer.name,
                    param_key=key,
                    auto_apply=True,
                )
            )
    return proposals


def unit_and_sign_proposals(scenario: DeviceScenario) -> list[RepairProposal]:
    proposals: list[RepairProposal] = []
    voc = scenario.reported_outputs.get("voc")
    if voc is not None and voc.unit.strip().lower() == "mv":
        proposals.append(
            RepairProposal(
                rank=0,
                action="unit",
                target="voc",
                record_ref=record_ref(scenario, voc, "voc"),
                current_value=voc.value,
                proposed_value=voc.value / 1000.0,
                unit="V",
                reason="deterministic unit conversion mV -> V",
                confidence=1.0,
                provenance=provenance(voc, scenario),
                output_key="voc",
                factor=1e-3,
                auto_apply=True,
            )
        )
    for layer in scenario.layer_stack:
        for key, record in layer.params.items():
            if key not in _STRICTLY_POSITIVE or record.value >= 0.0:
                continue
            proposals.append(
                RepairProposal(
                    rank=0,
                    action="abs",
                    target=key,
                    record_ref=record_ref(scenario, record, key),
                    current_value=record.value,
                    proposed_value=abs(record.value),
                    unit=record.unit,
                    reason=f"strictly positive {key} has a negative sign",
                    confidence=1.0,
                    provenance=provenance(record, scenario),
                    layer_name=layer.name,
                    param_key=key,
                    auto_apply=True,
                )
            )
    return proposals


__all__ = [
    "RepairProposal",
    "absorber",
    "alignment_score",
    "chi_eg_swap_proposals",
    "doping_exponent_proposals",
    "output_inversion_proposals",
    "provenance",
    "record_ref",
    "sigma_exponent_proposals",
    "thickness_scale_proposals",
    "unit_and_sign_proposals",
]
