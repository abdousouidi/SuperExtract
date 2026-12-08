"""Ranked single-edit repair proposals and bounded deterministic repair application."""

from __future__ import annotations

from ..graph.contracts_v2 import DeviceScenario
from ..graph.model import DocumentGraph, MeasurementRecord
from .pv_repair_rules import (
    RepairProposal,
    chi_eg_swap_proposals,
    doping_exponent_proposals,
    output_inversion_proposals,
    sigma_exponent_proposals,
    thickness_scale_proposals,
    unit_and_sign_proposals,
)
from .pv_units import si_fields


def propose_single_edit_repairs(scenario: DeviceScenario) -> list[RepairProposal]:
    """Return ranked one-parameter repair proposals with full provenance."""
    proposals = [
        *output_inversion_proposals(scenario),
        *thickness_scale_proposals(scenario),
        *sigma_exponent_proposals(scenario),
        *chi_eg_swap_proposals(scenario),
        *doping_exponent_proposals(scenario),
        *unit_and_sign_proposals(scenario),
    ]
    deduped: dict[tuple, RepairProposal] = {}
    for proposal in proposals:
        key = (
            proposal.action,
            proposal.target,
            repr(proposal.proposed_value),
            proposal.layer_name,
            proposal.output_key,
        )
        current = deduped.get(key)
        if current is None or proposal.confidence > current.confidence:
            deduped[key] = proposal
    ordered = sorted(
        deduped.values(),
        key=lambda p: (-p.confidence, p.action, p.target, p.record_ref),
    )
    for index, proposal in enumerate(ordered, start=1):
        proposal.rank = index
    return ordered


def _layer(scenario: DeviceScenario, name: str):
    return next((layer for layer in scenario.layer_stack if layer.name == name), None)


def _find_record(scenario: DeviceScenario, proposal: RepairProposal) -> MeasurementRecord | None:
    if proposal.output_key:
        return scenario.reported_outputs.get(proposal.output_key)
    layer = _layer(scenario, proposal.layer_name)
    if layer is None:
        return None
    return layer.params.get(proposal.param_key)


def _set_value(record: MeasurementRecord, value: float, unit: str | None = None) -> None:
    if value != record.value or (unit is not None and unit != record.unit):
        record.invalidate_verification_for_repair()
    if unit is not None:
        record.unit = unit
    record.value = float(value)
    si_value, si_unit, dimension = si_fields(record.value, record.unit)
    record.si_base_value = si_value
    record.si_base_unit = si_unit
    record.dimension = dimension
    record.canonical = f"{record.value:g} {record.unit}".strip()
    audit = dict(record.repair_audit or {})
    repairs = list(audit.get("repairs") or [])
    audit["repairs"] = repairs
    record.repair_audit = audit


def apply_repair_proposal(scenario: DeviceScenario, proposal: RepairProposal) -> bool:
    """Apply one proposal in place, returning whether a record was mutated."""
    record = _find_record(scenario, proposal)
    if record is None:
        return False
    if proposal.action == "swap":
        layer = _layer(scenario, proposal.layer_name)
        if layer is None:
            return False
        first = layer.params.get(proposal.param_key)
        second = layer.params.get(proposal.secondary_param_key)
        if first is None or second is None:
            return False
        first_value, first_unit = first.value, first.unit
        _set_value(first, second.value, second.unit)
        _set_value(second, first_value, first_unit)
        label = f"swap({proposal.param_key},{proposal.secondary_param_key})"
    else:
        _set_value(record, float(proposal.proposed_value), proposal.unit)
        label = f"{proposal.action}({proposal.target})"
    audit = dict(record.repair_audit or {})
    repairs = list(audit.get("repairs") or [])
    repairs.append(label)
    audit["repairs"] = repairs
    record.repair_audit = audit
    scenario.repairs_applied.append(f"{scenario.scenario_id}:{label}")
    return True


def closed_loop_pv_repair(
    graph: DocumentGraph,
    scenarios: list[DeviceScenario],
    *,
    max_iterations: int = 3,
) -> tuple[list[DeviceScenario], list, list[str]]:
    """Apply only deterministic unit/sign/exponent fixes, then report remaining residuals."""
    from .pv_consistency import check_scenario

    iterations = max(1, min(int(max_iterations), 10))
    all_repairs: list[str] = []
    for _ in range(iterations):
        round_repairs: list[str] = []
        for scenario in scenarios:
            for proposal in propose_single_edit_repairs(scenario):
                if not proposal.auto_apply or proposal.confidence < 0.99:
                    continue
                before = len(scenario.repairs_applied)
                if apply_repair_proposal(scenario, proposal):
                    round_repairs.extend(scenario.repairs_applied[before:])
        if not round_repairs:
            break
        all_repairs.extend(round_repairs)
    residuals = [residual for scenario in scenarios for residual in check_scenario(scenario)]
    for scenario in scenarios:
        scenario.physics_residuals = list(check_scenario(scenario))
    graph.metadata["pv_repair_audit"] = list(all_repairs)
    graph.metadata["pv_residuals"] = [residual.to_dict() for residual in residuals]
    return scenarios, residuals, all_repairs


__all__ = [
    "RepairProposal",
    "apply_repair_proposal",
    "closed_loop_pv_repair",
    "propose_single_edit_repairs",
]
