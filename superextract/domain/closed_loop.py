"""Bounded closed-loop physics -> re-decode tie-in (Phase 4.3).

Orchestrates up to ``max_rounds = 2`` strictly monotonic iterations combining
targeted single-bbox visual verification (via ``verifier.py`` on exact
``PhysicsResidual.involved_records``), Phase 4 factor-graph decoding, and
Phase 1 audited deterministic repairs (zero clamping).  Commits a round ONLY
when total scenario residuals strictly decrease; otherwise restores a complete
snapshot including ``factor_decode`` / ``physics_factor_decode`` metadata.
"""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

from ..graph.contracts_v2 import DeviceScenario, PhysicsResidual
from ..graph.model import DocumentGraph, MeasurementRecord
from ..metrology.factor_decoder import apply_factor_decode
from .pv_consistency import check_scenario
from .pv_repairs import apply_repair_proposal, propose_single_edit_repairs
from .pv_state_compiler import compile_pv_scenarios

_SEVERITY_WEIGHT = {"error": 100.0, "warning": 10.0, "info": 1.0}


def _collect_records(
    graph: DocumentGraph, scenarios: list[DeviceScenario]
) -> list[MeasurementRecord]:
    seen: dict[int, MeasurementRecord] = {}
    for rec in graph.measurements or []:
        seen[id(rec)] = rec
    for scenario in scenarios:
        for rec in scenario.reported_outputs.values():
            seen[id(rec)] = rec
        for layer in scenario.layer_stack:
            for rec in layer.params.values():
                seen[id(rec)] = rec
    return list(seen.values())


def _snapshot_records(records: list[MeasurementRecord]) -> list[tuple[Any, ...]]:
    return [
        (
            rec,
            rec.value,
            rec.unit,
            rec.si_base_value,
            rec.si_base_unit,
            rec.dimension,
            rec.canonical,
            rec.confidence,
            rec.verified_by_ocr,
            rec.verification_status,
            list(rec.hypotheses),
            rec.condition,
            copy.deepcopy(rec.repair_audit),
        )
        for rec in records
    ]


def _restore_records(snapshot: list[tuple[Any, ...]]) -> None:
    for (
        rec,
        value,
        unit,
        si_val,
        si_unit,
        dim,
        canonical,
        conf,
        v_ocr,
        v_status,
        hyps,
        cond,
        audit,
    ) in snapshot:
        rec.value = value
        rec.unit = unit
        rec.si_base_value = si_val
        rec.si_base_unit = si_unit
        rec.dimension = dim
        rec.canonical = canonical
        rec.confidence = conf
        rec.verified_by_ocr = v_ocr
        rec.verification_status = v_status
        rec.hypotheses = hyps
        rec.condition = cond
        rec.repair_audit = audit


def _scenario_residuals(scenarios: list[DeviceScenario]) -> list[PhysicsResidual]:
    residuals: list[PhysicsResidual] = []
    for scenario in scenarios:
        found = list(check_scenario(scenario))
        scenario.physics_residuals = found
        residuals.extend(found)
    return residuals


def _residual_score(residuals: list[PhysicsResidual]) -> tuple[int, float]:
    weight = sum(
        _SEVERITY_WEIGHT.get(r.severity, 1.0) + abs(float(getattr(r, "residual", 0.0) or 0.0))
        for r in residuals
    )
    return (len(residuals), round(weight, 6))


def _resolve_residual_records(
    graph: DocumentGraph,
    scenarios: list[DeviceScenario],
    residuals: list[PhysicsResidual],
) -> list[MeasurementRecord]:
    """Resolve ``PhysicsResidual.involved_records`` to exact measurement objects."""
    ref_map: dict[str, MeasurementRecord] = {}
    for scenario in scenarios:
        for key, rec in scenario.reported_outputs.items():
            ref_map[f"{scenario.scenario_id}:output:{key}:{rec.node_id or 'record'}"] = rec
        for layer in scenario.layer_stack:
            for key, rec in layer.params.items():
                ref_map[f"{scenario.scenario_id}:{layer.name}:{key}:{rec.node_id or 'record'}"] = rec

    resolved: dict[int, MeasurementRecord] = {}
    for res in residuals:
        for ref in getattr(res, "involved_records", ()) or ():
            rec = ref_map.get(ref)
            if rec is None:
                node_part = ref.split(":")[-1]
                for gm in graph.measurements or []:
                    if gm.node_id and gm.node_id == node_part:
                        resolved[id(gm)] = gm
                continue
            resolved[id(rec)] = rec
            for gm in graph.measurements or []:
                if (
                    gm is not rec
                    and gm.node_id == rec.node_id
                    and gm.page == rec.page
                    and gm.bbox == rec.bbox
                    and gm.raw == rec.raw
                ):
                    resolved[id(gm)] = gm
    return [
        rec
        for rec in resolved.values()
        if rec.bbox is not None and rec.page >= 1
    ]


def _targeted_reverify(
    graph: DocumentGraph,
    scenarios: list[DeviceScenario],
    residuals: list[PhysicsResidual],
    pdf_path: Any,
    *,
    ocr_cache: dict[tuple[int, tuple[float, float, float, float]], str] | None = None,
) -> int:
    if not pdf_path or not residuals:
        return 0
    path = Path(str(pdf_path))
    if not path.is_file() or path.suffix.lower() != ".pdf":
        return 0
    targets = _resolve_residual_records(graph, scenarios, residuals)
    if not targets:
        return 0
    from ..metrology.verifier import calibrate_and_verify_graph

    sub = DocumentGraph(
        source_path=str(path),
        backend=graph.backend,
        nodes=list(graph.nodes),
        measurements=targets,
        page_summaries=list(graph.page_summaries),
    )
    calibrate_and_verify_graph(
        sub,
        pdf_path=str(path),
        verify_numbers="all",
        emit_ocr_hypotheses=True,
        ocr_cache=ocr_cache,
    )
    stats = sub.metadata.get("verification_stats") or {}
    return int(stats.get("checked", 0))


def closed_loop_pv_repair(
    graph: DocumentGraph,
    scenarios: list[DeviceScenario] | None = None,
    *,
    pdf_path: Any = None,
    max_rounds: int = 2,
    use_factor_decode: bool = True,
) -> tuple[list[DeviceScenario], list[PhysicsResidual], list[dict[str, Any]]]:
    """Run up to ``max_rounds`` (max 2) strictly monotonic physics->re-decode rounds."""
    current = list(scenarios) if scenarios is not None else compile_pv_scenarios(graph)
    recompile = scenarios is None
    residuals = _scenario_residuals(current)
    score_before = _residual_score(residuals)
    audit: list[dict[str, Any]] = []
    ocr_cache: dict[tuple[int, tuple[float, float, float, float]], str] = {}
    cap = max(1, min(int(max_rounds), 2))

    for round_no in range(1, cap + 1):
        if round_no >= 2 and not residuals:
            break
        rec_snapshot = _snapshot_records(_collect_records(graph, current))
        scen_snapshot = copy.deepcopy(current)
        prev_fd = copy.deepcopy(graph.metadata.get("factor_decode"))
        prev_pfd = copy.deepcopy(graph.metadata.get("physics_factor_decode"))

        # 1. Targeted visual verification on exact residual records BEFORE decoding.
        reverified = _targeted_reverify(
            graph, current, residuals, pdf_path, ocr_cache=ocr_cache
        )

        # 2. Factor decode + scenario recompile/update + audited Phase 1 proposals.
        fd_summary = (
            apply_factor_decode(graph)
            if (use_factor_decode and graph.measurements)
            else {"records": len(graph.measurements or []), "applied": 0, "decisions": []}
        )
        if fd_summary.get("applied") and graph.metadata.get("schema_binder"):
            from ..metrology.schema_engine import bind_graph
            bind_graph(graph, mode=graph.metadata["schema_binder"]["mode"])
        candidate = (
            compile_pv_scenarios(graph)
            if (recompile and graph.measurements)
            else copy.deepcopy(current)
        )
        auto_applied = 0
        for scenario in candidate:
            for proposal in propose_single_edit_repairs(scenario):
                if proposal.auto_apply and proposal.confidence >= 0.99:
                    if apply_repair_proposal(scenario, proposal):
                        auto_applied += 1

        cand_residuals = _scenario_residuals(candidate)
        if pdf_path and (fd_summary.get("applied", 0) or auto_applied) and cand_residuals:
            reverified += _targeted_reverify(
                graph, candidate, cand_residuals, pdf_path, ocr_cache=ocr_cache
            )
            cand_residuals = _scenario_residuals(candidate)

        score_after = _residual_score(cand_residuals)
        committed = score_after < score_before

        audit.append(
            {
                "round": round_no,
                "residual_before": score_before[0],
                "residual_after": score_after[0],
                "weight_before": score_before[1],
                "weight_after": score_after[1],
                "factor_applied": int(fd_summary.get("applied", 0)),
                "auto_repairs": auto_applied,
                "targeted_reverify_checked": reverified,
                "committed": committed,
                "rolled_back": not committed,
            }
        )
        if committed:
            current = candidate
            residuals = cand_residuals
            score_before = score_after
        else:
            _restore_records(rec_snapshot)
            if fd_summary.get("applied") and graph.metadata.get("schema_binder"):
                from ..metrology.schema_engine import bind_graph
                bind_graph(graph, mode=graph.metadata["schema_binder"]["mode"])
            current = scen_snapshot
            residuals = _scenario_residuals(current)
            if prev_fd is not None:
                graph.metadata["factor_decode"] = prev_fd
            else:
                graph.metadata["factor_decode"] = {
                    "records": len(graph.measurements or []),
                    "applied": 0,
                    "decisions": [],
                    "rolled_back": True,
                }
            if prev_pfd is not None:
                graph.metadata["physics_factor_decode"] = prev_pfd
            elif use_factor_decode:
                graph.metadata["physics_factor_decode"] = dict(graph.metadata["factor_decode"])
            break

    graph.metadata["closed_loop_audit"] = audit
    graph.metadata["pv_residuals"] = [r.to_dict() for r in residuals]
    graph.metadata["pv_repair_audit"] = [
        f"round_{e['round']}:committed={e['committed']}" for e in audit
    ]
    return current, residuals, audit


__all__ = ["closed_loop_pv_repair"]
