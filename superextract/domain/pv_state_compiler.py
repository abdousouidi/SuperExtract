"""Compile typed device scenarios from grounded layer, output, interface, and regime evidence."""

from __future__ import annotations

import copy
import re

from ..graph.contracts_v2 import DeviceScenario, InterfaceSpec, LayerSpec
from ..graph.model import DocumentGraph, MeasurementRecord
from ..normalize import convert_to_si_base
from .pv_interfaces import (
    InterfaceContext,
    InterfaceEvidence,
    build_interface_context,
    extract_interface_evidence,
    is_interface_record,
    record_interface_evidence,
)
from .pv_priors import ELEMENTARY_CHARGE, classify_role, role_order
from .pv_regimes import (
    build_regime_map,
    parse_stack_notation,
    regime_rank,
    table_caption_regime,
)
from .pv_tables import table_layer_records, table_output_records
from .pv_units import (
    GENERIC_ENTITIES,
    clean_name,
    norm,
    normalise_property,
    output_key,
    output_score,
)

_SCENARIO_REGIMES = ("SWEEP_GRID", "OPTIMIZED", "LITERATURE_REF")


def _headings(graph: DocumentGraph) -> set[str]:
    return {
        norm(node.text.lstrip("#").strip())
        for node in graph.nodes
        if node.kind == "heading" and node.text.strip()
    }


def _layer_name(record: MeasurementRecord, headings: set[str]) -> str | None:
    """Return a usable layer label, rejecting output labels and section headings."""
    entity = clean_name(record.entity)
    if not entity:
        return None
    key = norm(entity)
    if key in headings or key in GENERIC_ENTITIES:
        return None
    if output_key(entity) is not None:
        return None
    return entity


def _collect_records(
    graph: DocumentGraph, regime_map: dict[str, str]
) -> list[MeasurementRecord]:
    """Merge graph measurements with table topology, preferring grounded graph records."""
    records: dict[tuple, MeasurementRecord] = {}
    for record in graph.measurements:
        node_regime = regime_map.get(record.node_id)
        if record.regime is None and node_regime:
            record.regime = node_regime
        key = (
            record.node_id,
            norm(record.entity),
            norm(record.property_name),
            round(float(record.value), 12),
            norm(record.unit),
        )
        records.setdefault(key, record)
    for table in graph.tables:
        regime = regime_map.get(table.node_id) or table_caption_regime(table)
        for record in [*table_layer_records(table, regime), *table_output_records(table, regime)]:
            key = (
                record.node_id,
                norm(record.entity),
                norm(record.property_name),
                round(float(record.value), 12),
                norm(record.unit),
            )
            records.setdefault(key, record)
    return list(records.values())


def _bandgap_ev(record: MeasurementRecord) -> float | None:
    if record.si_base_unit == "J" and record.si_base_value is not None:
        return float(record.si_base_value) / ELEMENTARY_CHARGE
    if norm(record.unit) == "ev":
        return float(record.value)
    conv = convert_to_si_base(record.value, record.unit)
    return float(conv[0]) / ELEMENTARY_CHARGE if conv is not None and conv[1] == "J" else None


def _thickness_m(record: MeasurementRecord | None) -> float | None:
    if record is None:
        return None
    if record.si_base_unit == "m" and record.si_base_value is not None:
        return float(record.si_base_value)
    conv = convert_to_si_base(record.value, record.unit)
    return float(conv[0]) if conv is not None and conv[1] == "m" else None


def _doping_m3(record: MeasurementRecord | None) -> float:
    if record is None:
        return 0.0
    if record.si_base_unit == "m⁻³" and record.si_base_value is not None:
        return float(record.si_base_value)
    conv = convert_to_si_base(record.value, record.unit)
    return float(conv[0]) if conv is not None and conv[1] == "m⁻³" else 0.0


def _select_outputs(records: list[MeasurementRecord]) -> dict[str, MeasurementRecord]:
    outputs: dict[str, MeasurementRecord] = {}
    scores: dict[str, int] = {}
    for record in records:
        key = output_key(f"{record.property_name or ''} {record.entity or ''}")
        if key is None:
            continue
        score = output_score(key, f"{record.property_name or ''} {record.entity or ''}")
        if key not in outputs or score > scores.get(key, -1):
            outputs[key] = record
            scores[key] = score
    return outputs


def _build_layer_map(
    records: list[MeasurementRecord],
    headings: set[str],
    ctx: InterfaceContext | None = None,
) -> dict[str, dict[str, MeasurementRecord]]:
    layers: dict[str, dict[str, MeasurementRecord]] = {}
    display: dict[str, str] = {}
    for record in records:
        name = _layer_name(record, headings)
        if name is None:
            continue
        prop = normalise_property(
            record.property_name, dimension=record.dimension, unit=record.unit
        )
        if prop is None or is_interface_record(record, prop, ctx):
            continue
        key = norm(name)
        display.setdefault(key, name)
        layers.setdefault(key, {}).setdefault(prop, record)
    return _merge_aliases(layers, display)


def _merge_aliases(
    layers: dict[str, dict[str, MeasurementRecord]],
    display: dict[str, str],
) -> dict[str, dict[str, MeasurementRecord]]:
    """Merge prefix aliases such as ``TiO2`` and ``TiO2 electron transport layer``."""
    merged: dict[str, dict[str, MeasurementRecord]] = {}
    for key in sorted(layers, key=lambda k: (-len(norm(display[k])), norm(display[k]))):
        words = norm(display[key]).split()
        canonical = None
        for existing in merged:
            existing_words = norm(existing).split()
            shorter, longer = (
                (words, existing_words) if len(words) <= len(existing_words) else (existing_words, words)
            )
            if not shorter or longer[: len(shorter)] != shorter:
                continue
            if norm(" ".join(shorter)) in {"absorber", "layer", "film", "device"}:
                continue
            canonical = existing
            break
        if canonical is None:
            merged[display[key]] = dict(layers[key])
            continue
        for prop, record in layers[key].items():
            merged[canonical].setdefault(prop, record)
    return merged


def _lookup(
    layers: dict[str, dict[str, MeasurementRecord]], name: str
) -> dict[str, MeasurementRecord] | None:
    if name in layers:
        return layers[name]
    target = norm(name)
    for key, params in layers.items():
        if norm(key) == target:
            return params
    return None


def _match_token(token: str, names: list[str]) -> str | None:
    token_norm = norm(token)
    if not token_norm:
        return None
    for name in names:
        name_norm = norm(name)
        if token_norm == name_norm or token_norm in name_norm or name_norm in token_norm:
            return name
    return None


def _absorber_index(
    ordered: list[tuple[str, dict[str, MeasurementRecord]]],
    roles: list[str],
) -> int | None:
    explicit = next((i for i, role in enumerate(roles) if role == "ABSORBER"), None)
    if explicit is not None:
        return explicit
    interior = list(range(1, len(ordered) - 1)) or list(range(len(ordered)))
    candidates: list[tuple[float, float, int]] = []
    for i in interior:
        params = ordered[i][1]
        gap = _bandgap_ev(params["bandgap"]) if "bandgap" in params else None
        if gap is None or not 0.5 <= gap <= 2.5:
            continue
        thickness = _thickness_m(params.get("thickness")) or 0.0
        candidates.append((-thickness, gap, i))
    if candidates:
        return min(candidates)[2]
    return None


def _infer_roles(
    ordered: list[tuple[str, dict[str, MeasurementRecord]]],
    explicit: bool,
) -> list[tuple[str, str, dict[str, MeasurementRecord]]]:
    """Assign functional roles from wording, doping, bandgap, and contact position."""
    roles = [
        classify_role(
            name,
            " ".join(
                f"{record.entity or ''} {record.property_name or ''}"
                for record in params.values()
            ),
        )
        for name, params in ordered
    ]
    absorber_idx = _absorber_index(ordered, roles)
    if absorber_idx is not None:
        roles[absorber_idx] = "ABSORBER"
    for index, (_, params) in enumerate(ordered):
        if index == absorber_idx or roles[index] != "UNKNOWN":
            continue
        na = _doping_m3(params.get("doping_acceptor"))
        nd = _doping_m3(params.get("doping_donor"))
        generic = _doping_m3(params.get("doping"))
        if na == 0.0 and nd == 0.0:
            na = nd = generic
        if nd > 0.0 and nd > na * 10.0:
            roles[index] = "ETL"
        elif na > 0.0 and na > nd * 10.0:
            roles[index] = "HTL"
    if absorber_idx is not None:
        absorber_gap = (
            _bandgap_ev(ordered[absorber_idx][1]["bandgap"])
            if "bandgap" in ordered[absorber_idx][1]
            else 0.0
        ) or 0.0
        front = [i for i in range(absorber_idx) if roles[i] == "UNKNOWN"]
        if front:
            widest = max(
                front,
                key=lambda i: (
                    _bandgap_ev(ordered[i][1]["bandgap"])
                    if "bandgap" in ordered[i][1]
                    else 0.0
                ),
            )
            widest_gap = (
                _bandgap_ev(ordered[widest][1]["bandgap"])
                if "bandgap" in ordered[widest][1]
                else 0.0
            ) or 0.0
            if widest_gap > absorber_gap + 0.3:
                roles[widest] = "ETL"
    for index, (_, params) in enumerate(ordered):
        if roles[index] != "UNKNOWN":
            continue
        if params and set(params) <= {"work_function"}:
            roles[index] = "CONTACT"
    if explicit and ordered:
        if roles[0] == "UNKNOWN":
            roles[0] = "FRONT_CONTACT"
        if roles[-1] == "UNKNOWN":
            roles[-1] = "BACK_CONTACT"
    return [(name, roles[index], params) for index, (name, params) in enumerate(ordered)]


def _build_stack(
    ordered: list[tuple[str, str, dict[str, MeasurementRecord]]],
    explicit: bool,
) -> list[LayerSpec]:
    stack: list[LayerSpec] = []
    for index, (name, role, params) in enumerate(ordered):
        stack.append(LayerSpec(name=name, role=role, order_idx=index, params=dict(params)))
    if not explicit:
        stack.sort(key=lambda layer: (role_order(layer.role), layer.order_idx))
        for index, layer in enumerate(stack):
            layer.order_idx = index
    return stack


def _resolve_pair(
    pair: tuple[str, str], stack: list[LayerSpec]
) -> tuple[str, str] | None:
    names = [layer.name for layer in stack]
    left = _match_token(pair[0], names)
    right = _match_token(pair[1], names)
    if left is None or right is None:
        role_map = {"etl": "ETL", "absorber": "ABSORBER", "htl": "HTL"}
        left = next((l.name for l in stack if l.role == role_map.get(norm(pair[0]))), None)
        right = next((l.name for l in stack if l.role == role_map.get(norm(pair[1]))), None)
    if (left is None or right is None) and len(stack) > 1:
        label = norm(" ".join(pair))
        match = re.search(r"\b(?:idl|interface)\s*(\d+)\b", label)
        if match:
            index = int(match.group(1)) - 1
            if 0 <= index < len(stack) - 1:
                left, right = stack[index].name, stack[index + 1].name
    if left is None or right is None or left == right:
        return None
    order = {layer.name: layer.order_idx for layer in stack}
    return (left, right) if order[left] <= order[right] else (right, left)


def _build_interfaces(
    evidence: list[InterfaceEvidence],
    stack: list[LayerSpec],
    regime: str,
) -> list[InterfaceSpec]:
    interfaces: dict[tuple[str, str], InterfaceSpec] = {}
    for item in evidence:
        if item.regime != regime:
            continue
        pair = _resolve_pair((item.left, item.right), stack)
        if pair is None:
            continue
        spec = interfaces.setdefault(pair, InterfaceSpec(left_layer=pair[0], right_layer=pair[1]))
        for prop, record in item.params.items():
            spec.params.setdefault(prop, record)
    return list(interfaces.values())


def _ensure_interfaces(
    stack: list[LayerSpec], interfaces: list[InterfaceSpec]
) -> list[InterfaceSpec]:
    """Guarantee one typed interface between every adjacent pair, in stack order."""
    by_pair = {(item.left_layer, item.right_layer): item for item in interfaces}
    ordered: list[InterfaceSpec] = []
    for left, right in zip(stack, stack[1:]):
        ordered.append(
            by_pair.get((left.name, right.name))
            or InterfaceSpec(left_layer=left.name, right_layer=right.name)
        )
    return ordered


def _group_by_node(records: list[MeasurementRecord]) -> list[list[MeasurementRecord]]:
    groups: dict[tuple[str, int], list[MeasurementRecord]] = {}
    for record in records:
        key = (record.node_id, int(record.start or 0) if record.source == "table_cell" else 0)
        groups.setdefault(key, []).append(record)
    return [groups[key] for key in sorted(groups)]


def _baseline_structure(
    baseline_layers: dict[str, dict[str, MeasurementRecord]],
    explicit_tokens: tuple[str, ...] | None,
) -> list[tuple[str, str, dict[str, MeasurementRecord]]]:
    if explicit_tokens:
        measured = list(baseline_layers)
        ordered = []
        for token in explicit_tokens:
            match = _match_token(token, measured)
            params = _lookup(baseline_layers, match) if match else None
            ordered.append((token, dict(params or {})))
        return _infer_roles(ordered, explicit=True)
    ordered = [(name, params) for name, params in baseline_layers.items()]
    return _infer_roles(ordered, explicit=False)


def _scenario_id(regime: str, index: int) -> str:
    if regime == "SWEEP_GRID":
        return f"S_{index + 1}"
    if regime == "OPTIMIZED":
        return "S_*" if index == 0 else f"S_*_{index + 1}"
    if regime == "LITERATURE_REF":
        return "S_lit" if index == 0 else f"S_lit_{index + 1}"
    return "S_0"


def _differential_stack(
    baseline: list[LayerSpec], group_params: dict[str, dict[str, MeasurementRecord]]
) -> list[LayerSpec]:
    stack: list[LayerSpec] = []
    for layer in baseline:
        params = copy.deepcopy(layer.params)
        params.update(copy.deepcopy(_lookup(group_params, layer.name) or {}))
        stack.append(
            LayerSpec(name=layer.name, role=layer.role, order_idx=layer.order_idx, params=params)
        )
    return stack


def _differential_interfaces(
    baseline: list[InterfaceSpec],
    evidence: list[InterfaceEvidence],
    stack: list[LayerSpec],
    regime: str,
) -> list[InterfaceSpec]:
    measured = _build_interfaces(evidence, stack, regime)
    by_pair = {(item.left_layer, item.right_layer): item for item in measured}
    interfaces: list[InterfaceSpec] = []
    for iface in baseline:
        params = copy.deepcopy(iface.params)
        extra = by_pair.get((iface.left_layer, iface.right_layer))
        if extra is not None:
            params.update(copy.deepcopy(extra.params))
        interfaces.append(
            InterfaceSpec(
                left_layer=iface.left_layer, right_layer=iface.right_layer, params=params
            )
        )
    return interfaces


def compile_pv_scenarios(graph: DocumentGraph) -> list[DeviceScenario]:
    """Compile baseline, sweep, optimized, and literature scenarios without cross-contamination."""
    headings = _headings(graph)
    regime_map = build_regime_map(graph)
    records = _collect_records(graph, regime_map)
    if not records:
        return []
    stack_notation = parse_stack_notation(graph)
    explicit_tokens = stack_notation.tokens if stack_notation is not None else None
    ctx = build_interface_context(graph, records, explicit_tokens)

    params_by_regime: dict[str, list[MeasurementRecord]] = {}
    outputs_by_regime: dict[str, list[MeasurementRecord]] = {}
    for record in records:
        regime = record.regime or "BASELINE"
        prop = normalise_property(
            record.property_name, dimension=record.dimension, unit=record.unit
        )
        combined = f"{record.property_name or ''} {record.entity or ''}"
        if is_interface_record(record, prop, ctx):
            continue
        if output_key(combined) is not None and prop != "thickness":
            outputs_by_regime.setdefault(regime, []).append(record)
        elif prop is not None:
            params_by_regime.setdefault(regime, []).append(record)

    baseline_layers = _build_layer_map(params_by_regime.get("BASELINE", []), headings, ctx)
    baseline_outputs = _select_outputs(outputs_by_regime.get("BASELINE", []))
    if not baseline_layers and not baseline_outputs and not stack_notation:
        return []

    baseline_structure = _baseline_structure(baseline_layers, explicit_tokens)
    baseline_stack = _build_stack(baseline_structure, explicit=explicit_tokens is not None)
    interface_evidence = [
        *record_interface_evidence(records, ctx, regime_map),
        *extract_interface_evidence(graph, regime_map),
    ]
    baseline_interfaces = _ensure_interfaces(
        baseline_stack, _build_interfaces(interface_evidence, baseline_stack, "BASELINE")
    )

    scenarios: list[DeviceScenario] = [
        DeviceScenario(
            scenario_id="S_0",
            parent_id=None,
            regime="BASELINE",
            layer_stack=baseline_stack,
            interfaces=baseline_interfaces,
            reported_outputs=baseline_outputs,
        )
    ]

    for regime in _SCENARIO_REGIMES:
        regime_records = params_by_regime.get(regime, [])
        regime_outputs = outputs_by_regime.get(regime, [])
        if not regime_records and not regime_outputs:
            continue
        source = regime_outputs if regime == "LITERATURE_REF" else [*regime_records, *regime_outputs]
        for index, group in enumerate(_group_by_node(source)):
            group_params = _build_layer_map([r for r in group if r in regime_records], headings, ctx)
            group_outputs = _select_outputs([r for r in group if r in regime_outputs])
            if regime == "LITERATURE_REF":
                # A literature row is a quoted result, not a device: keep it
                # stackless even when the paper prints stack notation elsewhere.
                lit_tokens = explicit_tokens if group_params else None
                structure = _baseline_structure(group_params, lit_tokens)
                stack = _build_stack(structure, explicit=lit_tokens is not None)
                interfaces = _ensure_interfaces(
                    stack, _build_interfaces(interface_evidence, stack, regime)
                )
                parent = None
            else:
                stack = _differential_stack(baseline_stack, group_params)
                interfaces = _differential_interfaces(
                    baseline_interfaces, interface_evidence, stack, regime
                )
                parent = "S_0"
            scenarios.append(
                DeviceScenario(
                    scenario_id=_scenario_id(regime, index),
                    parent_id=parent,
                    regime=regime,
                    layer_stack=stack,
                    interfaces=interfaces,
                    reported_outputs=group_outputs,
                )
            )

    for scenario in scenarios:
        for layer in scenario.layer_stack:
            for record in layer.params.values():
                record.scenario_id = scenario.scenario_id
                record.regime = scenario.regime
        for iface in scenario.interfaces:
            for record in iface.params.values():
                record.scenario_id = scenario.scenario_id
                record.regime = scenario.regime
        for record in scenario.reported_outputs.values():
            record.scenario_id = scenario.scenario_id
            record.regime = scenario.regime

    scenarios.sort(
        key=lambda s: (0 if s.regime == "BASELINE" else 1, regime_rank(s.regime), s.scenario_id)
    )
    graph.device_scenarios = scenarios
    return scenarios


__all__ = ["compile_pv_scenarios"]
