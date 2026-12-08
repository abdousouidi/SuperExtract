"""Phase 1 tests: device-scenario compilation, physics checks, and SCAPS export."""

from __future__ import annotations

import copy
import json
import re
import time
from pathlib import Path

import pytest

from superextract.cli import _serialize_result
from superextract.domain import (
    PARAM_BOUNDS,
    PROPERTY_SI_DIM,
    PROPERTY_UNITS,
    RepairProposal,
    check_scenario,
    compile_pv_scenarios,
    eta_sq,
    export_scenarios,
    ideal_fill_factor,
    jsc_sq_ma,
    propose_single_edit_repairs,
    scaps_structure_errors,
    scenario_completeness,
    scenario_to_scaps,
    voc_sq,
)
from superextract.graph import (
    DeviceScenario,
    DocumentGraph,
    GraphNode,
    InterfaceSpec,
    LayerSpec,
    MeasurementRecord,
    TableNode,
)
from superextract.domain.pv_units import si_fields
from superextract.domain.pv_repairs import closed_loop_pv_repair
from superextract.metrology import extract_graph_measurements
from superextract.pipeline import Pipeline

_PROSE = (
    "The perovskite absorber has a bandgap of 1.55 eV and a thickness of 500 nm.",
    "The SnO2 electron transport layer is 30 nm thick. "
    "The Spiro-OMeTAD hole transport layer has a thickness of 120 nm.",
    "The device achieved a power conversion efficiency of 22.5%, an open-circuit "
    "voltage of 1.12 V, a short-circuit current density of 24.8 mA/cm2, "
    "and a fill factor of 81%.",
)

_REGIME_PROSE = (
    "The perovskite absorber has a bandgap of 1.55 eV and a thickness of 500 nm.",
    "The SnO2 electron transport layer is 30 nm thick. "
    "The Spiro-OMeTAD hole transport layer has a thickness of 120 nm.",
    "The baseline device achieved a power conversion efficiency of 20.0%, an "
    "open-circuit voltage of 1.10 V, a short-circuit current density of "
    "23.0 mA/cm2, and a fill factor of 79%.",
    "In the sweep series, the perovskite absorber thickness is 600 nm. The sweep "
    "device achieved a power conversion efficiency of 21.0%, an open-circuit "
    "voltage of 1.11 V, a short-circuit current density of 23.5 mA/cm2, and a "
    "fill factor of 80%.",
    "The optimized champion device achieved a power conversion efficiency of "
    "22.5%, an open-circuit voltage of 1.12 V, a short-circuit current density "
    "of 24.8 mA/cm2, and a fill factor of 81%.",
    "A literature comparison reported a power conversion efficiency of 19.0%, an "
    "open-circuit voltage of 1.05 V, a short-circuit current density of "
    "22.0 mA/cm2, and a fill factor of 78%.",
)


def _graph_from_texts(texts: tuple[str, ...] | list[str]) -> DocumentGraph:
    graph = DocumentGraph(source_path="synthetic.pdf")
    graph.nodes = [
        GraphNode(
            node_id=f"n{index}",
            kind="paragraph",
            page=1,
            text=text,
            bbox=(0.0, 0.0, 612.0, 792.0),
        )
        for index, text in enumerate(texts)
    ]
    extract_graph_measurements(graph)
    return graph


def _prose_graph() -> DocumentGraph:
    return _graph_from_texts(_PROSE)


def _layer(scenario: DeviceScenario, role: str) -> LayerSpec:
    return next(layer for layer in scenario.layer_stack if layer.role == role)


def _rec(value: float, unit: str, entity: str, prop: str) -> MeasurementRecord:
    si_value, si_unit, dimension = si_fields(float(value), unit)
    return MeasurementRecord(
        raw=f"{value:g} {unit}".strip(),
        value=float(value),
        unit=unit,
        canonical=f"{value:g} {unit}".strip(),
        page=1,
        bbox=(0.0, 0.0, 1.0, 1.0),
        node_id="manual",
        entity=entity,
        property_name=prop,
        si_base_value=si_value,
        si_base_unit=si_unit,
        dimension=dimension,
        source="prose",
    )


def _manual_scenario() -> DeviceScenario:
    """A fully measured five-layer stack for exporter tests."""
    front = LayerSpec(
        name="FTO",
        role="FRONT_CONTACT",
        order_idx=0,
        params={"work_function": _rec(4.4, "eV", "FTO", "work_function")},
    )
    etl = LayerSpec(
        name="TiO2",
        role="ETL",
        order_idx=1,
        params={
            "thickness": _rec(30, "nm", "TiO2", "thickness"),
            "bandgap": _rec(3.2, "eV", "TiO2", "bandgap"),
            "electron_affinity": _rec(4.0, "eV", "TiO2", "electron_affinity"),
            "dielectric_constant": _rec(9.0, "1", "TiO2", "dielectric_constant"),
            "mobility_electron": _rec(1e-3, "m²/V·s", "TiO2", "mobility_electron"),
            "mobility_hole": _rec(1e-4, "m²/V·s", "TiO2", "mobility_hole"),
            "doping": _rec(1e24, "m⁻³", "TiO2", "doping"),
            "N_c": _rec(2.2e25, "m⁻³", "TiO2", "N_c"),
            "N_v": _rec(1.8e25, "m⁻³", "TiO2", "N_v"),
            "v_th": _rec(1e5, "m/s", "TiO2", "v_th"),
            "N_t": _rec(1e20, "m⁻³", "TiO2", "N_t"),
            "sigma_n": _rec(1e-19, "m²", "TiO2", "sigma_n"),
            "sigma_p": _rec(1e-20, "m²", "TiO2", "sigma_p"),
        },
    )
    absorber = LayerSpec(
        name="MAPbI3",
        role="ABSORBER",
        order_idx=2,
        params={
            "thickness": _rec(500, "nm", "MAPbI3", "thickness"),
            "bandgap": _rec(1.55, "eV", "MAPbI3", "bandgap"),
            "electron_affinity": _rec(4.0, "eV", "MAPbI3", "electron_affinity"),
            "dielectric_constant": _rec(10.0, "1", "MAPbI3", "dielectric_constant"),
            "mobility_electron": _rec(1e-2, "m²/V·s", "MAPbI3", "mobility_electron"),
            "mobility_hole": _rec(1e-2, "m²/V·s", "MAPbI3", "mobility_hole"),
            "doping": _rec(1e22, "m⁻³", "MAPbI3", "doping"),
        },
    )
    htl = LayerSpec(
        name="Spiro",
        role="HTL",
        order_idx=3,
        params={
            "thickness": _rec(120, "nm", "Spiro", "thickness"),
            "bandgap": _rec(3.0, "eV", "Spiro", "bandgap"),
            "electron_affinity": _rec(2.0, "eV", "Spiro", "electron_affinity"),
            "dielectric_constant": _rec(3.0, "1", "Spiro", "dielectric_constant"),
            "mobility_electron": _rec(1e-4, "m²/V·s", "Spiro", "mobility_electron"),
            "mobility_hole": _rec(1e-3, "m²/V·s", "Spiro", "mobility_hole"),
            "doping": _rec(1e24, "m⁻³", "Spiro", "doping"),
        },
    )
    back = LayerSpec(
        name="Au",
        role="BACK_CONTACT",
        order_idx=4,
        params={"work_function": _rec(5.1, "eV", "Au", "work_function")},
    )
    return DeviceScenario(
        scenario_id="S_0",
        parent_id=None,
        regime="BASELINE",
        layer_stack=[front, etl, absorber, htl, back],
        interfaces=[
            InterfaceSpec(
                left_layer="TiO2",
                right_layer="MAPbI3",
                params={
                    "N_it": _rec(1e16, "m⁻²", "TiO2/MAPbI3", "N_it"),
                    "sigma": _rec(1e-19, "m²", "TiO2/MAPbI3", "sigma"),
                },
            )
        ],
        reported_outputs={
            "efficiency": _rec(22.5, "%", "device", "efficiency"),
            "voc": _rec(1.12, "V", "device", "voc"),
            "jsc": _rec(24.8, "mA/cm²", "device", "jsc"),
            "fill_factor": _rec(81.0, "%", "device", "fill_factor"),
        },
    )


def _f1(expected: set[str], actual: set[str]) -> float:
    if not expected and not actual:
        return 1.0
    true_positive = len(expected & actual)
    precision = true_positive / len(actual) if actual else 0.0
    recall = true_positive / len(expected) if expected else 0.0
    return 2 * precision * recall / (precision + recall) if precision + recall else 0.0


def test_compile_scenarios_from_prose() -> None:
    graph = _prose_graph()
    scenarios = compile_pv_scenarios(graph)

    assert len(scenarios) == 1
    scenario = scenarios[0]
    assert scenario.scenario_id == "S_0"
    assert scenario.regime == "BASELINE"
    assert [layer.role for layer in scenario.layer_stack] == ["ETL", "ABSORBER", "HTL"]
    assert [layer.order_idx for layer in scenario.layer_stack] == [0, 1, 2]
    assert [iface.left_layer for iface in scenario.interfaces] == [
        scenario.layer_stack[0].name,
        scenario.layer_stack[1].name,
    ]

    absorber = _layer(scenario, "ABSORBER")
    assert absorber.params["thickness"].si_base_value == pytest.approx(5e-7)
    assert absorber.params["bandgap"].unit == "eV"
    assert scenario.reported_outputs["voc"].value == pytest.approx(1.12)
    assert scenario.reported_outputs["jsc"].value == pytest.approx(24.8)
    assert scenario.reported_outputs["fill_factor"].value == pytest.approx(81.0)
    assert scenario.reported_outputs["efficiency"].value == pytest.approx(22.5)

    assert graph.device_scenarios == scenarios
    for record in scenario.reported_outputs.values():
        assert record.scenario_id == "S_0"
        assert record.regime == "BASELINE"


def test_compile_scenarios_from_table_topology() -> None:
    graph = DocumentGraph(source_path="table.pdf")
    graph.nodes = [
        GraphNode(node_id="t0", kind="table", page=1, text="| layer |", bbox=(0.0, 0.0, 1.0, 1.0)),
        GraphNode(
            node_id="n1",
            kind="paragraph",
            page=1,
            text="The device reached 20.0% efficiency at 1.10 V and 23.0 mA/cm2.",
            bbox=(0.0, 1.0, 1.0, 2.0),
        ),
    ]
    graph.tables = [
        TableNode(
            node_id="t0",
            page=1,
            rows=[
                ["Layer name", "Thickness (nm)", "Band gap (eV)"],
                ["SnO2 electron transport layer", "30", "3.20"],
                ["Perovskite absorber", "500", "1.55"],
                ["Spiro-OMeTAD hole transport layer", "120", "3.00"],
            ],
            bbox=(0.0, 0.0, 1.0, 1.0),
            header_rows=1,
        )
    ]
    graph.nodes[0].table = graph.tables[0]
    extract_graph_measurements(graph)

    scenarios = compile_pv_scenarios(graph)
    assert len(scenarios) == 1
    roles = {layer.role: layer for layer in scenarios[0].layer_stack}
    assert set(roles) == {"ETL", "ABSORBER", "HTL"}
    assert roles["ABSORBER"].params["thickness"].si_base_value == pytest.approx(5e-7)
    assert roles["ETL"].params["bandgap"].value == pytest.approx(3.2)


def test_explicit_stack_notation_and_interface_binding() -> None:
    graph = _graph_from_texts(
        [
            "The device structure was FTO / TiO2 / MAPbI3 / Spiro / Au.",
            "The TiO2 electron transport layer has a bandgap of 3.20 eV and a thickness of 30 nm.",
            "The MAPbI3 absorber has a bandgap of 1.55 eV and a thickness of 500 nm.",
            "The Spiro hole transport layer has a thickness of 120 nm.",
            "The FTO front contact has a work function of 4.4 eV. "
            "The Au back contact has a work function of 5.1 eV.",
            "The device achieved a power conversion efficiency of 22.5%, an open-circuit "
            "voltage of 1.12 V, a short-circuit current density of 24.8 mA/cm2, "
            "and a fill factor of 81%.",
        ]
    )
    graph.nodes.append(
        GraphNode(node_id="t0", kind="table", page=1, text="interface", bbox=(0.0, 0.0, 1.0, 1.0))
    )
    graph.tables = [
        TableNode(
            node_id="t0",
            page=1,
            rows=[
                ["Interface", "N_it (cm-2)", "sigma (cm2)"],
                ["IDL1", "1e12", "1e-15"],
            ],
            bbox=(0.0, 0.0, 1.0, 1.0),
            header_rows=1,
            caption="Interface defect parameters for IDL1",
        )
    ]
    graph.nodes[-1].table = graph.tables[0]
    extract_graph_measurements(graph)

    scenario = compile_pv_scenarios(graph)[0]
    assert [layer.name for layer in scenario.layer_stack] == ["FTO", "TiO2", "MAPbI3", "Spiro", "Au"]
    assert [layer.role for layer in scenario.layer_stack] == [
        "FRONT_CONTACT",
        "ETL",
        "ABSORBER",
        "HTL",
        "BACK_CONTACT",
    ]
    assert scenario.interfaces[0].left_layer == "FTO"
    assert scenario.interfaces[0].right_layer == "TiO2"
    assert scenario.interfaces[0].params["N_it"].si_base_value == pytest.approx(1e16)
    assert scenario.interfaces[0].params["sigma"].si_base_value == pytest.approx(1e-19)


def test_role_inference_uses_doping_and_bandgap_physics() -> None:
    graph = DocumentGraph(source_path="roles.pdf")
    graph.nodes = [
        GraphNode(node_id="t0", kind="table", page=1, text="| layer |", bbox=(0.0, 0.0, 1.0, 1.0)),
        GraphNode(node_id="t1", kind="table", page=1, text="| interface |", bbox=(0.0, 0.0, 1.0, 1.0)),
    ]
    graph.tables = [
        TableNode(
            node_id="t0",
            page=1,
            rows=[
                ["Layer name", "Thickness (nm)", "Band gap (eV)", "Donor doping (cm-3)", "Acceptor doping (cm-3)"],
                ["A", "30", "3.20", "1e18", "0"],
                ["B", "500", "1.55", "0", "1e15"],
                ["C", "120", "3.00", "0", "1e18"],
            ],
            bbox=(0.0, 0.0, 1.0, 1.0),
            header_rows=1,
        ),
        TableNode(
            node_id="t1",
            page=1,
            rows=[
                ["Interface", "N_it (cm-2)", "sigma (cm2)"],
                ["ETL/Absorber", "1e11", "1e-14"],
            ],
            bbox=(0.0, 1.0, 1.0, 2.0),
            header_rows=1,
            caption="ETL/Absorber interface parameters",
        ),
    ]
    graph.nodes[0].table = graph.tables[0]
    graph.nodes[1].table = graph.tables[1]
    extract_graph_measurements(graph)

    scenario = compile_pv_scenarios(graph)[0]
    assert [layer.role for layer in scenario.layer_stack] == ["ETL", "ABSORBER", "HTL"]
    assert [layer.name for layer in scenario.layer_stack] == ["A", "B", "C"]
    iface = next(
        item for item in scenario.interfaces
        if item.left_layer == "A" and item.right_layer == "B"
    )
    assert iface.params["N_it"].si_base_value == pytest.approx(1e15)
    assert iface.params["sigma"].si_base_value == pytest.approx(1e-18)


def test_multi_regime_scenarios_are_pure_and_differential() -> None:
    graph = _graph_from_texts(_REGIME_PROSE)
    scenarios = compile_pv_scenarios(graph)
    actual = {scenario.scenario_id for scenario in scenarios}
    expected = {"S_0", "S_1", "S_*", "S_lit"}
    assert _f1(expected, actual) >= 0.95
    assert actual == expected

    by_id = {scenario.scenario_id: scenario for scenario in scenarios}
    assert by_id["S_0"].parent_id is None
    assert by_id["S_1"].parent_id == "S_0"
    assert by_id["S_*"].parent_id == "S_0"
    assert by_id["S_lit"].parent_id is None
    assert by_id["S_lit"].layer_stack == []

    # Differential inheritance: only the swept absorber changes.
    baseline = by_id["S_0"]
    sweep = by_id["S_1"]
    assert _layer(baseline, "ABSORBER").params["thickness"].value == pytest.approx(500.0)
    assert _layer(sweep, "ABSORBER").params["thickness"].value == pytest.approx(600.0)
    assert _layer(sweep, "ETL").params["thickness"].value == pytest.approx(30.0)

    # Sweep and optimized scenarios keep their own reported outputs.
    assert set(sweep.reported_outputs) == {"efficiency", "voc", "jsc", "fill_factor"}
    assert sweep.reported_outputs["efficiency"].value == pytest.approx(21.0)
    assert by_id["S_*"].reported_outputs["efficiency"].value == pytest.approx(22.5)
    assert by_id["S_lit"].reported_outputs["efficiency"].value == pytest.approx(19.0)

    # No Frankenstein mixing: every attached record carries its scenario regime.
    for scenario in scenarios:
        records = [
            record
            for layer in scenario.layer_stack
            for record in layer.params.values()
        ] + list(scenario.reported_outputs.values())
        if records:
            assert all(record.regime == scenario.regime for record in records)
            assert all(record.scenario_id == scenario.scenario_id for record in records)


def test_literature_scenario_stays_stackless_despite_stack_notation() -> None:
    texts = (
        "The device structure was FTO / TiO2 / MAPbI3 / Spiro / Au.",
        "The MAPbI3 absorber has a bandgap of 1.55 eV and a thickness of 500 nm.",
        "The baseline device achieved a power conversion efficiency of 22.5%, an "
        "open-circuit voltage of 1.12 V, a short-circuit current density of "
        "24.8 mA/cm2, and a fill factor of 81%.",
        "A literature comparison reported a power conversion efficiency of 19.0%, an "
        "open-circuit voltage of 1.05 V, a short-circuit current density of "
        "22.0 mA/cm2, and a fill factor of 78%.",
    )
    scenarios = compile_pv_scenarios(_graph_from_texts(texts))
    by_id = {scenario.scenario_id: scenario for scenario in scenarios}
    assert by_id["S_0"].layer_stack  # stack notation still drives the baseline
    assert by_id["S_lit"].layer_stack == []
    assert by_id["S_lit"].reported_outputs["efficiency"].value == pytest.approx(19.0)
    assert by_id["S_lit"].interfaces == []


def test_am15g_sq_table_matches_canonical_anchors() -> None:
    assert eta_sq(1.34) == pytest.approx(0.337, abs=0.002)
    assert jsc_sq_ma(1.34) == pytest.approx(35.1, abs=0.2)
    assert eta_sq(1.55) == pytest.approx(0.314, abs=0.002)
    assert jsc_sq_ma(1.55) == pytest.approx(27.2, abs=0.2)
    assert voc_sq(1.34) < voc_sq(1.55)
    assert eta_sq(0.4) < eta_sq(1.0) < eta_sq(1.34)
    for gap in (0.4, 0.9, 1.34, 1.55, 2.2, 4.0):
        assert ideal_fill_factor(voc_sq(gap)) > 0.0


def test_physics_checks_cover_all_five_groups() -> None:
    scenario = compile_pv_scenarios(_prose_graph())[0]
    assert check_scenario(scenario) == []

    # 1. Output identity uses a 3% tolerance.
    eta = scenario.reported_outputs["efficiency"]
    expected = 1.12 * 248.0 * 0.81 / 1000.0
    eta.value = expected * 1.02 * 100.0
    eta.si_base_value = expected * 1.02
    assert "efficiency_inconsistent_with_jv" not in {
        residual.check_id for residual in check_scenario(scenario)
    }
    eta.value = expected * 1.05 * 100.0
    eta.si_base_value = expected * 1.05
    assert "efficiency_inconsistent_with_jv" in {
        residual.check_id for residual in check_scenario(scenario)
    }

    # 2. Green ideal fill-factor bound.
    ff = scenario.reported_outputs["fill_factor"]
    ff.value = 95.0
    ff.si_base_value = 0.95
    assert "fill_factor_above_ideal_bound" in {
        residual.check_id for residual in check_scenario(scenario)
    }
    ff.value = 81.0
    ff.si_base_value = 0.81

    # 3. Beer-Lambert thickness/Jsc sanity.
    absorber = _layer(scenario, "ABSORBER")
    absorber.params["thickness"].value = 10.0
    absorber.params["thickness"].si_base_value = 1e-8
    assert "jsc_above_beer_lambert_limit" in {
        residual.check_id for residual in check_scenario(scenario)
    }
    absorber.params["thickness"].value = 500.0
    absorber.params["thickness"].si_base_value = 5e-7

    # 4. Anderson band alignment.
    etl = _layer(scenario, "ETL")
    etl.params["bandgap"] = _rec(3.2, "eV", etl.name, "bandgap")
    etl.params["electron_affinity"] = _rec(1.5, "eV", etl.name, "electron_affinity")
    absorber.params["electron_affinity"] = _rec(4.0, "eV", absorber.name, "electron_affinity")
    assert "anderson_alignment_implausible" in {
        residual.check_id for residual in check_scenario(scenario)
    }

    # 5. SRH lifetime, diffusion length, and degeneracy.
    absorber.params["N_t"] = _rec(1e22, "m⁻³", absorber.name, "N_t")
    absorber.params["sigma_n"] = _rec(1e-19, "m²", absorber.name, "sigma_n")
    absorber.params["v_th"] = _rec(1e5, "m/s", absorber.name, "v_th")
    absorber.params["lifetime"] = _rec(1e-3, "s", absorber.name, "lifetime")
    absorber.params["mobility_electron"] = _rec(1e-11, "m²/V·s", absorber.name, "mobility_electron")
    absorber.params["N_c"] = _rec(1e20, "m⁻³", absorber.name, "N_c")
    absorber.params["doping"] = _rec(1e22, "m⁻³", absorber.name, "doping")
    ids = {residual.check_id for residual in check_scenario(scenario)}
    assert "srh_lifetime_inconsistent" in ids
    assert "diffusion_length_below_thickness" in ids
    assert "degenerate_doping" in ids


def test_consistency_check_is_read_only() -> None:
    scenario = compile_pv_scenarios(_prose_graph())[0]
    before = copy.deepcopy(scenario.to_dict())
    check_scenario(scenario)
    assert scenario.to_dict() == before


def _fault_cases() -> list[tuple[str, callable, str, str]]:
    return [
        (
            "negative thickness",
            lambda s: _set(_layer(s, "ABSORBER").params["thickness"], -500.0, -5e-7),
            "thickness_nonpositive",
            "abs",
        ),
        (
            "efficiency digit inversion",
            lambda s: _set(s.reported_outputs["efficiency"], 2.25, 0.0225),
            "efficiency_inconsistent_with_jv",
            "scale",
        ),
        (
            "sigma exponent",
            lambda s: _layer(s, "ABSORBER").params.__setitem__(
                "sigma", _rec(1e19, "m²", "absorber", "sigma")
            ),
            "sigma_implausible",
            "negate_exponent",
        ),
        (
            "doping exponent collapse",
            lambda s: _layer(s, "ABSORBER").params.__setitem__(
                "doping", _rec(1016, "m⁻³", "absorber", "doping")
            ),
            "doping_exponent_collapse",
            "fix_exponent",
        ),
        (
            "chi/Eg swap",
            lambda s: _swap_chi_eg(s),
            "anderson_alignment_implausible",
            "swap",
        ),
    ]


def _set(record: MeasurementRecord, value: float, si_value: float) -> None:
    record.value = value
    record.si_base_value = si_value
    record.raw = f"{value:g} {record.unit}".strip()
    record.canonical = record.raw


def _swap_chi_eg(scenario: DeviceScenario) -> None:
    etl = _layer(scenario, "ETL")
    absorber = _layer(scenario, "ABSORBER")
    etl.params["electron_affinity"] = _rec(1.55, "eV", etl.name, "electron_affinity")
    etl.params["bandgap"] = _rec(4.0, "eV", etl.name, "bandgap")
    absorber.params["electron_affinity"] = _rec(4.0, "eV", absorber.name, "electron_affinity")


def test_five_adversarial_faults_caught_with_ranked_single_edit() -> None:
    caught = 0
    for label, mutate, check_id, action in _fault_cases():
        scenario = copy.deepcopy(compile_pv_scenarios(_prose_graph())[0])
        mutate(scenario)
        assert check_id in {residual.check_id for residual in check_scenario(scenario)}, label
        start = time.perf_counter()
        proposals = propose_single_edit_repairs(scenario)
        elapsed_ms = (time.perf_counter() - start) * 1000.0
        assert proposals, label
        top = proposals[0]
        assert isinstance(top, RepairProposal)
        assert top.action == action, (label, top.action, top.target)
        assert elapsed_ms < 2.0, (label, elapsed_ms)
        caught += 1
    assert caught == 5


def test_closed_loop_applies_only_deterministic_repairs() -> None:
    graph = _prose_graph()
    scenario = compile_pv_scenarios(graph)[0]
    absorber = _layer(scenario, "ABSORBER")
    _set(absorber.params["thickness"], -500.0, -5e-7)
    _set(scenario.reported_outputs["voc"], 2.0, 2.0)
    _set(scenario.reported_outputs["efficiency"], 80.0, 0.8)

    scenarios, residuals, audit = closed_loop_pv_repair(graph, [scenario])
    assert scenarios == [scenario]
    assert absorber.params["thickness"].value == pytest.approx(500.0)
    assert absorber.params["thickness"].repair_audit["repairs"] == ["abs(thickness)"]
    assert audit == ["S_0:abs(thickness)"]

    # No clamped or fabricated values: the impossible Voc and efficiency stay as reported.
    assert scenario.reported_outputs["voc"].value == pytest.approx(2.0)
    assert scenario.reported_outputs["efficiency"].value == pytest.approx(80.0)
    ids = {residual.check_id for residual in residuals}
    assert "voc_above_bandgap" in ids
    assert "efficiency_inconsistent_with_jv" in ids
    assert graph.metadata["pv_repair_audit"] == audit
    assert graph.metadata["pv_residuals"] == [residual.to_dict() for residual in residuals]


def _layer_blocks(text: str) -> dict[str, str]:
    blocks = re.split(r"(?m)^layer\s*$", text)[1:]
    result: dict[str, str] = {}
    for block in blocks:
        body = re.split(r"(?m)^(?:front contact|back contact|interface properties|>> end)\b", block)[0]
        name = re.search(r"^name : (.+)$", body, re.MULTILINE)
        if name:
            result[name.group(1).strip()] = body
    return result


def test_scaps_generic_doping_and_measured_parameter_propagation() -> None:
    scenario = _manual_scenario()
    text = scenario_to_scaps(scenario)
    assert scaps_structure_errors(text) == []

    blocks = _layer_blocks(text)
    assert set(blocks) == {"FTO", "TiO2", "MAPbI3", "Spiro", "Au"}
    assert re.search(r"^Nd\(uniform\) :\t1\.000000e\+24", blocks["TiO2"], re.MULTILINE)
    assert re.search(r"^Na\(uniform\) :\t0\.000000e\+00", blocks["TiO2"], re.MULTILINE)
    assert re.search(r"^Na\(uniform\) :\t1\.000000e\+22", blocks["MAPbI3"], re.MULTILINE)
    assert re.search(r"^Na\(uniform\) :\t1\.000000e\+24", blocks["Spiro"], re.MULTILINE)

    # Measured Nc, Nv, v_th, Nt, sigma_n, sigma_p propagate.
    assert "Nc :\t2.200000e+25" in blocks["TiO2"]
    assert "Nv :\t1.800000e+25" in blocks["TiO2"]
    assert "v_th_n :\t1.000000e+05" in blocks["TiO2"]
    assert "Nt(uniform) :\t1.000000e+20" in blocks["TiO2"]
    assert "sigma_n : 1.000e-19" in blocks["TiO2"]
    assert "sigma_p : 1.000e-20" in blocks["TiO2"]

    # Measured contact work functions and interface N_it / sigma propagate.
    assert "Fi_m :   4.400000 [eV]" in text
    assert "Fi_m :   5.100000 [eV]" in text
    assert "interfacename : MAPbI3 / TiO2" in text
    assert "N : 1.000e+16 [/m^2]" in text
    assert "sigma_nleft : 1.000e-19 [m^2]" in text


def test_scenario_completeness_reports_missing_parameters() -> None:
    scenario = _manual_scenario()
    report = scenario_completeness(scenario)
    assert report["completeness_score"] == pytest.approx(1.0)
    assert report["missing_required_params"] == []

    del _layer(scenario, "ETL").params["mobility_hole"]
    report = scenario_completeness(scenario)
    assert report["completeness_score"] < 1.0
    assert "layer:TiO2:mobility_hole" in report["missing_required_params"]


def test_scaps_export_units_and_structure() -> None:
    graph = _prose_graph()
    scenario = compile_pv_scenarios(graph)[0]
    text = scenario_to_scaps(scenario)

    assert scaps_structure_errors(text) == []
    assert ">> begin of problem definition file" in text
    assert ">> begin of action list file" in text
    assert "illuminated from : right" in text

    assert "d : 5.000000e-07 [m]" in text
    assert "Eg :\t1.550000e+00" in text
    assert "[m^2/Vs]" in text
    assert "[/m^3]" in text

    names = [line for line in text.splitlines() if line.startswith("name : ")]
    assert names[0].endswith("Spiro-OMeTAD hole transport layer")
    assert names[-1] == "name : SnO2"

    assert scaps_structure_errors(text.replace("convergence", "", 1))
    assert scaps_structure_errors(text.replace("working point", "", 1))


def test_scaps_export_writes_validated_files(tmp_path: Path) -> None:
    graph = _prose_graph()
    scenario = compile_pv_scenarios(graph)[0]

    paths = export_scenarios([scenario], tmp_path)
    names = sorted(path.name for path in paths)
    assert names == ["S_0.scaps", "S_0.script"]
    definition = (tmp_path / "S_0.scaps").read_text(encoding="utf-8")
    script = (tmp_path / "S_0.script").read_text(encoding="utf-8")
    assert "load scapsfile S_0.scaps" in script
    assert "save scriptvariables S_0.jv.out" in script
    assert scaps_structure_errors(definition) == []


def test_scaps_export_skips_literature_only_scenarios(tmp_path: Path) -> None:
    scenarios = compile_pv_scenarios(_graph_from_texts(_REGIME_PROSE))
    assert {scenario.scenario_id for scenario in scenarios} == {"S_0", "S_1", "S_*", "S_lit"}
    assert next(s for s in scenarios if s.scenario_id == "S_lit").layer_stack == []

    paths = export_scenarios(scenarios, tmp_path)
    stems = sorted({path.stem for path in paths})
    assert len(stems) == 3
    assert "S_lit" not in stems
    assert {"S_0", "S_1"} <= set(stems)
    for path in paths:
        if path.suffix == ".scaps":
            assert scaps_structure_errors(path.read_text(encoding="utf-8")) == []
            script = path.with_suffix(".script").read_text(encoding="utf-8")
            assert f"load scapsfile {path.name}" in script
    assert not (tmp_path / "S_lit.scaps").exists()

    # An explicit request for a stackless scenario still fails loudly.
    with pytest.raises(ValueError, match="has no layers"):
        scenario_to_scaps(next(s for s in scenarios if s.scenario_id == "S_lit"))


def test_pipeline_and_cli_emit_device_scenarios_only_when_populated() -> None:
    enabled = Pipeline(compile_pv_scenarios=True).run_on_graph(_prose_graph())
    payload = json.loads(_serialize_result(enabled, "json"))
    assert payload["metadata"]["device_scenario_count"] == 1
    assert payload["device_scenarios"][0]["scenario_id"] == "S_0"
    assert payload["metadata"]["pv_residuals"] == []

    repaired = Pipeline(
        compile_pv_scenarios=True,
        closed_loop_pv_repair=True,
    ).run_on_graph(_prose_graph())
    repaired_payload = json.loads(_serialize_result(repaired, "json"))
    assert repaired_payload["metadata"]["device_scenario_count"] == 1
    assert isinstance(repaired_payload["metadata"]["closed_loop_audit"], list)

    disabled = Pipeline().run_on_graph(_prose_graph())
    assert "device_scenarios" not in json.loads(_serialize_result(disabled, "json"))
    assert "device_scenario_count" not in disabled.metadata


def test_compilation_is_deterministic() -> None:
    first = [scenario.to_dict() for scenario in compile_pv_scenarios(_prose_graph())]
    second = [scenario.to_dict() for scenario in compile_pv_scenarios(_prose_graph())]
    assert json.dumps(first, sort_keys=True) == json.dumps(second, sort_keys=True)


def test_parameter_registry_covers_new_scaps_inputs() -> None:
    from superextract.domain.pv_units import normalise_property

    expected = {
        "Nc (cm-3)": "N_c",
        "Nv (cm-3)": "N_v",
        "v_th (m/s)": "v_th",
        "Nt (cm-3)": "N_t",
        "sigma_n (cm2)": "sigma_n",
        "sigma_p (cm2)": "sigma_p",
        "N_it (cm-2)": "N_it",
        "Fi_m (eV)": "work_function",
    }
    for key in ("N_c", "N_v", "v_th", "N_t", "sigma_n", "sigma_p", "N_it", "work_function"):
        assert key in PARAM_BOUNDS
        assert key in PROPERTY_SI_DIM
    for raw, key in expected.items():
        assert normalise_property(raw) == key


def test_si_dimensions_match_parsed_units() -> None:
    from superextract.normalize.si import parse_compound_unit

    for key, unit in PROPERTY_UNITS.items():
        parsed = parse_compound_unit(unit)
        if parsed is None:
            assert key == "dielectric_constant"
            assert PROPERTY_SI_DIM[key] == (0, 0, 0, 0, 0, 0, 0)
            continue
        assert PROPERTY_SI_DIM[key] == parsed.exponents, (key, unit, parsed.exponents)
    # The mobility fix: m^2/(V*s) is M^-1 T^2 I, not L^-1 M^-1 T^2 I.
    assert PROPERTY_SI_DIM["mobility"] == (0, -1, 2, 1, 0, 0, 0)


def test_diffusion_length_falls_back_to_srh_lifetime() -> None:
    scenario = compile_pv_scenarios(_prose_graph())[0]
    absorber = _layer(scenario, "ABSORBER")
    absorber.params.pop("lifetime", None)
    absorber.params["thickness"] = _rec(500.0, "nm", absorber.name, "thickness")
    absorber.params["mobility_electron"] = _rec(1e-3, "m²/V·s", absorber.name, "mobility_electron")
    absorber.params["sigma_n"] = _rec(1e-19, "m²", absorber.name, "sigma_n")
    absorber.params["N_t"] = _rec(2e24, "m⁻³", absorber.name, "N_t")
    absorber.params["v_th"] = _rec(1e5, "m/s", absorber.name, "v_th")

    residuals = {residual.check_id: residual for residual in check_scenario(scenario)}
    assert "srh_lifetime_inconsistent" not in residuals
    assert "diffusion_length_below_thickness" in residuals
    assert "SRH-implied" in residuals["diffusion_length_below_thickness"].message

    # Without sigma/Nt there is no implied lifetime, so no diffusion finding.
    absorber.params.pop("N_t")
    assert "diffusion_length_below_thickness" not in {
        residual.check_id for residual in check_scenario(scenario)
    }


def test_bulk_defect_parameters_compile_to_layers_while_interfaces_stay_isolated() -> None:
    from superextract.domain.pv_units import normalise_property

    assert normalise_property("active area", dimension="L²", unit="cm²") is None
    assert normalise_property("electron capture cross section", dimension="L²", unit="cm²") == "sigma_n"
    assert normalise_property("thermal velocity", dimension="L·T⁻¹", unit="cm/s") == "v_th"

    graph = _graph_from_texts(
        [
            "The P3HT:PCBM absorber has a bandgap of 1.90 eV and thickness of 205 nm.",
            "The P3HT:PCBM absorber has a hole capture cross section = 1e-18 cm2.",
            "The device active area is 0.16 cm2.",
        ]
    )
    graph.nodes.extend(
        [
            GraphNode(node_id="t0", kind="table", page=1, text="| Layer |", bbox=(0.0, 0.0, 1.0, 1.0)),
            GraphNode(node_id="t1", kind="table", page=1, text="| Interface |", bbox=(0.0, 1.0, 1.0, 2.0)),
        ]
    )
    graph.tables = [
        TableNode(
            node_id="t0",
            page=1,
            rows=[
                ["Layer", "Nt (cm-3)", "sigma_n (cm2)", "v_th (cm/s)"],
                ["TiO2", "1e16", "1e-15", "1e7"],
            ],
            bbox=(0.0, 0.0, 1.0, 1.0),
            header_rows=1,
            caption="Bulk layer defect parameters",
        ),
        TableNode(
            node_id="t1",
            page=1,
            rows=[
                ["Interface", "N_it (cm-2)", "sigma (cm2)"],
                ["TiO2/P3HT:PCBM", "1e11", "1e-14"],
            ],
            bbox=(0.0, 1.0, 1.0, 2.0),
            header_rows=1,
            caption="Interface defect parameters",
        ),
    ]
    graph.nodes[-2].table = graph.tables[0]
    graph.nodes[-1].table = graph.tables[1]
    extract_graph_measurements(graph)

    scenario = compile_pv_scenarios(graph)[0]
    by_name = {layer.name: layer for layer in scenario.layer_stack}
    assert "TiO2/P3HT:PCBM" not in by_name
    assert "sigma_p" in by_name["P3HT:PCBM absorber"].params
    assert by_name["P3HT:PCBM absorber"].params["sigma_p"].si_base_value == pytest.approx(1e-22)
    assert {"N_t", "sigma_n", "v_th"} <= set(by_name["TiO2"].params)
    assert by_name["TiO2"].params["N_t"].si_base_value == pytest.approx(1e22)
    assert by_name["TiO2"].params["sigma_n"].si_base_value == pytest.approx(1e-19)
    assert by_name["TiO2"].params["v_th"].si_base_value == pytest.approx(1e5)

    iface = next(
        item
        for item in scenario.interfaces
        if {item.left_layer, item.right_layer} == {"TiO2", "P3HT:PCBM absorber"}
    )
    assert iface.params["N_it"].si_base_value == pytest.approx(1e15)
    assert iface.params["sigma"].si_base_value == pytest.approx(1e-18)


def test_slash_named_bulk_blend_retains_defect_params_while_interfaces_isolate() -> None:
    # Exact Controller repro: P3HT/PCBM absorber with bandgap + sigma_p retains both.
    for entity_label in ("P3HT/PCBM absorber", "P3HT:PCBM absorber"):
        g = DocumentGraph(source_path="repro.pdf")
        g.measurements = [
            _rec(1.5, "eV", entity_label, "bandgap"),
            _rec(1e-18, "cm²", entity_label, "hole capture cross section"),
        ]
        scenarios = compile_pv_scenarios(g)
        assert len(scenarios) == 1
        assert len(scenarios[0].layer_stack) == 1
        layer = scenarios[0].layer_stack[0]
        assert set(layer.params) == {"bandgap", "sigma_p"}
        assert layer.params["bandgap"].value == pytest.approx(1.5)
        assert layer.params["sigma_p"].si_base_value == pytest.approx(1e-22)

    # Mixed bulk slash-blend + second layer + real interfaces (including spaced '/').
    graph = _graph_from_texts(
        [
            "The P3HT/PCBM absorber has a bandgap of 1.50 eV, thickness of 205 nm, "
            "and hole capture cross section = 1e-18 cm2.",
            "The TiO2 electron transport layer has a bandgap of 3.20 eV and thickness of 30 nm.",
        ]
    )
    graph.nodes.append(
        GraphNode(node_id="t_iface", kind="table", page=1, text="| Interface |", bbox=(0.0, 1.0, 1.0, 2.0))
    )
    graph.tables = [
        TableNode(
            node_id="t_iface",
            page=1,
            rows=[
                ["Interface", "N_it (cm-2)", "sigma (cm2)"],
                ["TiO2 / P3HT/PCBM", "1e11", "1e-14"],
            ],
            bbox=(0.0, 1.0, 1.0, 2.0),
            header_rows=1,
            caption="Interface defect parameters",
        )
    ]
    graph.nodes[-1].table = graph.tables[0]
    extract_graph_measurements(graph)
    scenario = compile_pv_scenarios(graph)[0]
    by_name = {layer.name: layer for layer in scenario.layer_stack}
    assert "TiO2 / P3HT/PCBM" not in by_name
    assert "TiO2/P3HT/PCBM" not in by_name
    assert {"bandgap", "thickness", "sigma_p"} <= set(by_name["P3HT/PCBM absorber"].params)
    assert by_name["P3HT/PCBM absorber"].params["sigma_p"].si_base_value == pytest.approx(1e-22)

    iface = next(
        item
        for item in scenario.interfaces
        if {item.left_layer, item.right_layer}
        == {"TiO2 electron transport layer", "P3HT/PCBM absorber"}
    )
    assert iface.params["N_it"].si_base_value == pytest.approx(1e15)
    assert iface.params["sigma"].si_base_value == pytest.approx(1e-18)


def test_table_layer_records_distinguishes_slash_blend_from_interfaces() -> None:
    from superextract.domain.pv_tables import table_layer_records

    col_table = TableNode(
        node_id="t_col",
        page=1,
        rows=[
            ["Layer name", "Bandgap (eV)", "sigma_p (cm2)"],
            ["TiO2", "3.20", "1e-15"],
            ["P3HT/PCBM", "1.50", "1e-18"],
            ["TiO2/P3HT/PCBM", "", "1e-14"],
            ["ETL/Absorber", "", "1e-14"],
        ],
        bbox=(0.0, 0.0, 1.0, 1.0),
        header_rows=1,
    )
    col_recs = table_layer_records(col_table, "BASELINE")
    assert {(r.entity, r.property_name) for r in col_recs} == {
        ("TiO2", "bandgap"),
        ("TiO2", "sigma_p"),
        ("P3HT/PCBM", "bandgap"),
        ("P3HT/PCBM", "sigma_p"),
    }

    row_table = TableNode(
        node_id="t_row",
        page=1,
        rows=[
            ["Layer", "Parameter", "Value"],
            ["TiO2", "bandgap", "3.20 eV"],
            ["P3HT/PCBM", "bandgap", "1.50 eV"],
            ["P3HT/PCBM", "hole capture cross section", "1e-18 cm2"],
            ["TiO2/P3HT/PCBM", "capture cross section", "1e-14 cm2"],
        ],
        bbox=(0.0, 0.0, 1.0, 1.0),
        header_rows=1,
    )
    row_recs = table_layer_records(row_table, "BASELINE")
    assert {(r.entity, r.property_name) for r in row_recs} == {
        ("TiO2", "bandgap"),
        ("P3HT/PCBM", "bandgap"),
        ("P3HT/PCBM", "sigma_p"),
    }


def test_interface_with_bandgap_and_sigma_stays_on_interface_not_third_layer() -> None:
    from superextract.domain.pv_tables import table_layer_records

    graph = _graph_from_texts(
        [
            "The TiO2/MAPbI3 absorber interface has an interface bandgap of 1.8 eV and sigma_n = 1e-15 cm2.",
        ]
    )
    node_id = graph.nodes[0].node_id
    tio2_t = _rec(30.0, "nm", "TiO2", "thickness")
    tio2_eg = _rec(3.2, "eV", "TiO2", "bandgap")
    mapbi3_t = _rec(500.0, "nm", "MAPbI3 absorber", "thickness")
    mapbi3_eg = _rec(1.55, "eV", "MAPbI3 absorber", "bandgap")
    iface_eg = _rec(1.8, "eV", "TiO2/MAPbI3 absorber", "bandgap")
    iface_eg.node_id = node_id
    iface_sigma = _rec(1e-15, "cm²", "TiO2/MAPbI3 absorber", "sigma_n")
    iface_sigma.node_id = node_id
    graph.measurements = [tio2_t, tio2_eg, mapbi3_t, mapbi3_eg, iface_eg, iface_sigma]

    scenarios = compile_pv_scenarios(graph)
    assert len(scenarios) == 1
    scenario = scenarios[0]
    assert {layer.name for layer in scenario.layer_stack} == {"TiO2", "MAPbI3 absorber"}
    assert len(scenario.interfaces) == 1
    iface = scenario.interfaces[0]
    assert {iface.left_layer, iface.right_layer} == {"TiO2", "MAPbI3 absorber"}
    assert iface.params["bandgap"].value == pytest.approx(1.8)
    assert iface.params["sigma_n"].si_base_value == pytest.approx(1e-19)

    mixed_table = TableNode(
        node_id="t_mix",
        page=1,
        rows=[
            ["Layer name", "Bandgap (eV)", "sigma_n (cm2)"],
            ["TiO2", "3.20", "1e-15"],
            ["MAPbI3 absorber", "1.55", "1e-16"],
            ["P3HT/PCBM", "1.50", "1e-18"],
            ["TiO2/MAPbI3 absorber", "1.80", "1e-15"],
        ],
        bbox=(0.0, 0.0, 1.0, 1.0),
        header_rows=1,
    )
    recs = table_layer_records(mixed_table, "BASELINE")
    entities = {r.entity for r in recs}
    assert "TiO2/MAPbI3 absorber" not in entities
    assert {"TiO2", "MAPbI3 absorber", "P3HT/PCBM"} <= entities


