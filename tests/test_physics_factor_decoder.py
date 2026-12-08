"""Comprehensive non-tautological tests for Phase 4.2 (hypothesis lattice, factor decoder, closed-loop)."""

from __future__ import annotations

import itertools
import json
import time

from superextract.domain.closed_loop import closed_loop_pv_repair
from superextract.graph.contracts_v2 import DeviceScenario, LayerSpec
from superextract.graph.model import DocumentGraph, MeasurementRecord, TableCellNode, TableNode
from superextract.metrology.factor_decoder import (
    AM1_5G_W_M2,
    _eta_identity_residual,
    apply_factor_decode,
    decode_graph_measurements,
    factor_decode_record,
)
from superextract.metrology.hypotheses import (
    K,
    _exponent_collapse_values,
    build_hypotheses,
    inherit_table_footnote_conditions,
    log_p_geo,
    log_p_phys,
)
from superextract.pipeline import Pipeline

_COUNTER = itertools.count(0)


def _rec(raw: str, value: float, unit: str, prop: str, **kw) -> MeasurementRecord:
    base = dict(
        raw=raw,
        value=value,
        unit=unit,
        canonical=raw,
        page=1,
        bbox=None,
        property_name=prop,
        entity=kw.get("entity", "unit_test"),
        node_id=kw.get("node_id", f"{prop}_{next(_COUNTER)}"),
    )
    base.update(kw)
    return MeasurementRecord(**base)


def test_exponent_collapse_and_noise_guard() -> None:
    assert _exponent_collapse_values("1017 cm^-3") == [1e17]
    assert any(abs(v - 1e-14) < 1e-30 for v in _exponent_collapse_values("10-14 cm^2"))
    assert any(abs(v - 1e-14) < 1e-30 for v in _exponent_collapse_values("10\u221214 cm^2"))
    assert any(abs(v - 1e5) < 1e-30 for v in _exponent_collapse_values("105 cm^-1"))
    assert any(abs(v - 1.5e16) < 1e-12 for v in _exponent_collapse_values("1.5 × 1016 m^-3"))
    # Noise guards: ordinary integers must never trigger exponent collapse.
    assert _exponent_collapse_values("1105 K") == []
    assert _exponent_collapse_values("155 eV") == []
    assert _exponent_collapse_values("241 %") == []


def test_per_candidate_scoring_and_exact_am1_5g_identity() -> None:
    assert AM1_5G_W_M2 == 1000.0
    assert _eta_identity_residual(voc_v=1.0, jsc_a2=250.0, ff=0.8, eta=0.20) == 0.0

    clean = _rec("1.55 eV", 1.55, "eV", "bandgap")
    assert log_p_geo(clean, "raw", 1.55, "eV") == 0.0
    assert log_p_geo(clean, "raw", 1.55, "eV") > log_p_geo(clean, "decimal_drop", 0.155, "eV")

    bad_eg = _rec("155 eV", 155.0, "eV", "bandgap")
    assert log_p_phys(bad_eg, 1.55, "eV") > log_p_phys(bad_eg, 155.0, "eV")


def test_all_seven_single_and_tuple_corruptions_decode_exactly() -> None:
    single_cases = [
        ("1017 cm^-3", 1017.0, "cm^-3", "doping_donor", 1e17, "cm^-3"),
        ("10\u221214 cm^2", 10.0, "cm^2", "sigma_n", 1e-14, "cm^2"),
        ("155 eV", 155.0, "eV", "bandgap", 1.55, "eV"),
        ("241 %", 241.0, "%", "efficiency", 24.1, "%"),
        ("112 V", 112.0, "V", "voc", 1.12, "V"),
        ("-21.5 %", -21.5, "%", "efficiency", 21.5, "%"),
        ("1e15 cm^2", 1e15, "cm^2", "sigma_n", 1e-15, "cm^2"),
        ("25 A/cm^2", 25.0, "A/cm^2", "jsc", 25.0, "mA/cm^2"),
    ]
    for raw, val, unit, prop, exp_val, exp_unit in single_cases:
        res = factor_decode_record(_rec(raw, val, unit, prop))
        assert res.selected is not None, f"{raw} ({prop}) was not decoded"
        assert res.selected.unit == exp_unit, (raw, res.selected)
        assert abs(res.selected.value - exp_val) <= 1e-6 * max(1.0, abs(exp_val)), (raw, res.selected)


def test_joint_tuple_recovery_canonical_property_names() -> None:
    graph1 = DocumentGraph(
        source_path="t1.pdf",
        backend="test",
        measurements=[
            _rec("112 V", 112.0, "V", "voc", entity="cell_a", node_id="shared_tbl"),
            _rec("25 mA/cm^2", 25.0, "mA/cm^2", "jsc", entity="cell_a", node_id="shared_tbl"),
            _rec("80 %", 80.0, "%", "fill_factor", entity="cell_a", node_id="shared_tbl"),
            _rec("22.4 %", 22.4, "%", "efficiency", entity="cell_a", node_id="shared_tbl"),
        ],
    )
    apply_factor_decode(graph1)
    assert abs(graph1.measurements[0].value - 1.12) < 1e-6
    assert abs(graph1.measurements[1].value - 25.0) < 1e-6
    assert abs(graph1.measurements[2].value - 80.0) < 1e-6
    assert abs(graph1.measurements[3].value - 22.4) < 1e-6

    graph2 = DocumentGraph(
        source_path="t2.pdf",
        backend="test",
        measurements=[
            _rec("1.15 V", 1.15, "V", "voc", entity="cell_b", node_id="shared_tbl"),
            _rec("25.5 mA/cm^2", 25.5, "mA/cm^2", "jsc", entity="cell_b", node_id="shared_tbl"),
            _rec("82.2 %", 82.2, "%", "fill_factor", entity="cell_b", node_id="shared_tbl"),
            _rec("241 %", 241.0, "%", "efficiency", entity="cell_b", node_id="shared_tbl"),
            _rec("1.55 eV", 1.55, "eV", "bandgap", entity="cell_b", node_id="shared_tbl"),
        ],
    )
    apply_factor_decode(graph2)
    assert abs(graph2.measurements[3].value - 24.1) < 1e-6
    assert abs(graph2.measurements[4].value - 1.55) < 1e-6


def test_shared_node_id_never_collides_and_clean_records_untouched() -> None:
    graph = DocumentGraph(
        source_path="l4.pdf",
        backend="test",
        measurements=[
            _rec("385.0 K", 385.0, "K", "temperature", entity="cat", node_id="p1_tbl_0", confidence=0.91),
            _rec("90.7 %", 90.7, "%", "conversion", entity="cat", node_id="p1_tbl_0", confidence=0.88),
            _rec("300 K", 300.0, "K", "temperature", entity="c", node_id="p1_tbl_0", confidence=0.80),
            _rec("1.55 eV", 1.55, "eV", "bandgap", entity="c", node_id="p1_tbl_0", confidence=0.90),
            _rec("24.1 %", 24.1, "%", "efficiency", entity="c", node_id="p1_tbl_0", confidence=0.92),
            _rec("12.5 W/mK", 12.5, "W/mK", "thermal_conductivity", entity="c", node_id="p1_tbl_0", confidence=0.85),
            _rec("1.12 V", 1.12, "V", "voc", entity="c", node_id="p1_tbl_0", confidence=0.95, verified_by_ocr=True),
        ],
    )
    before = [(r.value, r.unit, r.si_base_value, r.confidence) for r in graph.measurements]
    summary = apply_factor_decode(graph)
    assert summary["applied"] == 0
    after = [(r.value, r.unit, r.si_base_value, r.confidence) for r in graph.measurements]
    assert before == after


def test_large_cluster_does_not_drop_trailing_measurements() -> None:
    measurements = [
        _rec(f"{300 + i} K", 300.0 + i, "K", "voc" if i == 0 else "temperature", entity="big", node_id="n0")
        for i in range(7)
    ]
    # Replace index 0 with clean Voc and append corrupted bandgap/efficiency past index 6.
    measurements[0] = _rec("1.12 V", 1.12, "V", "voc", entity="big", node_id="n0")
    measurements.extend([
        _rec("155 eV", 155.0, "eV", "bandgap", entity="big", node_id="n7"),
        _rec("241 %", 241.0, "%", "efficiency", entity="big", node_id="n8"),
        _rec("1017 cm^-3", 1017.0, "cm^-3", "doping_donor", entity="big", node_id="n9"),
    ])
    graph = DocumentGraph(source_path="big.pdf", backend="test", measurements=measurements)
    summary = apply_factor_decode(graph)
    assert summary["applied"] == 3
    assert abs(graph.measurements[7].value - 1.55) < 1e-6
    assert abs(graph.measurements[8].value - 24.1) < 1e-6
    assert abs(graph.measurements[9].value - 1e17) < 1e12


def test_two_table_footnote_provenance_is_per_cell_and_per_table() -> None:
    t1 = TableNode(
        node_id="tbl1",
        page=1,
        rows=[["12.5a", "20.0"]],
        bbox=(10.0, 10.0, 300.0, 50.0),
        cells=[
            TableCellNode(0, 0, "12.5a", bbox=(10.0, 10.0, 50.0, 30.0)),
            TableCellNode(0, 1, "20.0", bbox=(100.0, 10.0, 150.0, 30.0)),
        ],
        metadata={"footnote_edges": [{"row": 0, "col": 0, "text": "Measured at AM1.5G, 300 K", "relation": "annotated_by"}]},
    )
    t2 = TableNode(
        node_id="tbl2",
        page=2,
        rows=[["1.55b"]],
        bbox=(10.0, 10.0, 200.0, 50.0),
        cells=[TableCellNode(0, 0, "1.55b", bbox=(10.0, 10.0, 50.0, 30.0))],
        metadata={"footnote_edges": [{"row": 0, "col": 0, "text": "Dark J-V at 350 K", "relation": "annotated_by"}]},
    )
    r1 = _rec("12.5", 12.5, "mA/cm^2", "jsc", node_id="tbl1", page=1, bbox=(12.0, 12.0, 45.0, 28.0), source="table_cell")
    r2 = _rec("20.0", 20.0, "%", "efficiency", node_id="tbl1", page=1, bbox=(102.0, 12.0, 145.0, 28.0), source="table_cell")
    r3 = _rec("1.55", 1.55, "eV", "bandgap", node_id="tbl2", page=2, bbox=(12.0, 12.0, 45.0, 28.0), source="table_cell")
    graph = DocumentGraph(source_path="two_tbl.pdf", backend="test", tables=[t1, t2], measurements=[r1, r2, r3])
    inherit_table_footnote_conditions(graph)
    assert r1.condition == "Measured at AM1.5G, 300 K"
    assert r2.condition is None
    assert r3.condition == "Dark J-V at 350 K"


def test_closed_loop_equal_residual_rollback_and_real_repair() -> None:
    # Equal-residual case: non-improving mutation must roll back completely.
    clean_rec = _rec("1.55 eV", 1.55, "eV", "bandgap", entity="abs", si_base_value=2.48337e-19, si_base_unit="J", dimension="M·L²·T⁻²", confidence=0.90)
    layer = LayerSpec(name="absorber", role="ABSORBER", order_idx=0, params={"bandgap": clean_rec})
    scen = DeviceScenario(scenario_id="S_0", parent_id=None, regime="BASELINE", layer_stack=[layer])
    graph_noop = DocumentGraph(source_path="eq.pdf", backend="test", measurements=[clean_rec])
    out_scens, residuals, audit = closed_loop_pv_repair(graph_noop, [scen])
    assert audit and audit[0]["committed"] is False and audit[0]["rolled_back"] is True
    assert clean_rec.value == 1.55 and clean_rec.unit == "eV" and clean_rec.si_base_unit == "J"
    assert clean_rec.confidence == 0.90 and isinstance(residuals, list)

    # Improving case: corrupted Voc=112 V in S_0 should be repaired & committed.
    eg_abs = _rec("1.55 eV", 1.55, "eV", "bandgap", entity="device", confidence=0.90)
    bad_voc = _rec("112 V", 112.0, "V", "voc", entity="device", confidence=0.80)
    good_eta = _rec("22.4 %", 22.4, "%", "efficiency", entity="device", confidence=0.90)
    good_jsc = _rec("25.0 mA/cm^2", 25.0, "mA/cm^2", "jsc", entity="device", confidence=0.90)
    good_ff = _rec("80.0 %", 80.0, "%", "fill_factor", entity="device", confidence=0.90)
    graph_fix = DocumentGraph(
        source_path="fix.pdf",
        backend="test",
        measurements=[eg_abs, bad_voc, good_eta, good_jsc, good_ff],
    )
    scen_fix = DeviceScenario(
        scenario_id="S_0",
        parent_id=None,
        regime="BASELINE",
        layer_stack=[LayerSpec(name="absorber", role="ABSORBER", order_idx=0, params={"bandgap": eg_abs})],
        reported_outputs={"voc": bad_voc, "eta": good_eta, "jsc": good_jsc, "ff": good_ff},
    )
    fixed_scens, rem_residuals, fix_audit = closed_loop_pv_repair(graph_fix, [scen_fix])
    assert fix_audit and fix_audit[0]["committed"] is True
    assert abs(bad_voc.value - 1.12) < 1e-6
    assert len(rem_residuals) < fix_audit[0]["residual_before"]


def test_twenty_fault_pv_recovery_exceeds_95_percent() -> None:
    faults = [
        ("1017 cm^-3", 1017.0, "cm^-3", "doping_donor", 1e17, "cm^-3"),
        ("1016 cm^-3", 1016.0, "cm^-3", "doping_acceptor", 1e16, "cm^-3"),
        ("1018 cm^-3", 1018.0, "cm^-3", "N_c", 1e18, "cm^-3"),
        ("1019 cm^-3", 1019.0, "cm^-3", "N_v", 1e19, "cm^-3"),
        ("10-14 cm^2", 10.0, "cm^2", "sigma_n", 1e-14, "cm^2"),
        ("10\u221215 cm^2", 10.0, "cm^2", "sigma_p", 1e-15, "cm^2"),
        ("1e15 cm^2", 1e15, "cm^2", "sigma_n", 1e-15, "cm^2"),
        ("1e14 cm^2", 1e14, "cm^2", "sigma_p", 1e-14, "cm^2"),
        ("155 eV", 155.0, "eV", "bandgap", 1.55, "eV"),
        ("134 eV", 134.0, "eV", "bandgap", 1.34, "eV"),
        ("172 eV", 172.0, "eV", "bandgap", 1.72, "eV"),
        ("241 %", 241.0, "%", "efficiency", 24.1, "%"),
        ("185 %", 185.0, "%", "efficiency", 18.5, "%"),
        ("-21.5 %", -21.5, "%", "efficiency", 21.5, "%"),
        ("-81.0 %", -81.0, "%", "fill_factor", 81.0, "%"),
        ("825 %", 825.0, "%", "fill_factor", 82.5, "%"),
        ("112 V", 112.0, "V", "voc", 1.12, "V"),
        ("108 V", 108.0, "V", "voc", 1.08, "V"),
        ("25 A/cm^2", 25.0, "A/cm^2", "jsc", 25.0, "mA/cm^2"),
        ("-1.09 V", -1.09, "V", "voc", 1.09, "V"),
    ]
    assert len(faults) == 20
    records = [
        _rec(raw, val, unit, prop, entity=f"dev_{i}", page=i + 1)
        for i, (raw, val, unit, prop, _, _) in enumerate(faults)
    ]
    graph = DocumentGraph(source_path="stress20.pdf", backend="test", measurements=records)
    fd_summary = apply_factor_decode(graph)
    scenarios, residuals, audit = closed_loop_pv_repair(graph)

    recovered = 0
    for rec, (_, _, _, _, exp_val, exp_unit) in zip(graph.measurements, faults):
        if rec.unit == exp_unit and abs(rec.value - exp_val) <= 1e-4 * max(1.0, abs(exp_val)):
            recovered += 1
    assert recovered / len(faults) >= 0.95, f"recovered {recovered}/{len(faults)}"
    assert fd_summary["applied"] >= 19
    assert isinstance(residuals, list) and isinstance(audit, list)


def test_value_hypothesis_roundtrip_and_flag_off_parity(tmp_path) -> None:
    import pymupdf

    r = _rec("155 eV", 155.0, "eV", "bandgap")
    hyps = build_hypotheses(r)
    assert len(hyps) <= K
    for h in hyps:
        restored = type(h).from_dict(json.loads(json.dumps(h.to_dict())))
        assert len(restored.si_dim) == 7
        assert restored.value == h.value and restored.origin == h.origin

    p_default = Pipeline()
    assert p_default.physics_factor_decode is False
    assert p_default.closed_loop_pv_repair is False

    pdf_path = tmp_path / "parity.pdf"
    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_text((72, 100), "The absorber bandgap is 1.55 eV at 300 K.", fontsize=10)
    doc.save(str(pdf_path))
    doc.close()

    r1 = Pipeline(verify_numbers="off").run(pdf_path)
    r2 = Pipeline(verify_numbers="off", physics_factor_decode=False, closed_loop_pv_repair=False).run(pdf_path)
    assert [m.to_dict() for m in r1.graph.measurements] == [m.to_dict() for m in r2.graph.measurements]
    assert "physics_factor_decode" not in r1.graph.metadata


def test_bounded_cluster_map_decode_stays_fast() -> None:
    graph = DocumentGraph(
        source_path="perf.pdf",
        backend="test",
        measurements=[
            _rec(f"{1017 + i} cm^-3", 1017.0 + i, "cm^-3", "doping_donor", entity="perf", page=1)
            for i in range(50)
        ],
    )
    t0 = time.perf_counter()
    decoded = decode_graph_measurements(graph, max_cluster=6)
    dt = time.perf_counter() - t0
    assert len(decoded) == 50 and dt < 0.5


def test_public_pdf_voc_above_bandgap_targeted_reverify_no_crash(tmp_path) -> None:
    import shutil
    import pymupdf

    pdf = tmp_path / "voc_repro.pdf"
    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_text(
        (72, 100),
        "The solar cell has an absorber bandgap of 1.55 eV and open-circuit voltage Voc of 3.2 V.",
        fontsize=11,
    )
    doc.save(str(pdf))
    doc.close()

    res = Pipeline(
        verify_numbers="off",
        physics_factor_decode=True,
        closed_loop_pv_repair=True,
    ).run(pdf)
    audit = res.graph.metadata["closed_loop_audit"]
    assert audit and audit[0]["committed"] is False and audit[0]["rolled_back"] is True
    if shutil.which("tesseract") is not None:
        assert audit[0]["targeted_reverify_checked"] >= 1
    voc_m = next(m for m in res.graph.measurements if m.unit == "V")
    assert voc_m.value == 3.2 and voc_m.unit == "V"
    assert res.graph.device_scenarios
    scen = res.graph.device_scenarios[0]
    assert scen.reported_outputs["voc"].value == 3.2
    assert any(r.check_id == "voc_above_bandgap" for r in scen.physics_residuals)
    assert res.graph.metadata["physics_factor_decode"]["applied"] == 0


def test_public_pdf_commit_boundary_accepted_and_rejected(tmp_path) -> None:
    import pymupdf

    # 1. Accepted PDF: Voc=112 V repairs to 1.12 V, residual drops 1 -> 0, committed=True.
    ok_pdf = tmp_path / "accepted.pdf"
    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_text(
        (72, 100),
        "The perovskite absorber has a bandgap of 1.55 eV and a thickness of 500 nm.",
        fontsize=10,
    )
    page.insert_text(
        (72, 120),
        "The device achieved an efficiency of 22.4%, open-circuit voltage Voc of 112 V, "
        "short-circuit current density Jsc of 25.0 mA/cm2, and fill factor FF of 80%.",
        fontsize=10,
    )
    doc.save(str(ok_pdf))
    doc.close()

    ok_res = Pipeline(
        verify_numbers="off",
        physics_factor_decode=True,
        closed_loop_pv_repair=True,
    ).run(ok_pdf)
    ok_audit = ok_res.graph.metadata["closed_loop_audit"]
    assert ok_audit and ok_audit[0]["committed"] is True
    assert ok_res.graph.metadata["physics_factor_decode"]["applied"] >= 1
    scen = ok_res.graph.device_scenarios[0]
    assert abs(scen.reported_outputs["voc"].value - 1.12) < 1e-6
    repaired = next(m for m in ok_res.graph.measurements if m.property_name == "Voc")
    assert repaired.value == 1.12
    for record in (repaired, scen.reported_outputs["voc"]):
        assert record.verification_status == "unverified"
        assert record.verified_by_ocr is None
        previous = record.repair_audit["prior_readings"][-1]
        assert (previous["value"], previous["unit"]) == (112, "V")
        if ok_audit[0]["targeted_reverify_checked"]:
            assert previous["verified_by_ocr"] is True
            assert previous["verification_status"] == "verified"
    assert ok_res.graph.metadata["pv_residuals"] == []

    # 2. Rejected PDF: unrecoverable uncoupled reading -> loop rolls back FIRST decode cleanly.
    rej_pdf = tmp_path / "rejected.pdf"
    doc2 = pymupdf.open()
    page2 = doc2.new_page()
    page2.insert_text(
        (72, 100),
        "The absorber bandgap is 1.55 eV and efficiency is 22.4% with Voc of 1.12 V.",
        fontsize=10,
    )
    doc2.save(str(rej_pdf))
    doc2.close()

    rej_res = Pipeline(
        verify_numbers="off",
        physics_factor_decode=True,
        closed_loop_pv_repair=True,
    ).run(rej_pdf)
    rej_audit = rej_res.graph.metadata["closed_loop_audit"]
    assert rej_audit and rej_audit[0]["committed"] is False and rej_audit[0]["rolled_back"] is True
    assert rej_res.graph.metadata["physics_factor_decode"]["applied"] == 0
    assert rej_res.graph.metadata["physics_factor_decode"].get("decisions", []) == []


def test_end_to_end_scaps_pdf_recovery_exceeds_95_percent(tmp_path) -> None:
    import pymupdf
    from superextract.domain import scaps_structure_errors, scenario_to_scaps

    docs_spec = [
        (
            "perovskite_cell.pdf",
            [
                "The SnO2 electron transport layer has a thickness of 30 nm and a bandgap of 3.6 eV.",
                "The perovskite absorber has a bandgap of 155 eV, a thickness of 500 nm, and donor density of 1017 cm^-3.",
                "The Spiro-OMeTAD hole transport layer has a thickness of 120 nm and a bandgap of 3.0 eV.",
                "The baseline device achieved a power conversion efficiency of 241% and an open-circuit voltage of 112 V.",
                "The baseline device achieved a short-circuit current density of 26.5 mA/cm2 and a fill factor of 812%.",
            ],
            [("155", 1.55, "eV"), ("1017", 1e17, "cm⁻³"), ("241", 24.1, "%"), ("112", 1.12, "V"), ("812", 81.2, "%")],
        ),
        (
            "cigs_cell.pdf",
            [
                "The ZnO electron transport layer has a thickness of 50 nm and a bandgap of 3.3 eV.",
                "The CIGS absorber has a bandgap of 115 eV, a thickness of 2.0 um, and acceptor density of 1016 cm^-3.",
                "The baseline device achieved a power conversion efficiency of 198% and an open-circuit voltage of -0.74 V.",
                "The baseline device achieved a short-circuit current density of 35.0 mA/cm2 and a fill factor of 765%.",
            ],
            [("115", 1.15, "eV"), ("1016", 1e16, "cm⁻³"), ("198", 19.8, "%"), ("-0.74", 0.74, "V"), ("765", 76.5, "%")],
        ),
        (
            "cdte_cell.pdf",
            [
                "The CdS electron transport layer has a thickness of 80 nm and a bandgap of 2.4 eV.",
                "The CdTe absorber has a bandgap of 145 eV, a thickness of 3.0 um, and acceptor density of 1015 cm^-3.",
                "The baseline device achieved a power conversion efficiency of -18.5% and an open-circuit voltage of 85 V.",
                "The baseline device achieved a short-circuit current density of 28.0 mA/cm2 and a fill factor of -78.0%.",
            ],
            [("145", 1.45, "eV"), ("1015", 1e15, "cm⁻³"), ("-18.5", 18.5, "%"), ("85", 0.85, "V"), ("-78.0", 78.0, "%")],
        ),
        (
            "shj_cell.pdf",
            [
                "The a-Si electron transport layer has a thickness of 10 nm and a bandgap of 1.7 eV.",
                "The c-Si absorber has a bandgap of 112 eV, a thickness of 150 um, and donor density of 1016 cm^-3.",
                "The p-a-Si hole transport layer has a thickness of 15 nm and a bandgap of 1.7 eV.",
                "The baseline device achieved a power conversion efficiency of 235% and an open-circuit voltage of 74 V.",
                "The baseline device achieved a short-circuit current density of 40.0 mA/cm2 and a fill factor of 794%.",
            ],
            [("112", 1.12, "eV"), ("1016", 1e16, "cm⁻³"), ("235", 23.5, "%"), ("74", 0.74, "V"), ("794", 79.4, "%")],
        ),
        (
            "sb2se3_cell.pdf",
            [
                "The CdS electron transport layer has a thickness of 60 nm and a bandgap of 2.4 eV.",
                "The Sb2Se3 absorber has a bandgap of 120 eV, a thickness of 1.0 um, and capture cross section of 1e15 cm^2.",
                "The baseline device achieved a power conversion efficiency of 105% and an open-circuit voltage of 48 V.",
                "The baseline device achieved a short-circuit current density of 28.5 mA/cm2 and a fill factor of 768%.",
            ],
            [("120", 1.20, "eV"), ("1e15", 1e-15, "cm²"), ("105", 10.5, "%"), ("48", 0.48, "V"), ("768", 76.8, "%")],
        ),
    ]

    total_faults = 0
    recovered = 0
    for fname, lines, expected in docs_spec:
        pdf = tmp_path / fname
        doc = pymupdf.open()
        page = doc.new_page()
        y = 90.0
        for line in lines:
            page.insert_text((72, y), line, fontsize=10)
            y += 28.0
        doc.save(str(pdf))
        doc.close()

        res = Pipeline(
            verify_numbers="off",
            physics_factor_decode=True,
            compile_pv_scenarios=True,
            closed_loop_pv_repair=True,
        ).run(pdf)
        assert res.graph.device_scenarios, fname
        baseline = next(s for s in res.graph.device_scenarios if s.regime == "BASELINE")
        assert scaps_structure_errors(scenario_to_scaps(baseline)) == []

        for raw_needle, exp_val, exp_unit in expected:
            total_faults += 1
            hit = next((m for m in res.graph.measurements if raw_needle in m.raw), None)
            if (
                hit is not None
                and hit.unit == exp_unit
                and abs(hit.value - exp_val) <= 1e-6 * abs(exp_val)
            ):
                recovered += 1

    assert total_faults == 25
    assert recovered / total_faults >= 0.95, f"SCAPS PDF recovery {recovered}/{total_faults}"



def test_spaced_scientific_exponents_preserve_value_and_sign() -> None:
    from superextract.normalize.si import extract_si_quantities

    quantities = extract_si_quantities("5E -15 cm³/s and 1E 18 cm²")
    assert [(q.value, q.unit) for q in quantities] == [(5e-15, "cm³/s"), (1e18, "cm²")]


def test_end_to_end_bulk_capture_cross_section_commits_and_preserves_provenance(tmp_path) -> None:
    import pymupdf

    pdf = tmp_path / "raeyani_p3_like.pdf"
    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_text((72, 90), "The P3HT:PCBM absorber has a thickness of 205 nm.", fontsize=10)
    page.insert_text(
        (72, 120),
        "The P3HT:PCBM absorber has a hole capture cross section = 1E 18 cm2.",
        fontsize=10,
    )
    doc.save(str(pdf))
    doc.close()

    res = Pipeline(
        verify_numbers="off",
        physics_factor_decode=True,
        closed_loop_pv_repair=True,
    ).run(pdf)
    scenarios = res.graph.device_scenarios
    assert scenarios
    assert any("sigma_p" in layer.params for layer in scenarios[0].layer_stack)

    audit = res.graph.metadata.get("closed_loop_audit") or []
    assert audit
    assert audit[0]["residual_before"] >= 1
    assert audit[0]["residual_after"] == 0
    assert audit[0]["committed"] is True
    assert audit[0]["rolled_back"] is False

    hit = next(
        m for m in res.graph.measurements if "1E 18" in m.raw and "capture" in (m.property_name or "").lower()
    )
    assert hit.unit == "cm²"
    assert abs(hit.value - 1e-18) <= 1e-24
    assert hit.verified_by_ocr is not True
    assert hit.repair_audit["prior_readings"]


def test_end_to_end_slash_named_bulk_blend_commits_capture_cross_section(tmp_path) -> None:
    import pymupdf

    pdf = tmp_path / "slash_blend.pdf"
    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_text((72, 90), "The P3HT/PCBM absorber has a bandgap of 1.5 eV.", fontsize=10)
    page.insert_text(
        (72, 120),
        "The P3HT/PCBM absorber has a hole capture cross section = 1E 18 cm2.",
        fontsize=10,
    )
    doc.save(str(pdf))
    doc.close()

    res = Pipeline(
        verify_numbers="off",
        physics_factor_decode=True,
        closed_loop_pv_repair=True,
    ).run(pdf)
    scenarios = res.graph.device_scenarios
    assert scenarios
    assert any(
        {"bandgap", "sigma_p"} <= set(layer.params)
        for layer in scenarios[0].layer_stack
    )
    audit = res.graph.metadata.get("closed_loop_audit") or []
    assert audit and audit[0]["committed"] is True and audit[0]["rolled_back"] is False
    hit = next(
        m for m in res.graph.measurements if "1E 18" in m.raw and "capture" in (m.property_name or "").lower()
    )
    assert hit.unit == "cm²"
    assert abs(hit.value - 1e-18) <= 1e-24

