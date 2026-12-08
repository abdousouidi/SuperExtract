"""Comprehensive tests for SuperExtract v1.0 metrology, SI/UCUM algebra, prose parsing, and visual verification."""

from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path
from unittest.mock import patch

import pytest

from superextract.graph.model import (
    DocumentGraph,
    GraphNode,
    PageGraphSummary,
    SpanNode,
    TableCellNode,
    TableNode,
)
from superextract.metrology import (
    ParsedUnit,
    calibrate_and_verify_graph,
    convert_unit_compositional,
    extract_graph_measurements,
    parse_compound_unit,
)
from superextract.metrology.verifier import (
    _match_ocr_to_measurement,
    _parse_ocr_numeric_tokens,
    _readings_agree_on_conflict,
)
from superextract.normalize import (
    convert_to_si_base,
    extract_header_unit,
    extract_si_quantities,
    normalize_si_text,
    parse_recognized_unit,
    parse_table_cell_with_unit,
)


# ---------------------------------------------------------------------------
# 1. Compositional SI & UCUM Unit Algebra
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("raw_unit", "val", "expected_si_val", "expected_si_unit", "expected_dim"),
    [
        ("mL/min", 60.0, 1e-6, "m³·s⁻¹", "volumetric_flow_rate"),
        ("W/mK", 12.5, 12.5, "W·m⁻¹·K⁻¹", "thermal_conductivity"),
        ("W/(m·K)", 15.0, 15.0, "W·m⁻¹·K⁻¹", "thermal_conductivity"),
        ("W m⁻¹ K⁻¹", 398.0, 398.0, "W·m⁻¹·K⁻¹", "thermal_conductivity"),
        ("F/g", 245.0, 245000.0, "F·kg⁻¹", "specific_capacitance"),
        ("mAh/g", 150.0, 540000.0, "C·kg⁻¹", "specific_capacity"),
        ("mAh/cm²", 2.0, 72000.0, "C·m⁻²", "areal_capacity"),
        ("mA/cm²", 10.0, 100.0, "A·m⁻²", "current_density"),
        ("Ω·cm", 5.0, 0.05, "Ω·m", "resistivity"),
        ("S/cm", 1.5, 150.0, "S·m⁻¹", "electrical_conductivity"),
        ("kPa.m3/kg", 2.0, 2000.0, "m²·s⁻²", "specific_energy"),
        ("J kg⁻¹ K⁻¹", 4184.0, 4184.0, "J·kg⁻¹·K⁻¹", "specific_heat_capacity"),
        ("kg m⁻³", 1000.0, 1000.0, "kg·m⁻³", "mass_concentration"),
        ("mJ/(cm²·s)", 100.0, 1000.0, "J·m⁻²·s⁻¹", "heat_flux"),
        ("ug/mL", 50.0, 0.05, "kg·m⁻³", "mass_concentration"),
        ("umol/L", 100.0, 0.1, "mol·m⁻³", "molar_concentration"),
        ("mol/L", 2.0, 2000.0, "mol·m⁻³", "molar_concentration"),
        ("m²/g", 500.0, 5e5, "m²·kg⁻¹", "specific_surface_area"),
        ("Wh/L", 200.0, 7.2e8, "J·m⁻³", "energy_density"),
        ("W/L", 50.0, 5e4, "W·m⁻³", "power_density"),
        ("Cel", 25.0, 298.15, "K", "temperature"),
        ("[degF]", 212.0, 373.15, "K", "temperature"),
        ("cm2", 4.0, 4e-4, "m²", "area"),
        ("m3", 2.0, 2.0, "m³", "volume"),
        ("kat", 1.0, 1.0, "kat", "catalytic_activity"),
        ("Bq", 10.0, 10.0, "Bq", "frequency"),
        ("Gy", 2.0, 2.0, "Gy", "specific_energy"),
        ("Sv", 0.1, 0.1, "Sv", "specific_energy"),
        ("lm", 800.0, 800.0, "lm", "luminous_intensity"),
        ("lx", 500.0, 500.0, "lx", "illuminance"),
        ("Wb", 1.0, 1.0, "Wb", "magnetic_flux"),
        ("H", 0.5, 0.5, "H", "inductance"),
        ("sr", 2.0, 2.0, "sr", "dimensionless"),
        ("dB", 20.0, 20.0, "dB", "dimensionless"),
        ("deg", 180.0, 3.141592653589793, "rad", "dimensionless"),
        ("kDa", 50.0, 50000.0 * 1.66053906660e-27, "kg", "mass"),
        ("kg·s⁻²·K⁻¹", 3.0, 3.0, "kg·s⁻²·K⁻¹", "M·T⁻²·Θ⁻¹"),
        ("N·m/J", 1.0, 1.0, "1", "dimensionless"),
        ("°C/min", 10.0, 10.0 / 60.0, "K·s⁻¹", "temperature_ramp_rate"),
    ],
)
def test_compositional_unit_algebra_positive(
    raw_unit: str,
    val: float,
    expected_si_val: float,
    expected_si_unit: str,
    expected_dim: str,
) -> None:
    parsed = parse_compound_unit(raw_unit)
    assert isinstance(parsed, ParsedUnit)
    conv = convert_unit_compositional(val, raw_unit)
    assert conv is not None
    si_val, si_unit, dim = conv
    assert si_val == pytest.approx(expected_si_val, rel=1e-9)
    assert si_unit == expected_si_unit
    assert dim == expected_dim


@pytest.mark.parametrize(
    "token",
    [
        "in",
        "at",
        "on",
        "or",
        "as",
        "is",
        "no",
        "a",
        "us",
        "4K",
        "A100",
        "2020s",
        "H2O",
        "CO2",
        "N2",
        "Section 2A",
        "$500m",
        "mold",
        "calm",
        "Al",
        "Hg",
        "apples",
        "",
        "/",
        "()",
        "m/",
        "/m",
    ],
)
def test_compositional_unit_strict_negative_controls(token: str) -> None:
    assert parse_compound_unit(token) is None
    assert convert_unit_compositional(1.0, token) is None


# ---------------------------------------------------------------------------
# 2. pdflatex / siunitx & CODATA Upgrades in normalize/si.py
# ---------------------------------------------------------------------------


def test_siunitx_circle_degrees_and_codata_uncertainty() -> None:
    src = (
        "T = 25 ◦C (77 ∘F), math f ∘ g stays intact. "
        "Thermal conductivity k = 12.5(3) W m⁻¹ K⁻¹, "
        "bandgap = 1.234(15) eV, annealing T = 400(12) K, "
        "step = 1.23(4) × 10⁻³ m, CTE = -3.4 × 10⁻⁵ K⁻¹. "
        "Ignore Table 1(a), 300(2023), 300(2023) K, Section 2(1), Section 2(1) K, and bare 12.5(3)."
    )
    norm = normalize_si_text(src)
    assert "25 °C (77 °F)" in norm
    assert "f ∘ g" in norm
    assert "12.5(3) W·m⁻¹·K⁻¹" in norm
    assert "1.234(15) eV" in norm
    assert "400(12) K" in norm
    assert "Table 1(a), 300(2023), 300(2023) K, Section 2(1), Section 2(1) K, and bare 12.5(3)" in norm
    assert normalize_si_text(norm) == norm  # idempotent

    qs = extract_si_quantities(src)
    for q in qs:
        assert src[q.start : q.end] == q.raw

    assert len(qs) == 7
    assert (qs[0].value, qs[0].unit, qs[0].si_base_value) == (25.0, "°C", pytest.approx(298.15))
    assert (qs[1].value, qs[1].unit, qs[1].si_base_value) == (77.0, "°F", pytest.approx(298.15))

    assert qs[2].value == pytest.approx(12.5)
    assert qs[2].uncertainty == pytest.approx(0.3)
    assert qs[2].unit == "W·m⁻¹·K⁻¹"
    assert qs[2].si_base_value == pytest.approx(12.5)

    assert qs[3].value == pytest.approx(1.234)
    assert qs[3].uncertainty == pytest.approx(0.015)
    assert qs[3].unit == "eV"

    assert qs[4].value == pytest.approx(400.0)
    assert qs[4].uncertainty == pytest.approx(12.0)
    assert qs[4].unit == "K"

    assert qs[5].value == pytest.approx(1.23e-3)
    assert qs[5].uncertainty == pytest.approx(4e-5)
    assert qs[5].unit == "m"

    assert qs[6].value == pytest.approx(-3.4e-5)
    assert qs[6].unit == "K⁻¹"


def test_siunitx_spaced_compounds_and_qtyrange() -> None:
    text = (
        "Pressure varied from 10 MPa to 20 MPa and temperature 10 to 20 °C. "
        "Properties: 4.2 J kg⁻¹ K⁻¹, 25 J mol⁻¹ K⁻¹, 1000 kg m⁻³, "
        "2.7 g cm⁻³, 15 m s⁻¹, 9.81 m s⁻², 0.5 S cm⁻¹, 2.0 mol L⁻¹, "
        "5.0 Ω cm, 12 W m⁻² K⁻¹, 245 F/g, 45 kPa.m3/kg."
    )
    qs = extract_si_quantities(text)
    for q in qs:
        assert text[q.start : q.end] == q.raw

    assert (qs[0].value, qs[0].range_min, qs[0].range_max, qs[0].unit) == (15.0, 10.0, 20.0, "MPa")
    assert (qs[1].value, qs[1].range_min, qs[1].range_max, qs[1].unit) == (15.0, 10.0, 20.0, "°C")

    units_got = [q.unit for q in qs[2:]]
    assert units_got == [
        "J·kg⁻¹·K⁻¹",
        "J·mol⁻¹·K⁻¹",
        "kg·m⁻³",
        "g·cm⁻³",
        "m·s⁻¹",
        "m·s⁻²",
        "S·cm⁻¹",
        "mol·L⁻¹",
        "Ω·cm",
        "W·m⁻²·K⁻¹",
        "F/g",
        "kPa·m³/kg",
    ]
    assert all(q.si_base_value is not None for q in qs)
    assert convert_to_si_base(245.0, "F/g") == (pytest.approx(245000.0), "F·kg⁻¹", "specific_capacitance")
    assert parse_recognized_unit("mJ/(cm²·s)") == "mJ/(cm²·s)"
    assert extract_header_unit("Transport: κ (W/mK)") == "W/mK"


def test_fresh_process_metrology_and_normalize_no_circular_import() -> None:
    for code in (
        "from superextract.normalize import convert_unit_compositional, parse_compound_unit; "
        "assert parse_compound_unit('F/g').dimension == 'specific_capacitance'",
        "from superextract.metrology import parse_compound_unit, extract_graph_measurements, calibrate_and_verify_graph; "
        "p = parse_compound_unit('W m⁻¹ K⁻¹'); assert p is not None and p.dimension == 'thermal_conductivity'",
    ):
        proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
        assert proc.returncode == 0, proc.stderr


# ---------------------------------------------------------------------------
# 3. Domain-Agnostic Prose Clause Parser & Multi-Row Table Extraction
# ---------------------------------------------------------------------------


def test_figure_panel_label_is_not_a_current() -> None:
    node = GraphNode(node_id="caption", kind="paragraph", page=1,
                     text="Fig. 5 A Schematic. The current was 5 A.", bbox=(0, 0, 300, 30))
    graph = DocumentGraph(source_path="figure.pdf", nodes=[node])
    records = extract_graph_measurements(graph)
    assert [record.raw for record in records] == ["5 A"]
    assert records[0].start == node.text.index("5 A", node.text.index("current"))


def test_domain_agnostic_prose_five_domains_and_enricher() -> None:
    prose = (
        "Compound 4b exhibited an IC50 of 14.2 nM at pH 7.4. "
        "Plasma half-life of drug X was 3.4 h in murine serum. "
        "Activated carbon achieved a specific capacitance of 245 F/g at 1 A/g. "
        "ResNet-50 demonstrated an inference latency of 4.8 ms under FP16 precision. "
        "Inference latency of ResNet-50 was 4.8 ms. "
        "MOF-5 showed a specific surface area of 3200 m²/g under nitrogen sorption. "
        "Silicon exhibited a thermal conductivity (κ) = 148 W/(m·K) at 300 K. "
        "Graphene oxide with a sheet resistance of 120 Ω·cm retained stability."
    )
    node = GraphNode(node_id="p1_b1", kind="paragraph", page=1, text=prose, bbox=(50.0, 50.0, 550.0, 250.0))
    graph = DocumentGraph(source_path="five_domains.pdf", nodes=[node])

    records = extract_graph_measurements(graph)
    by_raw = {r.raw: r for r in records}

    # Biomedicine
    m_ic50 = by_raw["14.2 nM"]
    assert m_ic50.entity == "Compound 4b"
    assert m_ic50.property_name == "IC50"
    assert m_ic50.condition == "at pH 7.4"

    m_t12 = by_raw["3.4 h"]
    assert m_t12.entity == "drug X"
    assert m_t12.property_name == "Plasma half-life"
    assert m_t12.condition == "in murine serum"

    # Electrochemistry
    m_cap = by_raw["245 F/g"]
    assert m_cap.entity == "Activated carbon"
    assert m_cap.property_name == "specific capacitance"
    assert m_cap.condition == "at 1 A/g"
    assert m_cap.dimension == "specific_capacitance"

    # CS / ML
    ml_recs = [r for r in records if r.raw == "4.8 ms"]
    assert len(ml_recs) == 2
    assert ml_recs[0].entity == "ResNet-50"
    assert ml_recs[0].property_name == "inference latency"
    assert ml_recs[0].condition == "under FP16 precision"
    assert ml_recs[1].entity == "ResNet-50"
    assert ml_recs[1].property_name == "Inference latency"

    # Chemistry
    m_ssa = by_raw["3200 m²/g"]
    assert m_ssa.entity == "MOF-5"
    assert m_ssa.property_name == "specific surface area"
    assert m_ssa.condition == "under nitrogen sorption"

    # Physics
    m_k = by_raw["148 W/(m·K)"]
    assert m_k.entity == "Silicon"
    assert m_k.property_name == "thermal conductivity"
    assert m_k.condition == "at 300 K"

    # Appositive with-PP
    m_sr = by_raw["120 Ω·cm"]
    assert m_sr.entity == "Graphene oxide"
    assert m_sr.property_name == "sheet resistance"

    # Custom prose_enricher hook
    def custom_enricher(txt: str, recs: list) -> list:
        for r in recs:
            if r.raw == "14.2 nM":
                r.entity = "Compound 4b (enriched)"
        return recs

    enriched = extract_graph_measurements(graph, prose_enricher=custom_enricher)
    assert any(r.entity == "Compound 4b (enriched)" for r in enriched)


def test_multirow_merged_table_headers_and_transposed_table() -> None:
    # Multi-row merged header table with explicit col_headers
    rows_multi = [
        ["Material", "Transport", "Transport"],
        ["", "κ (W/mK)", "c_p (J kg⁻¹ K⁻¹)"],
        ["Copper", "398(5)", "385"],
        ["Silicon", "148", "700"],
    ]
    cells_multi = [
        TableCellNode(row=2, col=1, text="398(5)", bbox=(120.0, 140.0, 200.0, 160.0)),
        TableCellNode(row=2, col=2, text="385", bbox=(200.0, 140.0, 280.0, 160.0)),
    ]
    tbl_multi = TableNode(
        node_id="tbl_multi",
        page=1,
        rows=rows_multi,
        bbox=(40.0, 100.0, 320.0, 200.0),
        cells=cells_multi,
        header_rows=2,
        col_headers=["Material", "Transport: κ (W/mK)", "Transport: c_p (J kg⁻¹ K⁻¹)"],
    )

    # Transposed property-row table (col 0 has property + unit)
    rows_trans = [
        ["Property", "Device-A", "Device-B"],
        ["Specific Capacitance (F/g)", "245", "310"],
        ["Areal Capacity (mAh/cm²)", "2.5", "3.1"],
    ]
    tbl_trans = TableNode(
        node_id="tbl_trans",
        page=1,
        rows=rows_trans,
        bbox=(40.0, 240.0, 320.0, 340.0),
    )

    graph = DocumentGraph(
        source_path="tables.pdf",
        nodes=[
            GraphNode(node_id="tbl_multi", kind="table", page=1, text="", bbox=tbl_multi.bbox, table=tbl_multi, reading_order=1),
            GraphNode(node_id="tbl_trans", kind="table", page=1, text="", bbox=tbl_trans.bbox, table=tbl_trans, reading_order=2),
        ],
        tables=[tbl_multi, tbl_trans],
    )
    recs = extract_graph_measurements(graph)
    assert len(recs) == 8

    # Multi-row table assertions (CODATA cell 398(5) + exact bbox + header_rows=2 skipped header rows)
    assert recs[0].entity == "Copper"
    assert recs[0].property_name == "Transport: κ"
    assert recs[0].value == pytest.approx(398.0)
    assert recs[0].uncertainty == pytest.approx(5.0)
    assert recs[0].unit == "W/mK"
    assert recs[0].bbox == (120.0, 140.0, 200.0, 160.0)
    assert recs[0].node_id == "tbl_multi"

    assert recs[1].entity == "Copper"
    assert recs[1].property_name == "Transport: c_p"
    assert recs[1].unit == "J·kg⁻¹·K⁻¹"

    # Transposed table assertions
    assert recs[4].entity == "Device-A"
    assert recs[4].property_name == "Specific Capacitance"
    assert recs[4].value == pytest.approx(245.0)
    assert recs[4].unit == "F/g"
    assert recs[7].entity == "Device-B"
    assert recs[7].property_name == "Areal Capacity"
    assert recs[7].unit == "mAh/cm²"

    # GraphEdge measured_in provenance recorded
    assert any(e.source_id == "tbl_multi" and e.relation == "measured_in" for e in graph.edges)
    assert any(e.source_id == "tbl_trans" and e.relation == "measured_in" for e in graph.edges)


# ---------------------------------------------------------------------------
# 4. Visual Verifier: Sign / Decimal / Exponent & Risk Gating
# ---------------------------------------------------------------------------


def test_ocr_token_sign_decimal_exponent_matching_regressions() -> None:
    from superextract.graph.model import MeasurementRecord

    def _m(raw: str, val: float, **kw) -> MeasurementRecord:
        return MeasurementRecord(raw=raw, value=val, unit="m", canonical=raw, page=1, bbox=(0, 0, 10, 10), **kw)

    # -5.2 MUST FAIL against +5.2 or 5.2
    assert not _match_ocr_to_measurement(_m("-5.2 m", -5.2), _parse_ocr_numeric_tokens("+5.2 m"))
    assert not _match_ocr_to_measurement(_m("-5.2 m", -5.2), _parse_ocr_numeric_tokens("5.2 m"))
    assert _match_ocr_to_measurement(_m("-5.2 m", -5.2), _parse_ocr_numeric_tokens("-5.2 m"))

    # 5.2 MUST NEVER match 52
    assert not _match_ocr_to_measurement(_m("5.2 m", 5.2), _parse_ocr_numeric_tokens("52 m"))
    assert _match_ocr_to_measurement(_m("5.2 m", 5.2), _parse_ocr_numeric_tokens("5.2 m"))

    # 3.4e-5 MUST FAIL against 3.4e5 or 3.4*105
    m_sci = _m("3.4 × 10⁻⁵ K⁻¹", 3.4e-5)
    assert not _match_ocr_to_measurement(m_sci, _parse_ocr_numeric_tokens("3.4 x 10^5 K^-1"))
    assert not _match_ocr_to_measurement(m_sci, _parse_ocr_numeric_tokens("3.4 * 105 K^-1"))
    assert not _match_ocr_to_measurement(m_sci, _parse_ocr_numeric_tokens("3.4 x 10°5 K*-1"))
    assert _match_ocr_to_measurement(m_sci, _parse_ocr_numeric_tokens("3.4 x 10*-5 K*-1"))
    assert _match_ocr_to_measurement(m_sci, _parse_ocr_numeric_tokens("3.4 x 10%-5 K*-1"))

    # Ranges: 10-20 °C parses as +10 and +20 (NOT -20!)
    m_rng = _m("10–20 °C", 15.0, range_min=10.0, range_max=20.0)
    assert _match_ocr_to_measurement(m_rng, _parse_ocr_numeric_tokens("10-20 °C"))
    assert not _match_ocr_to_measurement(m_rng, _parse_ocr_numeric_tokens("-10 to 20 °C"))

    # CODATA: 12.5(3) vs 12.5(8)
    m_cod = _m("12.5(3) W/mK", 12.5, uncertainty=0.3)
    assert _match_ocr_to_measurement(m_cod, _parse_ocr_numeric_tokens("12.5(3) W/mK"))
    assert not _match_ocr_to_measurement(m_cod, _parse_ocr_numeric_tokens("12.5(8) W/mK"))


@pytest.mark.skipif(shutil.which("tesseract") is None, reason="tesseract binary required for visual crop verification")
def test_real_pdf_batched_verifier_modes_and_mismatch_regression(tmp_path: Path) -> None:
    import pymupdf

    pdf_path = tmp_path / "metrology_verify.pdf"
    doc = pymupdf.open()
    page = doc.new_page(width=612, height=792)
    items = [
        ("Length was -5.2 m.", (72, 100), "-5.2 m"),
        ("Width was 52 m.", (72, 140), "52 m"),
        ("Coeff was 3.4 x 10^-5 K^-1.", (72, 180), "3.4 x 10^-5 K^-1"),
        ("Coeff2 was 3.4 x 10^5 K^-1.", (72, 220), "3.4 x 10^5 K^-1"),
        ("Clean was 25.0 °C.", (72, 260), "25.0 °C"),
        ("Cond was 12.5(3) W/mK.", (72, 300), "12.5(3) W/mK"),
    ]
    for line, pos, _ in items:
        page.insert_text(pos, line, fontsize=14)
    doc.save(str(pdf_path))
    doc.close()

    doc = pymupdf.open(str(pdf_path))
    nodes = []
    for idx, (line, _, target) in enumerate(items):
        rect = doc[0].search_for(target)[0]
        bbox = (float(rect.x0), float(rect.y0), float(rect.x1), float(rect.y1))
        s = line.index(target)
        nodes.append(
            GraphNode(
                node_id=f"n{idx}",
                kind="paragraph",
                page=1,
                text=line,
                bbox=bbox,
                spans=[SpanNode(text=target, page=1, bbox=bbox, char_start=s, char_end=s + len(target))],
            )
        )
    doc.close()

    def _fresh_graph() -> DocumentGraph:
        g = DocumentGraph(
            source_path=str(pdf_path),
            nodes=[
                GraphNode(
                    node_id=n.node_id,
                    kind=n.kind,
                    page=n.page,
                    text=n.text,
                    bbox=n.bbox,
                    spans=list(n.spans),
                )
                for n in nodes
            ],
            page_summaries=[
                PageGraphSummary(
                    page=1,
                    width=612.0,
                    height=792.0,
                    backend="pymupdf",
                    char_count=150,
                    printable_ratio=1.0,
                    garbage_ratio=0.0,
                )
            ],
        )
        extract_graph_measurements(g)
        return g

    # 1. Mode "off": zero Tesseract calls, all unverified
    g_off = _fresh_graph()
    calibrate_and_verify_graph(g_off, pdf_path=pdf_path, verify_numbers="off")
    assert g_off.metadata["verification_stats"] == {
        "mode": "off",
        "total": 6,
        "checked": 0,
        "verified": 0,
        "mismatched": 0,
        "skipped": 0,
    }
    assert all(m.verification_status == "unverified" and m.verified_by_ocr is None for m in g_off.measurements)

    # 2. Mode "auto": skips clean ordinary numbers (52 m, 25.0 °C), checks 4 risky items
    g_auto = _fresh_graph()
    calibrate_and_verify_graph(g_auto, pdf_path=pdf_path, verify_numbers="auto", dpi=250)
    assert g_auto.metadata["verification_stats"] == {
        "mode": "auto",
        "total": 6,
        "checked": 4,
        "verified": 4,
        "mismatched": 0,
        "skipped": 2,
    }
    assert g_auto.measurements[0].verification_status == "verified"
    assert g_auto.measurements[1].verification_status == "skipped"
    assert g_auto.measurements[1].verified_by_ocr is None
    assert g_auto.measurements[4].verification_status == "skipped"

    # 3. Mode "all": batched contact sheet verifies all 6 clean matches
    g_all = _fresh_graph()
    calibrate_and_verify_graph(g_all, pdf_path=pdf_path, verify_numbers="all", dpi=250)
    assert g_all.metadata["verification_stats"] == {
        "mode": "all",
        "total": 6,
        "checked": 6,
        "verified": 6,
        "mismatched": 0,
        "skipped": 0,
    }
    assert all(m.verified_by_ocr is True and m.verification_status == "verified" for m in g_all.measurements)

    # 4. Corrupt text layer claims vs real visual PDF glyphs -> ALL 5 corruptions caught!
    g_bad = _fresh_graph()
    g_bad.measurements[0].value, g_bad.measurements[0].raw = 5.2, "+5.2 m"          # visual is -5.2 m
    g_bad.measurements[1].value, g_bad.measurements[1].raw = 5.2, "5.2 m"           # visual is 52 m
    g_bad.measurements[2].value, g_bad.measurements[2].raw = 3.4e5, "3.4 × 10⁵ K⁻¹" # visual is 3.4e-5
    g_bad.measurements[3].value, g_bad.measurements[3].raw = 3.4e-5, "3.4 × 10⁻⁵ K⁻¹" # visual is 3.4e5
    g_bad.measurements[5].uncertainty, g_bad.measurements[5].raw = 0.8, "12.5(8) W/mK" # visual is 12.5(3)

    calibrate_and_verify_graph(g_bad, pdf_path=pdf_path, verify_numbers="all", dpi=250)
    assert g_bad.metadata["verification_stats"]["mismatched"] == 5
    for idx in (0, 1, 2, 3, 5):
        assert g_bad.measurements[idx].verified_by_ocr is False
        assert g_bad.measurements[idx].verification_status == "mismatch"
    assert g_bad.measurements[4].verification_status == "verified"
    assert len(g_bad.warnings) == 5


def test_mocked_verifier_rejects_sign_decimal_and_dropped_exponent(tmp_path: Path) -> None:
    import pymupdf

    pdf_path = tmp_path / "dummy.pdf"
    doc = pymupdf.open()
    page = doc.new_page(width=400, height=400)
    page.insert_text((50, 100), "placeholder", fontsize=12)
    doc.save(str(pdf_path))
    doc.close()

    text = "Values were -5.2 m, 5.2 m, and 3.4 × 10⁻⁵ K⁻¹."
    node = GraphNode(node_id="n1", kind="paragraph", page=1, text=text, bbox=(40.0, 80.0, 300.0, 120.0))
    graph = DocumentGraph(
        source_path=str(pdf_path),
        nodes=[node],
        page_summaries=[
            PageGraphSummary(
                page=1, width=400.0, height=400.0, backend="pymupdf",
                char_count=len(text), printable_ratio=1.0, garbage_ratio=0.0,
            )
        ],
    )
    extract_graph_measurements(graph)
    assert len(graph.measurements) == 3

    fake_ocr = {
        0: "+5.2 m",        # sign mismatch against -5.2 m
        1: "52 m",          # decimal loss against 5.2 m
        2: "3.4 * 105 K-1", # dropped superscript minus against 3.4e-5
    }
    with (
        patch("superextract.metrology.verifier.shutil.which", return_value="/usr/bin/tesseract"),
        patch("superextract.metrology.verifier._verify_page_crops_batched", return_value=fake_ocr),
    ):
        calibrate_and_verify_graph(graph, pdf_path=pdf_path, verify_numbers="all")

    assert graph.metadata["verification_stats"]["mismatched"] == 3
    assert all(m.verification_status == "mismatch" and m.verified_by_ocr is False for m in graph.measurements)


def test_information_units_and_prose_relational_regressions() -> None:
    p_gb = parse_compound_unit("GB")
    assert p_gb is not None
    assert p_gb.si_base_unit == "B"
    assert p_gb.dimension == "information"
    assert p_gb.scale_to_si == pytest.approx(1e9)

    p_gbps = parse_compound_unit("GB/s")
    assert p_gbps is not None
    assert p_gbps.si_base_unit == "B·s⁻¹"
    assert p_gbps.dimension == "data_rate"
    assert p_gbps.scale_to_si == pytest.approx(1e9)

    text = (
        "Steady-state thermal bridge measurements demonstrated that SiC-NW\n"
        "thermal conductivity reached 12.5(3) W·m⁻¹·K⁻¹ at ambient chamber temperature of 25.0 °C [1, 2]. "
        "Fused attention kernels reduced FlashAttn-3 inference latency to 1.85 ms "
        "while constraining peak memory footprint to 48.2 GB at sustained board power of 320.0 W [1, 2]. "
        "Post-reaction desorption confirmed that Ir1-MgO retained 93.1% selectivity after 120.0 h stream operation [3]."
    )
    graph = DocumentGraph(
        source_path="prose_regressions.pdf",
        nodes=[
            GraphNode(node_id="h_abs", kind="heading", page=1, text="Abstract", level=2, bbox=(40, 40, 200, 60)),
            GraphNode(node_id="p_1", kind="paragraph", page=1, text=text, bbox=(40, 70, 560, 220)),
        ],
    )
    recs = extract_graph_measurements(graph)
    by_raw = {r.raw: r for r in recs}

    m_sic = by_raw["12.5(3) W·m⁻¹·K⁻¹"]
    assert m_sic.entity == "SiC-NW"
    assert m_sic.property_name == "thermal conductivity"
    assert m_sic.condition == "at ambient chamber temperature of 25.0 °C"

    m_c = by_raw["25.0 °C"]
    assert m_c.entity == "chamber"
    assert m_c.property_name == "temperature"

    m_lat = by_raw["1.85 ms"]
    assert m_lat.entity == "FlashAttn-3"
    assert m_lat.property_name == "inference latency"

    m_gb = by_raw["48.2 GB"]
    assert m_gb.entity == "FlashAttn-3"
    assert m_gb.property_name == "peak memory footprint"
    assert m_gb.si_base_unit == "B"
    assert m_gb.dimension == "information"

    m_sel = by_raw["93.1%"]
    assert m_sel.entity == "Ir1-MgO"
    assert m_sel.property_name == "selectivity"
    assert m_sel.condition == "after 120.0 h stream operation"


def test_explicit_leading_plus_prose_and_table_extraction() -> None:
    prose = "Enthalpy reached +42.8 kJ/mol at +18.5 °C while 12.5 +/- 0.3 µm and x^2 + y^2 stayed clean."
    qs = extract_si_quantities(prose)
    assert [(q.raw, q.value, q.unit) for q in qs] == [
        ("+42.8 kJ/mol", 42.8, "kJ/mol"),
        ("+18.5 °C", 18.5, "°C"),
        ("12.5 +/- 0.3 µm", 12.5, "µm"),
    ]
    assert normalize_si_text("x^2 + y^2") == "x^2 + y^2"

    tbl_q = parse_table_cell_with_unit("+42.8", "kJ/mol", page=1, decimal_comma="auto")
    assert tbl_q is not None
    assert tbl_q.value == pytest.approx(42.8)
    assert tbl_q.raw == "+42.8"


@pytest.mark.skipif(shutil.which("tesseract") is None, reason="tesseract binary required for visual crop verification")
def test_multiscale_consensus_rejects_noise_and_catches_real_cmap_corruption() -> None:
    from superextract.pipeline import Pipeline

    # 1. Unit checks for multi-scale conflict consensus
    assert _readings_agree_on_conflict(
        _parse_ocr_numeric_tokens("-42.8 kJ/mol"),
        _parse_ocr_numeric_tokens("-42.8 kJ/mol"),
    )
    # Cross-scale decimal resolution ("68 h" at base DPI vs "6.8 h" at hi-res DPI)
    assert _readings_agree_on_conflict(
        _parse_ocr_numeric_tokens("68 h"),
        _parse_ocr_numeric_tokens("6.8 h"),
    )
    # Illegible superscripts lacking any exponent token on both scales must NOT confirm a conflict
    assert not _readings_agree_on_conflict(
        _parse_ocr_numeric_tokens("-3.4 x 10"),
        _parse_ocr_numeric_tokens("-3.4 x 10"),
        expected_exp=-5,
    )
    # Divergent noisy digits at two scales must be rejected
    assert not _readings_agree_on_conflict(
        _parse_ocr_numeric_tokens("-36.5"),
        _parse_ocr_numeric_tokens("-36.9"),
    )

    # 2. Real Corrupted-CMap pdflatex PDFs (when present): off misses silently, auto & all catch corruptions.
    # ``cmap_decrypt`` is pinned off here so the verifier sees the corrupted text
    # layer it is meant to catch; the Phase 2 repair path is covered by
    # ``tests/test_cmap_decrypt.py``.
    c1_pdf = Path("benchmarks/cmap_corpus/C1_cmap_sign_flip.pdf")
    c2_pdf = Path("benchmarks/cmap_corpus/C2_cmap_exponent_flip.pdf")
    if c1_pdf.is_file() and c2_pdf.is_file():
        r_c1_off = Pipeline(verify_numbers="off", cmap_decrypt=False).run(c1_pdf)
        assert r_c1_off.metadata["verification_stats"]["mismatched"] == 0
        assert any(m.raw == "+42.8" and m.value == pytest.approx(42.8) for m in r_c1_off.measurements)

        r_c1_auto = Pipeline(verify_numbers="auto", cmap_decrypt=False).run(c1_pdf)
        assert r_c1_auto.metadata["verification_stats"]["mismatched"] >= 3  # Ubuntu Tesseract 5.3 flags 3/4, macOS 5.5 flags 4/4 (0 when off)

        r_c2_auto = Pipeline(verify_numbers="auto", cmap_decrypt=False).run(c2_pdf)
        assert r_c2_auto.metadata["verification_stats"]["mismatched"] == 5

    # 3. Clean pdflatex PDFs L4 & L6: zero false-positive mismatches under verify_numbers="auto"
    for rel_path in (
        "benchmarks/pdflatex_corpus/L4_chemistry_catalysis_multipage.pdf",
        "benchmarks/pdflatex_corpus/L6_metrology_uncertainty.pdf",
    ):
        p = Path(rel_path)
        if p.is_file():
            r_clean = Pipeline(verify_numbers="auto").run(p)
            assert r_clean.metadata["verification_stats"]["mismatched"] == 0
