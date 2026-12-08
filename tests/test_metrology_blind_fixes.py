"""Unit and regression tests for Unicode, attached-unit, scientific-notation, and symbol-recovery fixes."""

from __future__ import annotations

from pathlib import Path
import time

import pytest

from superextract.graph.model import TableCellNode, TableNode
from superextract.metrology.measurements import _extract_table_measurements
from superextract.metrology.symbol_recovery import recover_missing_unit_symbols_on_page
from superextract.metrology.units import parse_compound_unit
from superextract.normalize.si import (
    extract_header_unit,
    extract_si_quantities,
    normalize_unicode,
    parse_recognized_unit,
    parse_table_cell_with_unit,
)


def test_unicode_math_alphanumeric_and_tonos_omega() -> None:
    assert normalize_unicode("LOD [𝛍M]") == "LOD [µM]"
    assert normalize_unicode("𝛀-cm") == "Ω-cm"
    assert normalize_unicode("Resistivity (Ώ-cm)") == "Resistivity (Ω-cm)"
    # Superscripts and subscripts must remain intact
    assert normalize_unicode("10⁻³ m²·s⁻¹") == "10⁻³ m²·s⁻¹"
    assert extract_header_unit("LOD [𝛍M]") == "µM"
    assert extract_header_unit("Resistivity (Ώ-cm)") == "Ω·cm"


def test_attached_percent_headers_and_table_extraction() -> None:
    for hdr, expected_prop in (
        ("Area%", "Area"),
        ("Yield%", "Yield"),
        ("Purity%", "Purity"),
        ("Porosity%", "Porosity"),
    ):
        assert extract_header_unit(hdr) == "%"
        tbl = TableNode(
            node_id="t1",
            page=1,
            rows=[["Sample", hdr], ["S1", "42.5"]],
            col_headers=["Sample", hdr],
        )
        recs = _extract_table_measurements(tbl)
        assert len(recs) == 1
        assert recs[0].property_name == expected_prop
        assert recs[0].unit == "%"
        assert recs[0].value == pytest.approx(42.5)

    assert extract_header_unit("Content wt%") == "wt%"


def test_electrical_and_tafel_units_exact_dimensions() -> None:
    for unit_str, expected_dim, expected_scale in (
        ("S/m", "electrical_conductivity", 1.0),
        ("S/cm", "electrical_conductivity", 100.0),
        ("S·cm⁻¹", "electrical_conductivity", 100.0),
        ("Ω·cm", "resistivity", 0.01),
        ("Ω-cm", "resistivity", 0.01),
        ("mV/dec", "voltage", 1e-3),
        ("mV/dec.", "voltage", 1e-3),
    ):
        assert parse_recognized_unit(unit_str) is not None
        parsed = parse_compound_unit(unit_str)
        assert parsed is not None
        assert parsed.dimension == expected_dim
        assert parsed.scale_to_si == pytest.approx(expected_scale)


def test_ascii_hyphen_and_plain_digit_scientific_exponents() -> None:
    tbl = TableNode(
        node_id="t_sci",
        page=1,
        rows=[
            ["Sample", "Electrical conductivity, σ (S/m)", "Resistivity (Ώ-cm)"],
            ["A1", "1.10 × 10-5", "9.00 × 104"],
            ["A2", "1.0 × 10-6", "2.50 × 103"],
        ],
        col_headers=["Sample", "Electrical conductivity, σ (S/m)", "Resistivity (Ώ-cm)"],
    )
    recs = _extract_table_measurements(tbl)
    assert len(recs) == 4
    by_val = sorted(recs, key=lambda r: r.value)
    assert by_val[0].value == pytest.approx(1.0e-6)
    assert by_val[0].unit == "S/m"
    assert by_val[1].value == pytest.approx(1.10e-5)
    assert by_val[1].unit == "S/m"
    assert by_val[2].value == pytest.approx(2.50e3)
    assert by_val[2].unit == "Ω·cm"
    assert by_val[3].value == pytest.approx(9.00e4)
    assert by_val[3].unit == "Ω·cm"

    # Range 10-50 m must not be misparsed as 10^-50
    rng = extract_si_quantities("10-50 m")
    assert len(rng) == 1
    assert rng[0].range_min == pytest.approx(10.0)
    assert rng[0].range_max == pytest.approx(50.0)

    q = parse_table_cell_with_unit("1.10 × 10-5", "S/m", page=1, decimal_comma="auto")
    assert q is not None
    assert q.value == pytest.approx(1.10e-5)


class _MockDoc:
    def __init__(self, xrefs: dict[int, str]) -> None:
        self._xrefs = xrefs

    def xref_object(self, xref: int) -> str:
        return self._xrefs.get(xref, "")


class _MockPage:
    def __init__(self, fonts: list[tuple], rawdict_by_clip: list[tuple[tuple[float, float, float, float], dict]]) -> None:
        self._fonts = fonts
        self._rawdict_by_clip = rawdict_by_clip

    def get_fonts(self, full: bool = True) -> list[tuple]:
        return self._fonts

    def get_text(self, mode: str, clip: tuple[float, float, float, float] | None = None) -> dict:
        if mode != "rawdict" or clip is None:
            return {}
        for box, rd in self._rawdict_by_clip:
            if abs(box[0] - clip[0]) < 1.0 and abs(box[1] - clip[1]) < 1.0:
                return rd
        return {}


def test_symbol_recovery_encoding_differences_and_pua() -> None:
    doc = _MockDoc(
        {
            10: "<< /Type /Font /BaseFont /F1 /Encoding 11 0 R >>",
            11: "<< /Type /Encoding /Differences [ 87 /Omega 109 /mu 176 /degree 197 /Angstrom ] >>",
        }
    )
    page = _MockPage(
        fonts=[(10, "cff", "Type1", "F1", "F1", "Custom", 0)],
        rawdict_by_clip=[
            (
                (100.0, 0.0, 200.0, 20.0),
                {
                    "blocks": [
                        {
                            "lines": [
                                {
                                    "spans": [
                                        {"font": "F1", "chars": [{"c": "W"}]},  # code 87 -> /Omega
                                    ]
                                }
                            ]
                        }
                    ]
                },
            ),
            (
                (200.0, 0.0, 300.0, 20.0),
                {
                    "blocks": [
                        {
                            "lines": [
                                {
                                    "spans": [
                                        {"font": "F1", "chars": [{"c": "m"}]},  # code 109 -> /mu
                                    ]
                                }
                            ]
                        }
                    ]
                },
            ),
            (
                (300.0, 0.0, 400.0, 20.0),
                {
                    "blocks": [
                        {
                            "lines": [
                                {
                                    "spans": [
                                        {"font": "F1", "chars": [{"c": "\u00b0"}]},  # code 176 -> /degree
                                    ]
                                }
                            ]
                        }
                    ]
                },
            ),
        ],
    )

    tbl = TableNode(
        node_id="t_sym",
        page=1,
        bbox=(0.0, 0.0, 400.0, 40.0),
        rows=[
            ["Coil", "ESR ( )", "tank ( )", "Temp ( )", "Gap (\uf06dm)", "R (\uf057)"],
            ["C1", "0.868", "596", "25", "10", "5"],
        ],
        col_headers=["Coil", "ESR ( )", "tank ( )", "Temp ( )", "Gap (\uf06dm)", "R (\uf057)"],
        cells=[
            TableCellNode(row=0, col=1, text="ESR ( )", bbox=(100.0, 0.0, 200.0, 20.0), is_header=True),
            TableCellNode(row=0, col=2, text="tank ( )", bbox=(200.0, 0.0, 300.0, 20.0), is_header=True),
            TableCellNode(row=0, col=3, text="Temp ( )", bbox=(300.0, 0.0, 400.0, 20.0), is_header=True),
            TableCellNode(row=0, col=4, text="Gap (\uf06dm)", bbox=(350.0, 0.0, 380.0, 20.0), is_header=True),
            TableCellNode(row=0, col=5, text="R (\uf057)", bbox=(380.0, 0.0, 400.0, 20.0), is_header=True),
        ],
    )

    updated = recover_missing_unit_symbols_on_page(doc, page, [tbl])
    assert updated > 0
    assert tbl.rows[0][1] == "ESR (Ω)"
    assert tbl.rows[0][2] == "tank (µ)"
    assert tbl.rows[0][3] == "Temp (°)"
    assert tbl.rows[0][4] == "Gap (µm)"
    assert tbl.rows[0][5] == "R (Ω)"
    assert tbl.col_headers[1] == "ESR (Ω)"
    assert tbl.cells[0].text == "ESR (Ω)"


def test_symbol_recovery_pmc13796052_p6_if_present(record_property) -> None:
    pdf_path = Path("benchmarks/blind_holdout_v1/papers/PMC13796052/article.pdf")
    if not pdf_path.exists():
        pytest.skip("PMC13796052 benchmark PDF not present")
    import pymupdf

    doc = pymupdf.open(str(pdf_path))
    try:
        page = doc[5]
        tbl = TableNode(
            node_id="p6_t1",
            page=6,
            bbox=(156.0, 265.0, 285.5, 420.0),
            rows=[["Coil", "L (nH)", "ESR ( )", "Q", "tank ( )"], ["C1", "267", "0.868", "26.2", "596"]],
            col_headers=["Coil", "L (nH)", "ESR ( )", "Q", "tank ( )"],
        )
        wall = time.perf_counter()
        cpu = time.process_time()
        res = recover_missing_unit_symbols_on_page(doc, page, [tbl])
        cpu_ms = (time.process_time() - cpu) * 1000.0
        wall_ms = (time.perf_counter() - wall) * 1000.0
        record_property("symbol_recovery_cpu_ms", cpu_ms)
        record_property("symbol_recovery_wall_ms", wall_ms)
        assert res >= 0
        # This in-process work budget excludes time when the OS schedules
        # another process. End-to-end wall time has its own replay gate.
        assert cpu_ms < 50.0, (cpu_ms, wall_ms)
    finally:
        doc.close()
