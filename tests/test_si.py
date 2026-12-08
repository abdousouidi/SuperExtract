"""Comprehensive unit tests for superextract.normalize.si."""

from __future__ import annotations

import subprocess
import sys

import pytest

from superextract.normalize import (
    convert_to_si_base,
    extract_si_quantities,
    extract_table_si_quantities,
    markdown_table,
    normalize_markdown,
    normalize_number,
    normalize_si_text,
    normalize_symbols,
    normalize_table,
    normalize_table_cell,
    normalize_unicode,
)


def test_normalize_symbols_and_dashes() -> None:
    src = (
        "R = 4.7\u2009k\u2126, d = 5\u00A0\u212B, T = 25\u2103 / 77\u2109 / 300\u202F\u212A, "
        "a\u22C5b\u2219c, \uFB00 \uFB01 \uFB02 \uFB03 \uFB04, "
        "x = \u22129.81, range 10\u201320 \u00B0C \u2014 exact\u2007value."
    )
    out = normalize_symbols(src)
    assert "4.7 kΩ" in out
    assert "5 Å" in out
    assert "25°C / 77°F / 300 K" in out
    assert "a·b·c" in out
    assert "ff fi fl ffi ffl" in out
    assert "x = -9.81" in out
    # En-dash and em-dash must remain untouched.
    assert "10\u201320 °C" in out
    assert "\u2014 exact value." in out


@pytest.mark.parametrize(
    ("raw_unit", "expected"),
    [
        ("\u03BCm", "\u00B5m"),
        ("\u03BCg", "\u00B5g"),
        ("\u03BCL", "\u00B5L"),
        ("\u03BCl", "\u00B5l"),
        ("\u03BCA", "\u00B5A"),
        ("\u03BCV", "\u00B5V"),
        ("\u03BCW", "\u00B5W"),
        ("\u03BCs", "\u00B5s"),
        ("\u03BCmol", "\u00B5mol"),
        ("\u03BCM", "\u00B5M"),
        ("\u03BCT", "\u00B5T"),
        ("\u03BCF", "\u00B5F"),
        ("\u03BCH", "\u00B5H"),
        ("\u03BC\u03A9", "\u00B5\u03A9"),
        ("\u03BC\u2126", "\u00B5\u03A9"),
        ("\u03BCPa", "\u00B5Pa"),
        ("\u03BCJ", "\u00B5J"),
        ("\u03BCN", "\u00B5N"),
        ("\u03BCHz", "\u00B5Hz"),
    ],
)
def test_normalize_symbols_greek_mu_micro_prefix(raw_unit: str, expected: str) -> None:
    assert normalize_symbols(f"10 {raw_unit}") == f"10 {expected}"


def test_normalize_symbols_preserves_standalone_greek_mu() -> None:
    text = "\u03BC = 0.5, \u03BC_0 = 1.256e-6, \u03BC-opioid, \u03BC\u03B1"
    assert normalize_symbols(text) == text


def test_normalize_unicode_preserves_superscripts_and_subscripts() -> None:
    text = "9.81 m/s\u00B2, 10 m\u00B3, s\u207B\u00B2, 10\u207B\u00B3, H\u2082O, CO\u2082, A\u030A, \uFB01lm"
    out = normalize_unicode(text)
    assert "9.81 m/s²" in out
    assert "10 m³" in out
    assert "s⁻²" in out
    assert "10⁻³" in out
    assert "H₂O" in out
    assert "CO₂" in out
    assert "Å" in out
    assert "film" in out


def test_normalize_number_modes() -> None:
    # Auto mode: only d,d or d,dd immediately followed by SI unit.
    assert normalize_number("1,23 m") == "1.23 m"
    assert normalize_number("0,05 µm") == "0.05 µm"
    assert normalize_number("9,81 m/s²") == "9.81 m/s²"
    assert normalize_number("23,5 °C") == "23.5 °C"
    assert normalize_number("1,5e-3 m") == "1.5e-3 m"
    # Auto mode must never corrupt English thousands or comma lists.
    for untouched in [
        "1,000",
        "1,000 kg",
        "1,250 m",
        "1,234,567",
        "1,234.56",
        "1,234.56 kg",
        "4,500,000 samples",
        "1,2,3",
        "1, 2, 3",
        "1,2,3 m",
        "1,2 million",
        "1,25 seconds",
        "values 1,23",
    ]:
        assert normalize_number(untouched, decimal_comma="auto") == untouched

    # Off mode: completely untouched.
    assert normalize_number("1,23 m and 0,05 µm", decimal_comma="off") == "1,23 m and 0,05 µm"

    # Force mode: European decimals converted even without units or with 3 decimals.
    assert normalize_number("1,25 m", decimal_comma="force") == "1.25 m"
    assert normalize_number("0,005 µm", decimal_comma="force") == "0.005 µm"
    assert normalize_number("1,23", decimal_comma="force") == "1.23"
    assert normalize_number("1,234", decimal_comma="force") == "1.234"
    # Multi-comma and mixed-dot numbers stay untouched even in force mode.
    assert normalize_number("1,234,567", decimal_comma="force") == "1,234,567"
    assert normalize_number("1,234.56", decimal_comma="force") == "1,234.56"
    assert normalize_number("1,2,3", decimal_comma="force") == "1,2,3"

    with pytest.raises(ValueError):
        normalize_number("1,23 m", decimal_comma="invalid")


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("1,23 m", "1.23 m"),
        ("10 µm", "10 µm"),
        ("500µm", "500 µm"),
        ("100mL", "100 mL"),
        ("25°C", "25 °C"),
        ("25℃", "25 °C"),
        ("10Ω", "10 Ω"),
        ("10Ω", "10 Ω"),
        ("10Å", "10 Å"),
        ("100ppm", "100 ppm"),
        ("500ms", "500 ms"),
        ("100MHz", "100 MHz"),
        ("100mg/L", "100 mg/L"),
        ("50W/m²", "50 W/m²"),
        ("1000m²", "1000 m²"),
        ("300m/s²", "300 m/s²"),
        ("9.81 m/s^2", "9.81 m/s²"),
        ("10 m·s^-2", "10 m·s⁻²"),
        ("25 m^2", "25 m²"),
        ("10 m^3", "10 m³"),
        ("12 cm^2", "12 cm²"),
        ("8 cm^3", "8 cm³"),
        ("4 mm^2", "4 mm²"),
        ("50 s^-1", "50 s⁻¹"),
        ("50 s^-2", "50 s⁻²"),
        ("1.5e-3m", "1.5e-3 m"),
        ("50g", "50 g"),
        ("1000g", "1000 g"),
        ("3.3V", "3.3 V"),
        ("2.5A", "2.5 A"),
        ("10um", "10 µm"),
        ("10ug", "10 µg"),
        ("10uL", "10 µL"),
        ("10uA", "10 µA"),
        ("10uV", "10 µV"),
        ("10uW", "10 µW"),
        ("10umol", "10 µmol"),
        ("10uT", "10 µT"),
        ("10uM", "10 µM"),
        ("10us", "10 µs"),
        ("10   m", "10 m"),
        ("300  K", "300 K"),
        ("4.7\tkΩ", "4.7 kΩ"),
        ("10  A", "10 A"),
        ("10\nm", "10\nm"),
        ("20\nµm", "20\nµm"),
        ("100mAh", "100 mAh"),
        ("500kWh", "500 kWh"),
        ("120mmHg", "120 mmHg"),
    ],
)
def test_normalize_si_text_positive(raw: str, expected: str) -> None:
    assert normalize_si_text(raw) == expected


@pytest.mark.parametrize(
    "text",
    [
        "1st",
        "2nd",
        "3rd",
        "4th",
        "10th",
        "20th",
        "3million",
        "5stars",
        "10times",
        "100TFLOPs",
        "Section 2A",
        "Table 1V",
        "4K video",
        "5G",
        "2020s",
        "100s",
        "10s",
        "1000t",
        "1L",
        "H2O",
        "CO2",
        "100MB",
        "16GB",
        "100Mbps",
        "50%",
        "$500m",
        "€10m",
        "1,000 kg",
        "1,234.56 kg",
        "1,234,567",
        "1,2,3",
        "for 10 us",
        "x^2 + y^2 = z^2",
        "m^2 + n^2",
        "10^6",
    ],
)
def test_normalize_si_text_negative_controls(text: str) -> None:
    out = normalize_si_text(text)
    assert out == text


def test_compound_units_not_split() -> None:
    assert normalize_si_text("100mAh") == "100 mAh"
    assert "mA h" not in normalize_si_text("100mAh")
    assert normalize_si_text("500kWh") == "500 kWh"
    assert "kW h" not in normalize_si_text("500kWh")


def test_normalize_markdown_protects_code_urls_and_base64() -> None:
    b64 = "data:image/png;base64,iVBORw0KGgo10um50g25C981ms2=="
    md = (
        "# Heading 10um\n\n"
        "  - Item 1: 25℃, 1,23 m, 1,000 kg, 9.81 m/s^2, Section 2A, 4K video\n"
        "  - Range: 10–20 °C — prose dash, μ = 0.5\n\n"
        "| Metric | Value |\n"
        "| --- | --- |\n"
        "| Density | 1,25 g/cm^3 |\n\n"
        "Inline code `10um 25℃ 1,23 m` and ``nested ` 10um`` stay untouched.\n\n"
        "```python\n"
        "thickness = '10um'\n"
        "temp = '25℃'\n"
        "```\n\n"
        "~~~\n"
        "x = 50g\n"
        "~~~\n\n"
        f"See [10um report](https://example.com/10um/50g?q=1,23m) and ![50g plot]({b64}).\n"
        "Bare URL: https://example.org/test_(10m)/50g.\n"
    )
    out = normalize_markdown(md)
    # Prose & tables normalized.
    assert "# Heading 10 µm" in out
    assert "  - Item 1: 25 °C, 1.23 m, 1,000 kg, 9.81 m/s², Section 2A, 4K video" in out
    assert "  - Range: 10–20 °C — prose dash, μ = 0.5" in out
    assert "| Density | 1.25 g/cm³ |" in out
    assert "[10 µm report](https://example.com/10um/50g?q=1,23m)" in out
    assert f"![50 g plot]({b64})" in out
    # Protected code blocks, inline code, and URLs untouched.
    assert "`10um 25℃ 1,23 m`" in out
    assert "``nested ` 10um``" in out
    assert "thickness = '10um'\ntemp = '25℃'" in out
    assert "~~~\nx = 50g\n~~~" in out
    assert "https://example.org/test_(10m)/50g." in out
    # Indentation & newlines preserved, idempotent.
    assert out == normalize_markdown(out)


def test_extract_si_quantities_and_offsets() -> None:
    b64 = "data:image/png;base64,AAAA10umBBBB50gCCCC"
    text = (
        "Thickness 12.5\u2009μm, g = \u22129,81 m/s^2, T = 25℃ (300 K), "
        "R = 4.7 kΩ, f = 100 MHz, m = 1,000 kg, p = 50%, t = 10 s, w = 50g, "
        "d = 1,23 m, tiny = 0,005 µm. "
        "Ignore 1st, 4th, 20th, 3million, 100TFLOPs, Section 2A, 4K, 2020s, 100s, H2O, CO2, 1,2,3 m, $500m, for 10 us. "
        f"Ignore `99 µm` and ```\n88 kg\n``` and [link](https://example.com/77m) and ![img]({b64})."
    )
    qs = extract_si_quantities(text)
    for q in qs:
        assert text[q.start : q.end] == q.raw

    got = [(q.value, q.unit, q.canonical) for q in qs]
    assert got == [
        (12.5, "µm", "12.5 µm"),
        (-9.81, "m/s²", "-9.81 m/s²"),
        (25.0, "°C", "25 °C"),
        (300.0, "K", "300 K"),
        (4.7, "kΩ", "4.7 kΩ"),
        (100.0, "MHz", "100 MHz"),
        (1000.0, "kg", "1000 kg"),
        (50.0, "%", "50%"),
        (10.0, "s", "10 s"),
        (50.0, "g", "50 g"),
        (1.23, "m", "1.23 m"),
        (0.005, "µm", "0.005 µm"),
    ]


def test_tables_and_markdown_table() -> None:
    assert normalize_table_cell(None) == ""
    assert normalize_table_cell("  1,23   m  ") == "1.23 m"
    assert normalize_table_cell("1,000 kg", decimal_comma="auto") == "1,000 kg"
    assert normalize_table_cell("1,23", decimal_comma="auto") == "1,23"
    assert normalize_table_cell("1,23", decimal_comma="force") == "1.23"
    assert normalize_table_cell("m/s^2") == "m/s²"
    assert normalize_table_cell("um") == "µm"
    assert normalize_table_cell("us") == "us"

    rows_auto = [["Value", "Unit"], ["1,23 m/s^2", "1,000 kg"], ["10   \u03BCm", None]]
    norm_auto = normalize_table(rows_auto, decimal_comma="auto")
    assert norm_auto == [["Value", "Unit"], ["1.23 m/s²", "1,000 kg"], ["10 µm", ""]]

    rows_force = [["Value", "Unit"], ["1,23", "m/s^2"], ["0,005", "um"]]
    norm_force = normalize_table(rows_force, decimal_comma="force")
    assert norm_force == [["Value", "Unit"], ["1.23", "m/s²"], ["0.005", "µm"]]

    assert markdown_table([]) == ""
    assert markdown_table([[], []]) == ""
    irregular = [["A|B", "Line1\r\nLine2"], ["x\ny\rz"]]
    md = markdown_table(irregular)
    assert md == "| A\\|B | Line1 Line2 |\n| --- | --- |\n| x y z |  |"


def test_fresh_process_no_circular_import() -> None:
    code = (
        "from superextract.normalize import extract_si_quantities; "
        "qs = extract_si_quantities('12.5 µm'); "
        "assert len(qs) == 1 and qs[0].canonical == '12.5 µm'"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr


def test_edge_cases_ranges_percentages_and_performance() -> None:
    # Hyphen & en-dash ranges extract midpoint with range_min/range_max, while
    # standalone negative values remain negative non-range quantities.
    qs_hyphen = extract_si_quantities("10-20 °C and at -20 °C")
    assert [(q.value, q.unit, q.range_min, q.range_max) for q in qs_hyphen] == [
        (15.0, "°C", 10.0, 20.0),
        (-20.0, "°C", None, None),
    ]

    qs_endash = extract_si_quantities("10\u201320 °C")
    assert [(q.value, q.unit, q.range_min, q.range_max) for q in qs_endash] == [
        (15.0, "°C", 10.0, 20.0)
    ]

    # Percentages & dotted version/IP strings.
    assert normalize_si_text("12,5%") == "12.5%"
    assert normalize_si_text("1,000%") == "1,000%"
    assert normalize_si_text("1.2.3.4 m") == "1.2.3.4 m"
    assert extract_si_quantities("1.2.3.4 m") == []
    assert [(q.value, q.unit, q.canonical) for q in extract_si_quantities("12,5%")] == [
        (12.5, "%", "12.5%")
    ]

    # Attached compound caret & u-prefix units.
    assert normalize_si_text("9.81m/s^2, 10m·s^-2, 100kg/m^3, 25J·mol^-1·K^-1") == (
        "9.81 m/s², 10 m·s⁻², 100 kg/m³, 25 J·mol⁻¹·K⁻¹"
    )
    assert normalize_si_text("10ug/mL and 10uL/min and 10umol/L") == (
        "10 µg/mL and 10 µL/min and 10 µmol/L"
    )

    # Nested 4-backtick fence and CRLF lines.
    nested_md = "````markdown\r\n```python\r\nx = 10um\r\n```\r\n````\r\nReal: 20um\r\n"
    assert normalize_markdown(nested_md) == (
        "````markdown\r\n```python\r\nx = 10um\r\n```\r\n````\r\nReal: 20 µm\r\n"
    )

    # Large base64 payload (500 KB) remains untouched and fast without false matches.
    huge_b64 = "data:image/png;base64," + ("A10umB50gC" * 50_000)
    md = f"Header 10um\n\n![fig]({huge_b64})\n\nFooter 50g\n"
    norm_md = normalize_markdown(md)
    assert norm_md == f"Header 10 µm\n\n![fig]({huge_b64})\n\nFooter 50 g\n"
    qs_huge = extract_si_quantities(md)
    assert [(q.value, q.unit) for q in qs_huge] == [(10.0, "µm"), (50.0, "g")]

    # Invalid decimal_comma modes raise ValueError everywhere.
    for fn in (normalize_si_text, normalize_markdown, normalize_table_cell):
        with pytest.raises(ValueError):
            fn("10 m", decimal_comma="bogus")  # type: ignore[call-arg]
    with pytest.raises(ValueError):
        normalize_table([["10 m"]], decimal_comma="bogus")
    with pytest.raises(ValueError):
        extract_table_si_quantities([["Length (m)"], ["10"]], decimal_comma="bogus")


# ---------------------------------------------------------------------------
# Scientific Metrology & SI Engine v2 Tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("1.5 x 10^-3 m", "1.5 × 10⁻³ m"),
        ("1.5 * 10^-3 m", "1.5 × 10⁻³ m"),
        ("1.5 × 10^-3 m", "1.5 × 10⁻³ m"),
        ("1.5·10^-3 m", "1.5 × 10⁻³ m"),
        ("1.5\u22C510^-3 m", "1.5 × 10⁻³ m"),
        ("2.4 × 10^4 Pa", "2.4 × 10⁴ Pa"),
        ("2.4 X 10^+4 Pa", "2.4 × 10⁴ Pa"),
        ("1.5 × 10⁻³m", "1.5 × 10⁻³ m"),
        ("10^-3 m", "10⁻³ m"),
        ("10⁻³m", "10⁻³ m"),
        ("1,5 x 10^-3 m", "1.5 × 10⁻³ m"),
        ("(1.5 +/- 0.1) x 10^-3 m", "(1.5 ± 0.1) × 10⁻³ m"),
        # Unitless math must remain untouched.
        ("10^6", "10^6"),
        ("x^2 + y^2", "x^2 + y^2"),
        ("10^6 samples", "10^6 samples"),
    ],
)
def test_scientific_notation_normalize_si_text(raw: str, expected: str) -> None:
    out = normalize_si_text(raw)
    assert out == expected
    assert normalize_si_text(out) == out  # idempotent


def test_scientific_notation_extract_no_double_extraction() -> None:
    text = (
        "Length 1.5 x 10^-3 m, pressure 2.4 × 10^4 Pa, "
        "flux 3.2 * 10⁻⁶ W/m², dot 4.0·10^2 Hz, "
        "step 10⁻³ m, freq 10^6 Hz, combo (1.5 ± 0.1) × 10⁻³ m. "
        "Unitless 10^6 and x^2 + y^2 stay ignored."
    )
    qs = extract_si_quantities(text)
    assert len(qs) == 7
    for q in qs:
        assert text[q.start : q.end] == q.raw

    assert qs[0].value == pytest.approx(1.5e-3)
    assert qs[0].unit == "m"
    assert qs[0].canonical == "1.5 × 10⁻³ m"
    assert qs[0].si_base_value == pytest.approx(1.5e-3)
    assert qs[0].si_base_unit == "m"
    assert qs[0].dimension == "L"

    assert qs[1].value == pytest.approx(2.4e4)
    assert qs[1].unit == "Pa"
    assert qs[1].canonical == "2.4 × 10⁴ Pa"
    assert qs[1].si_base_value == pytest.approx(2.4e4)
    assert qs[1].si_base_unit == "Pa"

    assert qs[2].value == pytest.approx(3.2e-6)
    assert qs[2].unit == "W/m²"
    assert qs[2].si_base_unit == "W·m⁻²"
    assert qs[2].dimension == "M·T⁻³"

    assert qs[3].value == pytest.approx(400.0)
    assert qs[3].unit == "Hz"
    assert qs[3].si_base_unit == "s⁻¹"

    assert qs[4].value == pytest.approx(1e-3)
    assert qs[4].unit == "m"
    assert qs[4].canonical == "10⁻³ m"

    assert qs[5].value == pytest.approx(1e6)
    assert qs[5].unit == "Hz"
    assert qs[5].canonical == "10⁶ Hz"

    assert qs[6].value == pytest.approx(1.5e-3)
    assert qs[6].uncertainty == pytest.approx(1e-4)
    assert qs[6].unit == "m"
    assert qs[6].canonical == "(1.5 ± 0.1) × 10⁻³ m"


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("9.81 +/- 0.02 m/s^2", "9.81 ± 0.02 m/s²"),
        ("(12.5 +/- 0.3) um", "(12.5 ± 0.3) µm"),
        ("300 +/- 5 K", "300 ± 5 K"),
        ("1.5 +/- 0.1 mm", "1.5 ± 0.1 mm"),
        ("3.3 +/- 0.1V", "3.3 ± 0.1 V"),
        ("50 +/- 2%", "50 ± 2%"),
        ("12,5 +/- 0,3 um", "12.5 ± 0.3 µm"),
        # Unitless +/- stays untouched.
        ("9.81 +/- 0.02", "9.81 +/- 0.02"),
    ],
)
def test_uncertainties_normalize_si_text(raw: str, expected: str) -> None:
    out = normalize_si_text(raw)
    assert out == expected
    assert normalize_si_text(out) == out


def test_uncertainties_extract_no_double_extraction() -> None:
    text = (
        "g = 9.81 ± 0.02 m/s², d = (12.5 ± 0.3) µm, "
        "T = 300 ± 5 K, L = 1.5 +/- 0.1 mm, V = 3.3 ± 0.1V, "
        "bare 10 +/- 2 ignored."
    )
    qs = extract_si_quantities(text)
    assert len(qs) == 5
    for q in qs:
        assert text[q.start : q.end] == q.raw

    assert (qs[0].value, qs[0].uncertainty, qs[0].unit, qs[0].canonical) == (
        9.81,
        0.02,
        "m/s²",
        "9.81 ± 0.02 m/s²",
    )
    assert qs[0].si_base_value == pytest.approx(9.81)
    assert qs[0].si_base_unit == "m·s⁻²"
    assert qs[0].dimension == "L·T⁻²"

    assert (qs[1].value, qs[1].uncertainty, qs[1].unit, qs[1].canonical) == (
        12.5,
        0.3,
        "µm",
        "12.5 ± 0.3 µm",
    )
    assert qs[1].si_base_value == pytest.approx(12.5e-6)
    assert qs[1].si_base_unit == "m"

    assert (qs[2].value, qs[2].uncertainty, qs[2].unit, qs[2].canonical) == (
        300.0,
        5.0,
        "K",
        "300 ± 5 K",
    )
    assert (qs[3].value, qs[3].uncertainty, qs[3].unit, qs[3].canonical) == (
        1.5,
        0.1,
        "mm",
        "1.5 ± 0.1 mm",
    )
    assert (qs[4].value, qs[4].uncertainty, qs[4].unit, qs[4].canonical) == (
        3.3,
        0.1,
        "V",
        "3.3 ± 0.1 V",
    )


def test_ranges_normalize_and_extract() -> None:
    assert normalize_si_text("10–20°C") == "10–20 °C"
    assert normalize_si_text("10–20 °C") == "10–20 °C"
    assert normalize_si_text("5-15nm") == "5-15 nm"
    assert normalize_si_text("10 to 20 m/s^2") == "10 to 20 m/s²"
    assert normalize_si_text("10,5–20,5 °C") == "10.5–20.5 °C"

    text = (
        "Operate at 10–20 °C, speed 10 to 20 m/s, grain 5-15 nm, "
        "cold -20 to -5 °C, single negative -5.2 °C, ignore 1990-2000s and 2-4K video."
    )
    qs = extract_si_quantities(text)
    assert len(qs) == 5
    for q in qs:
        assert text[q.start : q.end] == q.raw

    assert (qs[0].value, qs[0].range_min, qs[0].range_max, qs[0].unit, qs[0].canonical) == (
        15.0,
        10.0,
        20.0,
        "°C",
        "10–20 °C",
    )
    assert qs[0].si_base_value == pytest.approx(288.15)
    assert qs[0].si_base_unit == "K"
    assert qs[0].dimension == "Θ"

    assert (qs[1].value, qs[1].range_min, qs[1].range_max, qs[1].unit, qs[1].canonical) == (
        15.0,
        10.0,
        20.0,
        "m/s",
        "10–20 m/s",
    )
    assert qs[1].si_base_value == pytest.approx(15.0)
    assert qs[1].si_base_unit == "m·s⁻¹"

    assert (qs[2].value, qs[2].range_min, qs[2].range_max, qs[2].unit, qs[2].canonical) == (
        10.0,
        5.0,
        15.0,
        "nm",
        "5–15 nm",
    )
    assert qs[2].si_base_value == pytest.approx(10e-9)

    assert (qs[3].value, qs[3].range_min, qs[3].range_max, qs[3].unit) == (
        -12.5,
        -20.0,
        -5.0,
        "°C",
    )

    # Negative number must NOT be parsed as a range.
    assert (qs[4].value, qs[4].range_min, qs[4].range_max, qs[4].unit) == (
        -5.2,
        None,
        None,
        "°C",
    )


@pytest.mark.parametrize(
    ("value", "unit", "expected_val", "expected_unit", "expected_dim"),
    [
        # Length
        (500.0, "nm", 5e-7, "m", "L"),
        (10.0, "Å", 1e-9, "m", "L"),
        (2.5, "km", 2500.0, "m", "L"),
        # Area & Volume
        (4.0, "cm²", 4e-4, "m²", "L²"),
        (250.0, "mL", 2.5e-4, "m³", "L³"),
        (1.0, "L", 1e-3, "m³", "L³"),
        # Time, Frequency, Speed, Acceleration
        (2.0, "h", 7200.0, "s", "T"),
        (3000.0, "rpm", 50.0, "s⁻¹", "T⁻¹"),
        (36.0, "km/h", 10.0, "m·s⁻¹", "L·T⁻¹"),
        (9.81, "m/s²", 9.81, "m·s⁻²", "L·T⁻²"),
        # Mass, Amount, Force
        (250.0, "mg", 2.5e-4, "kg", "M"),
        (2.0, "t", 2000.0, "kg", "M"),
        (5.0, "mmol", 5e-3, "mol", "N"),
        (12.0, "kN", 12000.0, "N", "M·L·T⁻²"),
        # Pressure
        (2.0, "bar", 2e5, "Pa", "M·L⁻¹·T⁻²"),
        (1.0, "atm", 101325.0, "Pa", "M·L⁻¹·T⁻²"),
        (760.0, "Torr", 760.0 * 133.322368421, "Pa", "M·L⁻¹·T⁻²"),
        (10.0, "mmHg", 1333.22387415, "Pa", "M·L⁻¹·T⁻²"),
        (1.0, "psi", 6894.757293168, "Pa", "M·L⁻¹·T⁻²"),
        # Energy & Power
        (1.0, "eV", 1.602176634e-19, "J", "M·L²·T⁻²"),
        (2.0, "MeV", 2.0 * 1.602176634e-13, "J", "M·L²·T⁻²"),
        (1.0, "kcal", 4184.0, "J", "M·L²·T⁻²"),
        (1.5, "kWh", 5.4e6, "J", "M·L²·T⁻²"),
        (500.0, "mW", 0.5, "W", "M·L²·T⁻³"),
        # Electricity & Magnetism
        (20.0, "mA", 0.02, "A", "I"),
        (100.0, "mAh", 360.0, "C", "I·T"),
        (2.0, "Ah", 7200.0, "C", "I·T"),
        (3.3, "V", 3.3, "V", "M·L²·T⁻³·I⁻¹"),
        (4.7, "kΩ", 4700.0, "Ω", "M·L²·T⁻³·I⁻²"),
        (10.0, "µF", 1e-5, "F", "M⁻¹·L⁻²·T⁴·I²"),
        (50.0, "mT", 0.05, "T", "M·T⁻²·I⁻¹"),
        # Affine temperatures
        (0.0, "°C", 273.15, "K", "Θ"),
        (25.0, "°C", 298.15, "K", "Θ"),
        (32.0, "°F", 273.15, "K", "Θ"),
        (212.0, "°F", 373.15, "K", "Θ"),
        (500.0, "mK", 0.5, "K", "Θ"),
        # Density, Heat Flux, Molar Energy, Thermal Conductivity
        (2.7, "g/cm³", 2700.0, "kg·m⁻³", "M·L⁻³"),
        (500.0, "mg/L", 0.5, "kg·m⁻³", "M·L⁻³"),
        (2.5, "mg/mL", 2.5, "kg·m⁻³", "M·L⁻³"),
        (100.0, "mW/cm²", 1000.0, "W·m⁻²", "M·T⁻³"),
        (42.0, "kJ/mol", 42000.0, "J·mol⁻¹", "M·L²·T⁻²·N⁻¹"),
        (15.0, "W/m·K", 15.0, "W·m⁻¹·K⁻¹", "M·L·T⁻³·Θ⁻¹"),
        # Dimensionless
        (50.0, "%", 0.5, "1", "1"),
        (250.0, "ppm", 2.5e-4, "1", "1"),
        (10.0, "ppb", 1e-8, "1", "1"),
        (5.0, "ppt", 5e-12, "1", "1"),
        (1.5, "rad", 1.5, "rad", "1"),
        # Non-canonical unit alias passed directly
        (12.0, "um", 1.2e-5, "m", "L"),
    ],
)
def test_convert_to_si_base(
    value: float,
    unit: str,
    expected_val: float,
    expected_unit: str,
    expected_dim: str,
) -> None:
    res = convert_to_si_base(value, unit)
    assert res is not None
    si_val, si_unit, dim = res
    assert si_val == pytest.approx(expected_val, rel=1e-9)
    assert si_unit == expected_unit
    assert dim == expected_dim


def test_convert_to_si_base_unknown_unit() -> None:
    assert convert_to_si_base(10.0, "furlongs") is None
    assert convert_to_si_base(10.0, "") is None


def test_extract_table_si_quantities_pattern_a() -> None:
    rows = [
        [
            "Sample",
            "Thickness (µm)",
            "Temperature [°C]",
            "Pressure / kPa",
            "Velocity, m/s²",
            "Conductivity (W/m·K)",
        ],
        ["A", "12.5", "25", "101.3", "9.81 ± 0.02", "1.5 × 10⁻³"],
        ["B", "10–20", "-5.0", "200 kPa", "N/A", "2.4 x 10^2"],
    ]
    qs = extract_table_si_quantities(rows, page=3)
    # Row 1: 5 cells; Row 2: 3 cells ("200 kPa" skipped as explicit inline unit, "N/A" skipped)
    assert len(qs) == 8
    for q in qs:
        assert q.source == "table_header_inherited"
        assert q.page == 3
        assert q.start == 0
        assert q.end == len(q.raw)

    # Row 1 assertions
    assert (qs[0].value, qs[0].unit, qs[0].canonical) == (12.5, "µm", "12.5 µm")
    assert qs[0].si_base_value == pytest.approx(12.5e-6)
    assert (qs[0].si_base_unit, qs[0].dimension) == ("m", "L")

    assert (qs[1].value, qs[1].unit, qs[1].canonical) == (25.0, "°C", "25 °C")
    assert qs[1].si_base_value == pytest.approx(298.15)
    assert (qs[1].si_base_unit, qs[1].dimension) == ("K", "Θ")

    assert (qs[2].value, qs[2].unit) == (101.3, "kPa")
    assert qs[2].si_base_value == pytest.approx(101300.0)

    assert (qs[3].value, qs[3].uncertainty, qs[3].unit, qs[3].canonical) == (
        9.81,
        0.02,
        "m/s²",
        "9.81 ± 0.02 m/s²",
    )
    assert (qs[3].si_base_unit, qs[3].dimension) == ("m·s⁻²", "L·T⁻²")

    assert (qs[4].value, qs[4].unit, qs[4].canonical) == (
        pytest.approx(1.5e-3),
        "W/m·K",
        "1.5 × 10⁻³ W/m·K",
    )
    assert qs[4].si_base_unit == "W·m⁻¹·K⁻¹"

    # Row 2 assertions (200 kPa must NOT appear!)
    assert (qs[5].value, qs[5].range_min, qs[5].range_max, qs[5].unit) == (
        15.0,
        10.0,
        20.0,
        "µm",
    )
    assert (qs[6].value, qs[6].range_min, qs[6].unit) == (-5.0, None, "°C")
    assert qs[6].si_base_value == pytest.approx(268.15)
    assert (qs[7].value, qs[7].unit, qs[7].canonical) == (
        pytest.approx(240.0),
        "W/m·K",
        "2.4 × 10² W/m·K",
    )


def test_extract_table_si_quantities_pattern_b_and_decimal_comma() -> None:
    rows = [
        ["Property", "Value", "Unit", "Limit", "Units"],
        ["Bandgap", "1,12", "eV", "10–20", "meV"],
        ["Acceleration", "9.81 +/- 0.02", "m/s^2", "1.5e-3", "m"],
        ["InlineSkip", "50 µm", "µm", "(1.2 ± 0.1) × 10^-2", "bar"],
        ["NonUnit", "42", "apples", "1,234", "mg/L"],
    ]
    qs_auto = extract_table_si_quantities(rows, page=1, decimal_comma="auto")
    # Row 1: 1.12 eV, 10-20 meV (2)
    # Row 2: 9.81 ± 0.02 m/s², 1.5e-3 m (2)
    # Row 3: "50 µm" skipped, (1.2 ± 0.1) × 10⁻² bar (1)
    # Row 4: "apples" skipped, "1,234" mg/L -> 1234 mg/L (1)
    assert len(qs_auto) == 6
    assert (qs_auto[0].value, qs_auto[0].unit) == (pytest.approx(1.12), "eV")
    assert qs_auto[0].si_base_value == pytest.approx(1.12 * 1.602176634e-19)
    assert (qs_auto[1].value, qs_auto[1].range_min, qs_auto[1].range_max, qs_auto[1].unit) == (
        15.0,
        10.0,
        20.0,
        "meV",
    )
    assert (qs_auto[2].value, qs_auto[2].uncertainty, qs_auto[2].unit) == (9.81, 0.02, "m/s²")
    assert (qs_auto[3].value, qs_auto[3].unit) == (pytest.approx(1.5e-3), "m")
    assert (qs_auto[4].value, qs_auto[4].uncertainty, qs_auto[4].unit) == (
        pytest.approx(0.012),
        pytest.approx(0.001),
        "bar",
    )
    assert qs_auto[4].si_base_value == pytest.approx(1200.0)
    assert (qs_auto[5].value, qs_auto[5].unit) == (pytest.approx(1234.0), "mg/L")
    assert qs_auto[5].si_base_value == pytest.approx(1.234)

    # Force mode interprets "1,234" as European decimal 1.234
    qs_force = extract_table_si_quantities(rows, decimal_comma="force")
    assert qs_force[-1].value == pytest.approx(1.234)

    # Off mode skips "1,12" (non-thousands comma), keeps "1,234" as 1234.0
    qs_off = extract_table_si_quantities(rows, decimal_comma="off")
    assert len(qs_off) == 5
    assert qs_off[-1].value == pytest.approx(1234.0)

    # Empty / single-row tables return empty list
    assert extract_table_si_quantities([]) == []
    assert extract_table_si_quantities([["Thickness (µm)"]]) == []


def test_thermal_conductivity_w_per_mk() -> None:
    assert convert_to_si_base(398.0, "W/mK") == (
        pytest.approx(398.0),
        "W·m⁻¹·K⁻¹",
        "M·L·T⁻³·Θ⁻¹",
    )

    inline_qs = extract_si_quantities("Copper conductivity is 398.0 W/mK at room temperature.")
    assert len(inline_qs) == 1
    assert (inline_qs[0].value, inline_qs[0].unit, inline_qs[0].canonical) == (
        398.0,
        "W/mK",
        "398.0 W/mK",
    )
    assert inline_qs[0].si_base_value == pytest.approx(398.0)
    assert (inline_qs[0].si_base_unit, inline_qs[0].dimension) == (
        "W·m⁻¹·K⁻¹",
        "M·L·T⁻³·Θ⁻¹",
    )

    rows = [
        ["Material", "Conductivity (W/mK)"],
        ["Copper", "398.0"],
        ["Aluminum", "237.0"],
    ]
    table_qs = extract_table_si_quantities(rows, page=1)
    assert len(table_qs) == 2
    assert [(q.value, q.unit, q.si_base_value, q.si_base_unit, q.dimension) for q in table_qs] == [
        (398.0, "W/mK", 398.0, "W·m⁻¹·K⁻¹", "M·L·T⁻³·Θ⁻¹"),
        (237.0, "W/mK", 237.0, "W·m⁻¹·K⁻¹", "M·L·T⁻³·Θ⁻¹"),
    ]
    assert all(q.source == "table_header_inherited" and q.page == 1 for q in table_qs)


def test_fresh_process_v2_exports_no_circular_import() -> None:
    code = (
        "from superextract.normalize import convert_to_si_base, extract_table_si_quantities; "
        "assert convert_to_si_base(0.0, '°C') == (273.15, 'K', 'Θ'); "
        "qs = extract_table_si_quantities([['T [°C]'], ['25']]); "
        "assert len(qs) == 1 and qs[0].si_base_value == 298.15"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
