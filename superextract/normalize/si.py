"""SI-aware scientific text, Markdown, and table normalization."""

from __future__ import annotations

from decimal import Decimal
import re
import unicodedata
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from ..backends.base import SIQuantity
    from ..metrology.units import ParsedUnit

_DECIMAL_COMMA_MODES = frozenset({"auto", "off", "force"})

# Single-pass mapping of PDF compatibility artifacts, ligatures, non-ASCII spaces,
# and mathematical minus sign. En-dash (U+2013) and em-dash (U+2014) are preserved.
_SYMBOL_TRANS = str.maketrans(
    {
        "\u2126": "Ω",      # OHM SIGN -> GREEK CAPITAL LETTER OMEGA
        "\u038F": "Ω",      # GREEK CAPITAL LETTER OMEGA WITH TONOS -> Ω
        "\u212B": "Å",      # ANGSTROM SIGN -> LATIN CAPITAL LETTER A WITH RING ABOVE
        "\u2103": "°C",     # DEGREE CELSIUS
        "\u2109": "°F",     # DEGREE FAHRENHEIT
        "\u212A": "K",      # KELVIN SIGN
        "\u22C5": "·",      # DOT OPERATOR -> MIDDLE DOT
        "\u2219": "·",      # BULLET OPERATOR -> MIDDLE DOT
        "\uFB00": "ff",     # LATIN SMALL LIGATURE FF
        "\uFB01": "fi",     # LATIN SMALL LIGATURE FI
        "\uFB02": "fl",     # LATIN SMALL LIGATURE FL
        "\uFB03": "ffi",    # LATIN SMALL LIGATURE FFI
        "\uFB04": "ffl",    # LATIN SMALL LIGATURE FFL
        "\u00A0": " ",      # NO-BREAK SPACE
        "\u2007": " ",      # FIGURE SPACE
        "\u2009": " ",      # THIN SPACE
        "\u202F": " ",      # NARROW NO-BREAK SPACE
        "\u2212": "-",      # MINUS SIGN
    }
)

# Canonicalize Greek small mu (U+03BC) to micro sign (U+00B5) only when acting
# as a micro prefix before a recognized unit letter/symbol, preserving standalone
# variables such as "μ = 0.5" or "μ_0".
_GREEK_MU_UNIT_RE = re.compile(
    r"(?<![A-Za-z\u0370-\u03FF\u00B5])\u03BC"
    r"(?=(?:mol|Hz|Pa|eV|Sv|Gy|Bq|Wb|bar|rad|sr|lm|lx|[mgLlAVWsMTFHCΩJNKS])(?![A-Za-z]))"
)
# Normalize pdflatex siunitx ring/circle artifacts (U+25E6 ◦, U+2218 ∘) immediately before C/F.
_CIRCLE_DEG_CF_RE = re.compile(r"[\u25E6\u2218][ \t]*(?=[CF](?![A-Za-z]))")

_SUPERSCRIPT_TRANS = str.maketrans("-0123456789", "⁻⁰¹²³⁴⁵⁶⁷⁸⁹")
_SUP_TO_ASCII_TRANS = str.maketrans("⁻⁺⁰¹²³⁴⁵⁶⁷⁸⁹", "-+0123456789")
_CARET_EXP_RE = re.compile(r"\^(-?\d+)")
_U_PREFIX_UNIT_RE = re.compile(
    r"(?<![A-Za-z])u(?=(?:mol|Hz|Pa|bar|[mgLlAVWsMTFHSCΩJNK]))"
)

# Canonical multi-character and non-ASCII symbol units (excluding "%").
_BASE_MULTI_UNITS: tuple[str, ...] = (
    # Length, area, volume, reciprocal length
    "pm", "nm", "µm", "mm", "cm", "dm", "km", "Å",
    "nm²", "µm²", "mm²", "cm²", "dm²", "m²", "km²",
    "nm³", "µm³", "mm³", "cm³", "dm³", "m³", "km³",
    "m⁻¹", "cm⁻¹", "mm⁻¹", "µm⁻¹", "m⁻²", "cm⁻²", "mm⁻²", "m⁻³", "cm⁻³",
    "fL", "pL", "nL", "µL", "µl", "mL", "ml", "cL", "dL", "L⁻¹",
    # Time, frequency, speed, acceleration, angular/flow rates
    "fs", "ps", "ns", "µs", "ms", "min", "min⁻¹", "h⁻¹",
    "Hz", "mHz", "µHz", "kHz", "MHz", "GHz", "THz", "rpm",
    "s⁻¹", "s⁻²", "ms⁻¹",
    "m/s", "m/s²", "cm/s", "mm/s", "µm/s", "µm/min", "nm/s", "km/s", "km/h",
    "m·s⁻¹", "m·s⁻²", "cm·s⁻¹",
    "m²/s", "cm²/s", "mm²/s",
    "mL/min", "mL/h", "mL/s", "L/min", "L/h", "L/s",
    "µL/min", "µL/h", "µL/s", "µmol/min", "m³/h", "m³/s", "cm³/min",
    # Mass, amount, concentration, density
    "fg", "pg", "ng", "µg", "mg", "kg", "g⁻¹", "kg⁻¹",
    "fmol", "pmol", "nmol", "µmol", "mmol", "mol", "kmol", "mol⁻¹",
    "fM", "pM", "nM", "µM", "mM",
    "mg/kg", "µg/kg", "mL/kg", "µL/kg", "mg/g", "g/kg", "m²/g", "m²/kg", "cm²/g",
    "mg/min", "mg/h", "mg/d", "mg/day", "µg/min", "µg/d", "µg/day",
    "µmol/g", "µmol/kg", "mmol/g", "mmol/kg",
    "mg/L", "mg/mL", "µg/mL", "µg/L", "ng/mL", "ng/µL", "ng/L", "pg/mL",
    "mg/dL", "g/L", "g/mL", "g/dL", "kg/L",
    "kg/m³", "kg/m²", "g/cm³", "mg/m²", "mg/cm²",
    "mol/L", "mmol/L", "µmol/L", "mol/kg", "mol/m³", "g/mol", "kg/mol",
    "kg·m⁻³", "g·cm⁻³", "mol·L⁻¹", "mmol·L⁻¹", "mg·kg⁻¹", "mg·L⁻¹",
    "µg·mL⁻¹", "g·mol⁻¹", "kg·m/s", "kg·m²/s²", "kg·m·s⁻²",
    # Force, pressure, viscosity, energy, power
    "nN", "µN", "mN", "kN", "MN", "GN",
    "N·m", "N·m⁻¹", "N/m", "N/m²", "N/mm²",
    "µPa", "mPa", "Pa", "hPa", "kPa", "MPa", "GPa",
    "µPa·s", "mPa·s", "Pa·s", "N·s/m²",
    "mmHg", "mbar", "µbar", "bar", "atm", "Torr", "psi",
    "µJ", "mJ", "kJ", "MJ", "GJ",
    "meV", "eV", "keV", "MeV", "GeV", "TeV",
    "cal", "kcal", "Wh", "kWh", "MWh", "GWh", "Wh/kg", "Wh/L",
    "J/mol", "kJ/mol", "J/g", "kJ/g", "J/kg", "kJ/kg", "J/K",
    "J/m²", "kJ/m²", "mJ/cm²", "J·mol⁻¹", "kJ·mol⁻¹",
    "J·kg⁻¹·K⁻¹", "J·mol⁻¹·K⁻¹",
    "pW", "nW", "µW", "mW", "kW", "MW", "GW", "TW",
    "W/m²", "kW/m²", "mW/cm²", "W/cm²", "W/kg", "W/K", "kW/kg",
    "W/m·K", "W/(m·K)", "W/mK", "W·m⁻¹·K⁻¹", "W·m⁻²", "W·m⁻²·K⁻¹",
    # Electricity & magnetism
    "pA", "nA", "µA", "mA", "kA", "mAh", "Ah", "mAh/g", "mAh/cm²",
    "A/m²", "mA/cm²",
    "nV", "µV", "mV", "kV", "MV", "V/m", "kV/mm", "kV/cm", "mV/s", "V/s", "mV/dec", "V/dec",
    "mΩ", "µΩ", "Ω", "kΩ", "MΩ", "GΩ", "Ω·cm", "Ω·m", "kΩ·cm",
    "µS", "mS", "µS/cm", "mS/cm", "S/cm", "S/m", "S·cm⁻¹",
    "fF", "pF", "nF", "µF", "mF",
    "pH", "nH", "µH", "mH",
    "pC", "nC", "µC", "mC", "mC/cm²",
    "nT", "µT", "mT", "Wb", "mWb",
    # Temperature, angle, light, radiation, dimensionless
    "°C", "°F", "mK", "µK", "K⁻¹", "°C/min", "°C/s", "°C/h", "K/min", "K/s", "K/h",
    "rad", "mrad", "µrad", "rad/s", "deg/s", "°/s", "°/min",
    "sr", "lm", "lx", "cd", "cd/m²",
    "Bq", "kBq", "MBq", "GBq", "Gy", "mGy", "µGy", "Sv", "mSv", "µSv",
    "dB", "dBm", "dBi", "ppm", "ppb", "ppt", "wt%", "vol%", "mol%", "at%",
    "Debye",
)

_SUP_TO_CARET = (
    ("⁻¹", "^-1"),
    ("⁻²", "^-2"),
    ("⁻³", "^-3"),
    ("²", "^2"),
    ("³", "^3"),
)


def _expand_unit_variants(units: tuple[str, ...]) -> list[str]:
    """Generate PDF symbol, caret-exponent, and u-prefix aliases for unit tokens."""
    expanded: set[str] = set(units)
    # Add Kelvin sign U+212A (non-ASCII single char) without catching ASCII "4K".
    expanded.add("\u212A")

    # Caret exponent forms (e.g. m/s² -> m/s^2, m·s⁻² -> m·s^-2)
    for tok in list(expanded):
        caret_tok = tok
        for sup, caret in _SUP_TO_CARET:
            caret_tok = caret_tok.replace(sup, caret)
        expanded.add(caret_tok)

    # Middle-dot PDF operator variants (· -> ⋅, ∙)
    for tok in list(expanded):
        if "·" in tok:
            expanded.add(tok.replace("·", "\u22C5"))
            expanded.add(tok.replace("·", "\u2219"))

    # Symbol compatibility variants (Ω <-> Ω, Å <-> Å, °C -> ℃, °F -> ℉)
    for tok in list(expanded):
        if "Ω" in tok:
            expanded.add(tok.replace("Ω", "\u2126"))
        if "Å" in tok:
            expanded.add(tok.replace("Å", "\u212B"))
        if "°C" in tok:
            expanded.add(tok.replace("°C", "\u2103"))
        if "°F" in tok:
            expanded.add(tok.replace("°F", "\u2109"))

    # Micro sign variants: Greek μ for all µ-units; ASCII "u" for safe non-"us" units.
    for tok in list(expanded):
        if "µ" in tok:
            expanded.add(tok.replace("µ", "\u03BC"))
            if not tok.startswith("µs") and not tok.startswith("µl"):
                expanded.add(tok.replace("µ", "u"))

    return sorted(expanded, key=lambda u: (len(u), u), reverse=True)


SI_UNIT_TOKENS: list[str] = _expand_unit_variants(_BASE_MULTI_UNITS)

_MULTI_UNIT_ALT = "|".join(re.escape(u) for u in SI_UNIT_TOKENS)
# Single-character ASCII Latin units: space-separated always allowed; attached
# without space only for decimal/scientific numbers (A, V, W, J, N, K, T, L, s, t)
# or lowercase mass/length (g, m) without a leading currency symbol.
_SINGLE_SPACED_UNIT_ALT = r"m|s|g|A|V|W|J|N|K|T|L|t|h"
_SINGLE_DEC_ATTACHED_ALT = r"s|t|A|V|W|J|N|K|T|L"
_SINGLE_GM_ALT = r"g|m"

_LEAD = r"(?<![A-Za-z0-9_.,])"
_LEAD_NO_CURR = r"(?<![A-Za-z0-9_.,$€£¥])"
_LEAD_RANGE = r"(?<![A-Za-z0-9_.,])(?<!\d-)(?<!\d\u2013)"
_LEAD_RANGE_NO_CURR = r"(?<![A-Za-z0-9_.,$€£¥])(?<!\d-)(?<!\d\u2013)"
_TRAIL = r"(?![A-Za-z0-9_/%^⁰¹²³⁴⁵⁶⁷⁸⁹⁺⁻])"
_HSPACE_CLASS = r"[ \t\u00A0\u2007\u2009\u202F]"

# Standard English numbers (also allow BIPM thin-space fractional decimals 1.000 24).
_BIPM_FRAC_EXTRACT = r"\d+\.\d{3}(?:[ \t\u00A0\u2007\u2009\u202F]\d{1,3})+"
_NUM_STD = rf"-?(?:{_BIPM_FRAC_EXTRACT}|[1-9]\d{{0,2}}(?:,\d{{3}})+(?:\.\d+)?|\d+(?:\.\d+)?)(?:[eE][+-]?\d+)?"
_POS_NUM_STD = rf"(?:{_BIPM_FRAC_EXTRACT}|[1-9]\d{{0,2}}(?:,\d{{3}})+(?:\.\d+)?|\d+(?:\.\d+)?)(?:[eE][+-]?\d+)?"
_MANT_STD = rf"-?(?:{_BIPM_FRAC_EXTRACT}|[1-9]\d{{0,2}}(?:,\d{{3}})+(?:\.\d+)?|\d+(?:\.\d+)?)"
_NUM_DEC_OR_SCI = rf"-?(?:{_BIPM_FRAC_EXTRACT}|[1-9]\d{{0,2}}(?:,\d{{3}})+\.\d+|\d+\.\d+|\d+(?:\.\d+)?[eE][+-]?\d+)"

# Extraction numbers also allow BIPM thin-space fractional decimals (1.000 24), European commas, U+2212, and leading +.
_E_EXP_EXTRACT = rf"[Ee]{_HSPACE_CLASS}*(?:[+−-]{_HSPACE_CLASS}*)?\d+"
_NUM_EXTRACT = (
    rf"[+\-−]?(?:{_BIPM_FRAC_EXTRACT}|[1-9]\d{{0,2}}(?:,\d{{3}})+(?:\.\d+)?|\d+(?:\.\d+)?|\d+,\d{{1,2}}|0,\d+)"
    rf"(?:{_E_EXP_EXTRACT})?"
)
_POS_NUM_EXTRACT = (
    rf"(?:{_BIPM_FRAC_EXTRACT}|[1-9]\d{{0,2}}(?:,\d{{3}})+(?:\.\d+)?|\d+(?:\.\d+)?|\d+,\d{{1,2}}|0,\d+)"
    rf"(?:{_E_EXP_EXTRACT})?"
)
_MANT_EXTRACT = (
    rf"[+\-−]?(?:{_BIPM_FRAC_EXTRACT}|[1-9]\d{{0,2}}(?:,\d{{3}})+(?:\.\d+)?|\d+(?:\.\d+)?|\d+,\d{{1,2}}|0,\d+)"
)
_NUM_EXTRACT_DEC_OR_SCI = (
    rf"[+\-−]?(?:{_BIPM_FRAC_EXTRACT}|[1-9]\d{{0,2}}(?:,\d{{3}})+\.\d+|\d+\.\d+|\d+,\d{{1,2}}|0,\d+|"
    rf"\d+(?:[.,]\d+)?{_E_EXP_EXTRACT})"
)

# Scientific notation exponents and operators (allow single-newline wraps after mul op or en-dash).
_SCI_EXP_STD = r"(?:\^(?:\{[+-]?\d+\}|[+-]?\d+)|[⁻⁺]?[⁰¹²³⁴⁵⁶⁷⁸⁹]+)"
_SCI_EXP_STRICT = r"(?:\^(?:\{[-+−]?\d+\}|[-+−]?\d+)|[⁻⁺]?[⁰¹²³⁴⁵⁶⁷⁸⁹]+)"
_SCI_EXP_EXTRACT = r"(?:\^(?:\{[-+−]?\d+\}|[-+−]?\d+)|[⁻⁺]?[⁰¹²³⁴⁵⁶⁷⁸⁹]+|[-+−]\d{1,2}|[1-9](?!\d))"
_MUL_OP_STD = r"[×xX·*]"
_MUL_OP_EXTRACT = r"[×xX·\u22C5\u2219*]"
_WRAP_WS_STD = r"(?:[ \t]*\n?[ \t]*)"
_WRAP_WS_EXTRACT = rf"(?:{_HSPACE_CLASS}*\n?{_HSPACE_CLASS}*)"
_UNC_OP = r"(?:±|\+/-)"
_SCI_UNIT_ALT = rf"{_MULTI_UNIT_ALT}|%|{_SINGLE_SPACED_UNIT_ALT}"

# Decimal-comma patterns for normalize_number().
_AUTO_COMMA_UNIT_ALT = (
    rf"{_MULTI_UNIT_ALT}|{_SINGLE_SPACED_UNIT_ALT}|%|Cel|\[degF\]|\[degC\]"
)
_AUTO_COMMA_CONT = (
    rf"(?:\(\d{{1,3}}\)"
    rf"|[eE][+-]?\d+"
    rf"|{_HSPACE_CLASS}*{_MUL_OP_EXTRACT}{_HSPACE_CLASS}*10{_SCI_EXP_EXTRACT}"
    rf"|{_HSPACE_CLASS}*{_UNC_OP}{_HSPACE_CLASS}*\d+(?:[.,]\d+)?"
    rf"|{_HSPACE_CLASS}*(?:\u2013|-{_HSPACE_CLASS}*|{_HSPACE_CLASS}+to{_HSPACE_CLASS}+)-?\d+(?:[.,]\d+)?)?"
)
_DECIMAL_COMMA_AUTO_RE = re.compile(
    rf"(?<![A-Za-z\d.,])(\d+),(\d{{1,2}})"
    rf"(?={_AUTO_COMMA_CONT}\)?{_HSPACE_CLASS}*(?:{_AUTO_COMMA_UNIT_ALT}){_TRAIL})"
)
_DECIMAL_COMMA_FORCE_RE = re.compile(
    r"(?<![A-Za-z\d.,])(\d+),(\d+)(?![\d.,])"
)

# Spacing & canonicalization regex for normalize_si_text().
_SI_SPACING_RE = re.compile(
    # 1. Parenthesized uncertainty with scientific notation: (1.5 +/- 0.1) x 10^-3 m
    rf"\([ \t]*(?P<pus_a>{_MANT_STD})[ \t]*{_UNC_OP}[ \t]*(?P<pus_u>{_POS_NUM_STD})[ \t]*\)"
    rf"[ \t]*{_MUL_OP_STD}{_WRAP_WS_STD}10(?P<pus_e>{_SCI_EXP_STD})[ \t]*(?P<pus_unit>{_SCI_UNIT_ALT}){_TRAIL}"
    # 2. Parenthesized uncertainty: (12.5 +/- 0.3) um
    rf"|\([ \t]*(?P<pu_a>{_NUM_STD})[ \t]*{_UNC_OP}[ \t]*(?P<pu_u>{_POS_NUM_STD})[ \t]*\)"
    rf"(?:[ \t]*(?P<pu_u1>{_MULTI_UNIT_ALT}|%|{_SINGLE_GM_ALT}|{_SINGLE_DEC_ATTACHED_ALT})"
    rf"|[ \t]+(?P<pu_u2>{_SINGLE_SPACED_UNIT_ALT})){_TRAIL}"
    # 3. Bare uncertainty: 9.81 +/- 0.02 m/s^2, 300 +/- 5 K
    rf"|{_LEAD_NO_CURR}(?P<u_a>{_NUM_STD})[ \t]*{_UNC_OP}[ \t]*(?P<u_u>{_POS_NUM_STD})"
    rf"(?:[ \t]*(?P<u_u1>{_MULTI_UNIT_ALT}|%|{_SINGLE_GM_ALT}|{_SINGLE_DEC_ATTACHED_ALT})"
    rf"|[ \t]+(?P<u_u2>{_SINGLE_SPACED_UNIT_ALT})){_TRAIL}"
    # 4. Scientific notation: 1.5 x 10^-3 m, 2.4 × 10^4 Pa, 1.5 × 10⁻³m (supports wrapped '×\n10^')
    rf"|{_LEAD}(?P<sc_a>{_MANT_STD})[ \t]*{_MUL_OP_STD}{_WRAP_WS_STD}10(?P<sc_e>{_SCI_EXP_STD})"
    rf"[ \t]*(?P<sc_unit>{_SCI_UNIT_ALT}){_TRAIL}"
    # 5. Standalone power of 10 with unit: 10^-3 m, 10⁻³m
    rf"|{_LEAD}(?P<p10_s>-)?10(?P<p10_e>{_SCI_EXP_STD})[ \t]*(?P<p10_unit>{_SCI_UNIT_ALT}){_TRAIL}"
    # 6. Simple number + unit (existing v0.2.0 rules preserved verbatim)
    rf"|{_LEAD}(?P<n1>{_NUM_STD})[ \t]*(?P<u1>{_MULTI_UNIT_ALT}){_TRAIL}"
    rf"|{_LEAD}(?P<n2>{_NUM_STD})[ \t]+(?P<u2>{_SINGLE_SPACED_UNIT_ALT}){_TRAIL}"
    rf"|{_LEAD}(?P<n3>{_NUM_DEC_OR_SCI})[ \t]*(?P<u3>{_SINGLE_DEC_ATTACHED_ALT}){_TRAIL}"
    rf"|{_LEAD_NO_CURR}(?P<n4>{_NUM_STD})[ \t]*(?P<u4>{_SINGLE_GM_ALT}){_TRAIL}"
    rf"|{_LEAD}(?P<n5>{_NUM_STD})(?P<u5>us){_TRAIL}"
)

# Extraction regex operating directly on original (masked) text to preserve offsets.
_SI_EXTRACT_RE = re.compile(
    # 1. Parenthesized uncertainty with scientific notation: (1.5 ± 0.1) × 10⁻³ m
    rf"\({_HSPACE_CLASS}*(?P<pus_a>{_MANT_EXTRACT}){_HSPACE_CLASS}*{_UNC_OP}"
    rf"{_HSPACE_CLASS}*(?P<pus_u>{_POS_NUM_EXTRACT}){_HSPACE_CLASS}*\)"
    rf"{_HSPACE_CLASS}*{_MUL_OP_EXTRACT}{_WRAP_WS_EXTRACT}10(?P<pus_e>{_SCI_EXP_EXTRACT})"
    rf"{_HSPACE_CLASS}*(?P<pus_unit>{_SCI_UNIT_ALT}){_TRAIL}"
    # 2. Parenthesized uncertainty: (12.5 ± 0.3) µm
    rf"|\({_HSPACE_CLASS}*(?P<pu_a>{_NUM_EXTRACT}){_HSPACE_CLASS}*{_UNC_OP}"
    rf"{_HSPACE_CLASS}*(?P<pu_u>{_POS_NUM_EXTRACT}){_HSPACE_CLASS}*\)"
    rf"(?:{_HSPACE_CLASS}*(?P<pu_u1>{_MULTI_UNIT_ALT}|%|{_SINGLE_GM_ALT}|{_SINGLE_DEC_ATTACHED_ALT})"
    rf"|{_HSPACE_CLASS}+(?P<pu_u2>{_SINGLE_SPACED_UNIT_ALT})){_TRAIL}"
    # 3. Bare uncertainty: 9.81 ± 0.02 m/s², 300 ± 5 K, 1.5 +/- 0.1 mm
    rf"|{_LEAD_NO_CURR}(?P<u_a>{_NUM_EXTRACT}){_HSPACE_CLASS}*{_UNC_OP}"
    rf"{_HSPACE_CLASS}*(?P<u_u>{_POS_NUM_EXTRACT})"
    rf"(?:{_HSPACE_CLASS}*(?P<u_u1>{_MULTI_UNIT_ALT}|%|{_SINGLE_GM_ALT}|{_SINGLE_DEC_ATTACHED_ALT})"
    rf"|{_HSPACE_CLASS}+(?P<u_u2>{_SINGLE_SPACED_UNIT_ALT})){_TRAIL}"
    # 4. Scientific notation: 1.5 × 10⁻³ m, 1.5 x 10^-3 m, 2.4 * 10^4 Pa
    rf"|{_LEAD}(?P<sc_a>{_MANT_EXTRACT}){_HSPACE_CLASS}*{_MUL_OP_EXTRACT}"
    rf"{_WRAP_WS_EXTRACT}10(?P<sc_e>{_SCI_EXP_EXTRACT})"
    rf"{_HSPACE_CLASS}*(?P<sc_unit>{_SCI_UNIT_ALT}){_TRAIL}"
    # 5. Standalone power of 10 with unit: 10⁻³ m, 10^-3 m
    rf"|{_LEAD}(?P<p10_s>[+\-−])?10(?P<p10_e>{_SCI_EXP_STRICT})"
    rf"{_HSPACE_CLASS}*(?P<p10_unit>{_SCI_UNIT_ALT}){_TRAIL}"
    # 6a. Numeric range with multi-char/% or spaced single-char unit
    rf"|{_LEAD_RANGE}(?P<rg_lo>{_NUM_EXTRACT})"
    rf"(?:(?:{_HSPACE_CLASS}*\u2013{_WRAP_WS_EXTRACT}|{_HSPACE_CLASS}+to{_HSPACE_CLASS}+)(?P<rg_hi1>{_NUM_EXTRACT})"
    rf"|{_HSPACE_CLASS}*-{_HSPACE_CLASS}*(?P<rg_hi2>{_POS_NUM_EXTRACT}))"
    rf"(?:{_HSPACE_CLASS}*(?P<rg_u1>{_MULTI_UNIT_ALT}|%)"
    rf"|{_HSPACE_CLASS}+(?P<rg_u2>{_SINGLE_SPACED_UNIT_ALT})){_TRAIL}"
    # 6b. Numeric range with attached g|m (guarded against currency)
    rf"|{_LEAD_RANGE_NO_CURR}(?P<rg2_lo>{_NUM_EXTRACT})"
    rf"(?:(?:{_HSPACE_CLASS}*\u2013{_WRAP_WS_EXTRACT}|{_HSPACE_CLASS}+to{_HSPACE_CLASS}+)(?P<rg2_hi1>{_NUM_EXTRACT})"
    rf"|{_HSPACE_CLASS}*-{_HSPACE_CLASS}*(?P<rg2_hi2>{_POS_NUM_EXTRACT}))"
    rf"{_HSPACE_CLASS}*(?P<rg2_u>{_SINGLE_GM_ALT}){_TRAIL}"
    # 7. Simple number + unit (existing v0.2.0 rules preserved verbatim)
    rf"|{_LEAD}(?P<n1>{_NUM_EXTRACT}){_HSPACE_CLASS}*(?P<u1>{_MULTI_UNIT_ALT}|%){_TRAIL}"
    rf"|{_LEAD}(?P<n2>{_NUM_EXTRACT}){_HSPACE_CLASS}+(?P<u2>{_SINGLE_SPACED_UNIT_ALT}){_TRAIL}"
    rf"|{_LEAD}(?P<n3>{_NUM_EXTRACT_DEC_OR_SCI}){_HSPACE_CLASS}*(?P<u3>{_SINGLE_DEC_ATTACHED_ALT}){_TRAIL}"
    rf"|{_LEAD_NO_CURR}(?P<n4>{_NUM_EXTRACT}){_HSPACE_CLASS}*(?P<u4>{_SINGLE_GM_ALT}){_TRAIL}"
    rf"|{_LEAD}(?P<n5>{_NUM_EXTRACT})(?P<u5>us){_TRAIL}"
)

_THOUSANDS_ONLY_RE = re.compile(r"^[+-]?[1-9]\d{0,2}(?:,\d{3})+(?:[eE][+-]?\d+)?$")

# Standalone multi-char units safe to canonicalize in unit-only table cells.
_STANDALONE_UNIT_CANDIDATE_RE = re.compile(
    rf"^(?:{_MULTI_UNIT_ALT})$"
)

# Compositional unit scanning & CODATA uncertainty patterns.
_REF_LABEL_BEFORE_RE = re.compile(
    r"(?:\b(?:Table|Tables|Section|Sections|Sec\.?|Fig\.?|Figure|Figures|"
    r"Eq\.?|Equation|Equations|Ref\.?|Refs\.?|Chapter|Appendix|Step|Part))[ \t]+$",
    re.IGNORECASE,
)
_TEMP_DELTA_BEFORE_RE = re.compile(
    r"(?:"
    r"(?:[Δ∆]\s*T|delta\s+T)\s*(?:=|≈|~|of|by|:)?\s*"
    r"|(?:increas(?:ed|es|ing)|decreas(?:ed|es|ing)|reduc(?:ed|es|ing)|"
    r"rose|ris(?:es|ing)|dropp(?:ed|ing)|drops?|fell|falls?|"
    r"chang(?:e[sd]?|ing)|shift(?:ed|s|ing)?|vari(?:ed|es|ation)|"
    r"differ(?:ence|s|ed)?|warm(?:ed|ing)|cool(?:ed|ing)|heat(?:ed|ing)|"
    r"gradient|offset|tolerance)\s+(?:by|of)\s+"
    r")$",
    re.IGNORECASE,
)
_CODATA_CANDIDATE_RE = re.compile(
    rf"{_LEAD_NO_CURR}(?P<mant>{_MANT_EXTRACT})\((?P<unc>\d{{1,3}})\)"
    rf"(?:{_HSPACE_CLASS}*{_MUL_OP_EXTRACT}{_WRAP_WS_EXTRACT}10(?P<exp>{_SCI_EXP_EXTRACT}))?"
    rf"(?P<ws>{_HSPACE_CLASS}*)"
)
_COMP_FALLBACK_PREFIX_RE = re.compile(
    rf"(?:"
    rf"\({_HSPACE_CLASS}*(?P<pus_a>{_MANT_EXTRACT}){_HSPACE_CLASS}*{_UNC_OP}"
    rf"{_HSPACE_CLASS}*(?P<pus_u>{_POS_NUM_EXTRACT}){_HSPACE_CLASS}*\)"
    rf"{_HSPACE_CLASS}*{_MUL_OP_EXTRACT}{_WRAP_WS_EXTRACT}10(?P<pus_e>{_SCI_EXP_EXTRACT})"
    rf"|\({_HSPACE_CLASS}*(?P<pu_a>{_NUM_EXTRACT}){_HSPACE_CLASS}*{_UNC_OP}"
    rf"{_HSPACE_CLASS}*(?P<pu_u>{_POS_NUM_EXTRACT}){_HSPACE_CLASS}*\)"
    rf"|{_LEAD_NO_CURR}(?P<u_a>{_NUM_EXTRACT}){_HSPACE_CLASS}*{_UNC_OP}"
    rf"{_HSPACE_CLASS}*(?P<u_u>{_POS_NUM_EXTRACT})"
    rf"|{_LEAD}(?P<sc_a>{_MANT_EXTRACT}){_HSPACE_CLASS}*{_MUL_OP_EXTRACT}"
    rf"{_WRAP_WS_EXTRACT}10(?P<sc_e>{_SCI_EXP_EXTRACT})"
    rf"|{_LEAD}(?P<p10_s>[+\-−])?10(?P<p10_e>{_SCI_EXP_STRICT})"
    rf"|{_LEAD_RANGE}(?P<rg_lo>{_NUM_EXTRACT})"
    rf"(?:(?:{_HSPACE_CLASS}*\u2013{_WRAP_WS_EXTRACT}|{_HSPACE_CLASS}+to{_HSPACE_CLASS}+)(?P<rg_hi1>{_NUM_EXTRACT})"
    rf"|{_HSPACE_CLASS}*-{_HSPACE_CLASS}*(?P<rg_hi2>{_POS_NUM_EXTRACT}))"
    rf"|{_LEAD_NO_CURR}(?P<n>{_NUM_EXTRACT})"
    rf")(?P<ws>{_HSPACE_CLASS}*)"
    rf"(?=[A-Za-zµ\u03BCΩ\u2126Å\u212B°\u25E6\u2218\[\(%])"
)
_UNIT_CHUNK_RE = re.compile(
    r"\[(?:degF|degC|ppm|ppb|ppt)\]"
    r"|\((?P<grp>[A-Za-z0-9µ\u03BCΩ\u2126Å\u212B°%\s·\u22C5\u2219.*^⁻⁺⁰¹²³⁴⁵⁶⁷⁸⁹+-]+)\)"
    r"(?P<gexp>\^(?:\{[+-]?\d+\}|[+-]?\d+)|[⁻⁺]?[⁰¹²³⁴⁵⁶⁷⁸⁹]+)?"
    r"|(?P<sym>(?:[\u25E6\u2218°][ \t]*[CF](?![A-Za-z])|[A-Za-zµ\u03BCΩ\u2126Å\u212B°%]+))"
    r"(?P<exp>\^(?:\{[+-]?\d+\}|[+-]?\d+)|[⁻⁺]?[⁰¹²³⁴⁵⁶⁷⁸⁹]+|-[1-4](?![0-9])|[23](?![0-9A-Za-z]))?"
)
_PROSE_AMBIGUOUS_SINGLE_UNITS = frozenset({"C", "F", "H", "S", "M", "d", "l"})
_SINGLE_DEC_ATTACHED_SET = frozenset({"s", "t", "A", "V", "W", "J", "N", "K", "T", "L"})
_SPACED_SAFE_PAIRS: tuple[tuple[frozenset[str], frozenset[str]], ...] = (
    (frozenset({"Ω", "\u2126", "kΩ", "mΩ", "µΩ", "uΩ", "\u03BCΩ", "MΩ", "GΩ"}), frozenset({"cm", "mm", "m", "µm", "um", "\u03BCm"})),
    (frozenset({"Pa", "mPa", "µPa", "uPa", "\u03BCPa", "kPa"}), frozenset({"s"})),
    (frozenset({"N", "kN", "mN"}), frozenset({"m"})),
)
_TRAIL_UNIT_BLOCK_RE = re.compile(r"[A-Za-z0-9_/%^⁰¹²³⁴⁵⁶⁷⁸⁹⁺⁻]")
_SINGLE_UPPER_UNIT_GUARD = frozenset({"A", "V", "J", "L", "K", "W", "N", "C", "F", "H", "S", "T", "B"})
_AUTHOR_INITIAL_AFTER_RE = re.compile(
    r"^\.[ \t]+(?P<nxt>(?:de|del|da|di|la|le|van|von)\b|[A-Z](?:\.|[a-z]+))"
)
_AUTHOR_LEFT_CTX_RE = re.compile(r"(?:[⁰¹²³⁴⁵⁶⁷⁸⁹,][ \t]*$)")
_SENTENCE_START_ALLOW_WORDS = frozenset(
    {
        "The", "This", "These", "That", "Those", "In", "On", "At", "For", "With", "From",
        "However", "Moreover", "Therefore", "Thus", "We", "Our", "It", "As", "By", "To",
        "When", "Where", "While", "Table", "Figure", "Fig", "Section", "Sec", "Here",
        "After", "Before", "During", "Under", "Over", "Since", "Although", "All", "Both",
        "Each", "Some", "Many", "Such", "No", "An", "A", "If", "But", "And", "Or", "So",
        "Yet", "Next", "First", "Second", "Third", "Finally", "Calibration", "Measurement",
    }
)


def _is_author_affiliation_initial_false_positive(
    text: str, start: int, end: int, canon_unit: str
) -> bool:
    """Block author affiliation numbers paired with single-letter name initials (e.g. ', 83 J. Smith')."""
    if canon_unit not in _SINGLE_UPPER_UNIT_GUARD:
        return False
    m_after = _AUTHOR_INITIAL_AFTER_RE.match(text[end : end + 40])
    if m_after is None:
        return False
    nxt = m_after.group("nxt").rstrip(".")
    if nxt in _SENTENCE_START_ALLOW_WORDS:
        return False
    left_ctx = text[max(0, start - 10) : start]
    return bool(_AUTHOR_LEFT_CTX_RE.search(left_ctx))

# Markdown masking regexes.
_FENCE_OPEN_RE = re.compile(
    r"^[ \t]{0,3}(`{3,}|~{3,})([^\r\n]*)\r?$",
    re.MULTILINE,
)
_INLINE_TOKEN_RE = re.compile(r"\\.|`+|\]\(")
_BLANK_LINE_RE = re.compile(r"\r?\n[ \t]*\r?\n")
_BARE_URI_RE = re.compile(
    r"(?:https?|ftp)://[^\s<>\]\"'`]+"
    r"|data:[A-Za-z0-9.+_-]+/[A-Za-z0-9.+_-]+(?:;[A-Za-z0-9=._+-]+)*;base64,[A-Za-z0-9+/=]+"
)


def _validate_decimal_comma_mode(decimal_comma: str) -> None:
    if decimal_comma not in _DECIMAL_COMMA_MODES:
        raise ValueError(
            f"Invalid decimal_comma mode: {decimal_comma!r}. "
            "Expected one of 'auto', 'off', or 'force'."
        )


def _parse_unit_compositional(raw_unit: str) -> ParsedUnit | None:
    from ..metrology.units import parse_compound_unit

    return parse_compound_unit(raw_unit)


def _canonicalize_unit(unit: str) -> str:
    """Canonicalize symbol artifacts, caret exponents, and u-micro prefixes in a matched unit."""
    norm = re.sub(r"[ \t]*([·\u22C5\u2219*])[ \t]*", r"\1", normalize_symbols(unit).strip())
    norm_sup = _CARET_EXP_RE.sub(lambda m: m.group(1).translate(_SUPERSCRIPT_TRANS), norm)
    norm_sup = _U_PREFIX_UNIT_RE.sub("µ", norm_sup)
    if (
        norm_sup in _SI_BASE_CONVERSIONS
        or norm_sup in ("°C", "°F", "µl", "ml")
        or _TABLE_RECOGNIZED_MULTI_RE.fullmatch(norm_sup) is not None
    ):
        return norm_sup
    parsed = _parse_unit_compositional(norm if (" " in norm or "\t" in norm or "." in norm) else norm_sup)
    if parsed is not None:
        return parsed.canonical
    return norm_sup


def normalize_symbols(text: str) -> str:
    """Normalize PDF compatibility artifacts, ligatures, spaces, and minus signs.

    Preserves en-dash (U+2013) and em-dash (U+2014). Canonicalizes Greek ``μ``
    (U+03BC) to micro sign ``µ`` (U+00B5) only when acting as a prefix before a
    recognized unit letter, leaving standalone Greek variable ``μ`` untouched.
    Also normalizes TeX ``◦C`` / ``∘C`` / ``◦F`` / ``∘F`` degree artifacts.
    """
    if not text:
        return text
    text = text.translate(_SYMBOL_TRANS)
    text = _CIRCLE_DEG_CF_RE.sub("°", text)
    return _GREEK_MU_UNIT_RE.sub("µ", text)


def normalize_unicode(text: str) -> str:
    """Apply selective NFKC on Math Alphanumerics, NFC, and safe symbol canonicalization.

    NFKC-folds Unicode Mathematical Alphanumeric Symbols (U+1D400–U+1D7FF, e.g.
    ``𝛍`` -> ``μ`` -> ``µ``, ``𝛀`` -> ``Ω``), while using ``NFC`` elsewhere so
    superscripts and subscripts (such as ``m²``, ``m³``, ``s⁻²``, ``10⁻³``) are
    never destroyed.
    """
    if not text:
        return text
    if any(0x1D400 <= ord(ch) <= 0x1D7FF for ch in text):
        text = "".join(
            unicodedata.normalize("NFKC", ch) if 0x1D400 <= ord(ch) <= 0x1D7FF else ch
            for ch in text
        )
    return normalize_symbols(unicodedata.normalize("NFC", text))


def normalize_number(text: str, decimal_comma: str = "auto") -> str:
    """Normalize European decimal commas without corrupting English thousands separators.

    Modes:
        - ``"off"``: return ``text`` unchanged.
        - ``"auto"``: convert ``(\\d+),(\\d{1,2})`` to ``\\1.\\2`` only when not
          part of a multi-group or dotted number and immediately followed by
          horizontal whitespace and a recognized SI unit. Three-digit comma
          groups (``,\\d{3}``) remain untouched so ``1,000 kg`` and ``1,250 m``
          are never corrupted.
        - ``"force"``: convert single-comma number tokens ``(\\d+),(\\d+)`` to
          ``\\1.\\2`` when not mixed with ``.`` and not multi-comma
          (``1,234,567`` and ``1,234.56`` remain untouched).
    """
    _validate_decimal_comma_mode(decimal_comma)
    if not text or decimal_comma == "off":
        return text
    if decimal_comma == "auto":
        return _DECIMAL_COMMA_AUTO_RE.sub(r"\1.\2", text)
    return _DECIMAL_COMMA_FORCE_RE.sub(r"\1.\2", text)


def _parse_exponent(raw_exp: str) -> int:
    """Parse an ASCII caret or Unicode superscript exponent string to an integer."""
    cleaned = raw_exp.lstrip("^")
    if cleaned.startswith("{") and cleaned.endswith("}"):
        cleaned = cleaned[1:-1]
    cleaned = cleaned.translate(_SUP_TO_ASCII_TRANS).replace("\u2212", "-")
    return int(cleaned)


def _format_superscript_exp(exp: int) -> str:
    """Format an integer exponent using Unicode superscript digits."""
    return str(exp).translate(_SUPERSCRIPT_TRANS)


def _format_unit_pair(expr: str, unit: str) -> str:
    """Join a canonical numeric expression with its canonical unit."""
    return f"{expr}%" if unit == "%" else f"{expr} {unit}"


def _format_spacing_match(m: re.Match[str]) -> str:
    if m.group("pus_a") is not None:
        a = m.group("pus_a")
        u = m.group("pus_u")
        sup = _format_superscript_exp(_parse_exponent(m.group("pus_e")))
        unit = _canonicalize_unit(m.group("pus_unit"))
        return _format_unit_pair(f"({a} ± {u}) × 10{sup}", unit)
    if m.group("pu_a") is not None:
        a = m.group("pu_a")
        u = m.group("pu_u")
        raw_unit = m.group("pu_u1") or m.group("pu_u2")
        unit = _canonicalize_unit(raw_unit)
        return _format_unit_pair(f"({a} ± {u})", unit)
    if m.group("u_a") is not None:
        a = m.group("u_a")
        u = m.group("u_u")
        raw_unit = m.group("u_u1") or m.group("u_u2")
        unit = _canonicalize_unit(raw_unit)
        return _format_unit_pair(f"{a} ± {u}", unit)
    if m.group("sc_a") is not None:
        a = m.group("sc_a")
        sup = _format_superscript_exp(_parse_exponent(m.group("sc_e")))
        unit = _canonicalize_unit(m.group("sc_unit"))
        return _format_unit_pair(f"{a} × 10{sup}", unit)
    if m.group("p10_e") is not None:
        sign = m.group("p10_s") or ""
        sup = _format_superscript_exp(_parse_exponent(m.group("p10_e")))
        unit = _canonicalize_unit(m.group("p10_unit"))
        return _format_unit_pair(f"{sign}10{sup}", unit)
    for idx in range(1, 6):
        num = m.group(f"n{idx}")
        if num is not None:
            unit = _canonicalize_unit(m.group(f"u{idx}"))
            return f"{num} {unit}"
    return m.group(0)  # pragma: no cover


def _is_valid_prose_unit_context(
    raw_unit: str,
    ws: str,
    num_text: str,
    *,
    leading_char: str,
) -> bool:
    """Enforce prose unit boundary safety rules (protecting 4K, 2020s, $500m, 10 M params, etc.)."""
    if not raw_unit:
        return False
    # Block ambiguous single-letter standalone units (C, F, H, S, M, d, l) without compound syntax
    if raw_unit in _PROSE_AMBIGUOUS_SINGLE_UNITS:
        return False
    # Block bare lowercase/uppercase 'us' with space ('for 10 us')
    if raw_unit == "us" and ws != "":
        return False
    if ws == "":
        if raw_unit in {"kB", "KB", "MB", "GB", "TB", "PB", "KiB", "MiB", "GiB", "TiB"}:
            return False
        is_dec_or_sci = ("." in num_text) or ("e" in num_text.lower()) or ("×" in num_text) or ("10" in num_text and any(c in num_text for c in "^⁻⁺⁰¹²³⁴⁵⁶⁷⁸⁹"))
        if raw_unit in _SINGLE_DEC_ATTACHED_SET and not is_dec_or_sci:
            return False
        if raw_unit in {"g", "m"} and leading_char in "$€£¥":
            return False
        if len(raw_unit) == 1 and raw_unit in _PROSE_AMBIGUOUS_SINGLE_UNITS:
            return False
    return True


def _scan_compound_unit_from(
    text: str,
    unit_start: int,
    *,
    ws: str,
    num_text: str,
    leading_char: str,
) -> tuple[int, str, str] | None:
    """Scan a compositional SI/UCUM unit starting at ``unit_start`` and return ``(end, raw, canonical)``."""
    n = len(text)
    if unit_start >= n:
        return None
    first_m = _UNIT_CHUNK_RE.match(text, unit_start)
    if first_m is None:
        return None
    if first_m.group("grp") is not None:
        # Standalone parenthesized unit only valid if followed by '/' or '·' or '*'
        grp_body = first_m.group("grp")
        if re.match(r"^\s*\d", grp_body):
            return None
        after_first = first_m.end()
        if after_first >= n or text[after_first] not in "/·\u22C5\u2219*":
            return None

    chunks: list[tuple[int, int, str]] = [(first_m.start(), first_m.end(), first_m.group(0))]
    cur = first_m.end()
    has_slash = False

    while cur < n:
        ch = text[cur]
        if ch in "/·\u22C5\u2219*":
            after_op = cur + 1
            while after_op < n and text[after_op] in " \t":
                after_op += 1
            nxt = _UNIT_CHUNK_RE.match(text, after_op)
            if nxt is None:
                break
            if nxt.group("grp") is not None and re.match(r"^\s*\d", nxt.group("grp")):
                break
            if ch == "/":
                has_slash = True
            chunks.append((nxt.start(), nxt.end(), nxt.group(0)))
            cur = nxt.end()
            continue
        if ch == "." and cur + 1 < n and (text[cur + 1].isalpha() or text[cur + 1] in "µ\u03BCΩ\u2126Å\u212B("):
            nxt = _UNIT_CHUNK_RE.match(text, cur + 1)
            if nxt is None:
                break
            if nxt.group("grp") is not None and re.match(r"^\s*\d", nxt.group("grp")):
                break
            chunks.append((nxt.start(), nxt.end(), nxt.group(0)))
            cur = nxt.end()
            continue
        if ch in " \t":
            ws_end = cur
            while ws_end < n and text[ws_end] in " \t":
                ws_end += 1
            if ws_end < n and text[ws_end] in "·\u22C5\u2219*":
                dot_next = ws_end + 1
                while dot_next < n and text[dot_next] in " \t":
                    dot_next += 1
                nxt = _UNIT_CHUNK_RE.match(text, dot_next)
                if nxt is not None and not (nxt.group("grp") is not None and re.match(r"^\s*\d", nxt.group("grp"))):
                    if _parse_unit_compositional(nxt.group(0)) is not None:
                        chunks.append((nxt.start(), nxt.end(), nxt.group(0)))
                        cur = nxt.end()
                        continue
            nxt = _UNIT_CHUNK_RE.match(text, ws_end)
            if nxt is None:
                break
            if nxt.group("grp") is not None:
                break
            prev_tok = chunks[-1][2]
            nxt_tok = nxt.group(0)
            has_exp = (nxt.group("exp") is not None) or (nxt.group("gexp") is not None)
            safe_pair = any(prev_tok in a and nxt_tok in b for a, b in _SPACED_SAFE_PAIRS)
            slash_kelvin = has_slash and prev_tok in {"m", "kg", "g", "mol", "cm"} and nxt_tok == "K"
            if not (has_exp or safe_pair or slash_kelvin):
                break
            # Ensure next chunk is actually a valid unit factor before consuming space
            if _parse_unit_compositional(nxt_tok) is None:
                break
            chunks.append((nxt.start(), nxt.end(), nxt_tok))
            cur = nxt.end()
            continue
        break

    # Trim back from end if trailing token fails compositional validation
    while chunks:
        cand_end = chunks[-1][1]
        if cand_end < n and _TRAIL_UNIT_BLOCK_RE.match(text[cand_end]):
            return None
        cand_raw = text[unit_start:cand_end]
        if not _is_valid_prose_unit_context(cand_raw, ws, num_text, leading_char=leading_char):
            return None
        if cand_raw == "us" and ws == "":
            return cand_end, cand_raw, "µs"
        if _parse_recognized_unit_no_prose_leak(cand_raw):
            return cand_end, cand_raw, _canonicalize_unit(cand_raw)
        if len(chunks) == 1:
            return None
        chunks.pop()
    return None


def _parse_recognized_unit_no_prose_leak(cand_raw: str) -> bool:
    norm = normalize_symbols(cand_raw).strip()
    if norm in _SI_BASE_CONVERSIONS or norm in ("°C", "°F"):
        return True
    norm_sup = _CARET_EXP_RE.sub(lambda m: m.group(1).translate(_SUPERSCRIPT_TRANS), norm)
    norm_sup = _U_PREFIX_UNIT_RE.sub("µ", norm_sup)
    if norm_sup in _SI_BASE_CONVERSIONS or _TABLE_RECOGNIZED_MULTI_RE.fullmatch(norm_sup) is not None:
        return True
    if norm_sup in _SINGLE_DEC_ATTACHED_SET or norm_sup in {"g", "m", "h", "t", "%"}:
        return True
    return _parse_unit_compositional(norm) is not None


def _compute_codata_uncertainty(
    mant_clean: str, unc_digits: str, exp: int = 0
) -> tuple[float, float]:
    """Compute ``(value, uncertainty)`` from CODATA concise notation like ``12.5(3)``."""
    decimals = len(mant_clean.split(".", 1)[1]) if "." in mant_clean else 0
    u_dec = Decimal(int(unc_digits)) * (Decimal(10) ** (-decimals))
    if exp != 0:
        val = float(f"{mant_clean}e{exp}")
        unc = float(u_dec * (Decimal(10) ** exp))
    else:
        val = float(mant_clean)
        unc = float(u_dec)
    return val, unc


def _mask_spans(text: str, spans: list[tuple[int, int]]) -> str:
    """Replace ``spans`` in ``text`` with spaces (preserving newlines) for non-overlapping multi-pass scans."""
    if not spans:
        return text
    parts: list[str] = []
    cur = 0
    for s, e in sorted(spans):
        if s < cur:
            continue
        if cur < s:
            parts.append(text[cur:s])
        seg = text[s:e]
        parts.append("".join("\n" if c == "\n" else " " for c in seg) if "\n" in seg else " " * (e - s))
        cur = e
    if cur < len(text):
        parts.append(text[cur:])
    return "".join(parts)


def _extract_codata_spans(
    masked: str,
) -> list[tuple[int, int, str, float, float, str, str]]:
    """Find CODATA parenthetical uncertainty matches ``(start, end, num_repr, val, unc, unit, canonical)``."""
    out: list[tuple[int, int, str, float, float, str, str]] = []
    for m in _CODATA_CANDIDATE_RE.finditer(masked):
        if _REF_LABEL_BEFORE_RE.search(masked[max(0, m.start() - 24) : m.start()]):
            continue
        mant_raw = m.group("mant")
        unc_digits = m.group("unc")
        exp_raw = m.group("exp")
        ws = m.group("ws")
        lead_ch = masked[m.start() - 1] if m.start() > 0 else ""
        _, mant_clean = _parse_numeric_value(mant_raw)
        exp = _parse_exponent(exp_raw) if exp_raw is not None else 0
        scanned = _scan_compound_unit_from(
            masked,
            m.end(),
            ws=ws,
            num_text=mant_raw + (f"×10^{exp}" if exp_raw else ""),
            leading_char=lead_ch,
        )
        if scanned is None:
            continue
        u_end, _raw_u, canon_unit = scanned
        val, unc = _compute_codata_uncertainty(mant_clean, unc_digits, exp=exp)
        if exp_raw is not None:
            sup = _format_superscript_exp(exp)
            num_repr = f"{mant_clean}({unc_digits}) × 10{sup}"
            u_dec_str = format(
                Decimal(int(unc_digits)) * (Decimal(10) ** (-(len(mant_clean.split(".", 1)[1]) if "." in mant_clean else 0))),
                "f",
            )
            canon = _format_unit_pair(f"({mant_clean} ± {u_dec_str}) × 10{sup}", canon_unit)
        else:
            num_repr = f"{mant_clean}({unc_digits})"
            u_dec_str = format(
                Decimal(int(unc_digits)) * (Decimal(10) ** (-(len(mant_clean.split(".", 1)[1]) if "." in mant_clean else 0))),
                "f",
            )
            canon = _format_unit_pair(f"{mant_clean} ± {u_dec_str}", canon_unit)
        out.append((m.start(), u_end, num_repr, val, unc, canon_unit, canon))
    return out


def normalize_si_text(text: str, decimal_comma: str = "auto") -> str:
    """Normalize Unicode artifacts, numbers, and SI number+unit formatting in text.

    Unit spacing rules:
        - Multi-character and symbol units (``µm``, ``mL``, ``°C``, ``Ω``, ``Å``,
          ``m/s²``, ``mAh``, ``kWh``, ``mg/kg``, etc.) are always separated from
          their numeric value by a single ASCII space (excluding ``%``).
        - Single-character Latin units (``m, s, g, A, V, W, J, N, K, T, L, t, h``)
          collapse existing horizontal spaces to a single space.
        - Unspaced single-character ``s, t, A, V, W, J, N, K, T, L`` require a
          decimal or scientific number (e.g. ``3.3V`` -> ``3.3 V``) so integer
          tokens like ``Section 2A``, ``Table 1V``, ``4K``, ``100T``, ``2020s``,
          ``100s``, ``1000t``, and ``1L`` are never split.
        - Unspaced lowercase ``g`` and ``m`` (when not preceded by a currency
          symbol such as ``$``) are spaced (e.g. ``50g`` -> ``50 g``,
          ``1.5e-3m`` -> ``1.5e-3 m``), while trailing word boundaries protect
          words like ``3million``.
        - Caret exponents inside matched units (e.g. ``m/s^2``, ``m·s^-2``)
          become Unicode superscripts, and ``u``-micro prefixes (``um``, ``ug``,
          ``uL``, ``uA``, ``uV``, ``uW``, ``umol``, ``uT``, ``uM``; plus attached
          ``10us`` without space) become ``µ``.
        - Internal newlines and leading/trailing whitespace are preserved.
    """
    _validate_decimal_comma_mode(decimal_comma)
    if not text:
        return text
    text = normalize_unicode(text)
    text = normalize_number(text, decimal_comma=decimal_comma)

    replacements: list[tuple[int, int, str]] = []
    taken_spans: list[tuple[int, int]] = []

    # 1. CODATA parenthetical uncertainties
    for s, e, num_repr, _val, _unc, canon_unit, _canon in _extract_codata_spans(text):
        replacements.append((s, e, _format_unit_pair(num_repr, canon_unit)))
        taken_spans.append((s, e))

    masked1 = _mask_spans(text, taken_spans)

    # 2. Standard SI spacing matches (extended greedily for compound/siunitx units)
    for m in _SI_SPACING_RE.finditer(masked1):
        s, e = m.start(), m.end()
        formatted = _format_spacing_match(m)
        # Check if a compound continuation follows (e.g. '12.5 W' + ' m⁻¹ K⁻¹' or '45 kPa' + '.m3/kg')
        unit_text = ""
        unit_start = e
        for grp_name in ("pus_unit", "pu_u1", "pu_u2", "u_u1", "u_u2", "sc_unit", "p10_unit", "u1", "u2", "u3", "u4", "u5"):
            if m.group(grp_name) is not None:
                unit_text = m.group(grp_name)
                unit_start = m.start(grp_name)
                break
        if unit_text and unit_start < e:
            lead_ch = masked1[s - 1] if s > 0 else ""
            ext = _scan_compound_unit_from(
                masked1,
                unit_start,
                ws=" ",
                num_text=masked1[s:unit_start],
                leading_char=lead_ch,
            )
            if ext is not None and ext[0] > e:
                ext_end, _ext_raw, ext_canon = ext
                expr_prefix = formatted[: len(formatted) - len(_canonicalize_unit(unit_text))].rstrip()
                formatted = _format_unit_pair(expr_prefix, ext_canon)
                e = ext_end
        replacements.append((s, e, formatted))
        taken_spans.append((s, e))

    masked2 = _mask_spans(text, taken_spans)

    # 3. Compositional compound fallback in remaining gaps (e.g. 245F/g, 25 Cel, 77 [degF])
    for m in _COMP_FALLBACK_PREFIX_RE.finditer(masked2):
        s = m.start()
        ws = m.group("ws")
        lead_ch = masked2[s - 1] if s > 0 else ""
        num_end = m.end()
        ext = _scan_compound_unit_from(
            masked2,
            num_end,
            ws=ws,
            num_text=masked2[s : num_end - len(ws)],
            leading_char=lead_ch,
        )
        if ext is None:
            continue
        u_end, _raw_u, canon_unit = ext
        expr = _format_comp_fallback_expr(m)
        if expr is None:
            continue
        replacements.append((s, u_end, _format_unit_pair(expr, canon_unit)))

    if not replacements:
        return text
    replacements.sort(key=lambda item: item[0])
    out_parts: list[str] = []
    cur = 0
    for s, e, rep in replacements:
        if s < cur:
            continue
        if cur < s:
            out_parts.append(text[cur:s])
        out_parts.append(rep)
        cur = e
    if cur < len(text):
        out_parts.append(text[cur:])
    return "".join(out_parts)


def _format_comp_fallback_expr(m: re.Match[str]) -> str | None:
    if m.group("pus_a") is not None:
        _, a_c = _parse_numeric_value(m.group("pus_a"))
        _, u_c = _parse_numeric_value(m.group("pus_u"))
        sup = _format_superscript_exp(_parse_exponent(m.group("pus_e")))
        return f"({a_c} ± {u_c}) × 10{sup}"
    if m.group("pu_a") is not None:
        _, a_c = _parse_numeric_value(m.group("pu_a"))
        _, u_c = _parse_numeric_value(m.group("pu_u"))
        return f"({a_c} ± {u_c})"
    if m.group("u_a") is not None:
        _, a_c = _parse_numeric_value(m.group("u_a"))
        _, u_c = _parse_numeric_value(m.group("u_u"))
        return f"{a_c} ± {u_c}"
    if m.group("sc_a") is not None:
        _, a_c = _parse_numeric_value(m.group("sc_a"))
        sup = _format_superscript_exp(_parse_exponent(m.group("sc_e")))
        return f"{a_c} × 10{sup}"
    if m.group("p10_e") is not None:
        sign = "-" if m.group("p10_s") in ("-", "\u2212") else ""
        sup = _format_superscript_exp(_parse_exponent(m.group("p10_e")))
        return f"{sign}10{sup}"
    if m.group("rg_lo") is not None:
        raw_hi = m.group("rg_hi1") if m.group("rg_hi1") is not None else m.group("rg_hi2")
        return f"{m.group('rg_lo')}–{raw_hi}"
    if m.group("n") is not None:
        return m.group("n")
    return None


def _find_closing_backticks(
    text: str, start: int, end: int, tick_len: int
) -> int | None:
    blank = _BLANK_LINE_RE.search(text, start, end)
    limit = blank.start() if blank else end
    needle = "`" * tick_len
    pos = start
    while pos < limit:
        idx = text.find(needle, pos, limit)
        if idx == -1:
            return None
        run_end = idx + tick_len
        while run_end < limit and text[run_end] == "`":
            run_end += 1
        if run_end - idx == tick_len:
            return run_end
        pos = run_end
    return None


def _find_closing_paren(text: str, start: int, end: int) -> int | None:
    depth = 1
    i = start
    while i < end:
        ch = text[i]
        if ch == "\\" and i + 1 < end:
            i += 2
            continue
        if ch in "\r\n":
            return None
        if ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
            if depth == 0:
                return i + 1
        i += 1
    return None


def _trim_bare_url_end(url: str, start: int, end: int) -> int:
    if url.startswith("data:"):
        return end
    while end > start:
        ch = url[end - start - 1]
        if ch in ".,;:!?":
            end -= 1
            continue
        if ch == ")":
            sub = url[: end - start]
            if sub.count(")") > sub.count("("):
                end -= 1
                continue
        break
    return end


def _merge_spans(spans: list[tuple[int, int]]) -> list[tuple[int, int]]:
    if not spans:
        return []
    spans.sort()
    merged: list[tuple[int, int]] = [spans[0]]
    for s, e in spans[1:]:
        prev_s, prev_e = merged[-1]
        if s <= prev_e:
            merged[-1] = (prev_s, max(prev_e, e))
        else:
            merged.append((s, e))
    return merged


def _unprotected_gaps(
    spans: list[tuple[int, int]], length: int
) -> list[tuple[int, int]]:
    gaps: list[tuple[int, int]] = []
    cur = 0
    for s, e in spans:
        if cur < s:
            gaps.append((cur, s))
        cur = e
    if cur < length:
        gaps.append((cur, length))
    return gaps


def _find_protected_spans(text: str) -> list[tuple[int, int]]:
    """Locate fenced code blocks, inline code, link/image targets, and bare URIs."""
    protected: list[tuple[int, int]] = []
    n = len(text)
    i = 0

    while i < n:
        m_fence = _FENCE_OPEN_RE.search(text, i)
        # Check whether a valid fence opening occurs before or at the next inline token.
        m_inline = _INLINE_TOKEN_RE.search(text, i)
        fence_valid = False
        if m_fence is not None:
            fence = m_fence.group(1)
            info = m_fence.group(2)
            fence_char = fence[0]
            if not (fence_char == "`" and "`" in info):
                fence_valid = True

        if fence_valid and m_fence is not None and (
            m_inline is None or m_fence.start() <= m_inline.start()
        ):
            close_re = re.compile(
                rf"^[ \t]{{0,3}}{re.escape(fence_char)}{{{len(fence)},}}[ \t]*\r?$",
                re.MULTILINE,
            )
            close_m = close_re.search(text, m_fence.end())
            block_end = close_m.end() if close_m else n
            protected.append((m_fence.start(), block_end))
            i = block_end
            continue

        if m_inline is None:
            break

        tok = m_inline.group(0)
        if tok.startswith("\\"):
            i = m_inline.end()
            continue
        if tok.startswith("`"):
            close_end = _find_closing_backticks(text, m_inline.end(), n, len(tok))
            if close_end is not None:
                protected.append((m_inline.start(), close_end))
                i = close_end
                continue
            i = m_inline.end()
            continue
        # tok == "]("
        close_end = _find_closing_paren(text, m_inline.end(), n)
        if close_end is not None:
            protected.append((m_inline.start() + 1, close_end))
            i = close_end
            continue
        i = m_inline.end()

    merged = _merge_spans(protected)

    # Scan remaining unprotected gaps for bare URLs and bare base64 data URIs.
    final_spans = list(merged)
    for g_start, g_end in _unprotected_gaps(merged, n):
        for um in _BARE_URI_RE.finditer(text, g_start, g_end):
            u_end = _trim_bare_url_end(um.group(0), um.start(), um.end())
            if u_end > um.start():
                final_spans.append((um.start(), u_end))

    return _merge_spans(final_spans)


def _mask_nonprose_with_spaces(text: str) -> str:
    """Replace protected Markdown spans with same-length spaces (keeping newlines)."""
    spans = _find_protected_spans(text)
    if not spans:
        return text
    parts: list[str] = []
    cur = 0
    for s, e in spans:
        if cur < s:
            parts.append(text[cur:s])
        segment = text[s:e]
        if "\n" in segment:
            parts.append("".join("\n" if ch == "\n" else " " for ch in segment))
        else:
            parts.append(" " * (e - s))
        cur = e
    if cur < len(text):
        parts.append(text[cur:])
    return "".join(parts)


def normalize_markdown(md: str, decimal_comma: str = "auto") -> str:
    """Normalize scientific prose and tables in Markdown while preserving syntax.

    Fenced code blocks, inline code spans, link/image target destinations
    (including base64 data URIs), and bare URLs are protected verbatim.
    All newlines and indentation are preserved.
    """
    _validate_decimal_comma_mode(decimal_comma)
    if not md:
        return md
    spans = _find_protected_spans(md)
    if not spans:
        return normalize_si_text(md, decimal_comma=decimal_comma)
    parts: list[str] = []
    cur = 0
    for s, e in spans:
        if cur < s:
            parts.append(normalize_si_text(md[cur:s], decimal_comma=decimal_comma))
        parts.append(md[s:e])
        cur = e
    if cur < len(md):
        parts.append(normalize_si_text(md[cur:], decimal_comma=decimal_comma))
    return "".join(parts)


# ---------------------------------------------------------------------------
# SI Base-Unit & Dimensional Conversion Table
# ---------------------------------------------------------------------------

_SI_BASE_CONVERSIONS: dict[str, tuple[float, str, str]] = {
    # Length (L -> m)
    "pm": (1e-12, "m", "L"),
    "nm": (1e-9, "m", "L"),
    "µm": (1e-6, "m", "L"),
    "mm": (1e-3, "m", "L"),
    "cm": (1e-2, "m", "L"),
    "dm": (1e-1, "m", "L"),
    "m": (1.0, "m", "L"),
    "km": (1e3, "m", "L"),
    "Å": (1e-10, "m", "L"),
    # Area (L² -> m²)
    "nm²": (1e-18, "m²", "L²"),
    "µm²": (1e-12, "m²", "L²"),
    "mm²": (1e-6, "m²", "L²"),
    "cm²": (1e-4, "m²", "L²"),
    "dm²": (1e-2, "m²", "L²"),
    "m²": (1.0, "m²", "L²"),
    "km²": (1e6, "m²", "L²"),
    # Volume (L³ -> m³)
    "nm³": (1e-27, "m³", "L³"),
    "µm³": (1e-18, "m³", "L³"),
    "mm³": (1e-9, "m³", "L³"),
    "cm³": (1e-6, "m³", "L³"),
    "dm³": (1e-3, "m³", "L³"),
    "m³": (1.0, "m³", "L³"),
    "km³": (1e9, "m³", "L³"),
    "fL": (1e-18, "m³", "L³"),
    "pL": (1e-15, "m³", "L³"),
    "nL": (1e-12, "m³", "L³"),
    "µL": (1e-9, "m³", "L³"),
    "µl": (1e-9, "m³", "L³"),
    "mL": (1e-6, "m³", "L³"),
    "ml": (1e-6, "m³", "L³"),
    "cL": (1e-5, "m³", "L³"),
    "dL": (1e-4, "m³", "L³"),
    "L": (1e-3, "m³", "L³"),
    # Time (T -> s)
    "fs": (1e-15, "s", "T"),
    "ps": (1e-12, "s", "T"),
    "ns": (1e-9, "s", "T"),
    "µs": (1e-6, "s", "T"),
    "ms": (1e-3, "s", "T"),
    "s": (1.0, "s", "T"),
    "min": (60.0, "s", "T"),
    "h": (3600.0, "s", "T"),
    # Frequency (T⁻¹ -> s⁻¹)
    "µHz": (1e-6, "s⁻¹", "T⁻¹"),
    "mHz": (1e-3, "s⁻¹", "T⁻¹"),
    "Hz": (1.0, "s⁻¹", "T⁻¹"),
    "kHz": (1e3, "s⁻¹", "T⁻¹"),
    "MHz": (1e6, "s⁻¹", "T⁻¹"),
    "GHz": (1e9, "s⁻¹", "T⁻¹"),
    "THz": (1e12, "s⁻¹", "T⁻¹"),
    "s⁻¹": (1.0, "s⁻¹", "T⁻¹"),
    "rpm": (1.0 / 60.0, "s⁻¹", "T⁻¹"),
    "min⁻¹": (1.0 / 60.0, "s⁻¹", "T⁻¹"),
    "h⁻¹": (1.0 / 3600.0, "s⁻¹", "T⁻¹"),
    # Speed (L·T⁻¹ -> m·s⁻¹)
    "nm/s": (1e-9, "m·s⁻¹", "L·T⁻¹"),
    "µm/s": (1e-6, "m·s⁻¹", "L·T⁻¹"),
    "mm/s": (1e-3, "m·s⁻¹", "L·T⁻¹"),
    "cm/s": (1e-2, "m·s⁻¹", "L·T⁻¹"),
    "cm·s⁻¹": (1e-2, "m·s⁻¹", "L·T⁻¹"),
    "m/s": (1.0, "m·s⁻¹", "L·T⁻¹"),
    "m·s⁻¹": (1.0, "m·s⁻¹", "L·T⁻¹"),
    "km/s": (1e3, "m·s⁻¹", "L·T⁻¹"),
    "km/h": (1.0 / 3.6, "m·s⁻¹", "L·T⁻¹"),
    # Acceleration (L·T⁻² -> m·s⁻²)
    "m/s²": (1.0, "m·s⁻²", "L·T⁻²"),
    "m·s⁻²": (1.0, "m·s⁻²", "L·T⁻²"),
    # Mass (M -> kg)
    "fg": (1e-18, "kg", "M"),
    "pg": (1e-15, "kg", "M"),
    "ng": (1e-12, "kg", "M"),
    "µg": (1e-9, "kg", "M"),
    "mg": (1e-6, "kg", "M"),
    "g": (1e-3, "kg", "M"),
    "kg": (1.0, "kg", "M"),
    "t": (1000.0, "kg", "M"),
    # Amount (N -> mol)
    "fmol": (1e-15, "mol", "N"),
    "pmol": (1e-12, "mol", "N"),
    "nmol": (1e-9, "mol", "N"),
    "µmol": (1e-6, "mol", "N"),
    "mmol": (1e-3, "mol", "N"),
    "mol": (1.0, "mol", "N"),
    "kmol": (1e3, "mol", "N"),
    # Force (M·L·T⁻² -> N)
    "nN": (1e-9, "N", "M·L·T⁻²"),
    "µN": (1e-6, "N", "M·L·T⁻²"),
    "mN": (1e-3, "N", "M·L·T⁻²"),
    "N": (1.0, "N", "M·L·T⁻²"),
    "kN": (1e3, "N", "M·L·T⁻²"),
    "MN": (1e6, "N", "M·L·T⁻²"),
    "GN": (1e9, "N", "M·L·T⁻²"),
    # Pressure (M·L⁻¹·T⁻² -> Pa)
    "µPa": (1e-6, "Pa", "M·L⁻¹·T⁻²"),
    "mPa": (1e-3, "Pa", "M·L⁻¹·T⁻²"),
    "Pa": (1.0, "Pa", "M·L⁻¹·T⁻²"),
    "hPa": (1e2, "Pa", "M·L⁻¹·T⁻²"),
    "kPa": (1e3, "Pa", "M·L⁻¹·T⁻²"),
    "MPa": (1e6, "Pa", "M·L⁻¹·T⁻²"),
    "GPa": (1e9, "Pa", "M·L⁻¹·T⁻²"),
    "µbar": (1e-1, "Pa", "M·L⁻¹·T⁻²"),
    "mbar": (1e2, "Pa", "M·L⁻¹·T⁻²"),
    "bar": (1e5, "Pa", "M·L⁻¹·T⁻²"),
    "atm": (101325.0, "Pa", "M·L⁻¹·T⁻²"),
    "mmHg": (133.322387415, "Pa", "M·L⁻¹·T⁻²"),
    "Torr": (133.322368421, "Pa", "M·L⁻¹·T⁻²"),
    "psi": (6894.757293168, "Pa", "M·L⁻¹·T⁻²"),
    "N/m²": (1.0, "Pa", "M·L⁻¹·T⁻²"),
    "N/mm²": (1e6, "Pa", "M·L⁻¹·T⁻²"),
    # Energy (M·L²·T⁻² -> J)
    "µJ": (1e-6, "J", "M·L²·T⁻²"),
    "mJ": (1e-3, "J", "M·L²·T⁻²"),
    "J": (1.0, "J", "M·L²·T⁻²"),
    "kJ": (1e3, "J", "M·L²·T⁻²"),
    "MJ": (1e6, "J", "M·L²·T⁻²"),
    "GJ": (1e9, "J", "M·L²·T⁻²"),
    "meV": (1.602176634e-22, "J", "M·L²·T⁻²"),
    "eV": (1.602176634e-19, "J", "M·L²·T⁻²"),
    "keV": (1.602176634e-16, "J", "M·L²·T⁻²"),
    "MeV": (1.602176634e-13, "J", "M·L²·T⁻²"),
    "GeV": (1.602176634e-10, "J", "M·L²·T⁻²"),
    "TeV": (1.602176634e-7, "J", "M·L²·T⁻²"),
    "cal": (4.184, "J", "M·L²·T⁻²"),
    "kcal": (4184.0, "J", "M·L²·T⁻²"),
    "Wh": (3600.0, "J", "M·L²·T⁻²"),
    "kWh": (3.6e6, "J", "M·L²·T⁻²"),
    "MWh": (3.6e9, "J", "M·L²·T⁻²"),
    "GWh": (3.6e12, "J", "M·L²·T⁻²"),
    # Power (M·L²·T⁻³ -> W)
    "pW": (1e-12, "W", "M·L²·T⁻³"),
    "nW": (1e-9, "W", "M·L²·T⁻³"),
    "µW": (1e-6, "W", "M·L²·T⁻³"),
    "mW": (1e-3, "W", "M·L²·T⁻³"),
    "W": (1.0, "W", "M·L²·T⁻³"),
    "kW": (1e3, "W", "M·L²·T⁻³"),
    "MW": (1e6, "W", "M·L²·T⁻³"),
    "GW": (1e9, "W", "M·L²·T⁻³"),
    "TW": (1e12, "W", "M·L²·T⁻³"),
    # Current (I -> A)
    "pA": (1e-12, "A", "I"),
    "nA": (1e-9, "A", "I"),
    "µA": (1e-6, "A", "I"),
    "mA": (1e-3, "A", "I"),
    "A": (1.0, "A", "I"),
    "kA": (1e3, "A", "I"),
    # Charge (I·T -> C)
    "pC": (1e-12, "C", "I·T"),
    "nC": (1e-9, "C", "I·T"),
    "µC": (1e-6, "C", "I·T"),
    "mC": (1e-3, "C", "I·T"),
    "C": (1.0, "C", "I·T"),
    "mAh": (3.6, "C", "I·T"),
    "Ah": (3600.0, "C", "I·T"),
    # Voltage (M·L²·T⁻³·I⁻¹ -> V)
    "nV": (1e-9, "V", "M·L²·T⁻³·I⁻¹"),
    "µV": (1e-6, "V", "M·L²·T⁻³·I⁻¹"),
    "mV": (1e-3, "V", "M·L²·T⁻³·I⁻¹"),
    "V": (1.0, "V", "M·L²·T⁻³·I⁻¹"),
    "kV": (1e3, "V", "M·L²·T⁻³·I⁻¹"),
    "MV": (1e6, "V", "M·L²·T⁻³·I⁻¹"),
    # Resistance (M·L²·T⁻³·I⁻² -> Ω)
    "µΩ": (1e-6, "Ω", "M·L²·T⁻³·I⁻²"),
    "mΩ": (1e-3, "Ω", "M·L²·T⁻³·I⁻²"),
    "Ω": (1.0, "Ω", "M·L²·T⁻³·I⁻²"),
    "kΩ": (1e3, "Ω", "M·L²·T⁻³·I⁻²"),
    "MΩ": (1e6, "Ω", "M·L²·T⁻³·I⁻²"),
    "GΩ": (1e9, "Ω", "M·L²·T⁻³·I⁻²"),
    # Capacitance (M⁻¹·L⁻²·T⁴·I² -> F)
    "fF": (1e-15, "F", "M⁻¹·L⁻²·T⁴·I²"),
    "pF": (1e-12, "F", "M⁻¹·L⁻²·T⁴·I²"),
    "nF": (1e-9, "F", "M⁻¹·L⁻²·T⁴·I²"),
    "µF": (1e-6, "F", "M⁻¹·L⁻²·T⁴·I²"),
    "mF": (1e-3, "F", "M⁻¹·L⁻²·T⁴·I²"),
    "F": (1.0, "F", "M⁻¹·L⁻²·T⁴·I²"),
    # Magnetic flux density (M·T⁻²·I⁻¹ -> T)
    "nT": (1e-9, "T", "M·T⁻²·I⁻¹"),
    "µT": (1e-6, "T", "M·T⁻²·I⁻¹"),
    "mT": (1e-3, "T", "M·T⁻²·I⁻¹"),
    "T": (1.0, "T", "M·T⁻²·I⁻¹"),
    # Temperature (Θ -> K; °C and °F handled via affine conversion)
    "µK": (1e-6, "K", "Θ"),
    "mK": (1e-3, "K", "Θ"),
    "K": (1.0, "K", "Θ"),
    # Density / Mass concentration (M·L⁻³ -> kg·m⁻³)
    "kg/m³": (1.0, "kg·m⁻³", "M·L⁻³"),
    "kg·m⁻³": (1.0, "kg·m⁻³", "M·L⁻³"),
    "g/cm³": (1000.0, "kg·m⁻³", "M·L⁻³"),
    "g·cm⁻³": (1000.0, "kg·m⁻³", "M·L⁻³"),
    "g/mL": (1000.0, "kg·m⁻³", "M·L⁻³"),
    "kg/L": (1000.0, "kg·m⁻³", "M·L⁻³"),
    "g/L": (1.0, "kg·m⁻³", "M·L⁻³"),
    "mg/L": (1e-3, "kg·m⁻³", "M·L⁻³"),
    "mg·L⁻¹": (1e-3, "kg·m⁻³", "M·L⁻³"),
    "µg/L": (1e-6, "kg·m⁻³", "M·L⁻³"),
    "ng/L": (1e-9, "kg·m⁻³", "M·L⁻³"),
    "mg/mL": (1.0, "kg·m⁻³", "M·L⁻³"),
    "µg/mL": (1e-3, "kg·m⁻³", "M·L⁻³"),
    "µg·mL⁻¹": (1e-3, "kg·m⁻³", "M·L⁻³"),
    "ng/mL": (1e-6, "kg·m⁻³", "M·L⁻³"),
    "pg/mL": (1e-9, "kg·m⁻³", "M·L⁻³"),
    "mg/dL": (1e-2, "kg·m⁻³", "M·L⁻³"),
    "g/dL": (10.0, "kg·m⁻³", "M·L⁻³"),
    # Heat flux (M·T⁻³ -> W·m⁻²)
    "W/m²": (1.0, "W·m⁻²", "M·T⁻³"),
    "W·m⁻²": (1.0, "W·m⁻²", "M·T⁻³"),
    "kW/m²": (1e3, "W·m⁻²", "M·T⁻³"),
    "mW/cm²": (10.0, "W·m⁻²", "M·T⁻³"),
    "W/cm²": (1e4, "W·m⁻²", "M·T⁻³"),
    # Molar energy (M·L²·T⁻²·N⁻¹ -> J·mol⁻¹)
    "J/mol": (1.0, "J·mol⁻¹", "M·L²·T⁻²·N⁻¹"),
    "J·mol⁻¹": (1.0, "J·mol⁻¹", "M·L²·T⁻²·N⁻¹"),
    "kJ/mol": (1e3, "J·mol⁻¹", "M·L²·T⁻²·N⁻¹"),
    "kJ·mol⁻¹": (1e3, "J·mol⁻¹", "M·L²·T⁻²·N⁻¹"),
    # Thermal conductivity (M·L·T⁻³·Θ⁻¹ -> W·m⁻¹·K⁻¹)
    "W/m·K": (1.0, "W·m⁻¹·K⁻¹", "M·L·T⁻³·Θ⁻¹"),
    "W/(m·K)": (1.0, "W·m⁻¹·K⁻¹", "M·L·T⁻³·Θ⁻¹"),
    "W/mK": (1.0, "W·m⁻¹·K⁻¹", "M·L·T⁻³·Θ⁻¹"),
    "W·m⁻¹·K⁻¹": (1.0, "W·m⁻¹·K⁻¹", "M·L·T⁻³·Θ⁻¹"),
    # Dimensionless (1 -> 1 or rad)
    "%": (1e-2, "1", "1"),
    "ppm": (1e-6, "1", "1"),
    "ppb": (1e-9, "1", "1"),
    "ppt": (1e-12, "1", "1"),
    "rad": (1.0, "rad", "1"),
    "mrad": (1e-3, "rad", "1"),
    "µrad": (1e-6, "rad", "1"),
}


def convert_to_si_base(
    value: float, unit: str, *, is_delta: bool = False
) -> tuple[float, str, str] | None:
    """Convert ``(value, unit)`` to ``(si_base_value, si_base_unit, dimension)``.

    Supports linear scaling for SI/scientific units and affine temperature
    conversions for ``°C`` and ``°F`` to Kelvin (``K``), or interval-only scaling
    when ``is_delta=True``. Falls back to compositional SI/UCUM dimensional
    conversion via :func:`superextract.metrology.units.convert_unit_compositional`.
    """
    if not unit:
        return None
    u = unit.strip()
    if u not in _SI_BASE_CONVERSIONS and u not in ("°C", "°F"):
        u = _canonicalize_unit(u)
    if u == "°C":
        return (value if is_delta else value + 273.15, "K", "Θ")
    if u == "°F":
        if is_delta:
            return (value * 5.0 / 9.0, "K", "Θ")
        return ((value - 32.0) * 5.0 / 9.0 + 273.15, "K", "Θ")
    entry = _SI_BASE_CONVERSIONS.get(u)
    if entry is not None:
        factor, base_unit, dimension = entry
        return (value * factor, base_unit, dimension)
    from ..metrology.units import convert_unit_compositional

    return convert_unit_compositional(value, unit)


def _parse_numeric_value(raw_num: str) -> tuple[float, str]:
    num_ascii = raw_num.replace("\u2212", "-")
    if "e" in num_ascii.lower():
        num_ascii = "".join(num_ascii.split())
    if "." in num_ascii:
        clean = re.sub(r"[ \t\u00A0\u2007\u2009\u202F]+", "", num_ascii.replace(",", ""))
    elif "," in num_ascii:
        if _THOUSANDS_ONLY_RE.fullmatch(num_ascii):
            clean = num_ascii.replace(",", "")
        else:
            clean = num_ascii.replace(",", ".")
    else:
        clean = num_ascii
    return float(clean), clean


def _is_temperature_delta_context(
    text: str, start: int, unit: str, range_min: float | None
) -> bool:
    """Return True when a °C/°F value is explicitly a temperature difference/interval."""
    if unit not in ("°C", "°F") or range_min is not None:
        return False
    prefix = text[max(0, start - 48) : start]
    return _TEMP_DELTA_BEFORE_RE.search(prefix) is not None


def _build_si_quantity(
    *,
    raw: str,
    value: float,
    unit: str,
    canonical: str,
    start: int,
    end: int,
    uncertainty: float | None = None,
    range_min: float | None = None,
    range_max: float | None = None,
    page: int | None = None,
    source: str = "prose",
    is_delta: bool = False,
) -> SIQuantity:
    from ..backends.base import SIQuantity

    si_conv = convert_to_si_base(value, unit, is_delta=is_delta)
    if si_conv is not None:
        si_base_value, si_base_unit, dimension = si_conv
    else:
        si_base_value, si_base_unit, dimension = None, None, None
    return SIQuantity(
        raw=raw,
        value=value,
        unit=unit,
        canonical=canonical,
        start=start,
        end=end,
        uncertainty=uncertainty,
        range_min=range_min,
        range_max=range_max,
        si_base_value=si_base_value,
        si_base_unit=si_base_unit,
        dimension=dimension,
        page=page,
        source=source,
    )


def _collapsed_neg_pow10(
    raw_lo: str, raw_hi: str, sep_text: str
) -> tuple[float, int] | None:
    """Decode tight descending ``10-<k>`` (``1 <= k < 10``) as ``10⁻ᵏ`` rather than ``k–10``."""
    if sep_text != "-" or raw_lo.strip() != "10":
        return None
    hi_s = raw_hi.strip()
    if not hi_s.isdigit():
        return None
    exp = int(hi_s)
    if not (1 <= exp < 10):
        return None
    return float(f"1e-{exp}"), -exp


_MEDIAN_IQR_RE = re.compile(
    rf"(?<![A-Za-z0-9.])(?P<miq_val>{_NUM_EXTRACT}){_HSPACE_CLASS}*\("
    rf"{_HSPACE_CLASS}*(?P<miq_lo>{_NUM_EXTRACT}){_HSPACE_CLASS}*(?:\u2013|\u2014|\u2212|-|\bto\b){_HSPACE_CLASS}*"
    rf"(?P<miq_hi>{_NUM_EXTRACT}){_HSPACE_CLASS}*\)"
)


def _extract_median_iqr_spans(
    masked: str,
) -> list[tuple[int, int, float, float, float]]:
    """Find clinical ``value (lo - hi)`` median/IQR spans ``(start, end, val, lo, hi)``.

    The stated value stays ``value``; the parenthesized pair becomes
    ``range_min``/``range_max``. Guards: percent signs, ``n=`` counts and
    ``±`` uncertainty forms are excluded (numbers-only paren pair with a
    dash separator).
    """
    out: list[tuple[int, int, float, float, float]] = []
    for m in _MEDIAN_IQR_RE.finditer(masked):
        paren_body = masked[m.end("miq_val") : m.end()]
        if "%" in paren_body or "=" in paren_body or "\u00b1" in paren_body:
            continue
        val, _ = _parse_numeric_value(m.group("miq_val"))
        lo, _ = _parse_numeric_value(m.group("miq_lo"))
        hi, _ = _parse_numeric_value(m.group("miq_hi"))
        if lo == hi:
            continue
        out.append((m.start(), m.end(), val, min(lo, hi), max(lo, hi)))
    return out


def _merge_to_ranges(
    quantities: list[SIQuantity], masked: str, orig_text: str
) -> list[SIQuantity]:
    """Merge adjacent ``<lo> <unit> to <hi> <unit>`` quantities when units match."""
    if len(quantities) < 2:
        return quantities
    merged: list[SIQuantity] = []
    i = 0
    while i < len(quantities):
        q1 = quantities[i]
        if i + 1 < len(quantities):
            q2 = quantities[i + 1]
            if (
                q1.range_min is None
                and q1.uncertainty is None
                and q2.range_min is None
                and q2.uncertainty is None
                and q1.unit == q2.unit
            ):
                gap = masked[q1.end : q2.start]
                if re.fullmatch(r"[ \t]+to[ \t]+", gap):
                    rmin, rmax = (
                        (q1.value, q2.value) if q1.value <= q2.value else (q2.value, q1.value)
                    )
                    mid_val = (rmin + rmax) / 2.0
                    lo_expr = q1.canonical[: len(q1.canonical) - len(q1.unit)].strip() if q1.unit != "%" else q1.canonical[:-1].strip()
                    hi_expr = q2.canonical[: len(q2.canonical) - len(q2.unit)].strip() if q2.unit != "%" else q2.canonical[:-1].strip()
                    canonical = _format_unit_pair(f"{lo_expr}–{hi_expr}", q1.unit)
                    merged.append(
                        _build_si_quantity(
                            raw=orig_text[q1.start : q2.end],
                            value=mid_val,
                            unit=q1.unit,
                            canonical=canonical,
                            start=q1.start,
                            end=q2.end,
                            range_min=rmin,
                            range_max=rmax,
                            page=q1.page,
                            source=q1.source,
                        )
                    )
                    i += 2
                    continue
        merged.append(q1)
        i += 1
    return merged


def extract_si_quantities(
    text: str,
    *,
    page: int | None = None,
    source: str = "prose",
) -> list[SIQuantity]:
    """Extract normalized SI quantities from text with accurate source offsets.

    Recognizes standard values, scientific notation (``a × 10^b`` and ``10^b``),
    uncertainties (``±`` / ``+/-``, parenthesized forms, and CODATA ``12.5(3)``),
    numeric ranges (``a–b``, ``a to b``, ``a MPa to b MPa``, ``a-b``), and
    arbitrary compositional SI/UCUM compound units. Populates ``si_base_value``,
    ``si_base_unit``, and ``dimension`` via :func:`convert_to_si_base`.

    Code blocks, inline code, link/image targets (including base64 URIs), and
    bare URLs are masked with same-length spaces so ``start`` and ``end``
    character indices match ``text[q.start:q.end] == q.raw``.
    """
    if not text:
        return []
    masked = _mask_nonprose_with_spaces(text)
    quantities: list[SIQuantity] = []
    taken_spans: list[tuple[int, int]] = []

    # Pass 1: CODATA concise parenthetical uncertainties (e.g. 12.5(3) W m⁻¹ K⁻¹)
    for s, e, _num_repr, val, unc, canon_unit, canon in _extract_codata_spans(masked):
        quantities.append(
            _build_si_quantity(
                raw=text[s:e],
                value=val,
                unit=canon_unit,
                canonical=canon,
                start=s,
                end=e,
                uncertainty=unc,
                page=page,
                source=source,
                is_delta=_is_temperature_delta_context(text, s, canon_unit, None),
            )
        )
        taken_spans.append((s, e))

    # Pass 1b: clinical median (IQR) statistics format — value (lo - hi) unit.
    # Emitted as the stated value with range_min/range_max; spans masked so the
    # standard pass does not re-extract the parenthesized numbers. Unit
    # attachment is deferred to the table/prose layer (the unit follows the
    # parenthesized range in the raw text).
    for s, e, miq_val, miq_lo, miq_hi in _extract_median_iqr_spans(masked):
        unit = ""
        ws_skip = 0
        while e + ws_skip < len(masked) and masked[e + ws_skip] == " ":
            ws_skip += 1
        ext = _scan_compound_unit_from(masked, e + ws_skip, ws=" ", num_text=text[s:e], leading_char=")")
        miq_end = e
        if ext is not None:
            miq_end, unit_raw, unit = ext[0], ext[1], ext[2]
        quantities.append(
            _build_si_quantity(
                raw=text[s:miq_end],
                value=miq_val,
                unit=unit,
                canonical=(f"{miq_val:g} ({miq_lo:g}\u2013{miq_hi:g}) {unit}".strip()) if unit else f"{miq_val:g} ({miq_lo:g}\u2013{miq_hi:g})",
                start=s,
                end=miq_end,
                uncertainty=None,
                page=page,
                source=source,
                range_min=miq_lo,
                range_max=miq_hi,
            )
        )
        taken_spans.append((s, miq_end))

    masked1 = _mask_spans(masked, taken_spans)

    # Pass 2: Standard regex extraction (with greedy extension for compound/siunitx units)
    for m in _SI_EXTRACT_RE.finditer(masked1):
        start, end = m.start(), m.end()

        def _maybe_extend(unit_grp: str | None, u_start: int | None, expr_str: str) -> tuple[int, str, str]:
            if unit_grp is None or u_start is None:
                return end, "", ""
            lead_ch = masked1[start - 1] if start > 0 else ""
            ext = _scan_compound_unit_from(
                masked1,
                u_start,
                ws=" ",
                num_text=masked1[start:u_start],
                leading_char=lead_ch,
            )
            if ext is not None and ext[0] > end:
                return ext[0], ext[2], _format_unit_pair(expr_str, ext[2])
            cu = _canonicalize_unit(unit_grp)
            return end, cu, _format_unit_pair(expr_str, cu)

        if m.group("pus_a") is not None:
            _, a_clean = _parse_numeric_value(m.group("pus_a"))
            _, u_clean = _parse_numeric_value(m.group("pus_u"))
            exp = _parse_exponent(m.group("pus_e"))
            value = float(f"{a_clean}e{exp}")
            uncertainty = float(f"{u_clean}e{exp}")
            sup = _format_superscript_exp(exp)
            end, canon_unit, canonical = _maybe_extend(
                m.group("pus_unit"), m.start("pus_unit"), f"({a_clean} ± {u_clean}) × 10{sup}"
            )
            quantities.append(
                _build_si_quantity(
                    raw=text[start:end],
                    value=value,
                    unit=canon_unit,
                    canonical=canonical,
                    start=start,
                    end=end,
                    uncertainty=uncertainty,
                    page=page,
                    source=source,
                )
            )
            taken_spans.append((start, end))
            continue

        if m.group("pu_a") is not None:
            value, a_clean = _parse_numeric_value(m.group("pu_a"))
            uncertainty, u_clean = _parse_numeric_value(m.group("pu_u"))
            u_grp = "pu_u1" if m.group("pu_u1") is not None else "pu_u2"
            end, canon_unit, canonical = _maybe_extend(
                m.group(u_grp), m.start(u_grp), f"{a_clean} ± {u_clean}"
            )
            quantities.append(
                _build_si_quantity(
                    raw=text[start:end],
                    value=value,
                    unit=canon_unit,
                    canonical=canonical,
                    start=start,
                    end=end,
                    uncertainty=uncertainty,
                    page=page,
                    source=source,
                )
            )
            taken_spans.append((start, end))
            continue

        if m.group("u_a") is not None:
            value, a_clean = _parse_numeric_value(m.group("u_a"))
            uncertainty, u_clean = _parse_numeric_value(m.group("u_u"))
            u_grp = "u_u1" if m.group("u_u1") is not None else "u_u2"
            end, canon_unit, canonical = _maybe_extend(
                m.group(u_grp), m.start(u_grp), f"{a_clean} ± {u_clean}"
            )
            quantities.append(
                _build_si_quantity(
                    raw=text[start:end],
                    value=value,
                    unit=canon_unit,
                    canonical=canonical,
                    start=start,
                    end=end,
                    uncertainty=uncertainty,
                    page=page,
                    source=source,
                )
            )
            taken_spans.append((start, end))
            continue

        if m.group("sc_a") is not None:
            _, a_clean = _parse_numeric_value(m.group("sc_a"))
            exp = _parse_exponent(m.group("sc_e"))
            value = float(f"{a_clean}e{exp}")
            sup = _format_superscript_exp(exp)
            end, canon_unit, canonical = _maybe_extend(
                m.group("sc_unit"), m.start("sc_unit"), f"{a_clean} × 10{sup}"
            )
            quantities.append(
                _build_si_quantity(
                    raw=text[start:end],
                    value=value,
                    unit=canon_unit,
                    canonical=canonical,
                    start=start,
                    end=end,
                    page=page,
                    source=source,
                )
            )
            taken_spans.append((start, end))
            continue

        if m.group("p10_e") is not None:
            sign_raw = m.group("p10_s")
            sign = "-" if sign_raw in ("-", "\u2212") else ""
            exp = _parse_exponent(m.group("p10_e"))
            value = float(f"{sign}1e{exp}")
            sup = _format_superscript_exp(exp)
            end, canon_unit, canonical = _maybe_extend(
                m.group("p10_unit"), m.start("p10_unit"), f"{sign}10{sup}"
            )
            quantities.append(
                _build_si_quantity(
                    raw=text[start:end],
                    value=value,
                    unit=canon_unit,
                    canonical=canonical,
                    start=start,
                    end=end,
                    page=page,
                    source=source,
                )
            )
            taken_spans.append((start, end))
            continue

        if m.group("rg_lo") is not None or m.group("rg2_lo") is not None:
            if m.group("rg_lo") is not None:
                raw_lo = m.group("rg_lo")
                hi2 = m.group("rg_hi2")
                raw_hi = m.group("rg_hi1") if m.group("rg_hi1") is not None else hi2
                sep_text = masked1[m.end("rg_lo") : m.start("rg_hi2")] if hi2 is not None else ""
                u_grp = "rg_u1" if m.group("rg_u1") is not None else "rg_u2"
            else:
                raw_lo = m.group("rg2_lo")
                hi2 = m.group("rg2_hi2")
                raw_hi = m.group("rg2_hi1") if m.group("rg2_hi1") is not None else hi2
                sep_text = masked1[m.end("rg2_lo") : m.start("rg2_hi2")] if hi2 is not None else ""
                u_grp = "rg2_u"
            pow_hit = _collapsed_neg_pow10(raw_lo, raw_hi, sep_text) if hi2 is not None else None
            if pow_hit is not None:
                pow_val, neg_exp = pow_hit
                sup = _format_superscript_exp(neg_exp)
                end, canon_unit, canonical = _maybe_extend(
                    m.group(u_grp), m.start(u_grp), f"10{sup}"
                )
                quantities.append(
                    _build_si_quantity(
                        raw=text[start:end],
                        value=pow_val,
                        unit=canon_unit,
                        canonical=canonical,
                        start=start,
                        end=end,
                        page=page,
                        source=source,
                        is_delta=_is_temperature_delta_context(text, start, canon_unit, None),
                    )
                )
                taken_spans.append((start, end))
                continue
            lo_val, lo_clean = _parse_numeric_value(raw_lo)
            hi_val, hi_clean = _parse_numeric_value(raw_hi)
            rmin, rmax = (lo_val, hi_val) if lo_val <= hi_val else (hi_val, lo_val)
            value = (rmin + rmax) / 2.0
            end, canon_unit, canonical = _maybe_extend(
                m.group(u_grp), m.start(u_grp), f"{lo_clean}–{hi_clean}"
            )
            quantities.append(
                _build_si_quantity(
                    raw=text[start:end],
                    value=value,
                    unit=canon_unit,
                    canonical=canonical,
                    start=start,
                    end=end,
                    range_min=rmin,
                    range_max=rmax,
                    page=page,
                    source=source,
                )
            )
            taken_spans.append((start, end))
            continue

        raw_num: str | None = None
        raw_unit_simple: str | None = None
        unit_grp_name: str | None = None
        for idx in range(1, 6):
            cand_num = m.group(f"n{idx}")
            if cand_num is not None:
                raw_num = cand_num
                unit_grp_name = f"u{idx}"
                raw_unit_simple = m.group(unit_grp_name)
                break
        if raw_num is None or raw_unit_simple is None or unit_grp_name is None:  # pragma: no cover
            continue
        value, num_clean = _parse_numeric_value(raw_num)
        end, canon_unit, canonical = _maybe_extend(
            raw_unit_simple, m.start(unit_grp_name), num_clean
        )
        if _is_author_affiliation_initial_false_positive(masked1, start, end, canon_unit):
            continue
        quantities.append(
            _build_si_quantity(
                raw=text[start:end],
                value=value,
                unit=canon_unit,
                canonical=canonical,
                start=start,
                end=end,
                page=page,
                source=source,
                is_delta=_is_temperature_delta_context(text, start, canon_unit, None),
            )
        )
        taken_spans.append((start, end))

    masked2 = _mask_spans(masked, taken_spans)

    # Pass 3: Compositional fallback in remaining gaps (e.g. 245 F/g, 25 ◦C, 77 [degF], 25 Cel)
    for m in _COMP_FALLBACK_PREFIX_RE.finditer(masked2):
        start = m.start()
        ws = m.group("ws")
        lead_ch = masked2[start - 1] if start > 0 else ""
        num_end = m.end()
        ext = _scan_compound_unit_from(
            masked2,
            num_end,
            ws=ws,
            num_text=masked2[start : num_end - len(ws)],
            leading_char=lead_ch,
        )
        if ext is None:
            continue
        end, _raw_u, canon_unit = ext
        if _is_author_affiliation_initial_false_positive(masked2, start, end, canon_unit):
            continue
        val_info = _extract_comp_fallback_values(m)
        if val_info is None:
            continue
        value, unc, rmin, rmax, expr = val_info
        quantities.append(
            _build_si_quantity(
                raw=text[start:end],
                value=value,
                unit=canon_unit,
                canonical=_format_unit_pair(expr, canon_unit),
                start=start,
                end=end,
                uncertainty=unc,
                range_min=rmin,
                range_max=rmax,
                page=page,
                source=source,
                is_delta=_is_temperature_delta_context(text, start, canon_unit, rmin),
            )
        )

    quantities.sort(key=lambda q: (q.start, q.end))
    return _merge_to_ranges(quantities, masked, text)


def _extract_comp_fallback_values(
    m: re.Match[str],
) -> tuple[float, float | None, float | None, float | None, str] | None:
    if m.group("pus_a") is not None:
        _, a_c = _parse_numeric_value(m.group("pus_a"))
        _, u_c = _parse_numeric_value(m.group("pus_u"))
        exp = _parse_exponent(m.group("pus_e"))
        sup = _format_superscript_exp(exp)
        return float(f"{a_c}e{exp}"), float(f"{u_c}e{exp}"), None, None, f"({a_c} ± {u_c}) × 10{sup}"
    if m.group("pu_a") is not None:
        val, a_c = _parse_numeric_value(m.group("pu_a"))
        unc, u_c = _parse_numeric_value(m.group("pu_u"))
        return val, unc, None, None, f"{a_c} ± {u_c}"
    if m.group("u_a") is not None:
        val, a_c = _parse_numeric_value(m.group("u_a"))
        unc, u_c = _parse_numeric_value(m.group("u_u"))
        return val, unc, None, None, f"{a_c} ± {u_c}"
    if m.group("sc_a") is not None:
        _, a_c = _parse_numeric_value(m.group("sc_a"))
        exp = _parse_exponent(m.group("sc_e"))
        sup = _format_superscript_exp(exp)
        return float(f"{a_c}e{exp}"), None, None, None, f"{a_c} × 10{sup}"
    if m.group("p10_e") is not None:
        sign = "-" if m.group("p10_s") in ("-", "\u2212") else ""
        exp = _parse_exponent(m.group("p10_e"))
        sup = _format_superscript_exp(exp)
        return float(f"{sign}1e{exp}"), None, None, None, f"{sign}10{sup}"
    if m.group("rg_lo") is not None:
        hi2 = m.group("rg_hi2")
        raw_hi = m.group("rg_hi1") if m.group("rg_hi1") is not None else hi2
        sep_text = m.string[m.end("rg_lo") : m.start("rg_hi2")] if hi2 is not None else ""
        pow_hit = _collapsed_neg_pow10(m.group("rg_lo"), raw_hi, sep_text) if hi2 is not None else None
        if pow_hit is not None:
            pow_val, neg_exp = pow_hit
            return pow_val, None, None, None, f"10{_format_superscript_exp(neg_exp)}"
        lo_val, lo_c = _parse_numeric_value(m.group("rg_lo"))
        hi_val, hi_c = _parse_numeric_value(raw_hi)
        rmin, rmax = (lo_val, hi_val) if lo_val <= hi_val else (hi_val, lo_val)
        return (rmin + rmax) / 2.0, None, rmin, rmax, f"{lo_c}–{hi_c}"
    if m.group("n") is not None:
        val, n_c = _parse_numeric_value(m.group("n"))
        return val, None, None, None, n_c
    return None


# ---------------------------------------------------------------------------
# Table-Header Unit Inheritance
# ---------------------------------------------------------------------------

_TABLE_SINGLE_UNITS = frozenset(
    {"m", "s", "g", "A", "V", "W", "J", "N", "K", "T", "L", "t", "h", "C", "F", "Ω", "Å", "%"}
)
_TABLE_UNIT_COL_RE = re.compile(r"^(?:unit|units)$", re.IGNORECASE)
_TABLE_RECOGNIZED_MULTI_RE = re.compile(rf"^(?:{_MULTI_UNIT_ALT})$")
_HEADER_BRACKET_RE = re.compile(r"\[([^\[\]]+)\]")
_HEADER_PAREN_RE = re.compile(r"\(([^()]+)\)")
_HEADER_SLASH_RE = re.compile(r"^.+?\s+/\s+(.+?)\s*$")

_TABLE_NUM = (
    r"[+\-−]?(?:[1-9]\d{0,2}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?|\d+,\d+)"
    rf"(?:{_E_EXP_EXTRACT})?"
)
_TABLE_POS_NUM = (
    r"(?:[1-9]\d{0,2}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?|\d+,\d+)"
    rf"(?:{_E_EXP_EXTRACT})?"
)
_TABLE_MANT = r"[+\-−]?(?:[1-9]\d{0,2}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?|\d+,\d+)"
_THOUSANDS_WITH_DOT_RE = re.compile(r"^[+-]?[1-9]\d{0,2}(?:,\d{3})+\.\d+(?:[eE][+-]?\d+)?$")

_TABLE_CELL_PAREN_UNC_SCI_RE = re.compile(
    rf"^\({_HSPACE_CLASS}*(?P<a>{_TABLE_MANT}){_HSPACE_CLASS}*{_UNC_OP}"
    rf"{_HSPACE_CLASS}*(?P<u>{_TABLE_POS_NUM}){_HSPACE_CLASS}*\)"
    rf"{_HSPACE_CLASS}*{_MUL_OP_EXTRACT}{_HSPACE_CLASS}*10(?P<e>{_SCI_EXP_EXTRACT})$"
)
_TABLE_CELL_UNC_RE = re.compile(
    rf"^(?P<lp>\()?{_HSPACE_CLASS}*(?P<a>{_TABLE_NUM}){_HSPACE_CLASS}*{_UNC_OP}"
    rf"{_HSPACE_CLASS}*(?P<u>{_TABLE_POS_NUM}){_HSPACE_CLASS}*(?(lp)\))$"
)
_TABLE_CELL_SCI_RE = re.compile(
    rf"^(?P<a>{_TABLE_MANT}){_HSPACE_CLASS}*{_MUL_OP_EXTRACT}"
    rf"{_HSPACE_CLASS}*10(?P<e>{_SCI_EXP_EXTRACT})$"
)
_TABLE_CELL_POW10_RE = re.compile(
    rf"^(?P<s>[+\-−])?10(?P<e>{_SCI_EXP_STRICT})$"
)
_TABLE_CELL_RANGE_RE = re.compile(
    rf"^(?P<lo>{_TABLE_NUM})"
    rf"(?:(?:{_HSPACE_CLASS}*\u2013{_HSPACE_CLASS}*|{_HSPACE_CLASS}+to{_HSPACE_CLASS}+)(?P<hi1>{_TABLE_NUM})"
    rf"|{_HSPACE_CLASS}*-{_HSPACE_CLASS}*(?P<hi2>{_TABLE_POS_NUM}))$"
)
_TABLE_CELL_CODATA_RE = re.compile(
    rf"^(?P<mant>{_TABLE_MANT})\((?P<unc>\d{{1,3}})\)"
    rf"(?:{_HSPACE_CLASS}*{_MUL_OP_EXTRACT}{_HSPACE_CLASS}*10(?P<e>{_SCI_EXP_EXTRACT}))?$"
)
_TABLE_CELL_NUM_RE = re.compile(rf"^(?P<n>{_TABLE_NUM})$")


_EXTRA_CLINICAL_UNITS = {
    "ng/ml·h": "ng/mL·h",
    "ng/ml*h": "ng/mL·h",
    "h·ng/ml": "h·ng/mL",
    "h*ng/ml": "h·ng/mL",
    "ev/cell": "eV/cell",
    "iu/ml": "IU/mL",
    "log10 iu/ml": "log10 IU/mL",
    "log10iu/ml": "log10 IU/mL",
    "log₁₀ iu/ml": "log10 IU/mL",
    "log₁₀iu/ml": "log10 IU/mL",
    "ohm": "Ω",
}


def _parse_recognized_unit(raw_unit: str) -> str | None:
    """Return canonical unit if ``raw_unit`` is a recognized standalone SI/UCUM unit, else ``None``."""
    cleaned_raw = normalize_unicode(raw_unit).strip().replace("˚A", "Å").replace("°A", "Å")
    cand = re.sub(r"[ \t]*([·\u22C5\u2219*])[ \t]*", r"\1", cleaned_raw)
    if not cand or cand == "us":
        return None
    extra = _EXTRA_CLINICAL_UNITS.get(cand.lower())
    if extra is not None:
        return extra
    if cand in _TABLE_SINGLE_UNITS:
        return cand
    if _TABLE_RECOGNIZED_MULTI_RE.fullmatch(cand):
        return _canonicalize_unit(cand)
    canon = _canonicalize_unit(cand)
    if canon in _SI_BASE_CONVERSIONS or canon in ("°C", "°F"):
        return canon
    parsed = _parse_unit_compositional(cand)
    if parsed is not None:
        return parsed.canonical
    return None


def _extract_header_unit(header: str) -> str | None:
    """Extract a canonical SI unit from a table header cell (Pattern A)."""
    cleaned = normalize_unicode(header).replace("\u00ad", "").strip().replace("˚A", "Å").replace("°A", "Å")
    if not cleaned:
        return None
    cleaned = re.sub(r"\)[a-f*†‡§#]+$", ")", cleaned)
    if re.search(r"(?:^|\b)n\s*\(%\)$", cleaned, re.IGNORECASE):
        return "%"

    # 1. Bracketed unit: "Temperature [°C]", "Conductivity [W/(m·K)]"
    for m in reversed(list(_HEADER_BRACKET_RE.finditer(cleaned))):
        unit = _parse_recognized_unit(m.group(1))
        if unit is not None:
            return unit

    # 2. Parenthesized unit: "Thickness (µm)", "Conductivity (W/m·K)", "Conductivity (W/(m·K))"
    if cleaned.endswith(")"):
        depth = 0
        open_idx: int | None = None
        for idx in range(len(cleaned) - 1, -1, -1):
            ch = cleaned[idx]
            if ch == ")":
                depth += 1
            elif ch == "(":
                depth -= 1
                if depth == 0:
                    open_idx = idx
                    break
        if open_idx is not None:
            unit = _parse_recognized_unit(cleaned[open_idx + 1 : -1])
            if unit is not None:
                return unit

    for m in reversed(list(_HEADER_PAREN_RE.finditer(cleaned))):
        unit = _parse_recognized_unit(m.group(1))
        if unit is not None:
            return unit

    # 3. Slash separator: "Pressure / kPa", "Velocity / m/s²"
    m_slash = _HEADER_SLASH_RE.match(cleaned)
    if m_slash is not None:
        unit = _parse_recognized_unit(m_slash.group(1))
        if unit is not None:
            return unit

    # 4. Comma separator: "Velocity, m/s²" or "HBV DNA, log₁₀ IU/mL, mean (SD)"
    if "," in cleaned:
        parts = [p.strip() for p in cleaned.split(",") if p.strip()]
        for tail in reversed(parts[1:]):
            unit = _parse_recognized_unit(tail)
            if unit is not None:
                return unit

    # 5. Attached suffix % without spaces/brackets: "Area%", "Yield%", "Purity%", "Porosity%", "wt%"
    m_pct = re.search(r"(?:^|\b)(wt%|vol%|mol%|at%)$", cleaned)
    if m_pct is not None:
        return m_pct.group(1)
    if re.search(r"[A-Za-z][A-Za-z0-9_]*%$", cleaned):
        return "%"

    # 6. Colon-separated multi-row header segments (e.g. "Content%: C1s" -> "%")
    if ":" in cleaned:
        for seg in reversed([s.strip() for s in cleaned.split(":") if s.strip()]):
            u = _extract_header_unit(seg)
            if u is not None:
                return u

    return None


def _parse_table_numeric(raw_num: str, decimal_comma: str) -> tuple[float, str] | None:
    """Parse one numeric token from a table cell respecting ``decimal_comma`` mode."""
    num_ascii = raw_num.replace("\u2212", "-")
    if "e" in num_ascii.lower():
        num_ascii = "".join(num_ascii.split())
    if "." in num_ascii:
        if "," in num_ascii and not _THOUSANDS_WITH_DOT_RE.fullmatch(num_ascii):
            return None
        clean = num_ascii.replace(",", "")
    elif "," in num_ascii:
        if decimal_comma == "off":
            if not _THOUSANDS_ONLY_RE.fullmatch(num_ascii):
                return None
            clean = num_ascii.replace(",", "")
        elif decimal_comma == "force":
            if num_ascii.count(",") == 1:
                clean = num_ascii.replace(",", ".")
            elif _THOUSANDS_ONLY_RE.fullmatch(num_ascii):
                clean = num_ascii.replace(",", "")
            else:
                return None
        else:  # "auto"
            if _THOUSANDS_ONLY_RE.fullmatch(num_ascii):
                clean = num_ascii.replace(",", "")
            elif num_ascii.count(",") == 1:
                int_part, frac_part = num_ascii.lstrip("+-").split(",", 1)
                frac_digits = frac_part.split("e", 1)[0].split("E", 1)[0]
                if len(frac_digits) <= 2 or int_part == "0":
                    clean = num_ascii.replace(",", ".")
                else:
                    return None
            else:
                return None
    else:
        clean = num_ascii
    try:
        return float(clean), clean
    except ValueError:  # pragma: no cover
        return None


_TABLE_CELL_MEAN_SD_RE = re.compile(
    rf"^(?P<a>{_TABLE_NUM}){_HSPACE_CLASS}+\((?P<u>{_TABLE_POS_NUM}|NA|N/A)\)$",
    re.IGNORECASE,
)
_TABLE_CELL_COUNT_PCT_RE = re.compile(
    rf"^\d+{_HSPACE_CLASS}+\((?P<n>{_TABLE_NUM})\)$"
)
_TABLE_CELL_PAREN_PCT_RE = re.compile(
    rf"^\({_HSPACE_CLASS}*(?P<n>{_TABLE_NUM}){_HSPACE_CLASS}*\)$"
)


def _parse_table_cell_with_unit(
    cell_raw: str,
    canon_unit: str,
    *,
    page: int | None,
    decimal_comma: str,
) -> SIQuantity | None:
    """Parse one bare numeric/uncertainty/range/scientific table cell using an inherited unit."""
    stripped = re.sub(r"\s*[*†‡§#]+$", "", cell_raw.strip()).strip()
    stripped = re.sub(r"^([+\-\u2212\u2013])\s+(?=\d)", r"\1", stripped).replace("\u2212", "-")
    if not stripped:
        return None
    # Skip cells that already contain an explicit inline SI unit (prevent double-counting).
    if extract_si_quantities(stripped):
        return None

    if canon_unit == "%":
        for pat in (_TABLE_CELL_COUNT_PCT_RE, _TABLE_CELL_PAREN_PCT_RE):
            m_pct = pat.fullmatch(stripped)
            if m_pct is not None:
                n_parsed = _parse_table_numeric(m_pct.group("n"), decimal_comma)
                if n_parsed is not None:
                    val, n_clean = n_parsed
                    return _build_si_quantity(
                        raw=cell_raw,
                        value=val,
                        unit="%",
                        canonical=f"{n_clean} %",
                        start=0,
                        end=len(cell_raw),
                        page=page,
                        source="table_header_inherited",
                    )

    m_msd = _TABLE_CELL_MEAN_SD_RE.fullmatch(stripped)
    if m_msd is not None:
        a_parsed = _parse_table_numeric(m_msd.group("a"), decimal_comma)
        if a_parsed is not None:
            val, a_clean = a_parsed
            u_raw = m_msd.group("u")
            u_parsed = None if u_raw.upper() in ("NA", "N/A") else _parse_table_numeric(u_raw, decimal_comma)
            unc = u_parsed[0] if u_parsed is not None else None
            return _build_si_quantity(
                raw=cell_raw,
                value=val,
                unit=canon_unit,
                canonical=_format_unit_pair(a_clean, canon_unit),
                start=0,
                end=len(cell_raw),
                uncertainty=unc,
                page=page,
                source="table_header_inherited",
            )

    m = _TABLE_CELL_PAREN_UNC_SCI_RE.fullmatch(stripped)
    if m is not None:
        a_parsed = _parse_table_numeric(m.group("a"), decimal_comma)
        u_parsed = _parse_table_numeric(m.group("u"), decimal_comma)
        if a_parsed is None or u_parsed is None:
            return None
        _, a_clean = a_parsed
        _, u_clean = u_parsed
        exp = _parse_exponent(m.group("e"))
        value = float(f"{a_clean}e{exp}")
        uncertainty = float(f"{u_clean}e{exp}")
        sup = _format_superscript_exp(exp)
        canonical = _format_unit_pair(f"({a_clean} ± {u_clean}) × 10{sup}", canon_unit)
        return _build_si_quantity(
            raw=cell_raw,
            value=value,
            unit=canon_unit,
            canonical=canonical,
            start=0,
            end=len(cell_raw),
            uncertainty=uncertainty,
            page=page,
            source="table_header_inherited",
        )

    m = _TABLE_CELL_UNC_RE.fullmatch(stripped)
    if m is not None:
        a_parsed = _parse_table_numeric(m.group("a"), decimal_comma)
        u_parsed = _parse_table_numeric(m.group("u"), decimal_comma)
        if a_parsed is None or u_parsed is None:
            return None
        value, a_clean = a_parsed
        uncertainty, u_clean = u_parsed
        canonical = _format_unit_pair(f"{a_clean} ± {u_clean}", canon_unit)
        return _build_si_quantity(
            raw=cell_raw,
            value=value,
            unit=canon_unit,
            canonical=canonical,
            start=0,
            end=len(cell_raw),
            uncertainty=uncertainty,
            page=page,
            source="table_header_inherited",
        )

    m = _TABLE_CELL_SCI_RE.fullmatch(stripped)
    if m is not None:
        a_parsed = _parse_table_numeric(m.group("a"), decimal_comma)
        if a_parsed is None:
            return None
        _, a_clean = a_parsed
        exp = _parse_exponent(m.group("e"))
        value = float(f"{a_clean}e{exp}")
        sup = _format_superscript_exp(exp)
        canonical = _format_unit_pair(f"{a_clean} × 10{sup}", canon_unit)
        return _build_si_quantity(
            raw=cell_raw,
            value=value,
            unit=canon_unit,
            canonical=canonical,
            start=0,
            end=len(cell_raw),
            page=page,
            source="table_header_inherited",
        )

    m = _TABLE_CELL_POW10_RE.fullmatch(stripped)
    if m is not None:
        sign = "-" if m.group("s") in ("-", "\u2212") else ""
        exp = _parse_exponent(m.group("e"))
        value = float(f"{sign}1e{exp}")
        sup = _format_superscript_exp(exp)
        canonical = _format_unit_pair(f"{sign}10{sup}", canon_unit)
        return _build_si_quantity(
            raw=cell_raw,
            value=value,
            unit=canon_unit,
            canonical=canonical,
            start=0,
            end=len(cell_raw),
            page=page,
            source="table_header_inherited",
        )

    m = _TABLE_CELL_RANGE_RE.fullmatch(stripped)
    if m is not None:
        hi2 = m.group("hi2")
        raw_hi = m.group("hi1") if m.group("hi1") is not None else hi2
        sep_text = stripped[m.end("lo") : m.start("hi2")] if hi2 is not None else ""
        pow_hit = _collapsed_neg_pow10(m.group("lo"), raw_hi, sep_text) if hi2 is not None else None
        if pow_hit is not None:
            pow_val, neg_exp = pow_hit
            sup = _format_superscript_exp(neg_exp)
            return _build_si_quantity(
                raw=cell_raw,
                value=pow_val,
                unit=canon_unit,
                canonical=_format_unit_pair(f"10{sup}", canon_unit),
                start=0,
                end=len(cell_raw),
                page=page,
                source="table_header_inherited",
            )
        lo_parsed = _parse_table_numeric(m.group("lo"), decimal_comma)
        hi_parsed = _parse_table_numeric(raw_hi, decimal_comma)
        if lo_parsed is None or hi_parsed is None:
            return None
        lo_val, lo_clean = lo_parsed
        hi_val, hi_clean = hi_parsed
        rmin, rmax = (lo_val, hi_val) if lo_val <= hi_val else (hi_val, lo_val)
        value = (rmin + rmax) / 2.0
        canonical = _format_unit_pair(f"{lo_clean}–{hi_clean}", canon_unit)
        return _build_si_quantity(
            raw=cell_raw,
            value=value,
            unit=canon_unit,
            canonical=canonical,
            start=0,
            end=len(cell_raw),
            range_min=rmin,
            range_max=rmax,
            page=page,
            source="table_header_inherited",
        )

    m = _TABLE_CELL_CODATA_RE.fullmatch(stripped)
    if m is not None:
        mant_parsed = _parse_table_numeric(m.group("mant"), decimal_comma)
        if mant_parsed is None:
            return None
        _, mant_clean = mant_parsed
        unc_digits = m.group("unc")
        exp = _parse_exponent(m.group("e")) if m.group("e") is not None else 0
        value, uncertainty = _compute_codata_uncertainty(mant_clean, unc_digits, exp=exp)
        decimals = len(mant_clean.split(".", 1)[1]) if "." in mant_clean else 0
        u_dec_str = format(Decimal(int(unc_digits)) * (Decimal(10) ** (-decimals)), "f")
        if m.group("e") is not None:
            sup = _format_superscript_exp(exp)
            expr = f"({mant_clean} ± {u_dec_str}) × 10{sup}"
        else:
            expr = f"{mant_clean} ± {u_dec_str}"
        return _build_si_quantity(
            raw=cell_raw,
            value=value,
            unit=canon_unit,
            canonical=_format_unit_pair(expr, canon_unit),
            start=0,
            end=len(cell_raw),
            uncertainty=uncertainty,
            page=page,
            source="table_header_inherited",
        )

    m = _TABLE_CELL_NUM_RE.fullmatch(stripped)
    if m is not None:
        n_parsed = _parse_table_numeric(m.group("n"), decimal_comma)
        if n_parsed is None:
            return None
        value, n_clean = n_parsed
        canonical = _format_unit_pair(n_clean, canon_unit)
        return _build_si_quantity(
            raw=cell_raw,
            value=value,
            unit=canon_unit,
            canonical=canonical,
            start=0,
            end=len(cell_raw),
            page=page,
            source="table_header_inherited",
        )

    return None


parse_recognized_unit = _parse_recognized_unit
extract_header_unit = _extract_header_unit
parse_table_cell_with_unit = _parse_table_cell_with_unit


def extract_table_si_quantities(
    rows: list[list[str]],
    *,
    page: int | None = None,
    decimal_comma: str = "auto",
) -> list[SIQuantity]:
    """Extract SI quantities from structured tables via header-inherited units.

    Supports two table header conventions:
        - **Pattern A (unit inside header cell):** ``"Thickness (µm)"``,
          ``"Temperature [°C]"``, ``"Pressure / kPa"``, ``"Velocity, m/s²"``,
          ``"Conductivity (W/m·K)"``.
        - **Pattern B (adjacent Value + Unit columns):** when header column ``c``
          matches ``Unit`` / ``Units`` (case-insensitive) and column ``c - 1``
          exists, each data row inherits the unit from ``row[c]`` for value cell
          ``row[c - 1]``.

    Cells that already contain an explicit inline SI unit are skipped to avoid
    double-counting against prose/inline extraction.
    """
    _validate_decimal_comma_mode(decimal_comma)
    if not rows or len(rows) < 2:
        return []

    header = ["" if c is None else str(c) for c in rows[0]]
    header_units: dict[int, str] = {}
    value_to_unit_col: dict[int, int] = {}

    for col_idx, h_cell in enumerate(header):
        if _TABLE_UNIT_COL_RE.fullmatch(h_cell.strip()) and col_idx > 0:
            value_to_unit_col[col_idx - 1] = col_idx
            continue
        unit = _extract_header_unit(h_cell)
        if unit is not None:
            header_units[col_idx] = unit

    if not header_units and not value_to_unit_col:
        return []

    quantities: list[SIQuantity] = []
    for row in rows[1:]:
        n_cols = len(row)
        for col_idx in range(len(header)):
            if col_idx >= n_cols:
                continue
            canon_unit: str | None = None
            if col_idx in value_to_unit_col:
                unit_col = value_to_unit_col[col_idx]
                if unit_col < n_cols and row[unit_col] is not None:
                    canon_unit = _parse_recognized_unit(str(row[unit_col]))
            if canon_unit is None:
                canon_unit = header_units.get(col_idx)
            if canon_unit is None:
                continue
            cell_raw = "" if row[col_idx] is None else str(row[col_idx])
            qty = _parse_table_cell_with_unit(
                cell_raw,
                canon_unit,
                page=page,
                decimal_comma=decimal_comma,
            )
            if qty is not None:
                quantities.append(qty)
    return quantities


def normalize_table_cell(cell: str | None, decimal_comma: str = "auto") -> str:
    """Normalize one table cell, preserving number+unit pairing."""
    _validate_decimal_comma_mode(decimal_comma)
    if cell is None:
        return ""
    text = str(cell)
    text = normalize_si_text(text, decimal_comma=decimal_comma)
    text = re.sub(r"[ \t]{2,}", " ", text).strip()
    if text and text != "\u212A" and _STANDALONE_UNIT_CANDIDATE_RE.fullmatch(text):
        text = _canonicalize_unit(text)
    return text


def normalize_table(
    rows: list[list[str | None]], decimal_comma: str = "auto"
) -> list[list[str]]:
    """Normalize all cells in a 2D table."""
    _validate_decimal_comma_mode(decimal_comma)
    return [[normalize_table_cell(cell, decimal_comma=decimal_comma) for cell in row] for row in rows]


def _escape_md(text: str | None) -> str:
    if text is None:
        return ""
    cleaned = str(text).replace("\r\n", " ").replace("\r", " ").replace("\n", " ")
    return re.sub(r"(?<!\\)\|", r"\|", cleaned)


def markdown_table(rows: list[list[str]]) -> str:
    """Render rows as a GitHub-flavored Markdown table."""
    if not rows:
        return ""
    width = max((len(r) for r in rows), default=0)
    if width == 0:
        return ""
    padded = [list(r) + [""] * (width - len(r)) for r in rows]
    header = padded[0]
    sep = ["---"] * width
    body = padded[1:]
    lines = [
        "| " + " | ".join(_escape_md(c) for c in header) + " |",
        "| " + " | ".join(sep) + " |",
    ]
    for row in body:
        lines.append("| " + " | ".join(_escape_md(c) for c in row) + " |")
    return "\n".join(lines)


def parse_compound_unit(raw_unit: str) -> ParsedUnit | None:
    """Parse an arbitrary SI/UCUM compound unit via :mod:`superextract.metrology.units`."""
    from ..metrology.units import parse_compound_unit as _parse_compound_unit

    return _parse_compound_unit(raw_unit)


def convert_unit_compositional(
    value: float, raw_unit: str
) -> tuple[float, str, str] | None:
    """Convert ``(value, raw_unit)`` to SI base via :mod:`superextract.metrology.units`."""
    from ..metrology.units import (
        convert_unit_compositional as _convert_unit_compositional,
    )

    return _convert_unit_compositional(value, raw_unit)
