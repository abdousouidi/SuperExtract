"""Compositional SI & UCUM algebraic dimensional unit parser."""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from functools import lru_cache

# Exponent tuple order: (L, M, T, I, Θ, N, J)
Exponents = tuple[int, int, int, int, int, int, int]

_ZERO_EXP: Exponents = (0, 0, 0, 0, 0, 0, 0)
_DIM_SYMBOLS: tuple[str, ...] = ("M", "L", "T", "I", "Θ", "N", "J")
# Map display order (M, L, T, I, Θ, N, J) -> index in (L, M, T, I, Θ, N, J)
_DIM_DISPLAY_INDICES: tuple[int, ...] = (1, 0, 2, 3, 4, 5, 6)
_SI_BASE_SYMBOLS: tuple[str, ...] = ("m", "kg", "s", "A", "K", "mol", "cd")
# Display order for compound SI base units: kg, m, s, A, K, mol, cd
_SI_BASE_DISPLAY_INDICES: tuple[int, ...] = (1, 0, 2, 3, 4, 5, 6)

_SUP_DIGITS = str.maketrans("-+0123456789", "⁻⁺⁰¹²³⁴⁵⁶⁷⁸⁹")
_SUP_TO_ASCII = str.maketrans("⁻⁺⁰¹²³⁴⁵⁶⁷⁸⁹", "-+0123456789")

# All 24 official SI prefixes (including Greek mu U+03BC and ASCII 'u' alias for micro)
_SI_PREFIXES: dict[str, tuple[float, str]] = {
    "Q": (1e30, "Q"),
    "R": (1e27, "R"),
    "Y": (1e24, "Y"),
    "Z": (1e21, "Z"),
    "E": (1e18, "E"),
    "P": (1e15, "P"),
    "T": (1e12, "T"),
    "G": (1e9, "G"),
    "M": (1e6, "M"),
    "k": (1e3, "k"),
    "h": (1e2, "h"),
    "da": (1e1, "da"),
    "d": (1e-1, "d"),
    "c": (1e-2, "c"),
    "m": (1e-3, "m"),
    "µ": (1e-6, "µ"),
    "\u03BC": (1e-6, "µ"),
    "u": (1e-6, "µ"),
    "n": (1e-9, "n"),
    "p": (1e-12, "p"),
    "f": (1e-15, "f"),
    "a": (1e-18, "a"),
    "z": (1e-21, "z"),
    "y": (1e-24, "y"),
    "r": (1e-27, "r"),
    "q": (1e-30, "q"),
}
_ORDERED_PREFIXES: tuple[str, ...] = tuple(
    sorted(_SI_PREFIXES.keys(), key=len, reverse=True)
)

# Common English prose stopwords that must never parse as units standalone or in expressions
_PROSE_STOPWORDS: frozenset[str] = frozenset(
    {
        "a", "am", "an", "and", "any", "are", "as", "at", "be", "but", "by",
        "can", "did", "do", "for", "go", "had", "has", "he", "her", "him",
        "his", "if", "in", "is", "it", "its", "may", "me", "my", "new", "no",
        "not", "now", "of", "old", "on", "one", "or", "our", "out", "own",
        "per", "put", "run", "saw", "say", "see", "set", "she", "so", "the",
        "to", "too", "two", "up", "us", "use", "was", "way", "we", "who",
        "why", "you",
    }
)

_SUB_PREFIXES: frozenset[str] = frozenset(
    {"m", "µ", "\u03BC", "u", "n", "p", "f", "a", "z", "y", "r", "q"}
)
_SUB_MOLAR_PREFIXES: frozenset[str] = frozenset(
    {"m", "µ", "\u03BC", "u", "n", "p", "f", "a", "z"}
)
_LARGE_SMALL_MASS_PREFIXES: frozenset[str] = frozenset(
    {"k", "M", "G", "T", "m", "µ", "\u03BC", "u"}
)
_POWER_TIME_PREFIXES: frozenset[str] = frozenset(
    {"p", "n", "µ", "\u03BC", "u", "m", "k", "M", "G", "T", "P"}
)
_BAR_PREFIXES: frozenset[str] = frozenset(
    {"µ", "\u03BC", "u", "m", "c", "d", "k", "M", "G"}
)
_CAL_PREFIXES: frozenset[str] = frozenset({"m", "k", "M"})
_METRIC_L_PREFIXES: frozenset[str] = frozenset({"m", "µ", "\u03BC"})


@dataclass(frozen=True)
class _UnitAtomDef:
    symbol: str
    scale: float
    offset: float
    exponents: Exponents
    prefix_policy: str  # "all" | "none" | "sub_molar" | "sub_angle" | "large_mass" | "power_time" | "bar" | "cal" | "metric_l"
    coherent_symbol: str
    is_affine: bool = False
    is_energy_like: bool = False
    is_volume_like: bool = False


# Canonical base, derived SI, and accepted non-SI atoms
_ATOM_DEFS: dict[str, _UnitAtomDef] = {
    # 7 SI Base Units (note: g has scale 1e-3 relative to kg)
    "m": _UnitAtomDef("m", 1.0, 0.0, (1, 0, 0, 0, 0, 0, 0), "all", "m"),
    "g": _UnitAtomDef("g", 1e-3, 0.0, (0, 1, 0, 0, 0, 0, 0), "all", "kg"),
    "s": _UnitAtomDef("s", 1.0, 0.0, (0, 0, 1, 0, 0, 0, 0), "all", "s"),
    "A": _UnitAtomDef("A", 1.0, 0.0, (0, 0, 0, 1, 0, 0, 0), "all", "A"),
    "K": _UnitAtomDef("K", 1.0, 0.0, (0, 0, 0, 0, 1, 0, 0), "all", "K"),
    "mol": _UnitAtomDef("mol", 1.0, 0.0, (0, 0, 0, 0, 0, 1, 0), "all", "mol"),
    "cd": _UnitAtomDef("cd", 1.0, 0.0, (0, 0, 0, 0, 0, 0, 1), "all", "cd"),
    # 22 Derived SI Coherent Symbols (excluding °C handled below as affine)
    "Hz": _UnitAtomDef("Hz", 1.0, 0.0, (0, 0, -1, 0, 0, 0, 0), "all", "s⁻¹"),
    "N": _UnitAtomDef("N", 1.0, 0.0, (1, 1, -2, 0, 0, 0, 0), "all", "N"),
    "Pa": _UnitAtomDef("Pa", 1.0, 0.0, (-1, 1, -2, 0, 0, 0, 0), "all", "Pa"),
    "J": _UnitAtomDef("J", 1.0, 0.0, (2, 1, -2, 0, 0, 0, 0), "all", "J", is_energy_like=True),
    "W": _UnitAtomDef("W", 1.0, 0.0, (2, 1, -3, 0, 0, 0, 0), "all", "W"),
    "C": _UnitAtomDef("C", 1.0, 0.0, (0, 0, 1, 1, 0, 0, 0), "all", "C"),
    "V": _UnitAtomDef("V", 1.0, 0.0, (2, 1, -3, -1, 0, 0, 0), "all", "V"),
    "F": _UnitAtomDef("F", 1.0, 0.0, (-2, -1, 4, 2, 0, 0, 0), "all", "F"),
    "Ω": _UnitAtomDef("Ω", 1.0, 0.0, (2, 1, -3, -2, 0, 0, 0), "all", "Ω"),
    "S": _UnitAtomDef("S", 1.0, 0.0, (-2, -1, 3, 2, 0, 0, 0), "all", "S"),
    "Wb": _UnitAtomDef("Wb", 1.0, 0.0, (2, 1, -2, -1, 0, 0, 0), "all", "Wb"),
    "T": _UnitAtomDef("T", 1.0, 0.0, (0, 1, -2, -1, 0, 0, 0), "all", "T"),
    "H": _UnitAtomDef("H", 1.0, 0.0, (2, 1, -2, -2, 0, 0, 0), "all", "H"),
    "lm": _UnitAtomDef("lm", 1.0, 0.0, (0, 0, 0, 0, 0, 0, 1), "all", "lm"),
    "lx": _UnitAtomDef("lx", 1.0, 0.0, (-2, 0, 0, 0, 0, 0, 1), "all", "lx"),
    "Bq": _UnitAtomDef("Bq", 1.0, 0.0, (0, 0, -1, 0, 0, 0, 0), "all", "Bq"),
    "Gy": _UnitAtomDef("Gy", 1.0, 0.0, (2, 0, -2, 0, 0, 0, 0), "all", "Gy"),
    "Sv": _UnitAtomDef("Sv", 1.0, 0.0, (2, 0, -2, 0, 0, 0, 0), "all", "Sv"),
    "kat": _UnitAtomDef("kat", 1.0, 0.0, (0, 0, -1, 0, 0, 1, 0), "all", "kat"),
    "rad": _UnitAtomDef("rad", 1.0, 0.0, _ZERO_EXP, "sub_angle", "rad"),
    "sr": _UnitAtomDef("sr", 1.0, 0.0, _ZERO_EXP, "sub_angle", "sr"),
    # Accepted Non-SI & Scientific Units
    "L": _UnitAtomDef("L", 1e-3, 0.0, (3, 0, 0, 0, 0, 0, 0), "all", "m³", is_volume_like=True),
    "l": _UnitAtomDef("L", 1e-3, 0.0, (3, 0, 0, 0, 0, 0, 0), "metric_l", "m³", is_volume_like=True),
    "min": _UnitAtomDef("min", 60.0, 0.0, (0, 0, 1, 0, 0, 0, 0), "none", "s"),
    "h": _UnitAtomDef("h", 3600.0, 0.0, (0, 0, 1, 0, 0, 0, 0), "none", "s"),
    "d": _UnitAtomDef("d", 86400.0, 0.0, (0, 0, 1, 0, 0, 0, 0), "none", "s"),
    "day": _UnitAtomDef("d", 86400.0, 0.0, (0, 0, 1, 0, 0, 0, 0), "none", "s"),
    "t": _UnitAtomDef("t", 1000.0, 0.0, (0, 1, 0, 0, 0, 0, 0), "none", "kg"),
    "eV": _UnitAtomDef("eV", 1.602176634e-19, 0.0, (2, 1, -2, 0, 0, 0, 0), "all", "J", is_energy_like=True),
    "bar": _UnitAtomDef("bar", 1e5, 0.0, (-1, 1, -2, 0, 0, 0, 0), "bar", "Pa"),
    "atm": _UnitAtomDef("atm", 101325.0, 0.0, (-1, 1, -2, 0, 0, 0, 0), "none", "Pa"),
    "Torr": _UnitAtomDef("Torr", 101325.0 / 760.0, 0.0, (-1, 1, -2, 0, 0, 0, 0), "none", "Pa"),
    "mmHg": _UnitAtomDef("mmHg", 133.322387415, 0.0, (-1, 1, -2, 0, 0, 0, 0), "none", "Pa"),
    "psi": _UnitAtomDef("psi", 6894.757293168, 0.0, (-1, 1, -2, 0, 0, 0, 0), "none", "Pa"),
    "Å": _UnitAtomDef("Å", 1e-10, 0.0, (1, 0, 0, 0, 0, 0, 0), "none", "m"),
    "Da": _UnitAtomDef("Da", 1.66053906660e-27, 0.0, (0, 1, 0, 0, 0, 0, 0), "large_mass", "kg"),
    "M": _UnitAtomDef("M", 1000.0, 0.0, (-3, 0, 0, 0, 0, 1, 0), "sub_molar", "mol·m⁻³"),
    "Wh": _UnitAtomDef("Wh", 3600.0, 0.0, (2, 1, -2, 0, 0, 0, 0), "power_time", "J", is_energy_like=True),
    "Ah": _UnitAtomDef("Ah", 3600.0, 0.0, (0, 0, 1, 1, 0, 0, 0), "power_time", "C"),
    "cal": _UnitAtomDef("cal", 4.184, 0.0, (2, 1, -2, 0, 0, 0, 0), "cal", "J", is_energy_like=True),
    "rpm": _UnitAtomDef("rpm", 1.0 / 60.0, 0.0, (0, 0, -1, 0, 0, 0, 0), "none", "s⁻¹"),
    "dec": _UnitAtomDef("dec", 1.0, 0.0, _ZERO_EXP, "none", "1"),
    "ppm": _UnitAtomDef("ppm", 1e-6, 0.0, _ZERO_EXP, "none", "1"),
    "ppb": _UnitAtomDef("ppb", 1e-9, 0.0, _ZERO_EXP, "none", "1"),
    "ppt": _UnitAtomDef("ppt", 1e-12, 0.0, _ZERO_EXP, "none", "1"),
    "%": _UnitAtomDef("%", 1e-2, 0.0, _ZERO_EXP, "none", "1"),
    "wt%": _UnitAtomDef("wt%", 1e-2, 0.0, _ZERO_EXP, "none", "1"),
    "vol%": _UnitAtomDef("vol%", 1e-2, 0.0, _ZERO_EXP, "none", "1"),
    "mol%": _UnitAtomDef("mol%", 1e-2, 0.0, _ZERO_EXP, "none", "1"),
    "at%": _UnitAtomDef("at%", 1e-2, 0.0, _ZERO_EXP, "none", "1"),
    "°C": _UnitAtomDef("°C", 1.0, 273.15, (0, 0, 0, 0, 1, 0, 0), "none", "K", is_affine=True),
    "°F": _UnitAtomDef(
        "°F", 5.0 / 9.0, 273.15 - 32.0 * 5.0 / 9.0, (0, 0, 0, 0, 1, 0, 0), "none", "K", is_affine=True
    ),
    "deg": _UnitAtomDef("deg", math.pi / 180.0, 0.0, _ZERO_EXP, "none", "rad"),
    "°": _UnitAtomDef("°", math.pi / 180.0, 0.0, _ZERO_EXP, "none", "rad"),
    "dB": _UnitAtomDef("dB", 1.0, 0.0, _ZERO_EXP, "none", "dB"),
    "dBm": _UnitAtomDef("dBm", 1.0, 0.0, _ZERO_EXP, "none", "dB"),
    "dBi": _UnitAtomDef("dBi", 1.0, 0.0, _ZERO_EXP, "none", "dB"),
    # Information storage units (prefix-locked to avoid bare 'B')
    "kB": _UnitAtomDef("kB", 1e3, 0.0, _ZERO_EXP, "none", "B"),
    "KB": _UnitAtomDef("KB", 1024.0, 0.0, _ZERO_EXP, "none", "B"),
    "MB": _UnitAtomDef("MB", 1e6, 0.0, _ZERO_EXP, "none", "B"),
    "GB": _UnitAtomDef("GB", 1e9, 0.0, _ZERO_EXP, "none", "B"),
    "TB": _UnitAtomDef("TB", 1e12, 0.0, _ZERO_EXP, "none", "B"),
    "PB": _UnitAtomDef("PB", 1e15, 0.0, _ZERO_EXP, "none", "B"),
    "KiB": _UnitAtomDef("KiB", 1024.0, 0.0, _ZERO_EXP, "none", "B"),
    "MiB": _UnitAtomDef("MiB", float(1024**2), 0.0, _ZERO_EXP, "none", "B"),
    "GiB": _UnitAtomDef("GiB", float(1024**3), 0.0, _ZERO_EXP, "none", "B"),
    "TiB": _UnitAtomDef("TiB", float(1024**4), 0.0, _ZERO_EXP, "none", "B"),
}

# UCUM and Unicode aliases resolved before atom parsing
_UCUM_ALIASES: dict[str, str] = {
    "Cel": "°C",
    "[degF]": "°F",
    "[degC]": "°C",
    "[ppm]": "ppm",
    "[ppb]": "ppb",
    "[ppt]": "ppt",
}

# Single coherent SI derived symbols mapped by (L, M, T, I, Θ, N, J)
_COHERENT_DERIVED_BY_EXP: dict[Exponents, str] = {
    (1, 1, -2, 0, 0, 0, 0): "N",
    (-1, 1, -2, 0, 0, 0, 0): "Pa",
    (2, 1, -2, 0, 0, 0, 0): "J",
    (2, 1, -3, 0, 0, 0, 0): "W",
    (0, 0, 1, 1, 0, 0, 0): "C",
    (2, 1, -3, -1, 0, 0, 0): "V",
    (-2, -1, 4, 2, 0, 0, 0): "F",
    (2, 1, -3, -2, 0, 0, 0): "Ω",
    (-2, -1, 3, 2, 0, 0, 0): "S",
    (2, 1, -2, -1, 0, 0, 0): "Wb",
    (0, 1, -2, -1, 0, 0, 0): "T",
    (2, 1, -2, -2, 0, 0, 0): "H",
}

# Coherent unit -> base-7 exponent footprint for overlap/cancellation checks
_COHERENT_UNIT_EXP: dict[str, Exponents] = {
    "m": (1, 0, 0, 0, 0, 0, 0),
    "kg": (0, 1, 0, 0, 0, 0, 0),
    "s": (0, 0, 1, 0, 0, 0, 0),
    "A": (0, 0, 0, 1, 0, 0, 0),
    "K": (0, 0, 0, 0, 1, 0, 0),
    "mol": (0, 0, 0, 0, 0, 1, 0),
    "cd": (0, 0, 0, 0, 0, 0, 1),
    "N": (1, 1, -2, 0, 0, 0, 0),
    "Pa": (-1, 1, -2, 0, 0, 0, 0),
    "J": (2, 1, -2, 0, 0, 0, 0),
    "W": (2, 1, -3, 0, 0, 0, 0),
    "C": (0, 0, 1, 1, 0, 0, 0),
    "V": (2, 1, -3, -1, 0, 0, 0),
    "F": (-2, -1, 4, 2, 0, 0, 0),
    "Ω": (2, 1, -3, -2, 0, 0, 0),
    "S": (-2, -1, 3, 2, 0, 0, 0),
    "Wb": (2, 1, -2, -1, 0, 0, 0),
    "T": (0, 1, -2, -1, 0, 0, 0),
    "H": (2, 1, -2, -2, 0, 0, 0),
    "lm": (0, 0, 0, 0, 0, 0, 1),
    "lx": (-2, 0, 0, 0, 0, 0, 1),
    "Bq": (0, 0, -1, 0, 0, 0, 0),
    "Gy": (2, 0, -2, 0, 0, 0, 0),
    "Sv": (2, 0, -2, 0, 0, 0, 0),
    "kat": (0, 0, -1, 0, 0, 1, 0),
}

# Common scientific dimension names indexed by (L, M, T, I, Θ, N, J)
_DIMENSION_NAMES: dict[Exponents, str] = {
    _ZERO_EXP: "dimensionless",
    (1, 0, 0, 0, 0, 0, 0): "length",
    (2, 0, 0, 0, 0, 0, 0): "area",
    (3, 0, 0, 0, 0, 0, 0): "volume",
    (0, 1, 0, 0, 0, 0, 0): "mass",
    (0, 0, 1, 0, 0, 0, 0): "time",
    (0, 0, 0, 1, 0, 0, 0): "electric_current",
    (0, 0, 0, 0, 1, 0, 0): "temperature",
    (0, 0, 0, 0, 0, 1, 0): "amount_of_substance",
    (0, 0, 0, 0, 0, 0, 1): "luminous_intensity",
    (0, 0, -1, 0, 0, 0, 0): "frequency",
    (-1, 0, 0, 0, 0, 0, 0): "wavenumber",
    (1, 0, -1, 0, 0, 0, 0): "velocity",
    (1, 0, -2, 0, 0, 0, 0): "acceleration",
    (3, 0, -1, 0, 0, 0, 0): "volumetric_flow_rate",
    (0, 1, -1, 0, 0, 0, 0): "mass_flow_rate",
    (2, 0, -1, 0, 0, 0, 0): "kinematic_viscosity",
    (-3, 1, 0, 0, 0, 0, 0): "mass_concentration",
    (-2, 1, 0, 0, 0, 0, 0): "areal_mass_density",
    (2, -1, 0, 0, 0, 0, 0): "specific_surface_area",
    (-3, 0, 0, 0, 0, 1, 0): "molar_concentration",
    (0, -1, 0, 0, 0, 1, 0): "molality",
    (0, 1, 0, 0, 0, -1, 0): "molar_mass",
    (1, 1, -2, 0, 0, 0, 0): "force",
    (-1, 1, -2, 0, 0, 0, 0): "pressure",
    (-1, 1, -1, 0, 0, 0, 0): "dynamic_viscosity",
    (0, 1, -2, 0, 0, 0, 0): "surface_tension",
    (2, 1, -2, 0, 0, 0, 0): "energy",
    (2, 1, -3, 0, 0, 0, 0): "power",
    (0, 1, -3, 0, 0, 0, 0): "heat_flux",
    (-1, 1, -3, 0, 0, 0, 0): "power_density",
    (2, 0, -2, 0, 0, 0, 0): "specific_energy",
    (2, 0, -3, 0, 0, 0, 0): "specific_power",
    (2, 1, -2, 0, 0, -1, 0): "molar_energy",
    (2, 1, -2, 0, -1, 0, 0): "heat_capacity",
    (2, 0, -2, 0, -1, 0, 0): "specific_heat_capacity",
    (2, 1, -2, 0, -1, -1, 0): "molar_heat_capacity",
    (1, 1, -3, 0, -1, 0, 0): "thermal_conductivity",
    (0, 1, -3, 0, -1, 0, 0): "heat_transfer_coefficient",
    (0, 0, 1, 1, 0, 0, 0): "electric_charge",
    (0, -1, 0, 1, 0, 0, 0): "specific_current",
    (0, -1, 1, 1, 0, 0, 0): "specific_capacity",
    (-2, 0, 1, 1, 0, 0, 0): "areal_capacity",
    (-2, 0, 0, 1, 0, 0, 0): "current_density",
    (2, 1, -3, -1, 0, 0, 0): "voltage",
    (1, 1, -3, -1, 0, 0, 0): "electric_field",
    (2, 1, -3, -2, 0, 0, 0): "electrical_resistance",
    (3, 1, -3, -2, 0, 0, 0): "resistivity",
    (-2, -1, 3, 2, 0, 0, 0): "electrical_conductance",
    (-3, -1, 3, 2, 0, 0, 0): "electrical_conductivity",
    (-2, -1, 4, 2, 0, 0, 0): "capacitance",
    (-2, -2, 4, 2, 0, 0, 0): "specific_capacitance",
    (-4, -1, 4, 2, 0, 0, 0): "areal_capacitance",
    (2, 1, -2, -1, 0, 0, 0): "magnetic_flux",
    (0, 1, -2, -1, 0, 0, 0): "magnetic_flux_density",
    (2, 1, -2, -2, 0, 0, 0): "inductance",
    (0, -1, 2, 1, 0, 0, 0): "carrier_mobility",
    (-2, 0, 0, 0, 0, 0, 1): "illuminance",
    (0, 0, -1, 0, 0, 1, 0): "catalytic_activity",
    (0, 0, -1, 0, 1, 0, 0): "temperature_ramp_rate",
    (0, 0, 0, 0, -1, 0, 0): "thermal_expansion_coefficient",
}

_EXP_SUFFIX_RE = re.compile(
    r"^(?P<stem>.+?)(?:"
    r"\^(?P<caret>\{[+-]?\d+\}|[+-]?\d+)"
    r"|(?P<sup>[⁻⁺]?[⁰¹²³⁴⁵⁶⁷⁸⁹]+)"
    r"|(?P<neg>-[1-4])"
    r"|(?P<bare23>[23])"
    r")$"
)
_GROUP_EXP_RE = re.compile(
    r"^(?:\^(?P<caret>\{[+-]?\d+\}|[+-]?\d+)|(?P<sup>[⁻⁺]?[⁰¹²³⁴⁵⁶⁷⁸⁹]+))"
)
_BARE_POS23_ALLOWED_STEMS = frozenset({"m", "s"})
_BARE_POS23_LENGTH_SUFFIX = re.compile(r"^(?:[QRYZEPTGMkhdcmuµ\u03BCnpfazyrq]|da)?m$")

_SYMBOL_NORMALIZE_TRANS = str.maketrans(
    {
        "\u2126": "Ω",
        "\u038F": "Ω",
        "\u212B": "Å",
        "\u2103": "°C",
        "\u2109": "°F",
        "\u212A": "K",
        "\u2212": "-",
        "\u22C5": "·",
        "\u2219": "·",
        "\u00A0": " ",
        "\u2007": " ",
        "\u2009": " ",
        "\u202F": " ",
    }
)
_CIRCLE_DEG_RE = re.compile(r"[\u25E6\u2218][ \t]*(?=[CF](?![A-Za-z]))")
_LEAD_DIGIT_OR_CURR_RE = re.compile(r"^[0-9$€£¥+]")


@dataclass
class ParsedUnit:
    """Result of compositional algebraic SI/UCUM unit parsing."""

    canonical: str
    scale_to_si: float
    offset_to_si: float
    exponents: Exponents
    si_base_unit: str
    dimension: str
    dimension_formula: str = ""

    def __post_init__(self) -> None:
        if not self.dimension_formula:
            self.dimension_formula = format_dimension_formula(self.exponents)


@dataclass(frozen=True)
class _FactorTerm:
    canonical_stem: str
    coherent_symbol: str
    scale: float
    offset: float
    exponents: Exponents
    power: int
    is_affine: bool = False
    is_energy_like: bool = False
    is_volume_like: bool = False


def _format_sup(exp: int) -> str:
    return str(exp).translate(_SUP_DIGITS)


def format_dimension_formula(exponents: Exponents) -> str:
    """Format an SI exponent tuple ``(L, M, T, I, Θ, N, J)`` into canonical formula string."""
    parts: list[str] = []
    for sym, idx in zip(_DIM_SYMBOLS, _DIM_DISPLAY_INDICES):
        e = exponents[idx]
        if e == 0:
            continue
        parts.append(sym if e == 1 else f"{sym}{_format_sup(e)}")
    return "·".join(parts) if parts else "1"


def _add_exp(a: Exponents, b: Exponents, sign: int = 1) -> Exponents:
    return (
        a[0] + sign * b[0],
        a[1] + sign * b[1],
        a[2] + sign * b[2],
        a[3] + sign * b[3],
        a[4] + sign * b[4],
        a[5] + sign * b[5],
        a[6] + sign * b[6],
    )


def _scale_exp(a: Exponents, k: int) -> Exponents:
    return (a[0] * k, a[1] * k, a[2] * k, a[3] * k, a[4] * k, a[5] * k, a[6] * k)


def _prefix_allowed(prefix: str, policy: str) -> bool:
    if policy == "none":
        return False
    if policy == "all":
        return True
    if policy == "sub_molar":
        return prefix in _SUB_MOLAR_PREFIXES
    if policy == "sub_angle":
        return prefix in _SUB_PREFIXES and prefix in {"m", "µ", "\u03BC", "u", "n"}
    if policy == "large_mass":
        return prefix in _LARGE_SMALL_MASS_PREFIXES
    if policy == "power_time":
        return prefix in _POWER_TIME_PREFIXES
    if policy == "bar":
        return prefix in _BAR_PREFIXES
    if policy == "cal":
        return prefix in _CAL_PREFIXES
    if policy == "metric_l":
        return prefix in _METRIC_L_PREFIXES
    return False


def _resolve_atom(stem: str) -> tuple[str, _UnitAtomDef, float] | None:
    """Resolve a single un-exponentiated unit symbol (with optional SI prefix)."""
    if not stem or stem in _PROSE_STOPWORDS:
        return None
    if stem in _UCUM_ALIASES:
        stem = _UCUM_ALIASES[stem]

    # Exact base/derived/accepted symbol takes precedence over prefix splitting (e.g. cd, kat, m, T, S)
    exact = _ATOM_DEFS.get(stem)
    if exact is not None:
        return exact.symbol, exact, 1.0

    # Prefix + atom decomposition
    for pref in _ORDERED_PREFIXES:
        if not stem.startswith(pref):
            continue
        rest = stem[len(pref) :]
        if not rest:
            continue
        atom = _ATOM_DEFS.get(rest)
        if atom is None:
            continue
        if not _prefix_allowed(pref, atom.prefix_policy):
            continue
        # Block "us" (microsecond ASCII typo / English word) and "as"
        if pref == "u" and rest in {"s", "l"}:
            continue
        if pref == "a" and rest == "s":
            continue
        pref_scale, pref_canon = _SI_PREFIXES[pref]
        canon_sym = f"{pref_canon}{atom.symbol}"
        if canon_sym in _PROSE_STOPWORDS:
            continue
        return canon_sym, atom, pref_scale

    return None


def _parse_exp_value(raw_exp: str, *, allow_large: bool) -> int | None:
    cleaned = raw_exp.lstrip("^")
    if cleaned.startswith("{") and cleaned.endswith("}"):
        cleaned = cleaned[1:-1]
    cleaned = cleaned.translate(_SUP_TO_ASCII)
    try:
        val = int(cleaned)
    except ValueError:
        return None
    limit = 6 if allow_large else 4
    if val == 0 or abs(val) > limit:
        return None
    return val


def _parse_single_factor(token: str) -> _FactorTerm | None:
    """Parse one factor token with optional exponent (e.g. 'cm²', 's⁻¹', 'm3', 'W')."""
    if not token or token in _PROSE_STOPWORDS:
        return None
    if _LEAD_DIGIT_OR_CURR_RE.match(token):
        return None

    # Check exact UCUM bracketed alias first
    if token in _UCUM_ALIASES:
        res = _resolve_atom(_UCUM_ALIASES[token])
        if res is None:
            return None
        canon_sym, atom, pref_scale = res
        return _FactorTerm(
            canonical_stem=canon_sym,
            coherent_symbol=atom.coherent_symbol,
            scale=atom.scale * pref_scale,
            offset=atom.offset,
            exponents=atom.exponents,
            power=1,
            is_affine=atom.is_affine,
            is_energy_like=atom.is_energy_like,
            is_volume_like=atom.is_volume_like,
        )

    m = _EXP_EXP_MATCH(token)
    if m is not None:
        stem, exp = m
        res = _resolve_atom(stem)
        if res is None:
            return None
        canon_sym, atom, pref_scale = res
        return _FactorTerm(
            canonical_stem=canon_sym,
            coherent_symbol=atom.coherent_symbol,
            scale=atom.scale * pref_scale,
            offset=atom.offset,
            exponents=atom.exponents,
            power=exp,
            is_affine=atom.is_affine,
            is_energy_like=atom.is_energy_like,
            is_volume_like=atom.is_volume_like,
        )

    res = _resolve_atom(token)
    if res is None:
        return None
    canon_sym, atom, pref_scale = res
    return _FactorTerm(
        canonical_stem=canon_sym,
        coherent_symbol=atom.coherent_symbol,
        scale=atom.scale * pref_scale,
        offset=atom.offset,
        exponents=atom.exponents,
        power=1,
        is_affine=atom.is_affine,
        is_energy_like=atom.is_energy_like,
        is_volume_like=atom.is_volume_like,
    )


def _EXP_EXP_MATCH(token: str) -> tuple[str, int] | None:
    m = _EXP_SUFFIX_RE.match(token)
    if m is None:
        return None
    stem = m.group("stem")
    if m.group("caret") is not None:
        exp = _parse_exp_value(m.group("caret"), allow_large=True)
        return (stem, exp) if exp is not None else None
    if m.group("sup") is not None:
        exp = _parse_exp_value(m.group("sup"), allow_large=True)
        return (stem, exp) if exp is not None else None
    if m.group("neg") is not None:
        exp = _parse_exp_value(m.group("neg"), allow_large=False)
        return (stem, exp) if exp is not None else None
    if m.group("bare23") is not None:
        # Restrict bare unsigned digits (2, 3) without '^' to length/time stems (cm2, m3, s2)
        if stem in _BARE_POS23_ALLOWED_STEMS or _BARE_POS23_LENGTH_SUFFIX.match(stem):
            return stem, int(m.group("bare23"))
        return None
    return None


def _try_split_juxtaposed(token: str, *, in_compound: bool) -> list[_FactorTerm] | None:
    """Split safe juxtaposed unit chains like 'W/mK' ('mK' -> m*K), 'Ωcm', 'kgK', 'm2K'."""
    if not token or len(token) < 2 or _LEAD_DIGIT_OR_CURR_RE.match(token):
        return None

    # Allow 'mK' -> m * K inside slash/compound denominator (e.g., W/mK, W/(mK))
    if token == "mK" and in_compound:
        f1 = _parse_single_factor("m")
        f2 = _parse_single_factor("K")
        if f1 is not None and f2 is not None:
            return [f1, f2]

    # Allow 'Vs' -> V * s inside slash/compound denominator (e.g., cm2/Vs, cm²/Vs, m2/Vs)
    if token == "Vs" and in_compound:
        f1 = _parse_single_factor("V")
        f2 = _parse_single_factor("s")
        if f1 is not None and f2 is not None:
            return [f1, f2]

    n = len(token)
    memo: dict[int, list[_FactorTerm] | None] = {}

    def _dfs(pos: int) -> list[_FactorTerm] | None:
        if pos == n:
            return []
        if pos in memo:
            return memo[pos]
        # Prefer longest valid prefix factor
        for end in range(n, pos, -1):
            sub = token[pos:end]
            term = _parse_single_factor(sub)
            if term is None:
                continue
            if end == n:
                # Require multi-factor split overall; validate safe split constraints below
                memo[pos] = [term]
                return [term]
            rest = _dfs(end)
            if rest is not None:
                out = [term, *rest]
                memo[pos] = out
                return out
        memo[pos] = None
        return None

    parts = _dfs(0)
    if parts is None or len(parts) < 2:
        return None

    # Safety guard: prevent chemical elements ('Al', 'Hg', 'Na') or prose words ('mold', 'calm')
    # from splitting arbitrarily unless there is a structural unit boundary:
    # (a) compound context with explicit exponent or non-ASCII symbol (Ω, Å, µ) or trailing K after multi-char/exp
    has_non_ascii = any(ord(ch) > 127 for ch in token)
    has_explicit_exp = any(p.power != 1 for p in parts)
    ends_with_kelvin_after_compound = in_compound and parts[-1].canonical_stem == "K" and (
        len(parts[0].canonical_stem) >= 2 or parts[0].power != 1
    )
    if has_non_ascii or has_explicit_exp or ends_with_kelvin_after_compound:
        return parts
    return None


def _tokenize_unit_expr(expr: str) -> list[tuple[str, str]] | None:
    """Tokenize a normalized unit string into LPAREN/RPAREN/SLASH/MUL/EXP/ATOM tokens."""
    tokens: list[tuple[str, str]] = []
    i = 0
    n = len(expr)
    while i < n:
        ch = expr[i]
        if ch in " \t":
            while i < n and expr[i] in " \t":
                i += 1
            if tokens and tokens[-1][0] not in {"LPAREN", "SLASH", "MUL"}:
                tokens.append(("MUL", " "))
            continue
        if ch == "(":
            tokens.append(("LPAREN", "("))
            i += 1
            continue
        if ch == ")":
            tokens.append(("RPAREN", ")"))
            i += 1
            m_exp = _GROUP_EXP_RE.match(expr[i:])
            if m_exp is not None:
                tokens.append(("EXP", m_exp.group(0)))
                i += len(m_exp.group(0))
            continue
        if ch == "/":
            tokens.append(("SLASH", "/"))
            i += 1
            continue
        if ch in "·*.":
            tokens.append(("MUL", "·" if ch in "·." else "*"))
            i += 1
            continue
        if ch == "[":
            close_idx = expr.find("]", i + 1)
            if close_idx == -1:
                return None
            tokens.append(("ATOM", expr[i : close_idx + 1]))
            i = close_idx + 1
            continue
        start = i
        while i < n and expr[i] not in " \t()/·*.[":
            i += 1
        tokens.append(("ATOM", expr[start:i]))

    if tokens and tokens[-1][0] == "MUL":
        tokens.pop()
    return tokens


class _UnitExprParser:
    """Recursive-descent parser: expr := term ( '/' term )* ; term := factor ( ('·'|'*'|' ') factor )*."""

    def __init__(self, tokens: list[tuple[str, str]], *, has_slash_or_mul: bool) -> None:
        self.tokens = tokens
        self.pos = 0
        self.has_slash_or_mul = has_slash_or_mul
        self._in_denom = False

    def _peek(self) -> tuple[str, str] | None:
        return self.tokens[self.pos] if self.pos < len(self.tokens) else None

    def _consume(self) -> tuple[str, str]:
        tok = self.tokens[self.pos]
        self.pos += 1
        return tok

    def parse(self) -> tuple[list[_FactorTerm], str] | None:
        res = self._parse_expr()
        if res is None or self.pos != len(self.tokens):
            return None
        return res

    def _parse_expr(self) -> tuple[list[_FactorTerm], str] | None:
        first = self._parse_term()
        if first is None:
            return None
        terms, canon = first
        while (tok := self._peek()) is not None and tok[0] == "SLASH":
            self._consume()
            prev_denom = self._in_denom
            self._in_denom = True
            rhs = self._parse_term()
            self._in_denom = prev_denom
            if rhs is None:
                return None
            r_terms, r_canon = rhs
            inverted = [
                _FactorTerm(
                    canonical_stem=t.canonical_stem,
                    coherent_symbol=t.coherent_symbol,
                    scale=t.scale,
                    offset=t.offset,
                    exponents=t.exponents,
                    power=-t.power,
                    is_affine=t.is_affine,
                    is_energy_like=t.is_energy_like,
                    is_volume_like=t.is_volume_like,
                )
                for t in r_terms
            ]
            terms.extend(inverted)
            canon = f"{canon}/{r_canon}"
        return terms, canon

    def _parse_term(self) -> tuple[list[_FactorTerm], str] | None:
        first = self._parse_factor()
        if first is None:
            return None
        terms, canon = first
        while (tok := self._peek()) is not None and tok[0] == "MUL":
            self._consume()
            nxt = self._parse_factor()
            if nxt is None:
                return None
            n_terms, n_canon = nxt
            terms.extend(n_terms)
            canon = f"{canon}·{n_canon}"
        return terms, canon

    def _parse_factor(self) -> tuple[list[_FactorTerm], str] | None:
        tok = self._peek()
        if tok is None:
            return None
        kind, val = tok
        if kind == "LPAREN":
            self._consume()
            inner = self._parse_expr()
            if inner is None:
                return None
            close = self._peek()
            if close is None or close[0] != "RPAREN":
                return None
            self._consume()
            terms, inner_canon = inner
            exp = 1
            exp_suffix = ""
            if (exp_tok := self._peek()) is not None and exp_tok[0] == "EXP":
                self._consume()
                parsed_exp = _parse_exp_value(exp_tok[1], allow_large=True)
                if parsed_exp is None:
                    return None
                exp = parsed_exp
                exp_suffix = _format_sup(exp) if exp != 1 else ""
            if exp != 1:
                terms = [
                    _FactorTerm(
                        canonical_stem=t.canonical_stem,
                        coherent_symbol=t.coherent_symbol,
                        scale=t.scale,
                        offset=t.offset,
                        exponents=t.exponents,
                        power=t.power * exp,
                        is_affine=t.is_affine,
                        is_energy_like=t.is_energy_like,
                        is_volume_like=t.is_volume_like,
                    )
                    for t in terms
                ]
            return terms, f"({inner_canon}){exp_suffix}"

        if kind == "ATOM":
            self._consume()
            if self._in_denom and val == "mK":
                juxt = _try_split_juxtaposed(val, in_compound=True)
                if juxt is not None:
                    return juxt, "m·K"
            if self._in_denom and val == "Vs":
                juxt = _try_split_juxtaposed(val, in_compound=True)
                if juxt is not None:
                    return juxt, "V·s"
            single = _parse_single_factor(val)
            if single is not None:
                exp_str = _format_sup(single.power) if single.power != 1 else ""
                return [single], f"{single.canonical_stem}{exp_str}"
            juxt = _try_split_juxtaposed(val, in_compound=self.has_slash_or_mul)
            if juxt is not None:
                j_canon = "".join(
                    f"{p.canonical_stem}{_format_sup(p.power) if p.power != 1 else ''}"
                    for p in juxt
                )
                return juxt, j_canon
            return None

        return None


def _format_coherent_si_unit(terms: list[_FactorTerm], net_exp: Exponents) -> str:
    """Format canonical SI coherent unit string from parsed terms and net exponents."""
    if net_exp == _ZERO_EXP:
        stems = {t.coherent_symbol for t in terms}
        if stems == {"rad"}:
            return "rad"
        if stems == {"sr"}:
            return "sr"
        if stems == {"dB"}:
            return "dB"
        if stems == {"B"}:
            return "B"
        return "1"

    # Special single coherent derived symbols (N, Pa, J, W, C, V, F, Ω, S, Wb, T, H)
    # unless user wrote an explicit compound of distinct units that shouldn't collapse (e.g. J/m³)
    if net_exp in _COHERENT_DERIVED_BY_EXP:
        if len(terms) == 1 or net_exp not in {(-1, 1, -2, 0, 0, 0, 0), (2, 1, -2, 0, 0, 0, 0)}:
            return _COHERENT_DERIVED_BY_EXP[net_exp]
        # Pressure vs energy_density (J/m³): keep J·m⁻³ if energy-like/volume-like, else Pa
        has_energy_vol = any(t.is_energy_like for t in terms) and any(t.is_volume_like or t.coherent_symbol == "m" for t in terms)
        if not has_energy_vol:
            return _COHERENT_DERIVED_BY_EXP[net_exp]

    # Merge coherent symbols (e.g., F/g -> F·kg⁻¹, W/mK -> W·m⁻¹·K⁻¹, Ω·cm -> Ω·m)
    _COMPOSITE_COHERENT: dict[str, tuple[tuple[str, int], ...]] = {
        "m³": (("m", 3),),
        "s⁻¹": (("s", -1),),
        "mol·m⁻³": (("mol", 1), ("m", -3)),
    }
    merged_powers: dict[str, int] = {}
    for t in terms:
        sym = t.coherent_symbol
        if sym in {"1", "rad", "sr", "dB"}:
            continue
        expanded = _COMPOSITE_COHERENT.get(sym)
        if expanded is not None:
            for sub_sym, sub_pow in expanded:
                merged_powers[sub_sym] = merged_powers.get(sub_sym, 0) + sub_pow * t.power
        else:
            merged_powers[sym] = merged_powers.get(sym, 0) + t.power
    merged_powers = {k: v for k, v in merged_powers.items() if v != 0}

    # Keep a single numerator derived unit paired with base units (e.g. W·m⁻¹·K⁻¹, F·kg⁻¹, Ω·m, S·m⁻¹),
    # except Pa*m^k which simplifies via base cancellation (e.g. kPa·m³/kg -> m²·s⁻²).
    base_set = {"m", "kg", "s", "A", "K", "mol", "cd"}
    derived_syms = [k for k in merged_powers if k not in base_set]
    keep_merged = False
    if len(derived_syms) == 0 and merged_powers:
        keep_merged = True
    elif (
        len(derived_syms) == 1
        and merged_powers[derived_syms[0]] == 1
        and not (derived_syms[0] == "Pa" and "m" in merged_powers)
    ):
        keep_merged = True

    if keep_merged:
        pos = [(k, v) for k, v in merged_powers.items() if v > 0]
        neg = [(k, v) for k, v in merged_powers.items() if v < 0]
        parts = [
            f"{k}{_format_sup(v) if v != 1 else ''}"
            for k, v in [*pos, *neg]
        ]
        return "·".join(parts)

    # Pure SI 7-base fallback (kg, m, s, A, K, mol, cd)
    pos_base: list[str] = []
    neg_base: list[str] = []
    for idx in _SI_BASE_DISPLAY_INDICES:
        e = net_exp[idx]
        if e == 0:
            continue
        sym = _SI_BASE_SYMBOLS[idx]
        formatted = sym if e == 1 else f"{sym}{_format_sup(e)}"
        if e > 0:
            pos_base.append(formatted)
        else:
            neg_base.append(formatted)
    all_parts = pos_base + neg_base
    return "·".join(all_parts) if all_parts else "1"


def _resolve_dimension_name(terms: list[_FactorTerm], net_exp: Exponents) -> str:
    """Resolve scientific dimension name or fall back to canonical dimensional formula."""
    if net_exp == _ZERO_EXP and {t.coherent_symbol for t in terms} == {"B"}:
        return "information"
    if net_exp == (0, 0, -1, 0, 0, 0, 0) and any(
        t.coherent_symbol == "B" and t.power > 0 for t in terms
    ):
        return "data_rate"
    if net_exp == (-1, 1, -2, 0, 0, 0, 0):
        # Disambiguate energy/volume (Wh/L, J/m³) from pressure (Pa, bar, atm)
        has_energy = any(t.is_energy_like and t.power > 0 for t in terms)
        has_inv_vol = any(t.power < 0 and (t.is_volume_like or t.coherent_symbol == "m") for t in terms)
        if has_energy and has_inv_vol:
            return "energy_density"
        return "pressure"
    named = _DIMENSION_NAMES.get(net_exp)
    if named is not None:
        return named
    return format_dimension_formula(net_exp)


@lru_cache(maxsize=2048)
def parse_compound_unit(raw_unit: str) -> ParsedUnit | None:
    """Parse an arbitrary SI or UCUM compound unit algebraically.

    Supports arbitrary combinations of SI prefixes, SI base/derived symbols,
    accepted non-SI units, UCUM aliases (``ug/mL``, ``umol/L``, ``Cel``,
    ``[degF]``), ``/``, ``·``/``*``/``.``, space-separated compound units
    (``W m⁻¹ K⁻¹``), parentheses (``W/(m·K)``), and integer/superscript
    exponents. Returns ``None`` for non-unit prose tokens.
    """
    if not raw_unit or not isinstance(raw_unit, str):
        return None
    s = raw_unit.strip()
    if not s or len(s) > 80:
        return None
    if _LEAD_DIGIT_OR_CURR_RE.match(s):
        return None

    # Normalize compatibility symbols and circle-degree before C/F
    norm = s.translate(_SYMBOL_NORMALIZE_TRANS)
    norm = _CIRCLE_DEG_RE.sub("°", norm)
    norm = re.sub(r"(?<=[A-Za-zΩÅ°µ\u03BC])-(?=[A-Za-zΩÅ°µ\u03BC])", "·", norm)
    if norm.endswith("dec."):
        norm = norm[:-1]
    norm = re.sub(r"[ \t]+", " ", norm).strip()
    if not norm or norm in _PROSE_STOPWORDS:
        return None

    # Exact UCUM alias shortcut
    if norm in _UCUM_ALIASES:
        norm = _UCUM_ALIASES[norm]

    tokens = _tokenize_unit_expr(norm)
    if not tokens:
        return None

    has_slash_or_mul = any(k in {"SLASH", "MUL"} for k, _ in tokens)
    parser = _UnitExprParser(tokens, has_slash_or_mul=has_slash_or_mul)
    parsed = parser.parse()
    if parsed is None:
        return None
    terms, canonical = parsed
    if not terms:
        return None

    # Accumulate scale, exponents, and affine temperature offset (only when pure single °C / °F)
    net_exp: Exponents = _ZERO_EXP
    scale = 1.0
    for t in terms:
        net_exp = _add_exp(net_exp, t.exponents, sign=t.power)
        scale *= t.scale ** t.power

    is_pure_affine = (
        len(terms) == 1
        and terms[0].is_affine
        and terms[0].power == 1
    )
    offset = terms[0].offset if is_pure_affine else 0.0

    # Strip unnecessary outer parentheses on simple single-factor inputs like "(m)"
    si_base_unit = _format_coherent_si_unit(terms, net_exp)
    dimension = _resolve_dimension_name(terms, net_exp)
    dim_formula = format_dimension_formula(net_exp)

    return ParsedUnit(
        canonical=canonical,
        scale_to_si=scale,
        offset_to_si=offset,
        exponents=net_exp,
        si_base_unit=si_base_unit,
        dimension=dimension,
        dimension_formula=dim_formula,
    )


def convert_unit_compositional(
    value: float, raw_unit: str
) -> tuple[float, str, str] | None:
    """Convert ``(value, raw_unit)`` to ``(si_base_value, si_base_unit, dimension)``."""
    parsed = parse_compound_unit(raw_unit)
    if parsed is None:
        return None
    si_val = value * parsed.scale_to_si + parsed.offset_to_si
    return (si_val, parsed.si_base_unit, parsed.dimension)


__all__ = [
    "Exponents",
    "ParsedUnit",
    "convert_unit_compositional",
    "format_dimension_formula",
    "parse_compound_unit",
]
