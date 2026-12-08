"""Unit-aware measurement accessors and closed-form device-physics helpers."""

from __future__ import annotations

import math

from ..graph.model import MeasurementRecord
from ..metrology.units import parse_compound_unit
from ..normalize import convert_to_si_base
from .pv_priors import (
    BOLTZMANN,
    CELL_TEMPERATURE_K,
    ELEMENTARY_CHARGE,
    eta_sq,
    ideal_fill_factor,
    jsc_sq_a_m2,
)


def _compound(value: float, unit: str):
    candidate = (
        unit.replace("cm2", "cm²")
        .replace("cm^2", "cm²")
        .replace("m2", "m²")
        .replace("m^2", "m²")
        .replace("Vs", "V·s")
    )
    parsed = parse_compound_unit(candidate)
    if parsed is None:
        return None
    return value * parsed.scale_to_si, parsed.si_base_unit, parsed.dimension


def _convert(record: MeasurementRecord):
    conv = convert_to_si_base(record.value, record.unit)
    return conv if conv is not None else _compound(record.value, record.unit)


def thickness_m(record: MeasurementRecord) -> float | None:
    if record.si_base_unit == "m" and record.si_base_value is not None:
        return float(record.si_base_value)
    conv = _convert(record)
    return float(conv[0]) if conv is not None and conv[1] == "m" else None


def energy_ev(record: MeasurementRecord) -> float | None:
    if record.unit.strip().lower() == "ev":
        return float(record.value)
    if record.si_base_unit == "J" and record.si_base_value is not None:
        return float(record.si_base_value) / ELEMENTARY_CHARGE
    conv = _convert(record)
    return float(conv[0]) / ELEMENTARY_CHARGE if conv is not None and conv[1] == "J" else None


def bandgap_ev(record: MeasurementRecord) -> float | None:
    return energy_ev(record)


def density_m3(record: MeasurementRecord) -> float | None:
    if record.si_base_unit == "m⁻³" and record.si_base_value is not None:
        return float(record.si_base_value)
    conv = _convert(record)
    return float(conv[0]) if conv is not None and conv[1] == "m⁻³" else None


def area_m2(record: MeasurementRecord) -> float | None:
    if record.si_base_unit == "m²" and record.si_base_value is not None:
        return float(record.si_base_value)
    conv = _convert(record)
    return float(conv[0]) if conv is not None and conv[1] == "m²" else None


def area_density_m2(record: MeasurementRecord) -> float | None:
    if record.si_base_unit == "m⁻²" and record.si_base_value is not None:
        return float(record.si_base_value)
    conv = _convert(record)
    return float(conv[0]) if conv is not None and conv[1] == "m⁻²" else None


def mobility_m2_vs(record: MeasurementRecord) -> float | None:
    if record.dimension == "carrier_mobility" and record.si_base_value is not None:
        return float(record.si_base_value)
    conv = _convert(record)
    return float(conv[0]) if conv is not None and conv[2] == "carrier_mobility" else None


def velocity_m_s(record: MeasurementRecord) -> float | None:
    if record.si_base_unit in {"m/s", "m·s⁻¹"} and record.si_base_value is not None:
        return float(record.si_base_value)
    conv = _convert(record)
    if conv is not None and conv[1] in {"m/s", "m·s⁻¹"}:
        return float(conv[0])
    return None


def voltage_v(record: MeasurementRecord) -> float | None:
    unit = record.unit.strip().lower()
    if unit == "mv":
        return float(record.value) / 1000.0
    if unit == "v":
        return float(record.value)
    conv = _convert(record)
    return float(conv[0]) if conv is not None and conv[1] == "V" else None


def current_density_a_m2(record: MeasurementRecord) -> float | None:
    if record.si_base_unit in {"A·m⁻²", "A/m²"} and record.si_base_value is not None:
        return float(record.si_base_value)
    conv = _convert(record)
    if conv is not None and conv[2] == "current_density":
        return float(conv[0])
    return None


def fraction(record: MeasurementRecord) -> float | None:
    unit = record.unit.strip().lower()
    value = float(record.value)
    if unit == "%":
        return value / 100.0
    if record.si_base_unit == "1" and record.si_base_value is not None:
        normalized = float(record.si_base_value)
        if 0.0 <= normalized <= 1.0:
            return normalized
        if 1.0 < normalized <= 100.0:
            return normalized / 100.0
        return None
    if unit in {"", "1", "a.u."}:
        return value if 0.0 <= value <= 1.0 else value / 100.0
    return None


def expected_efficiency(voc_v: float, jsc_a_m2: float, ff: float) -> float:
    """Fractional PCE from Voc, Jsc in A/m^2, and fill factor."""
    return voc_v * jsc_a_m2 * ff / 1000.0


def absorption_fraction(thickness_m: float, alpha_m: float = 1e7) -> float:
    """Beer-Lambert single-pass absorption fraction for a generic direct-gap alpha."""
    if thickness_m <= 0.0 or alpha_m <= 0.0:
        return 0.0
    return 1.0 - math.exp(-alpha_m * thickness_m)


def beer_lambert_max_jsc(eg_ev: float, thickness_m: float, alpha_m: float = 1e7) -> float:
    """Maximum Jsc in A/m^2 for an absorber of this thickness and bandgap."""
    return jsc_sq_a_m2(eg_ev) * absorption_fraction(thickness_m, alpha_m)


def band_offsets(
    left_chi_ev: float,
    left_eg_ev: float,
    right_chi_ev: float,
    right_eg_ev: float,
) -> tuple[float, float]:
    """Anderson electron and hole offsets between adjacent layers."""
    delta_ec = left_chi_ev - right_chi_ev
    delta_ev = (left_chi_ev + left_eg_ev) - (right_chi_ev + right_eg_ev)
    return delta_ec, delta_ev


def srh_lifetime(
    sigma_m2: float, n_t_m3: float, v_th_m_s: float = 1e5
) -> float | None:
    """SRH lifetime ``tau = 1 / (sigma * v_th * N_t)`` in seconds."""
    denom = sigma_m2 * v_th_m_s * n_t_m3
    if denom <= 0.0:
        return None
    return 1.0 / denom


def diffusion_length(mu_m2_vs: float, tau_s: float, temperature_k: float = CELL_TEMPERATURE_K) -> float:
    """Diffusion length ``L_D = sqrt((kT/q) * mu * tau)`` in metres."""
    if mu_m2_vs <= 0.0 or tau_s <= 0.0:
        return 0.0
    return math.sqrt(BOLTZMANN * temperature_k / ELEMENTARY_CHARGE * mu_m2_vs * tau_s)


def intrinsic_density(
    n_c_m3: float,
    n_v_m3: float,
    eg_ev: float,
    temperature_k: float = CELL_TEMPERATURE_K,
) -> float:
    """Intrinsic carrier density ``n_i = sqrt(Nc*Nv)*exp(-Eg/2kT)`` in m^-3."""
    if n_c_m3 <= 0.0 or n_v_m3 <= 0.0 or eg_ev <= 0.0:
        return 0.0
    kt = BOLTZMANN * temperature_k / ELEMENTARY_CHARGE
    return math.sqrt(n_c_m3 * n_v_m3) * math.exp(-eg_ev / (2.0 * kt))


def ideal_ff_bound(voc_v: float) -> float:
    """Green's ideal fill-factor bound."""
    return ideal_fill_factor(voc_v)


def sq_efficiency(eg_ev: float) -> float:
    """AM1.5G SQ efficiency alias for checkers."""
    return eta_sq(eg_ev)


__all__ = [
    "absorption_fraction",
    "area_density_m2",
    "area_m2",
    "band_offsets",
    "bandgap_ev",
    "beer_lambert_max_jsc",
    "current_density_a_m2",
    "density_m3",
    "diffusion_length",
    "energy_ev",
    "expected_efficiency",
    "fraction",
    "ideal_ff_bound",
    "intrinsic_density",
    "mobility_m2_vs",
    "sq_efficiency",
    "srh_lifetime",
    "thickness_m",
    "velocity_m_s",
    "voltage_v",
]
