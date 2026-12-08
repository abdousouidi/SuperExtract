"""Generic photovoltaic physics priors, SI property registry, and AM1.5G SQ data.

Nothing here encodes paper-specific metadata or a material-to-parameter lookup
table. Bounds are broad physical ranges, SCAPS defaults are labelled simulation
fallbacks, and the radiative limit is an interpolated AM1.5G Shockley-Queisser
table rather than a diluted-blackbody approximation.
"""

from __future__ import annotations

import math

#: Physical constants (CODATA 2018 exact values).
ELEMENTARY_CHARGE = 1.602176634e-19
BOLTZMANN = 1.380649e-23
PLANCK = 6.62607015e-34
SPEED_OF_LIGHT = 299792458.0

CELL_TEMPERATURE_K = 300.0
STANDARD_IRRADIANCE_W_M2 = 1000.0

#: Front-to-back ordering used by the scenario compiler.
ROLE_ORDER = {
    "FRONT_CONTACT": 0,
    "ETL": 1,
    "BUFFER": 2,
    "ABSORBER": 3,
    "HTL": 4,
    "SUBSTRATE": 5,
    "BACK_CONTACT": 6,
    "CONTACT": 7,
    "UNKNOWN": 8,
}

#: Functional role cues only; no material-specific parameter mapping.
ROLE_KEYWORDS: dict[str, tuple[str, ...]] = {
    "FRONT_CONTACT": (
        "front contact",
        "transparent contact",
        "transparent conducting",
        "window layer",
        "front electrode",
    ),
    "BACK_CONTACT": (
        "back contact",
        "rear contact",
        "metal contact",
        "metal electrode",
        "back electrode",
    ),
    "ETL": (
        "electron transport",
        "electron-transport",
        "electron selective",
        "electron extraction",
        "cathode buffer",
        "etl",
    ),
    "HTL": (
        "hole transport",
        "hole-transport",
        "hole selective",
        "hole extraction",
        "anode buffer",
        "htl",
    ),
    "ABSORBER": (
        "absorber",
        "active layer",
        "light absorbing",
        "light-absorbing",
        "light harvesting",
        "light-harvesting",
        "photovoltaic layer",
    ),
    "BUFFER": ("buffer layer", "buffer"),
    "SUBSTRATE": ("substrate", "glass", "quartz"),
}

#: Broad physical ranges. Values outside these are impossible or implausible,
#: not merely unusual for one material system.
PARAM_BOUNDS: dict[str, tuple[float, float]] = {
    "thickness": (1e-10, 1e-2),            # m
    "bandgap": (0.05, 6.5),                # eV
    "electron_affinity": (0.0, 7.0),       # eV
    "work_function": (2.0, 6.5),           # eV
    "dielectric_constant": (1.0, 200.0),   # dimensionless
    "mobility": (1e-10, 1e3),              # m^2 / (V s)
    "mobility_electron": (1e-10, 1e3),
    "mobility_hole": (1e-10, 1e3),
    "doping": (0.0, 1e32),                 # m^-3
    "doping_acceptor": (0.0, 1e32),
    "doping_donor": (0.0, 1e32),
    "N_c": (1e18, 1e30),                   # m^-3
    "N_v": (1e18, 1e30),
    "v_th": (1e2, 1e7),                    # m/s
    "N_t": (1e12, 1e30),                   # m^-3
    "sigma": (1e-26, 1e-16),               # m^2
    "sigma_n": (1e-26, 1e-16),
    "sigma_p": (1e-26, 1e-16),
    "N_it": (1e10, 1e24),                  # m^-2
    "lifetime": (1e-12, 1.0),              # s
    "efficiency": (0.0, 1.0),              # fraction
    "voc": (0.0, 10.0),                    # V
    "jsc": (0.0, 2000.0),                  # A / m^2
    "fill_factor": (0.0, 1.0),             # fraction
}

#: Canonical property names -> SI base dimension string used by metrology.
PROPERTY_DIMENSIONS: dict[str, str] = {
    "thickness": "L",
    "bandgap": "M·L²·T⁻²",
    "electron_affinity": "M·L²·T⁻²",
    "work_function": "M·L²·T⁻²",
    "dielectric_constant": "1",
    "mobility": "carrier_mobility",
    "mobility_electron": "carrier_mobility",
    "mobility_hole": "carrier_mobility",
    "doping": "L⁻³",
    "doping_acceptor": "L⁻³",
    "doping_donor": "L⁻³",
    "N_c": "L⁻³",
    "N_v": "L⁻³",
    "N_t": "L⁻³",
    "v_th": "L·T⁻¹",
    "sigma": "L²",
    "sigma_n": "L²",
    "sigma_p": "L²",
    "N_it": "L⁻²",
    "lifetime": "T",
}

#: Canonical property names -> 7-int SI exponents ``(L, M, T, I, Θ, N, J)``.
PROPERTY_SI_DIM: dict[str, tuple[int, int, int, int, int, int, int]] = {
    "voc": (2, 1, -3, -1, 0, 0, 0),
    "jsc": (-2, 0, 0, 1, 0, 0, 0),
    "fill_factor": (0, 0, 0, 0, 0, 0, 0),
    "efficiency": (0, 0, 0, 0, 0, 0, 0),
    "thickness": (1, 0, 0, 0, 0, 0, 0),
    "bandgap": (2, 1, -2, 0, 0, 0, 0),
    "electron_affinity": (2, 1, -2, 0, 0, 0, 0),
    "work_function": (2, 1, -2, 0, 0, 0, 0),
    "dielectric_constant": (0, 0, 0, 0, 0, 0, 0),
    "mobility": (0, -1, 2, 1, 0, 0, 0),
    "mobility_electron": (0, -1, 2, 1, 0, 0, 0),
    "mobility_hole": (0, -1, 2, 1, 0, 0, 0),
    "doping": (-3, 0, 0, 0, 0, 0, 0),
    "doping_acceptor": (-3, 0, 0, 0, 0, 0, 0),
    "doping_donor": (-3, 0, 0, 0, 0, 0, 0),
    "N_c": (-3, 0, 0, 0, 0, 0, 0),
    "N_v": (-3, 0, 0, 0, 0, 0, 0),
    "N_t": (-3, 0, 0, 0, 0, 0, 0),
    "v_th": (1, 0, -1, 0, 0, 0, 0),
    "sigma": (2, 0, 0, 0, 0, 0, 0),
    "sigma_n": (2, 0, 0, 0, 0, 0, 0),
    "sigma_p": (2, 0, 0, 0, 0, 0, 0),
    "N_it": (-2, 0, 0, 0, 0, 0, 0),
    "lifetime": (0, 0, 1, 0, 0, 0, 0),
}

#: Canonical property names -> SCAPS/base-unit display unit.
PROPERTY_UNITS: dict[str, str] = {
    "thickness": "m",
    "bandgap": "eV",
    "electron_affinity": "eV",
    "work_function": "eV",
    "dielectric_constant": "1",
    "mobility": "m²/V·s",
    "mobility_electron": "m²/V·s",
    "mobility_hole": "m²/V·s",
    "doping": "m⁻³",
    "doping_acceptor": "m⁻³",
    "doping_donor": "m⁻³",
    "N_c": "m⁻³",
    "N_v": "m⁻³",
    "N_t": "m⁻³",
    "v_th": "m/s",
    "sigma": "m²",
    "sigma_n": "m²",
    "sigma_p": "m²",
    "N_it": "m⁻²",
    "lifetime": "s",
}

#: Interpolated AM1.5G Shockley-Queisser anchors ``(Eg eV, Jsc mA/cm^2, Voc V, eta fraction)``.
#: The photon-current column follows the ASTM G173 cumulative flux above ``Eg``
#: (68.7 mA/cm^2 at 0.40 eV down to 0.5 at 4.0 eV), so measured silicon currents
#: of 41-43 mA/cm^2 sit below the 1.12 eV bound instead of tripping a false
#: warning. The efficiency column remains the published AM1.5G SQ curve, anchored
#: at 33.7 % / 1.34 eV and 31.4 % / 1.55 eV.
SQ_TABLE: tuple[tuple[float, float, float, float], ...] = (
    (0.40, 68.7, 0.2200, 0.080),
    (0.50, 63.6, 0.3110, 0.120),
    (0.60, 59.6, 0.4307, 0.170),
    (0.70, 56.1, 0.5379, 0.210),
    (0.80, 53.0, 0.6554, 0.250),
    (0.90, 50.3, 0.7613, 0.280),
    (1.00, 47.9, 0.8669, 0.305),
    (1.10, 44.2, 0.9641, 0.322),
    (1.20, 40.2, 1.0281, 0.332),
    (1.30, 35.5, 1.0660, 0.336),
    (1.34, 35.1, 1.0800, 0.337),
    (1.40, 33.8, 1.1088, 0.334),
    (1.50, 30.0, 1.1961, 0.322),
    (1.55, 27.2, 1.2790, 0.314),
    (1.60, 25.2, 1.3320, 0.304),
    (1.70, 22.0, 1.4276, 0.286),
    (1.80, 19.5, 1.5033, 0.268),
    (2.00, 15.0, 1.6651, 0.230),
    (2.20, 11.5, 1.8212, 0.194),
    (2.50, 7.5, 2.0305, 0.142),
    (2.80, 4.8, 2.2229, 0.100),
    (3.00, 3.5, 2.3410, 0.077),
    (3.30, 2.0, 2.5432, 0.048),
    (3.60, 1.1, 2.6902, 0.028),
    (4.00, 0.5, 2.7453, 0.013),
)

#: Simulation fallbacks used only when a scenario lacks a measured value.
#: These are not claims about any particular material.
SCAPS_ROLE_DEFAULTS: dict[str, dict[str, float]] = {
    "ABSORBER": {
        "thickness": 5e-7,
        "bandgap": 1.5,
        "electron_affinity": 4.0,
        "dielectric_constant": 10.0,
        "mobility_electron": 1e-2,
        "mobility_hole": 1e-2,
        "doping_acceptor": 1e22,
        "doping_donor": 0.0,
    },
    "ETL": {
        "thickness": 3e-8,
        "bandgap": 3.2,
        "electron_affinity": 4.0,
        "dielectric_constant": 9.0,
        "mobility_electron": 1e-3,
        "mobility_hole": 1e-4,
        "doping_acceptor": 0.0,
        "doping_donor": 1e22,
    },
    "HTL": {
        "thickness": 1e-7,
        "bandgap": 3.0,
        "electron_affinity": 2.0,
        "dielectric_constant": 3.0,
        "mobility_electron": 1e-4,
        "mobility_hole": 1e-3,
        "doping_acceptor": 1e22,
        "doping_donor": 0.0,
    },
    "FRONT_CONTACT": {
        "thickness": 1e-7,
        "bandgap": 3.5,
        "electron_affinity": 4.5,
        "dielectric_constant": 9.0,
        "mobility_electron": 1e-3,
        "mobility_hole": 1e-3,
        "doping_acceptor": 0.0,
        "doping_donor": 1e25,
    },
    "BACK_CONTACT": {
        "thickness": 1e-7,
        "bandgap": 0.0,
        "electron_affinity": 4.0,
        "dielectric_constant": 1.0,
        "mobility_electron": 1.0,
        "mobility_hole": 1.0,
        "doping_acceptor": 0.0,
        "doping_donor": 1e25,
    },
    "UNKNOWN": {
        "thickness": 1e-7,
        "bandgap": 2.0,
        "electron_affinity": 3.5,
        "dielectric_constant": 8.0,
        "mobility_electron": 1e-3,
        "mobility_hole": 1e-3,
        "doping_acceptor": 0.0,
        "doping_donor": 0.0,
    },
}

SCAPS_CONTACT_DEFAULTS: dict[str, float] = {
    "back_fi_m": 5.1,
    "back_sn": 1e3,
    "back_sp": 1e5,
    "front_fi_m": 4.4,
    "front_sn": 1e5,
    "front_sp": 1e3,
}

SCAPS_INTERFACE_DEFAULTS: dict[str, float] = {
    "sigma": 1e-19,
    "defect_energy": 0.6,
    "characteristic_energy": 0.1,
    "defect_density": 1e14,
}

SCAPS_SIMULATION_DEFAULTS: dict[str, float] = {
    "v_th_n": 1e5,
    "v_th_p": 1e5,
    "Nc": 1e25,
    "Nv": 1e25,
    "K_rad": 1e-29,
    "c_n_auger": 2.8e-43,
    "c_p_auger": 9.9e-44,
    "absorption_coefficient": 1e7,
    "defect_density": 1e20,
    "defect_sigma": 1e-19,
    "defect_energy": 0.6,
}


def role_order(role: str) -> int:
    """Return the deterministic front-to-back sort index for a layer role."""
    return ROLE_ORDER.get(role, ROLE_ORDER["UNKNOWN"])


def classify_role(name: str, *context: str) -> str:
    """Classify a layer role from functional wording, never from material tables."""
    text = " ".join([name or "", *context]).lower()
    for role in ("FRONT_CONTACT", "BACK_CONTACT", "ETL", "HTL", "ABSORBER", "BUFFER", "SUBSTRATE"):
        if any(keyword in text for keyword in ROLE_KEYWORDS[role]):
            return role
    return "UNKNOWN"


def ideal_fill_factor(voc_v: float, cell_temperature_k: float = CELL_TEMPERATURE_K) -> float:
    """Ideal single-diode fill factor from open-circuit voltage (Green's bound)."""
    if voc_v <= 0.0:
        return 0.0
    kt = BOLTZMANN * cell_temperature_k / ELEMENTARY_CHARGE
    v = voc_v / kt
    if v <= 0.0:
        return 0.0
    return max(0.0, min(1.0, (v - math.log(v + 0.72)) / (v + 1.0)))


def _sq_interp(eg_ev: float, column: int) -> float:
    """Linearly interpolate one AM1.5G SQ column, clamping outside the table."""
    eg = float(eg_ev)
    if eg <= SQ_TABLE[0][0]:
        return SQ_TABLE[0][column]
    if eg >= SQ_TABLE[-1][0]:
        return SQ_TABLE[-1][column]
    for left, right in zip(SQ_TABLE, SQ_TABLE[1:]):
        if left[0] <= eg <= right[0]:
            span = right[0] - left[0]
            if span <= 0.0:
                return left[column]
            frac = (eg - left[0]) / span
            return left[column] + frac * (right[column] - left[column])
    return SQ_TABLE[-1][column]


def jsc_sq_ma(eg_ev: float) -> float:
    """AM1.5G SQ short-circuit current density in mA/cm^2."""
    return _sq_interp(eg_ev, 1)


def jsc_sq_a_m2(eg_ev: float) -> float:
    """AM1.5G SQ short-circuit current density in A/m^2."""
    return jsc_sq_ma(eg_ev) * 10.0


def voc_sq(eg_ev: float) -> float:
    """AM1.5G SQ open-circuit voltage in volts."""
    return _sq_interp(eg_ev, 2)


def eta_sq(eg_ev: float) -> float:
    """AM1.5G SQ power-conversion efficiency as a fraction."""
    return _sq_interp(eg_ev, 3)


def max_jsc_a_m2(eg_ev: float) -> float:
    """AM1.5G SQ photon-current upper bound in A/m^2."""
    return jsc_sq_a_m2(eg_ev)


def prior_penalty(value: float, key: str, role: str | None = None) -> float:
    """Return a non-negative log-scale penalty for a value outside broad bounds."""
    bounds = PARAM_BOUNDS.get(key)
    if bounds is None:
        return 0.0
    lo, hi = bounds
    try:
        x = float(value)
    except (TypeError, ValueError):
        return 12.0
    if not math.isfinite(x):
        return 12.0
    if x < lo:
        if x <= 0.0:
            return 12.0
        return min(12.0, math.log10(lo / x))
    if x > hi:
        return min(12.0, math.log10(x / hi))
    return 0.0


def default_layer_params(role: str) -> dict[str, float]:
    """Return a copy of the simulation fallback parameters for ``role``."""
    return dict(SCAPS_ROLE_DEFAULTS.get(role, SCAPS_ROLE_DEFAULTS["UNKNOWN"]))


__all__ = [
    "BOLTZMANN",
    "CELL_TEMPERATURE_K",
    "ELEMENTARY_CHARGE",
    "PARAM_BOUNDS",
    "PLANCK",
    "PROPERTY_DIMENSIONS",
    "PROPERTY_SI_DIM",
    "PROPERTY_UNITS",
    "ROLE_KEYWORDS",
    "ROLE_ORDER",
    "SCAPS_CONTACT_DEFAULTS",
    "SCAPS_INTERFACE_DEFAULTS",
    "SCAPS_ROLE_DEFAULTS",
    "SCAPS_SIMULATION_DEFAULTS",
    "SPEED_OF_LIGHT",
    "SQ_TABLE",
    "STANDARD_IRRADIANCE_W_M2",
    "classify_role",
    "default_layer_params",
    "eta_sq",
    "ideal_fill_factor",
    "jsc_sq_a_m2",
    "jsc_sq_ma",
    "max_jsc_a_m2",
    "prior_penalty",
    "role_order",
    "voc_sq",
]
