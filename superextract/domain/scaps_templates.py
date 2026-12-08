"""SCAPS 3.3.12 text templates and measured-to-SCAPS unit conversion."""

from __future__ import annotations

import re

from ..metrology.units import parse_compound_unit
from ..normalize import convert_to_si_base
from ..graph.contracts_v2 import InterfaceSpec, LayerSpec
from .pv_priors import (
    ELEMENTARY_CHARGE,
    SCAPS_CONTACT_DEFAULTS,
    SCAPS_INTERFACE_DEFAULTS,
    SCAPS_SIMULATION_DEFAULTS,
    default_layer_params,
)


def _si(record, value: float, unit: str):
    conv = convert_to_si_base(value, unit)
    if conv is not None:
        return conv
    candidate = (
        unit.replace("cm2", "cm²")
        .replace("cm^2", "cm²")
        .replace("m2", "m²")
        .replace("m^2", "m²")
        .replace("Vs", "V·s")
    )
    parsed = parse_compound_unit(candidate)
    if parsed is not None:
        return value * parsed.scale_to_si, parsed.si_base_unit, parsed.dimension
    return None, None, None


def thickness(record) -> float | None:
    if record.si_base_unit == "m" and record.si_base_value is not None:
        return float(record.si_base_value)
    conv = convert_to_si_base(record.value, record.unit)
    return float(conv[0]) if conv is not None and conv[1] == "m" else None


def ev(record) -> float | None:
    if record.unit.strip().lower() == "ev":
        return float(record.value)
    if record.si_base_unit == "J" and record.si_base_value is not None:
        return float(record.si_base_value) / ELEMENTARY_CHARGE
    conv = convert_to_si_base(record.value, record.unit)
    return float(conv[0]) / ELEMENTARY_CHARGE if conv is not None and conv[1] == "J" else None


def mobility(record) -> float | None:
    if record.si_base_unit in {"m²/V·s", "m^2/Vs"} and record.si_base_value is not None:
        return float(record.si_base_value)
    conv = _si(record, record.value, record.unit)
    return float(conv[0]) if conv[0] is not None and conv[2] == "carrier_mobility" else None


def density(record) -> float | None:
    if record.si_base_unit == "m⁻³" and record.si_base_value is not None:
        return float(record.si_base_value)
    conv = convert_to_si_base(record.value, record.unit)
    return float(conv[0]) if conv is not None and conv[1] == "m⁻³" else None


def velocity(record) -> float | None:
    if record.si_base_unit in {"m/s", "m·s⁻¹"} and record.si_base_value is not None:
        return float(record.si_base_value)
    conv = _si(record, record.value, record.unit)
    if conv[0] is not None and conv[1] in {"m/s", "m·s⁻¹"}:
        return float(conv[0])
    return None


def area(record) -> float | None:
    if record.si_base_unit == "m²" and record.si_base_value is not None:
        return float(record.si_base_value)
    conv = _si(record, record.value, record.unit)
    return float(conv[0]) if conv[0] is not None and conv[1] == "m²" else None


def layer_value(layer: LayerSpec, key: str, converter, default_key: str | None = None) -> float | None:
    record = layer.params.get(key)
    if record is not None:
        value = converter(record)
        if value is not None:
            return float(value)
    if default_key is None:
        return None
    defaults = default_layer_params(layer.role)
    return float(defaults.get(default_key, 0.0))


def sim_value(layer: LayerSpec, key: str, converter, sim_key: str) -> float:
    record = layer.params.get(key)
    if record is not None:
        value = converter(record)
        if value is not None:
            return float(value)
    return float(SCAPS_SIMULATION_DEFAULTS[sim_key])


def doping_values(layer: LayerSpec) -> tuple[float, float]:
    """Resolve acceptor/donor doping without letting generic doping flip type."""
    defaults = default_layer_params(layer.role)
    na_rec, nd_rec = layer.params.get("doping_acceptor"), layer.params.get("doping_donor")
    na = density(na_rec) if na_rec is not None else None
    nd = density(nd_rec) if nd_rec is not None else None
    generic_rec = layer.params.get("doping")
    generic = density(generic_rec) if generic_rec is not None else None
    if generic is not None and na is None and nd is None:
        if layer.role in {"ETL", "FRONT_CONTACT"}:
            nd = generic
        elif layer.role in {"HTL", "ABSORBER", "BACK_CONTACT"}:
            na = generic
        elif defaults.get("doping_donor", 0.0) > defaults.get("doping_acceptor", 0.0):
            nd = generic
        else:
            na = generic
    na = float(defaults.get("doping_acceptor", 0.0)) if na is None else na
    nd = float(defaults.get("doping_donor", 0.0)) if nd is None else nd
    return na, nd


def row7(value: float, unit: str, flag: int = 1, typ: int = 2) -> str:
    text = f"{value:.6e}"
    return (
        f"{text}\t{text}\t{text}\t1.000000e+00\t1.000000e+00\t{text}\t{text}"
        f"\t {flag}\t {typ}\t[{unit}]"
    )


def scaps_name(name: str, index: int) -> str:
    cleaned = re.sub(r"\s+", " ", str(name or "")).strip()
    cleaned = cleaned.replace("/", "-").replace(">", " ").strip()
    return cleaned[:60] or f"layer_{index}"


def global_block() -> str:
    return """convergence

clamp_psi :  5.00e-01 units kT
clamp_n :  5.00e-01 units kT
clamp_p :  5.00e-01 units kT
termination_psi :  1.00e-03 units kT
termination_Fn :  1.00e-03 units kT
termination_Fp :  1.00e-03 units kT
termination_Meta_full :  1.00e-03 (rel.)
maxmetaiter_full :   250
clamp_meta :  1.00e-02 (rel.)
usemetaclamping : 0
maxiter :  1000
defectdiscretisations :     3
widthtail :  7.00e+00
widthgauss :  6.00e+00
QE calculation mode:  1
number of photons :  3.00e+22
incident power :  1.00e+00
recalculate mesh :  0
maximum mesh changes per iteration step :  10
maximum ratio between neighbouring points :  1.60e+00
minimum ratio between neighbouring points :  1.05e+00
generation limit :  1.00e+00 microA/cm2
recombination limit :  1.00e-03 microA/cm2
Mott-Schottky analysis epsilon of layer number : -1
"""


def contact_block(kind: str, stack: list[LayerSpec]) -> str:
    contact = stack[0] if kind == "front" else stack[-1]
    work_function = contact.params.get("work_function")
    measured = ev(work_function) if work_function is not None else None
    if kind == "back":
        fi = measured if measured is not None else SCAPS_CONTACT_DEFAULTS["back_fi_m"]
        sn = SCAPS_CONTACT_DEFAULTS["back_sn"]
        sp = SCAPS_CONTACT_DEFAULTS["back_sp"]
        optical, filterfile = "reflection", "mirror.ftr"
    else:
        fi = measured if measured is not None else SCAPS_CONTACT_DEFAULTS["front_fi_m"]
        sn = SCAPS_CONTACT_DEFAULTS["front_sn"]
        sp = SCAPS_CONTACT_DEFAULTS["front_sp"]
        optical, filterfile = "transmission", "0loss.ftr"
    return f"""{kind} contact

flatband : 0
recalculate : 0
Fi_m :   {fi:.6f} [eV]
Sn :  {sn:.3e} [m/s]
Sp :  {sp:.3e} [m/s]
Tunneling to contact: 0
Relative electron mass :   1.0000e+00
Relative hole mass :   1.0000e+00
optical filter : {optical}
wavelength independent: 0
filterfile : {filterfile}
"""


def layer_block(layer: LayerSpec, name: str) -> str:
    sim = SCAPS_SIMULATION_DEFAULTS
    d = layer_value(layer, "thickness", thickness, "thickness")
    eg = layer_value(layer, "bandgap", ev, "bandgap")
    chi = layer_value(layer, "electron_affinity", ev, "electron_affinity")
    eps = layer_value(layer, "dielectric_constant", lambda r: float(r.value), "dielectric_constant")
    mu_n = layer_value(layer, "mobility_electron", mobility, "mobility_electron")
    mu_p = layer_value(layer, "mobility_hole", mobility, "mobility_hole")
    generic_mu = layer_value(layer, "mobility", mobility, None)
    if generic_mu is not None:
        if "mobility_electron" not in layer.params:
            mu_n = generic_mu
        if "mobility_hole" not in layer.params:
            mu_p = generic_mu
    na, nd = doping_values(layer)
    nc = sim_value(layer, "N_c", density, "Nc")
    nv = sim_value(layer, "N_v", density, "Nv")
    v_th_n = sim_value(layer, "v_th", velocity, "v_th_n")
    v_th_p = sim_value(layer, "v_th", velocity, "v_th_p")
    n_t = sim_value(layer, "N_t", density, "defect_density")
    sigma_n = sim_value(layer, "sigma_n", area, "defect_sigma")
    sigma_p = sim_value(layer, "sigma_p", area, "defect_sigma")
    generic_sigma = layer.params.get("sigma")
    if generic_sigma is not None:
        value = area(generic_sigma)
        if value is not None:
            if "sigma_n" not in layer.params:
                sigma_n = value
            if "sigma_p" not in layer.params:
                sigma_p = value
    return f"""layer

name : {name}
d : {d:.6e} [m]
Tunneling in layer: 0
Relative electron mass :\t{row7(1.0, "-", 1, 0)}
Relative hole mass :\t{row7(1.0, "-", 1, 0)}
composition grading :\t{row7(0.0, "-", 0, 1)}
v_th_n :\t{row7(v_th_n, "m/s")}
v_th_p :\t{row7(v_th_p, "m/s")}
eps :\t{row7(eps, "-")}
chi :\t{row7(chi, "eV")}
Eg :\t{row7(eg, "eV")}
Nc :\t{row7(nc, "/m^3")}
Nv :\t{row7(nv, "/m^3")}
mu_n :\t{row7(mu_n, "m^2/Vs")}
mu_p :\t{row7(mu_p, "m^2/Vs")}
K_rad :\t{row7(sim["K_rad"], "m^3/s", 1, 0)}
c_n_auger :\t{row7(sim["c_n_auger"], "m^6/s", 1, 0)}
c_p_auger :\t{row7(sim["c_p_auger"], "m^6/s", 1, 0)}
Na(uniform) :\t{row7(na, "/m^3", 0, 2)}
Nd(uniform) :\t{row7(nd, "/m^3", 0, 2)}
absorptionmodel pure A material (y=0) : from model
absorption model A, model : sqrt(hv-Eg) law
absorption model A, value of parameter 1 :   {sim["absorption_coefficient"]:.6e}
absorption model A, value of parameter 2 :   0.000000e+00

srhrecombination

type : neutral
energy distribution : single
Reference for defect energy :  2 ; 2 = above Ei
Ekar :  0.0500 [eV]
Nt(uniform) :\t{row7(n_t, "/m^3", 0, 2)}
profile : homogenous
Lkar : 1.000e+00 [m]
Nleft : {n_t:.3e} [/m^3]
Nright : {n_t:.3e} [/m^3]
leveltype : single
sigma_n : {sigma_n:.3e}\t[m^2]
sigma_p : {sigma_p:.3e}\t[m^2]
Et :   {sim["defect_energy"]:.3f}\t[eV]
"""


def interface_block(left: str, right: str, spec: InterfaceSpec | None = None) -> str:
    d = SCAPS_INTERFACE_DEFAULTS
    params = spec.params if spec is not None else {}
    generic = area(params["sigma"]) if "sigma" in params else None
    sigma_n = area(params["sigma_n"]) if "sigma_n" in params else generic
    sigma_p = area(params["sigma_p"]) if "sigma_p" in params else generic
    sigma_n = d["sigma"] if sigma_n is None else sigma_n
    sigma_p = d["sigma"] if sigma_p is None else sigma_p
    n_it = params.get("N_it")
    defect_density = n_it.si_base_value if n_it is not None and n_it.si_base_value is not None else None
    if defect_density is None:
        defect_density = d["defect_density"]
    return f"""interface properties

interfacename : {left} / {right}
Intraband tunneling : 0
Relative electron mass :  1.00
Relative hole mass :  1.00

interface recombination

type : neutral
sigma_nleft : {sigma_n:.3e} [m^2]
sigma_nright : {sigma_n:.3e} [m^2]
sigma_pleft : {sigma_p:.3e} [m^2]
sigma_pright : {sigma_p:.3e} [m^2]
Tunneling to trap: 0
Relative electron mass :  1.00
Relative hole mass :  1.00
energy distribution : single
Reference for defect energy :  3 ; 3 = above highest EV
Et :  {d["defect_energy"]:.2f} [eV]
Ekar :  {d["characteristic_energy"]:.2f} [eV]
N : {defect_density:.3e} [/m^2]
"""


def action_block(temperature_k: float, spectrum: str) -> str:
    return f""">> begin of action list file

Temperature :   {temperature_k:.2f} K
Voltage :     0.0000 V
Frequency :   1.0000e+06 Hz
Number of points :   5
dark :  0
incident illumination specified
incident spectrum from file :{spectrum}
spectrum cut off :  0
short wavelength cut off :   200.00 nm
long wavelength cut off :   900.00 nm
neutral density :     0.0000
transmission :   100.0000 %
attenuation :   100.0000 %

pause :  0
IV_startV :    -0.5000 V
IV_stopV :     2.0000 V
IV_points :  100
IV_increment :     0.025000 V
IV_calculate :  1
stop after Voc :  1
CV_calculate :  0
QE_startlambda :   300.00 nm
QE_stoplambda :   900.00 nm
QE_points :  61
QE_increment :    10.00 nm
QE_calculate :  1

>> end of action list file
"""


__all__ = [
    "action_block",
    "area",
    "contact_block",
    "density",
    "doping_values",
    "ev",
    "global_block",
    "interface_block",
    "layer_block",
    "layer_value",
    "mobility",
    "row7",
    "scaps_name",
    "sim_value",
    "thickness",
    "velocity",
]
