"""Five physics-consistency checks for compiled device scenarios.

The checker is read-only: it reports residuals and never clamps or fabricates a
value. Repairs are ranked separately by :mod:`superextract.domain.pv_repairs`.
"""

from __future__ import annotations

import math

from ..graph.contracts_v2 import DeviceScenario, LayerSpec, PhysicsResidual
from ..graph.model import MeasurementRecord
from .pv_metrics import (
    band_offsets,
    bandgap_ev,
    beer_lambert_max_jsc,
    current_density_a_m2,
    density_m3,
    diffusion_length,
    energy_ev,
    expected_efficiency,
    fraction,
    ideal_ff_bound,
    intrinsic_density,
    mobility_m2_vs,
    srh_lifetime,
    thickness_m,
    velocity_m_s,
    voltage_v,
)
from .pv_priors import PARAM_BOUNDS, jsc_sq_a_m2

_EFFICIENCY_TOLERANCE = 0.03
_ALIGNMENT_LIMIT_EV = 1.5
_LIFETIME_FACTOR = 30.0
_DIFFUSION_FRACTION = 0.1
_INVERSION_FIELDS = ("voc", "jsc", "fill_factor", "efficiency")


def _residual(
    check_id: str,
    severity: str,
    message: str,
    *refs: str,
    repairs: tuple[str, ...] = (),
) -> PhysicsResidual:
    return PhysicsResidual(
        check_id=check_id,
        severity=severity,
        message=message,
        involved_records=[ref for ref in refs if ref],
        suggested_repairs=list(repairs),
    )


def _ref(scenario: DeviceScenario, label: str, record: MeasurementRecord) -> str:
    return f"{scenario.scenario_id}:{label}:{record.node_id or 'record'}"


def _absorber(scenario: DeviceScenario) -> LayerSpec | None:
    absorbers = [layer for layer in scenario.layer_stack if layer.role == "ABSORBER"]
    if absorbers:
        return absorbers[0]
    candidates: list[tuple[float, LayerSpec]] = []
    for layer in scenario.layer_stack:
        record = layer.params.get("bandgap")
        if record is None:
            continue
        gap = bandgap_ev(record)
        if gap is not None and 0.5 <= gap <= 2.5:
            candidates.append((gap, layer))
    return min(candidates, key=lambda item: item[0])[1] if candidates else None


def _collapsed_exponent(record: MeasurementRecord) -> bool:
    text = str(record.value)
    if text.endswith(".0"):
        text = text[:-2]
    return text.isdigit() and text.startswith("10") and 4 <= len(text) <= 5


def _check_ranges(scenario: DeviceScenario) -> list[PhysicsResidual]:
    residuals: list[PhysicsResidual] = []
    if not scenario.layer_stack:
        residuals.append(
            _residual("empty_stack", "error", "Scenario has no physical layers; a device stack is required.")
        )
    for layer in scenario.layer_stack:
        thickness = layer.params.get("thickness")
        if thickness is not None:
            value = thickness_m(thickness)
            ref = _ref(scenario, f"{layer.name}:thickness", thickness)
            if value is None:
                residuals.append(
                    _residual(
                        "thickness_unreadable",
                        "warning",
                        f"Layer {layer.name!r} thickness {thickness.raw!r} cannot be converted to metres.",
                        ref,
                    )
                )
            elif value <= 0.0:
                residuals.append(
                    _residual(
                        "thickness_nonpositive",
                        "error",
                        f"Layer {layer.name!r} thickness must be positive, got {value:g} m.",
                        ref,
                        repairs=("abs(thickness)",),
                    )
                )
            elif not PARAM_BOUNDS["thickness"][0] <= value <= PARAM_BOUNDS["thickness"][1]:
                residuals.append(
                    _residual(
                        "thickness_implausible",
                        "warning",
                        f"Layer {layer.name!r} thickness {value:g} m is outside the broad physical range.",
                        ref,
                    )
                )
        bandgap = layer.params.get("bandgap")
        if bandgap is not None:
            value = bandgap_ev(bandgap)
            ref = _ref(scenario, f"{layer.name}:bandgap", bandgap)
            if value is None:
                residuals.append(
                    _residual(
                        "bandgap_unreadable",
                        "warning",
                        f"Layer {layer.name!r} bandgap {bandgap.raw!r} cannot be converted to eV.",
                        ref,
                    )
                )
            elif value <= 0.0:
                residuals.append(
                    _residual(
                        "bandgap_nonpositive",
                        "error",
                        f"Layer {layer.name!r} bandgap must be positive, got {value:g} eV.",
                        ref,
                        repairs=("abs(bandgap)",),
                    )
                )
            elif not PARAM_BOUNDS["bandgap"][0] <= value <= PARAM_BOUNDS["bandgap"][1]:
                residuals.append(
                    _residual(
                        "bandgap_implausible",
                        "warning",
                        f"Layer {layer.name!r} bandgap {value:g} eV is outside the broad physical range.",
                        ref,
                    )
                )
        for key, label in (
            ("dielectric_constant", "dielectric constant"),
            ("mobility_electron", "electron mobility"),
            ("mobility_hole", "hole mobility"),
            ("mobility", "carrier mobility"),
        ):
            record = layer.params.get(key)
            if record is None:
                continue
            value = float(record.value) if key == "dielectric_constant" else mobility_m2_vs(record)
            ref = _ref(scenario, f"{layer.name}:{key}", record)
            if value is None:
                residuals.append(
                    _residual(
                        f"{key}_unreadable",
                        "warning",
                        f"Layer {layer.name!r} {label} {record.raw!r} cannot be normalized.",
                        ref,
                    )
                )
            elif value <= 0.0:
                residuals.append(
                    _residual(
                        f"{key}_nonpositive",
                        "error",
                        f"Layer {layer.name!r} {label} must be positive, got {value:g}.",
                        ref,
                        repairs=(f"abs({key})",),
                    )
                )
        for key, label in (
            ("doping", "doping"),
            ("doping_acceptor", "acceptor doping"),
            ("doping_donor", "donor doping"),
            ("N_c", "conduction-band density of states"),
            ("N_v", "valence-band density of states"),
            ("N_t", "trap density"),
        ):
            record = layer.params.get(key)
            if record is None:
                continue
            value = density_m3(record)
            ref = _ref(scenario, f"{layer.name}:{key}", record)
            if value is None:
                residuals.append(
                    _residual(
                        f"{key}_unreadable",
                        "warning",
                        f"Layer {layer.name!r} {label} {record.raw!r} cannot be normalized.",
                        ref,
                    )
                )
            elif value < 0.0:
                residuals.append(
                    _residual(
                        f"{key}_negative",
                        "error",
                        f"Layer {layer.name!r} {label} cannot be negative, got {value:g} m^-3.",
                        ref,
                        repairs=(f"abs({key})",),
                    )
                )
            elif _collapsed_exponent(record):
                residuals.append(
                    _residual(
                        f"{key}_exponent_collapse",
                        "warning",
                        f"Layer {layer.name!r} {label} {record.raw!r} looks like a "
                        f"collapsed exponent (10^n written as digits).",
                        ref,
                        repairs=(f"fix_exponent({key})",),
                    )
                )
        for key, label in (("sigma", "capture cross-section"), ("sigma_n", "electron capture cross-section"), ("sigma_p", "hole capture cross-section")):
            record = layer.params.get(key)
            if record is None:
                continue
            value = record.si_base_value
            ref = _ref(scenario, f"{layer.name}:{key}", record)
            if value is None or not PARAM_BOUNDS["sigma"][0] <= float(value) <= PARAM_BOUNDS["sigma"][1]:
                residuals.append(
                    _residual(
                        f"{key}_implausible",
                        "warning",
                        f"Layer {layer.name!r} {label} {record.raw!r} is outside the physical range.",
                        ref,
                    )
                )
    return residuals


def _check_output_identity(scenario: DeviceScenario) -> list[PhysicsResidual]:
    residuals: list[PhysicsResidual] = []
    outputs = scenario.reported_outputs
    for key in _INVERSION_FIELDS:
        if key not in outputs:
            continue
        record = outputs[key]
        value = {
            "voc": voltage_v,
            "jsc": current_density_a_m2,
            "fill_factor": fraction,
            "efficiency": fraction,
        }[key](record)
        if value is None:
            residuals.append(
                _residual(
                    f"{key}_unreadable",
                    "warning",
                    f"Reported {key} {record.raw!r} cannot be normalized.",
                    _ref(scenario, f"output:{key}", record),
                )
            )
    voc = voltage_v(outputs["voc"]) if "voc" in outputs else None
    jsc = current_density_a_m2(outputs["jsc"]) if "jsc" in outputs else None
    ff = fraction(outputs["fill_factor"]) if "fill_factor" in outputs else None
    eta = fraction(outputs["efficiency"]) if "efficiency" in outputs else None
    if voc is not None and voc <= 0.0:
        residuals.append(
            _residual(
                "voc_nonpositive",
                "error",
                f"Reported open-circuit voltage must be positive, got {voc:g} V.",
                _ref(scenario, "output:voc", outputs["voc"]),
            )
        )
    if jsc is not None and jsc <= 0.0:
        residuals.append(
            _residual(
                "jsc_nonpositive",
                "error",
                f"Reported current density must be positive, got {jsc:g} A/m^2.",
                _ref(scenario, "output:jsc", outputs["jsc"]),
            )
        )
    if ff is not None and not 0.0 < ff <= 1.0:
        residuals.append(
            _residual(
                "fill_factor_out_of_range",
                "error",
                f"Reported fill factor {ff:.4g} is outside (0, 1] as a fraction.",
                _ref(scenario, "output:fill_factor", outputs["fill_factor"]),
            )
        )
    if eta is not None and not 0.0 <= eta <= 1.0:
        residuals.append(
            _residual(
                "efficiency_out_of_range",
                "error",
                f"Reported conversion efficiency {eta:.4g} is outside [0, 1] as a fraction.",
                _ref(scenario, "output:efficiency", outputs["efficiency"]),
            )
        )
    if None in (voc, jsc, ff, eta) or min(voc, jsc, ff, eta) <= 0.0:
        return residuals
    expected = expected_efficiency(voc, jsc, ff)
    relative = abs(eta - expected) / max(eta, 1e-9)
    if relative > _EFFICIENCY_TOLERANCE:
        residuals.append(
            _residual(
                "efficiency_inconsistent_with_jv",
                "warning",
                f"Reported efficiency {eta:.3f} differs from Voc*Jsc*FF/1000 = "
                f"{expected:.3f} by {relative:.0%}.",
                *[_ref(scenario, f"output:{key}", outputs[key]) for key in _INVERSION_FIELDS],
                repairs=("propose_single_edit_repairs",),
            )
        )
    return residuals


def _check_voc_and_photon_limit(scenario: DeviceScenario) -> list[PhysicsResidual]:
    residuals: list[PhysicsResidual] = []
    outputs = scenario.reported_outputs
    layer = _absorber(scenario)
    gap = None
    if layer is not None and "bandgap" in layer.params:
        gap = bandgap_ev(layer.params["bandgap"])
    if gap is None:
        return residuals
    voc = voltage_v(outputs["voc"]) if "voc" in outputs else None
    if voc is not None and voc > gap + 0.05:
        residuals.append(
            _residual(
                "voc_above_bandgap",
                "error",
                f"Reported Voc {voc:.3f} V exceeds the absorber bandgap {gap:.3f} eV.",
                _ref(scenario, "output:voc", outputs["voc"]),
                repairs=("convert(mV->V)", "propose_single_edit_repairs"),
            )
        )
    jsc = current_density_a_m2(outputs["jsc"]) if "jsc" in outputs else None
    if jsc is not None and jsc > jsc_sq_a_m2(gap) * 1.05:
        residuals.append(
            _residual(
                "jsc_above_photon_limit",
                "warning",
                f"Reported Jsc {jsc:.1f} A/m^2 exceeds the AM1.5G photon-current "
                f"bound {jsc_sq_a_m2(gap):.1f} A/m^2 for a {gap:.2f} eV absorber.",
                _ref(scenario, "output:jsc", outputs["jsc"]),
            )
        )
    return residuals


def _check_fill_factor_bound(scenario: DeviceScenario) -> list[PhysicsResidual]:
    outputs = scenario.reported_outputs
    if "voc" not in outputs or "fill_factor" not in outputs:
        return []
    voc = voltage_v(outputs["voc"])
    ff = fraction(outputs["fill_factor"])
    if voc is None or ff is None or voc <= 0.0:
        return []
    bound = ideal_ff_bound(voc)
    if ff > bound + 0.02:
        return [
            _residual(
                "fill_factor_above_ideal_bound",
                "warning",
                f"Reported fill factor {ff:.3f} exceeds Green's ideal single-diode "
                f"bound {bound:.3f} at Voc={voc:.3f} V.",
                _ref(scenario, "output:voc", outputs["voc"]),
                _ref(scenario, "output:fill_factor", outputs["fill_factor"]),
                repairs=("propose_single_edit_repairs",),
            )
        ]
    return []


def _check_beer_lambert(scenario: DeviceScenario) -> list[PhysicsResidual]:
    outputs = scenario.reported_outputs
    layer = _absorber(scenario)
    if layer is None or "jsc" not in outputs:
        return []
    gap_rec = layer.params.get("bandgap")
    thickness_rec = layer.params.get("thickness")
    if gap_rec is None or thickness_rec is None:
        return []
    gap = bandgap_ev(gap_rec)
    thickness = thickness_m(thickness_rec)
    jsc = current_density_a_m2(outputs["jsc"])
    if gap is None or thickness is None or jsc is None or thickness <= 0.0:
        return []
    limit = beer_lambert_max_jsc(gap, thickness)
    if jsc > limit * 1.25:
        return [
            _residual(
                "jsc_above_beer_lambert_limit",
                "warning",
                f"Reported Jsc {jsc:.1f} A/m^2 exceeds the Beer-Lambert absorption "
                f"limit {limit:.1f} A/m^2 for d={thickness * 1e9:.0f} nm at {gap:.2f} eV.",
                _ref(scenario, "output:jsc", outputs["jsc"]),
                _ref(scenario, f"{layer.name}:thickness", thickness_rec),
                repairs=("propose_single_edit_repairs",),
            )
        ]
    return []


def _check_alignment(scenario: DeviceScenario) -> list[PhysicsResidual]:
    residuals: list[PhysicsResidual] = []
    for left, right in zip(scenario.layer_stack, scenario.layer_stack[1:]):
        lchi, leg = left.params.get("electron_affinity"), left.params.get("bandgap")
        rchi, reg = right.params.get("electron_affinity"), right.params.get("bandgap")
        if not all((lchi, leg, rchi, reg)):
            continue
        left_chi, right_chi = energy_ev(lchi), energy_ev(rchi)
        left_gap, right_gap = bandgap_ev(leg), bandgap_ev(reg)
        if None in (left_chi, right_chi, left_gap, right_gap):
            continue
        d_ec, d_ev = band_offsets(left_chi, left_gap, right_chi, right_gap)
        if abs(d_ec) <= _ALIGNMENT_LIMIT_EV and abs(d_ev) <= _ALIGNMENT_LIMIT_EV:
            continue
        residuals.append(
            _residual(
                "anderson_alignment_implausible",
                "warning",
                f"Anderson offsets at {left.name!r}/{right.name!r} are "
                f"dEc={d_ec:.2f} eV and dEv={d_ev:.2f} eV; one exceeds "
                f"{_ALIGNMENT_LIMIT_EV:.1f} eV.",
                _ref(scenario, f"{left.name}:electron_affinity", lchi),
                _ref(scenario, f"{right.name}:electron_affinity", rchi),
                repairs=("propose_single_edit_repairs",),
            )
        )
    return residuals


def _check_srh(scenario: DeviceScenario) -> list[PhysicsResidual]:
    residuals: list[PhysicsResidual] = []
    for layer in scenario.layer_stack:
        sigma = layer.params.get("sigma_n") or layer.params.get("sigma_p") or layer.params.get("sigma")
        n_t = layer.params.get("N_t")
        v_th_rec = layer.params.get("v_th")
        tau_rec = layer.params.get("lifetime")
        v_th = velocity_m_s(v_th_rec) if v_th_rec is not None else 1e5
        sigma_value = sigma.si_base_value if sigma is not None else None
        n_t_value = density_m3(n_t) if n_t is not None else None
        implied: float | None = None
        if sigma_value is not None and n_t_value and n_t_value > 0.0 and v_th is not None:
            implied = srh_lifetime(float(sigma_value), n_t_value, v_th)
            if implied is not None and tau_rec is not None:
                measured = tau_rec.si_base_value
                if measured is not None and measured > 0.0:
                    ratio = max(implied, float(measured)) / max(min(implied, float(measured)), 1e-30)
                    if ratio > _LIFETIME_FACTOR:
                        residuals.append(
                            _residual(
                                "srh_lifetime_inconsistent",
                                "warning",
                                f"Layer {layer.name!r} measured lifetime {float(measured):.3g} s "
                                f"differs from 1/(sigma*v_th*Nt) = {implied:.3g} s by "
                                f"{ratio:.0f}x.",
                                _ref(scenario, f"{layer.name}:lifetime", tau_rec),
                                _ref(scenario, f"{layer.name}:N_t", n_t),
                                repairs=("propose_single_edit_repairs",),
                            )
                        )
        if layer.role == "ABSORBER":
            # Fall back to the SRH-implied lifetime when the paper reports
            # sigma, Nt, and v_th but no explicit lifetime.
            tau = tau_rec.si_base_value if tau_rec is not None else implied
            mu_rec = layer.params.get("mobility_electron") or layer.params.get("mobility")
            thickness_rec = layer.params.get("thickness")
            if tau is not None and mu_rec is not None and thickness_rec is not None:
                mu = mobility_m2_vs(mu_rec)
                thickness = thickness_m(thickness_rec)
                if mu is not None and thickness is not None and mu > 0.0 and tau > 0.0:
                    length = diffusion_length(mu, float(tau))
                    if 0.0 < length < thickness * _DIFFUSION_FRACTION:
                        source = "measured" if tau_rec is not None else "SRH-implied"
                        residuals.append(
                            _residual(
                                "diffusion_length_below_thickness",
                                "warning",
                                f"Layer {layer.name!r} {source} diffusion length "
                                f"{length * 1e9:.0f} nm is below 10% of its "
                                f"{thickness * 1e9:.0f} nm thickness.",
                                _ref(scenario, f"{layer.name}:lifetime", tau_rec or sigma),
                                _ref(scenario, f"{layer.name}:mobility", mu_rec),
                                repairs=("propose_single_edit_repairs",),
                            )
                        )
        n_c, n_v = layer.params.get("N_c"), layer.params.get("N_v")
        nd_rec = layer.params.get("doping_donor")
        na_rec = layer.params.get("doping_acceptor")
        gen_rec = layer.params.get("doping")
        nd_val = density_m3(nd_rec) if nd_rec is not None else None
        na_val = density_m3(na_rec) if na_rec is not None else None
        gen_val = density_m3(gen_rec) if gen_rec is not None else None
        doping_checks: list[tuple[str, MeasurementRecord, float, str, MeasurementRecord, float]] = []
        if n_c is not None and nd_rec is not None and nd_val and nd_val > 0.0:
            nc_val = density_m3(n_c)
            if nc_val and nd_val > nc_val:
                doping_checks.append(("doping_donor", nd_rec, nd_val, "Nc", n_c, nc_val))
        if n_v is not None and na_rec is not None and na_val and na_val > 0.0:
            nv_val = density_m3(n_v)
            if nv_val and na_val > nv_val:
                doping_checks.append(("doping_acceptor", na_rec, na_val, "Nv", n_v, nv_val))
        if not (nd_val and nd_val > 0.0) and not (na_val and na_val > 0.0) and gen_rec is not None and gen_val and gen_val > 0.0:
            dos_rec = n_c or n_v
            dos_label = "Nc" if n_c is not None else "Nv"
            dos_val = density_m3(dos_rec) if dos_rec is not None else None
            if dos_rec is not None and dos_val and gen_val > dos_val:
                doping_checks.append(("doping", gen_rec, gen_val, dos_label, dos_rec, dos_val))
        for d_key, d_rec, d_val, dos_label, dos_rec, dos_val in doping_checks:
            residuals.append(
                _residual(
                    "degenerate_doping",
                    "warning",
                    f"Layer {layer.name!r} doping {d_val:.3g} m^-3 exceeds "
                    f"{dos_label} {dos_val:.3g} m^-3; the non-degenerate approximation fails.",
                    _ref(scenario, f"{layer.name}:{dos_label if dos_label == 'Nc' else 'N_v'}", dos_rec),
                    _ref(scenario, f"{layer.name}:{d_key}", d_rec),
                )
            )
        if n_c is not None and n_v is not None:
            gap_rec = layer.params.get("bandgap")
            gap = bandgap_ev(gap_rec) if gap_rec is not None else None
            nc_value, nv_value = density_m3(n_c), density_m3(n_v)
            if gap is not None and nc_value and nv_value:
                n_i = intrinsic_density(nc_value, nv_value, gap)
                if n_i > 0.0 and not math.isfinite(n_i):
                    residuals.append(
                        _residual(
                            "intrinsic_density_overflow",
                            "warning",
                            f"Layer {layer.name!r} Nc*Nv*exp(-Eg/2kT) is not finite.",
                            _ref(scenario, f"{layer.name}:N_c", n_c),
                        )
                    )
    return residuals


def check_scenario(scenario: DeviceScenario) -> list[PhysicsResidual]:
    """Return all physics-consistency findings for one device scenario."""
    return [
        *_check_ranges(scenario),
        *_check_output_identity(scenario),
        *_check_voc_and_photon_limit(scenario),
        *_check_fill_factor_bound(scenario),
        *_check_beer_lambert(scenario),
        *_check_alignment(scenario),
        *_check_srh(scenario),
    ]


__all__ = ["check_scenario"]
