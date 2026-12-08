"""Fast 1D steady-state Poisson + Scharfetter-Gummel drift-diffusion solar-cell PDE solver.

Pure Python stdlib (``math`` only — zero eager heavy dependencies, ``< 50 ms`` per cell).
Solves coupled 1D electrostatics and electron/hole continuity across a compiled
:class:`DeviceScenario` layer stack using exact Bernoulli functions and ``O(N)``
Thomas tridiagonal elimination to extract physical J-V curves and ``Voc, Jsc, FF, eta``.
"""

from __future__ import annotations

import math
from typing import Any

from ..graph.contracts_v2 import DeviceScenario
from .pv_priors import jsc_sq_a_m2
from .scaps_templates import (
    doping_values,
    ev,
    mobility,
    thickness,
)

_Q_E = 1.602176634e-19
_K_B = 1.380649e-23
_EPS_0 = 8.8541878128e-12


def _bernoulli(x: float) -> float:
    """Numerically stable Bernoulli function ``B(x) = x / (exp(x) - 1)``."""
    if abs(x) < 1e-6:
        return 1.0 - 0.5 * x + (x * x) / 12.0 - (x ** 4) / 720.0
    if x > 70.0:
        return 0.0
    if x < -70.0:
        return -x
    return x / math.expm1(x)


def _solve_tridiag(
    a: list[float],
    b: list[float],
    c: list[float],
    d: list[float],
) -> list[float]:
    """O(N) Thomas algorithm for a strictly/weakly diagonally dominant tridiagonal system."""
    n = len(d)
    if n == 0:
        return []
    cp = [0.0] * n
    dp = [0.0] * n
    b0 = b[0] if abs(b[0]) > 1e-30 else 1e-30
    cp[0] = c[0] / b0
    dp[0] = d[0] / b0
    for i in range(1, n):
        denom = b[i] - a[i] * cp[i - 1]
        if abs(denom) < 1e-30:
            denom = 1e-30 if denom >= 0.0 else -1e-30
        cp[i] = c[i] / denom
        dp[i] = (d[i] - a[i] * dp[i - 1]) / denom
    x = [0.0] * n
    x[-1] = dp[-1]
    for i in range(n - 2, -1, -1):
        x[i] = dp[i] - cp[i] * x[i + 1]
    return x


def _extract_stack_params(scenario: DeviceScenario) -> dict[str, Any]:
    """Map compiled DeviceScenario layers into effective 1D p-i-n / n-i-p parameters."""
    absorber = next((l for l in scenario.layer_stack if l.role == "ABSORBER"), None)
    etl = next((l for l in scenario.layer_stack if l.role == "ETL"), None)
    htl = next((l for l in scenario.layer_stack if l.role == "HTL"), None)

    eg_abs = (ev(absorber.params["bandgap"]) if absorber and "bandgap" in absorber.params else None) or 1.55
    d_abs = (thickness(absorber.params["thickness"]) if absorber and "thickness" in absorber.params else None) or 500e-9
    d_abs = max(50e-9, min(5e-4, d_abs))
    eps_abs = (
        float(absorber.params["dielectric_constant"].si_base_value or absorber.params["dielectric_constant"].value)
        if (absorber and "dielectric_constant" in absorber.params)
        else 10.0
    )

    mu_n = ((mobility(absorber.params["mobility_electron"]) if absorber and "mobility_electron" in absorber.params else None) or 20.0) * 1e-4
    mu_p = ((mobility(absorber.params["mobility_hole"]) if absorber and "mobility_hole" in absorber.params else None) or 20.0) * 1e-4
    mu_n = max(1e-7, min(1.0, mu_n))
    mu_p = max(1e-7, min(1.0, mu_p))

    na_htl = 1e24
    if htl:
        na_cm3, nd_cm3 = doping_values(htl)
        if na_cm3 > 0.0 or nd_cm3 > 0.0:
            na_htl = max(1e20, min(1e26, max(na_cm3, nd_cm3) * 1e6))
    nd_etl = 1e24
    if etl:
        na_cm3, nd_cm3 = doping_values(etl)
        if na_cm3 > 0.0 or nd_cm3 > 0.0:
            nd_etl = max(1e20, min(1e26, max(na_cm3, nd_cm3) * 1e6))
    na_abs = 1e21
    if absorber:
        na_cm3, nd_cm3 = doping_values(absorber)
        if na_cm3 > 0.0 or nd_cm3 > 0.0:
            na_abs = max(1e19, min(1e24, max(na_cm3, nd_cm3) * 1e6))

    # Effective lifetime from interface/bulk trap density if present, else realistic PV tau
    tau_srh = 1.5e-6
    for iface in scenario.interfaces:
        if "N_it" in iface.params:
            n_it = max(1e12, float(iface.params["N_it"].si_base_value or iface.params["N_it"].value))
            if n_it > 1e18:
                tau_srh = min(tau_srh, 1e-7)
            elif n_it > 1e16:
                tau_srh = min(tau_srh, 4e-7)

    return {
        "eg": max(0.5, min(3.5, eg_abs)),
        "d_abs": d_abs,
        "d_etl": max(20e-9, min(200e-9, (thickness(etl.params["thickness"]) if etl and "thickness" in etl.params else None) or 40e-9)),
        "d_htl": max(20e-9, min(300e-9, (thickness(htl.params["thickness"]) if htl and "thickness" in htl.params else None) or 100e-9)),
        "eps_rel": max(2.0, min(50.0, eps_abs)),
        "mu_n": mu_n,
        "mu_p": mu_p,
        "na_htl": na_htl,
        "nd_etl": nd_etl,
        "na_abs": na_abs,
        "tau_srh": tau_srh,
    }


def solve_pv_drift_diffusion_1d(
    scenario: DeviceScenario,
    *,
    temperature_k: float = 300.0,
    n_nodes: int = 90,
    v_steps: int = 25,
) -> dict[str, Any]:
    """Solve 1D coupled Poisson + Scharfetter-Gummel continuity equations for a PV cell.

    Returns ``voc`` (V), ``jsc`` (A/m^2), ``fill_factor`` (0..1), ``efficiency`` (0..1),
    ``jv_curve``, ``max_residual``, and ``engine="scharfetter-gummel-1d"``.
    """
    p = _extract_stack_params(scenario)
    vt = (_K_B * temperature_k) / _Q_E
    eg = p["eg"]
    nc = 2.5e25
    nv = 2.5e25
    ni = math.sqrt(nc * nv) * math.exp(-eg / (2.0 * vt))
    ni = max(ni, 1e6)

    d_n = p["d_etl"]
    d_i = p["d_abs"]
    d_p = p["d_htl"]
    total_len = d_n + d_i + d_p
    n_pts = max(30, int(n_nodes))
    dx = total_len / (n_pts - 1)
    xs = [i * dx for i in range(n_pts)]

    # Net doping profile N_d - N_a (m^-3) and Beer-Lambert AM1.5G generation profile
    j_ph_sq = jsc_sq_a_m2(eg) * 0.94  # 6% optical reflection/parasitic loss
    alpha = 4.0e6  # m^-1 effective above-bandgap absorption
    net_dop = [0.0] * n_pts
    gen = [0.0] * n_pts
    abs_norm = max(1e-12, 1.0 - math.exp(-alpha * d_i))
    g_pref = (j_ph_sq / _Q_E) * alpha / abs_norm

    for i, x in enumerate(xs):
        if x < d_n:
            net_dop[i] = p["nd_etl"]
            gen[i] = 0.0
        elif x <= d_n + d_i:
            net_dop[i] = -p["na_abs"]
            gen[i] = g_pref * math.exp(-alpha * (x - d_n))
        else:
            net_dop[i] = -p["na_htl"]
            gen[i] = 0.0

    # Boundary equilibrium carrier concentrations (ohmic contacts)
    nd0 = max(p["nd_etl"], ni)
    na_l = max(p["na_htl"], ni)
    psi_left = vt * math.asinh(nd0 / (2.0 * ni))
    psi_right = -vt * math.asinh(na_l / (2.0 * ni))
    v_bi = psi_left - psi_right

    n_left = 0.5 * (nd0 + math.sqrt(nd0 * nd0 + 4.0 * ni * ni))
    p_left = (ni * ni) / n_left
    p_right = 0.5 * (na_l + math.sqrt(na_l * na_l + 4.0 * ni * ni))
    n_right = (ni * ni) / p_right

    eps_abs = _EPS_0 * p["eps_rel"]
    dx2 = dx * dx
    dn = p["mu_n"] * vt
    dp = p["mu_p"] * vt
    tau_n = p["tau_srh"]
    tau_p = p["tau_srh"]
    b_rad = 1e-16  # m^3/s radiative coefficient

    # Initialize equilibrium potential via nonlinear Boltzmann Poisson (V=0, G=0)
    psi = [psi_left + (psi_right - psi_left) * (x / total_len) for x in xs]
    for _eq in range(20):
        a_p = [0.0] * n_pts
        b_p = [1.0] * n_pts
        c_p = [0.0] * n_pts
        d_p = [0.0] * n_pts
        for i in range(1, n_pts - 1):
            u_loc = max(-40.0, min(40.0, psi[i] / vt))
            n_eq = ni * math.exp(u_loc)
            p_eq = ni * math.exp(-u_loc)
            rho = _Q_E * (p_eq - n_eq + net_dop[i])
            drho = -(_Q_E / vt) * (n_eq + p_eq)
            a_p[i] = eps_abs / dx2
            c_p[i] = eps_abs / dx2
            b_p[i] = -2.0 * eps_abs / dx2 + drho
            lap = eps_abs * (psi[i + 1] - 2.0 * psi[i] + psi[i - 1]) / dx2
            d_p[i] = -(lap + rho)
        dpsi = _solve_tridiag(a_p, b_p, c_p, d_p)
        max_dp = 0.0
        for i in range(1, n_pts - 1):
            step = max(-0.08, min(0.08, dpsi[i]))
            psi[i] += step
            max_dp = max(max_dp, abs(step))
        if max_dp < 1e-7:
            break

    n_conc = [ni * math.exp(max(-40.0, min(40.0, p_v / vt))) for p_v in psi]
    p_conc = [ni * math.exp(max(-40.0, min(40.0, -p_v / vt))) for p_v in psi]
    n_conc[0], p_conc[0] = n_left, p_left
    n_conc[-1], p_conc[-1] = n_right, p_right

    def _solve_bias(v_app: float) -> tuple[float, float]:
        nonlocal psi, n_conc, p_conc
        # Set contact Dirichlet potential: left cathode = psi_left, right anode = psi_right + v_app
        psi[0] = psi_left
        psi[-1] = psi_right + v_app
        n_conc[0], p_conc[0] = n_left, p_left
        n_conc[-1], p_conc[-1] = n_right, p_right

        max_res = 0.0
        for _gummel in range(25):
            # 1. Nonlinear Gummel-Bank-Rose Newton-Poisson step
            psi_base = list(psi)
            for _newt in range(10):
                a_p = [0.0] * n_pts
                b_p = [1.0] * n_pts
                c_p = [0.0] * n_pts
                d_p = [0.0] * n_pts
                for i in range(1, n_pts - 1):
                    du = max(-25.0, min(25.0, (psi[i] - psi_base[i]) / vt))
                    n_loc = n_conc[i] * math.exp(du)
                    p_loc = p_conc[i] * math.exp(-du)
                    rho = _Q_E * (p_loc - n_loc + net_dop[i])
                    drho_dpsi = -(_Q_E / vt) * (n_loc + p_loc)
                    a_p[i] = eps_abs / dx2
                    c_p[i] = eps_abs / dx2
                    b_p[i] = -2.0 * eps_abs / dx2 + drho_dpsi
                    lap = eps_abs * (psi[i + 1] - 2.0 * psi[i] + psi[i - 1]) / dx2
                    d_p[i] = -(lap + rho)
                dpsi = _solve_tridiag(a_p, b_p, c_p, d_p)
                max_dp = 0.0
                for i in range(1, n_pts - 1):
                    step = max(-0.08, min(0.08, dpsi[i]))
                    psi[i] += step
                    max_dp = max(max_dp, abs(step))
                if max_dp < 1e-6:
                    break

            # 2. Scharfetter-Gummel electron continuity: -dJn/dx = q (G - R)
            a_n = [0.0] * n_pts
            b_n = [1.0] * n_pts
            c_n = [0.0] * n_pts
            d_n_rhs = [n_left] + [0.0] * (n_pts - 2) + [n_right]

            # 3. Scharfetter-Gummel hole continuity: dJp/dx = q (G - R)
            a_h = [0.0] * n_pts
            b_h = [1.0] * n_pts
            c_h = [0.0] * n_pts
            d_h_rhs = [p_left] + [0.0] * (n_pts - 2) + [p_right]

            for i in range(1, n_pts - 1):
                u_l = (psi[i] - psi[i - 1]) / vt
                u_r = (psi[i + 1] - psi[i]) / vt

                # Electron SG fluxes
                bn_l_p = _bernoulli(u_l)
                bn_l_m = _bernoulli(-u_l)
                bn_r_p = _bernoulli(u_r)
                bn_r_m = _bernoulli(-u_r)

                # Linearized SRH + radiative recombination R_i
                ni2 = ni * ni
                denom_srh = tau_p * (n_conc[i] + ni) + tau_n * (p_conc[i] + ni)
                inv_tau_eff_n = (1.0 / max(denom_srh / max(p_conc[i], ni), 1e-12)) + b_rad * p_conc[i]
                inv_tau_eff_p = (1.0 / max(denom_srh / max(n_conc[i], ni), 1e-12)) + b_rad * n_conc[i]

                coeff_n = dn / dx2
                a_n[i] = coeff_n * bn_l_m
                c_n[i] = coeff_n * bn_r_p
                b_n[i] = -(coeff_n * (bn_l_p + bn_r_m) + inv_tau_eff_n)
                d_n_rhs[i] = -(gen[i] + inv_tau_eff_n * (ni2 / max(p_conc[i], 1.0)))

                coeff_p = dp / dx2
                a_h[i] = coeff_p * bn_l_p
                c_h[i] = coeff_p * bn_r_m
                b_h[i] = -(coeff_p * (bn_l_m + bn_r_p) + inv_tau_eff_p)
                d_h_rhs[i] = -(gen[i] + inv_tau_eff_p * (ni2 / max(n_conc[i], 1.0)))

            n_new = [max(1.0, v) for v in _solve_tridiag(a_n, b_n, c_n, d_n_rhs)]
            p_new = [max(1.0, v) for v in _solve_tridiag(a_h, b_h, c_h, d_h_rhs)]
            max_rel = max(
                max(abs(nn - no) / max(no, 1e10) for nn, no in zip(n_new, n_conc)),
                max(abs(pn - po) / max(po, 1e10) for pn, po in zip(p_new, p_conc)),
            )
            n_conc = n_new
            p_conc = p_new
            max_res = max_rel
            if max_rel < 1e-4:
                break

        # Compute total terminal current density J (A/m^2) averaged across active absorber
        # Note: J_pv > 0 at V=0 under illumination; forward bias injection is negative.
        mid_lo = max(1, int(0.35 * n_pts))
        mid_hi = min(n_pts - 2, int(0.65 * n_pts))
        j_sum = 0.0
        for m_i in range(mid_lo, mid_hi + 1):
            u_m = (psi[m_i + 1] - psi[m_i]) / vt
            jn_m = (_Q_E * dn / dx) * (n_conc[m_i + 1] * _bernoulli(u_m) - n_conc[m_i] * _bernoulli(-u_m))
            jp_m = -(_Q_E * dp / dx) * (p_conc[m_i + 1] * _bernoulli(-u_m) - p_conc[m_i] * _bernoulli(u_m))
            j_sum += jn_m + jp_m
        j_pv = j_sum / max(1, (mid_hi - mid_lo + 1))
        return float(j_pv), float(max_res)

    v_max = min(max(eg + 0.15, 0.9), max(v_bi + 0.25, 1.35))
    v_grid = [v_max * (k / max(1, v_steps - 1)) for k in range(v_steps)]
    jv_curve: list[tuple[float, float]] = []
    worst_res = 0.0
    for v_app in v_grid:
        j_val, res = _solve_bias(v_app)
        worst_res = max(worst_res, res)
        jv_curve.append((round(v_app, 4), round(j_val, 3)))
        if j_val < -0.25 * max(jv_curve[0][1], 1.0) and v_app > 0.3:
            break

    jsc = max(0.0, jv_curve[0][1])
    voc = 0.0
    for (v0, j0), (v1, j1) in zip(jv_curve, jv_curve[1:]):
        if j0 >= 0.0 >= j1 and (j0 - j1) > 1e-9:
            voc = v0 + (v1 - v0) * (j0 / (j0 - j1))
            break
    if voc <= 0.0 and jv_curve:
        voc = jv_curve[-1][0]

    p_max = max((max(0.0, v * j) for v, j in jv_curve), default=0.0)
    ff = p_max / (voc * jsc) if (voc > 1e-6 and jsc > 1e-6) else 0.0
    ff = max(0.0, min(1.0, ff))
    eta = p_max / 1000.0  # AM1.5G 1000 W/m^2

    return {
        "engine": "scharfetter-gummel-1d",
        "voc": round(voc, 4),
        "jsc": round(jsc, 2),
        "fill_factor": round(ff, 4),
        "efficiency": round(eta, 4),
        "v_bi": round(v_bi, 4),
        "max_residual": round(worst_res, 6),
        "jv_curve": jv_curve,
    }


__all__ = ["solve_pv_drift_diffusion_1d"]
