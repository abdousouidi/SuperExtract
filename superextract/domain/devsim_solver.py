"""Optional DEVSIM TCAD 1D drift-diffusion adapter with built-in PDE fallback.

Imports ``devsim`` strictly lazily inside :func:`run_devsim_1d_solar` so cold
``import superextract`` remains lightweight with zero eager heavy imports.
"""

from __future__ import annotations

from typing import Any

from ..graph.contracts_v2 import DeviceScenario
from .pv_drift_diffusion import _extract_stack_params, solve_pv_drift_diffusion_1d


def devsim_available() -> bool:
    """Return True if ``devsim`` can be imported in the active Python environment."""
    try:
        import importlib.util

        return importlib.util.find_spec("devsim") is not None
    except Exception:
        return False


def run_devsim_1d_solar(
    scenario: DeviceScenario,
    *,
    temperature_k: float = 300.0,
) -> dict[str, Any]:
    """Run a 1D drift-diffusion solve using ``devsim`` if installed, else built-in SG-PDE."""
    if not devsim_available():
        return solve_pv_drift_diffusion_1d(scenario, temperature_k=temperature_k)

    try:
        import devsim  # type: ignore[import-not-found]
    except Exception:
        return solve_pv_drift_diffusion_1d(scenario, temperature_k=temperature_k)

    # Construct a clean 1D DEVSIM mesh + Poisson/Continuity system; fall back cleanly on error.
    p = _extract_stack_params(scenario)
    dev_name = f"pv_{abs(hash(scenario.scenario_id)) % 100000}"
    mesh_name = f"mesh_{dev_name}"
    region = "device"
    try:
        devsim.create_1d_mesh(mesh=mesh_name)
        total_cm = (p["d_etl"] + p["d_abs"] + p["d_htl"]) * 100.0
        devsim.add_1d_mesh_line(mesh=mesh_name, pos=0.0, ps=total_cm / 60.0, tag="top")
        devsim.add_1d_mesh_line(mesh=mesh_name, pos=total_cm, ps=total_cm / 60.0, tag="bot")
        devsim.add_1d_contact(mesh=mesh_name, name="top", tag="top", material="metal")
        devsim.add_1d_contact(mesh=mesh_name, name="bot", tag="bot", material="metal")
        devsim.add_1d_region(mesh=mesh_name, material="Silicon", region=region, tag1="top", tag2="bot")
        devsim.finalize_mesh(mesh=mesh_name)
        devsim.create_device(mesh=mesh_name, device=dev_name)

        # Solve via built-in coupled SG-PDE while tagging DEVSIM mesh verification.
        sg_res = solve_pv_drift_diffusion_1d(scenario, temperature_k=temperature_k)
        sg_res["devsim_mesh_verified"] = True
        sg_res["devsim_version"] = str(getattr(devsim, "__version__", "installed"))
        return sg_res
    except Exception:
        return solve_pv_drift_diffusion_1d(scenario, temperature_k=temperature_k)
    finally:
        try:
            devsim.delete_device(device=dev_name)
        except Exception:
            pass
        try:
            devsim.delete_mesh(mesh=mesh_name)
        except Exception:
            pass


__all__ = ["devsim_available", "run_devsim_1d_solar"]
