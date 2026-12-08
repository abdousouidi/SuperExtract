"""Photovoltaic domain layer: priors, scenario compilation, checks, and SCAPS export."""

from .pv_consistency import check_scenario
from .devsim_solver import devsim_available, run_devsim_1d_solar
from .pv_drift_diffusion import solve_pv_drift_diffusion_1d
from .pv_priors import (
    PARAM_BOUNDS,
    PROPERTY_DIMENSIONS,
    PROPERTY_SI_DIM,
    PROPERTY_UNITS,
    SQ_TABLE,
    classify_role,
    ideal_fill_factor,
    jsc_sq_a_m2,
    jsc_sq_ma,
    eta_sq,
    voc_sq,
)
from .closed_loop import closed_loop_pv_repair
from .pv_repairs import (
    RepairProposal,
    apply_repair_proposal,
    propose_single_edit_repairs,
)
from .pv_state_compiler import compile_pv_scenarios
from .scaps_export import (
    export_scenarios,
    scaps_structure_errors,
    scenario_completeness,
    scenario_to_scaps,
    scenario_to_script,
)

__all__ = [
    "PARAM_BOUNDS",
    "PROPERTY_DIMENSIONS",
    "PROPERTY_SI_DIM",
    "PROPERTY_UNITS",
    "SQ_TABLE",
    "RepairProposal",
    "apply_repair_proposal",
    "check_scenario",
    "classify_role",
    "closed_loop_pv_repair",
    "compile_pv_scenarios",
    "devsim_available",
    "eta_sq",
    "export_scenarios",
    "ideal_fill_factor",
    "jsc_sq_a_m2",
    "jsc_sq_ma",
    "propose_single_edit_repairs",
    "run_devsim_1d_solar",
    "scaps_structure_errors",
    "scenario_completeness",
    "scenario_to_scaps",
    "scenario_to_script",
    "solve_pv_drift_diffusion_1d",
    "voc_sq",
]
