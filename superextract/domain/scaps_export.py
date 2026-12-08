"""Deterministic SCAPS-1D export for compiled device scenarios.

The writer emits the documented SCAPS 3.3.12 problem-definition and batch-script
sections, converts measured values to SCAPS base units, and refuses to write a
file that fails its own structural gate. It does not run SCAPS.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Iterable

from ..graph.contracts_v2 import DeviceScenario
from .scaps_templates import (
    action_block,
    contact_block,
    global_block,
    interface_block,
    layer_block,
    scaps_name,
)

_DEFAULT_SPECTRUM = "AM1_5G 1 sun.spe"
_REQUIRED_SECTIONS = (
    ("convergence block", r"^convergence\s*$"),
    ("back contact", r"^back contact\s*$"),
    ("layer", r"^layer\s*$"),
    ("front contact", r"^front contact\s*$"),
    ("working point", r"^working point\s*$"),
    ("action list", r"^>> begin of action list file\s*$"),
)
_REQUIRED_GLOBAL = (
    "clamp_psi",
    "clamp_n",
    "clamp_p",
    "termination_psi",
    "termination_Fn",
    "termination_Fp",
    "maxmetaiter_full",
    "clamp_meta",
    "usemetaclamping",
    "maxiter",
    "defectdiscretisations",
    "QE calculation mode",
    "number of photons",
    "incident power",
    "recalculate mesh",
    "maximum mesh changes per iteration step",
    "maximum ratio between neighbouring points",
    "minimum ratio between neighbouring points",
    "generation limit",
    "recombination limit",
    "Mott-Schottky analysis epsilon of layer number",
)
_REQUIRED_LAYER = (
    "name",
    "d",
    "Tunneling in layer",
    "Relative electron mass",
    "Relative hole mass",
    "composition grading",
    "v_th_n",
    "v_th_p",
    "eps",
    "chi",
    "Eg",
    "Nc",
    "Nv",
    "mu_n",
    "mu_p",
    "K_rad",
    "c_n_auger",
    "c_p_auger",
    "Na(uniform)",
    "Nd(uniform)",
    "absorptionmodel pure A material (y=0)",
    "absorption model A, model",
    "absorption model A, value of parameter 1",
    "absorption model A, value of parameter 2",
)
_REQUIRED_CONTACT = (
    "flatband",
    "recalculate",
    "Fi_m",
    "Sn",
    "Sp",
    "Tunneling to contact",
    "Relative electron mass",
    "Relative hole mass",
    "optical filter",
    "wavelength independent",
    "filterfile",
)
_REQUIRED_WORKING_POINT = (
    "illuminated from",
    "internal Rfront",
    "internal Tfront",
    "voltage V applied to",
    "cell reference system",
)
_REQUIRED_ACTION = (
    "Temperature",
    "Voltage",
    "Frequency",
    "Number of points",
    "dark",
    "incident illumination specified",
    "incident spectrum from file",
    "spectrum cut off",
    "short wavelength cut off",
    "long wavelength cut off",
    "neutral density",
    "transmission",
    "attenuation",
)
_REQUIRED_OUTPUTS = ("efficiency", "voc", "jsc", "fill_factor")
_REQUIRED_LAYER_KEYS = (
    "thickness",
    "bandgap",
    "electron_affinity",
    "dielectric_constant",
    "mobility_electron",
    "mobility_hole",
)


def scenario_completeness(scenario: DeviceScenario) -> dict[str, object]:
    """Report which required SCAPS inputs are measured versus defaulted."""
    missing: list[str] = []
    present = 0
    total = 0
    for layer in scenario.layer_stack:
        if layer.role in {"FRONT_CONTACT", "BACK_CONTACT", "CONTACT"}:
            total += 1
            if "work_function" in layer.params:
                present += 1
            else:
                missing.append(f"layer:{layer.name}:work_function")
            continue
        for key in _REQUIRED_LAYER_KEYS:
            total += 1
            if key in layer.params:
                present += 1
            else:
                missing.append(f"layer:{layer.name}:{key}")
        total += 1
        if any(key in layer.params for key in ("doping", "doping_acceptor", "doping_donor")):
            present += 1
        else:
            missing.append(f"layer:{layer.name}:doping")
    for key in _REQUIRED_OUTPUTS:
        total += 1
        if key in scenario.reported_outputs:
            present += 1
        else:
            missing.append(f"output:{key}")
    for iface in scenario.interfaces:
        for key in ("N_it", "sigma"):
            total += 1
            if key in iface.params or (key == "sigma" and {"sigma_n", "sigma_p"} & set(iface.params)):
                present += 1
            else:
                missing.append(f"interface:{iface.left_layer}/{iface.right_layer}:{key}")
    score = round(present / total, 4) if total else 0.0
    return {
        "scenario_id": scenario.scenario_id,
        "completeness_score": score,
        "missing_required_params": missing,
        "measured_required_params": present,
        "required_params": total,
    }


def scenario_to_scaps(
    scenario: DeviceScenario,
    *,
    temperature_k: float = 300.0,
    spectrum: str = _DEFAULT_SPECTRUM,
) -> str:
    """Render one scenario as a complete SCAPS 3.3.12 problem-definition file."""
    stack = list(scenario.layer_stack)
    if not stack:
        raise ValueError(f"Scenario {scenario.scenario_id!r} has no layers to export.")
    # SCAPS writes the stack left-to-right and the illuminated front contact last.
    scaps_layers = list(reversed(stack))
    names = {id(layer): scaps_name(layer.name, index) for index, layer in enumerate(scaps_layers)}
    specs = {(item.left_layer, item.right_layer): item for item in scenario.interfaces}
    parts = [
        f"> SuperExtract v2 SCAPS export for scenario {scenario.scenario_id}",
        "> Values are deterministic conversions of grounded measurements.",
        "> Simulation fallbacks are documented in superextract.domain.pv_priors.",
        "",
        ">> begin of problem definition file",
        "",
        global_block(),
        "",
        contact_block("back", scaps_layers),
        "",
    ]
    for layer in scaps_layers:
        parts.append(layer_block(layer, names[id(layer)]))
        parts.append("")
    for left, right in zip(scaps_layers, scaps_layers[1:]):
        spec = specs.get((right.name, left.name)) or specs.get((left.name, right.name))
        parts.append(interface_block(names[id(left)], names[id(right)], spec))
        parts.append("")
    parts.extend(
        [
            contact_block("front", scaps_layers),
            "",
            "working point",
            "",
            "illuminated from : right",
            "internal Rfront :   0.0000",
            "internal Tfront :   1.0000e+00",
            "voltage V applied to : -1",
            "cell reference system :  1",
            "",
            "shunt",
            "Rsh : 1.000e+10 [Ohm m^2]",
            "",
            ">> end of problem definition file",
            "",
            action_block(temperature_k, spectrum),
            "",
            ">> begin of batch settings file",
            "batch display mode = not suppressed",
            ">> end of batch settings file",
            "",
            ">> begin of recorder settings file",
            ">> end of recorder settings file",
            "",
            ">> begin of curve fitting settings file",
            ">> end of curve fitting settings file",
            "",
            ">> begin of general SCAPS settings file",
            ">> end of general SCAPS settings file",
            "",
        ]
    )
    return "\n".join(parts)


def scenario_to_script(scenario: DeviceScenario, def_name: str, jv_out: str) -> str:
    """Render a minimal SCAPS batch script for one exported definition."""
    return (
        "set script_display_mode.fully_suppressed\n"
        f"load scapsfile {def_name}\n"
        "calculate singleshot\n"
        "get iv ab\n"
        f"save scriptvariables {jv_out}\n"
        "set quitscript.quitSCAPS 1\n"
    )


def _block(text: str, start: str, stops: Iterable[str]) -> str:
    match = re.search(start, text, re.MULTILINE)
    if match is None:
        return ""
    tail = text[match.end():]
    stop = next(
        (m.start() for pattern in stops for m in [re.search(pattern, tail, re.MULTILINE)] if m),
        len(tail),
    )
    return tail[:stop]


def scaps_structure_errors(text: str) -> list[str]:
    """Return structural errors that would make SCAPS reject the definition."""
    errors: list[str] = []
    for label, pattern in _REQUIRED_SECTIONS:
        if not re.search(pattern, text, re.MULTILINE):
            errors.append(f"missing required section: {label}")
    for key in _REQUIRED_GLOBAL:
        if not re.search(rf"^{re.escape(key)}\s*:", text, re.MULTILINE):
            errors.append(f"missing global key: {key}")

    layer_blocks = re.split(r"(?m)^layer\s*$", text)[1:]
    if not layer_blocks:
        errors.append("no layer blocks")
    for block in layer_blocks:
        body = re.split(r"(?m)^(?:front contact|back contact|interface properties|>> end)\b", block)[0]
        for key in _REQUIRED_LAYER:
            if not re.search(rf"^{re.escape(key)}\s*:", body, re.MULTILINE):
                errors.append(f"layer missing key: {key}")

    for kind in ("back", "front"):
        body = _block(text, rf"^{kind} contact\s*$", (r"^layer\s*$", r"^working point\s*$", r"^>>"))
        for key in _REQUIRED_CONTACT:
            if not re.search(rf"^{re.escape(key)}\s*:", body, re.MULTILINE):
                errors.append(f"{kind} contact missing key: {key}")

    working = _block(text, r"^working point\s*$", (r"^shunt\s*$", r"^>> end of problem definition"))
    for key in _REQUIRED_WORKING_POINT:
        if not re.search(rf"^{re.escape(key)}\s*:", working, re.MULTILINE):
            errors.append(f"working point missing key: {key}")

    action = _block(text, r"^>> begin of action list file\s*$", (r"^>> end of action list file\s*$",))
    for key in _REQUIRED_ACTION:
        if not (
            re.search(rf"^{re.escape(key)}\s*:", action, re.MULTILINE)
            or re.search(rf"^{re.escape(key)}\s*$", action, re.MULTILINE)
        ):
            errors.append(f"action list missing key: {key}")

    for line in text.splitlines():
        match = re.match(r"^xdef\s*:\s*(.+)$", line)
        if match and len(match.group(1).split()) != 4:
            errors.append(f"xdef must have 4 columns: {line.strip()}")
    return errors


def export_scenarios(
    scenarios: Iterable[DeviceScenario],
    out_dir: str | Path,
    *,
    temperature_k: float = 300.0,
    spectrum: str = _DEFAULT_SPECTRUM,
) -> list[Path]:
    """Write validated ``.scaps`` and ``.script`` files and return their paths.

    Scenarios with an empty layer stack (literature references, which report
    outputs only) have nothing to simulate and are skipped. A scenario that does
    carry layers but fails structural validation raises, so a broken definition
    never reaches disk.
    """
    target = Path(out_dir)
    target.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    used: set[str] = set()
    for scenario in scenarios:
        if not scenario.layer_stack:
            continue
        base = re.sub(r"[^A-Za-z0-9_.-]+", "_", scenario.scenario_id).strip("_.") or "scenario"
        stem = base
        suffix = 2
        while stem in used:
            stem = f"{base}_{suffix}"
            suffix += 1
        used.add(stem)
        def_name = f"{stem}.scaps"
        jv_name = f"{stem}.jv.out"
        text = scenario_to_scaps(scenario, temperature_k=temperature_k, spectrum=spectrum)
        errors = scaps_structure_errors(text)
        if errors:
            raise ValueError(f"SCAPS export for {scenario.scenario_id!r} failed validation: {errors}")
        def_path = target / def_name
        script_path = target / f"{stem}.script"
        def_path.write_text(text, encoding="utf-8")
        script_path.write_text(scenario_to_script(scenario, def_name, jv_name), encoding="utf-8")
        written.extend([def_path, script_path])
    return written


__all__ = [
    "export_scenarios",
    "scaps_structure_errors",
    "scenario_completeness",
    "scenario_to_scaps",
    "scenario_to_script",
]
