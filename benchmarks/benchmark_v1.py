"""Isolated-subprocess head-to-head benchmark harness for SuperExtract v1.0.0.

Runs each ``(extractor, document)`` evaluation in a fresh child Python subprocess
using ``--worker <extractor> <pdf_path> <mode_arg>`` so OS Peak Resident Set Size
(``resource.getrusage(RUSAGE_SELF).ru_maxrss``) and wall-clock latency are measured
honestly with zero cross-extractor or cross-document memory contamination.

Evaluates:
  - Raw / external baselines: ``pymupdf``, ``pdfplumber``, ``pdftotext``, ``pymupdf4llm``
  - SuperExtract v1.0.0: ``superextract_v1`` (verify=off), ``superextract_v1_verify_auto``,
    ``superextract_v1_verify_all``
Across:
  - Synthetic Scientific Corpus (``benchmarks/corpus``, 01-08)
  - Hard Challenge Corpus (``benchmarks/challenge_corpus``, H1-H6)
  - Real ``pdflatex`` Scientific Corpus (``benchmarks/pdflatex_corpus``, L1-L6)
  - External IR Adapter Suite (``benchmarks/fixtures/{docling,mineru,marker}_sample.json``)
"""

from __future__ import annotations

import argparse
import contextlib
from dataclasses import asdict, is_dataclass
import inspect
import io
import json
import math
import os
from pathlib import Path
import resource
import shutil
import subprocess
import sys
import time
from typing import Any, Sequence

_REPO_ROOT = str(Path(__file__).resolve().parent.parent)
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from benchmarks.generate_corpus import generate_corpus  # noqa: E402
from benchmarks.hard_challenge_corpus import generate_hard_challenge_corpus  # noqa: E402
from benchmarks.pdflatex_corpus import generate_pdflatex_corpus  # noqa: E402
from superextract.eval.metrics import (  # noqa: E402
    _canonicalize_unit,
    _max_weight_matching,
    citation_link_f1,
    evaluate_document,
    expected_calibration_error,
    provenance_coverage,
    relational_measurement_f1,
)
from superextract.layout.tables import parse_markdown_tables  # noqa: E402

EXTRACTOR_SPECS: list[tuple[str, str, str]] = [
    ("pymupdf", "default", "PyMuPDF (raw)"),
    ("pdfplumber", "default", "pdfplumber (raw)"),
    ("pdftotext", "default", "pdftotext (Poppler)"),
    ("pymupdf4llm", "default", "pymupdf4llm"),
    ("superextract_v1", "verify_off", "SuperExtract v1.0 (off)"),
    ("superextract_v1_verify_auto", "verify_auto", "SuperExtract v1.0 (auto)"),
    ("superextract_v1_verify_all", "verify_all", "SuperExtract v1.0 (all)"),
    ("superextract_v1_phase3", "verify_auto", "SuperExtract v1.0 + Phase 3"),
    ("superextract_v1_phase4", "verify_auto", "SuperExtract v1.0 + Phase 4"),
]

ADAPTER_FIXTURE_GROUND_TRUTH: dict[str, dict[str, Any]] = {
    "docling_sample.json": {
        "doc_id": "adapter_docling_sample",
        "adapter_fn": "from_docling_json",
        "reference_text": (
            "Thermal Conductivity Metrology of Epitaxial Silicon Carbide\n"
            "1. Experimental Measurements\n"
            "SiC-NW thermal conductivity reached 12.5 ± 0.3 W/mK at 300 K with substrate thickness of 42.0 µm [1, 2].\n"
            "q = -k \\nabla T\n"
            "Table 1: Benchmark solid thermal conductivity.\n"
            "Material Conductivity (W/mK) Density (g/cm³)\n"
            "Cu-OFHC 398.0 8.96\n"
            "Si-Mono 148.0 2.33\n"
            "Al2O3-99 30.5 3.95"
        ),
        "ordered_anchors": [
            "Thermal Conductivity Metrology",
            "1. Experimental Measurements",
            "12.5 ± 0.3 W/mK",
            "Cu-OFHC",
            "Al2O3-99",
        ],
        "headings": [
            [1, "Thermal Conductivity Metrology of Epitaxial Silicon Carbide"],
            [2, "1. Experimental Measurements"],
        ],
        "tables": [
            [
                ["Material", "Conductivity (W/mK)", "Density (g/cm³)"],
                ["Cu-OFHC", "398.0", "8.96"],
                ["Si-Mono", "148.0", "2.33"],
                ["Al2O3-99", "30.5", "3.95"],
            ]
        ],
        "si_quantities": [
            {"value": 12.5, "unit": "W/mK", "uncertainty": 0.3},
            {"value": 300.0, "unit": "K"},
            {"value": 42.0, "unit": "µm"},
            {"value": 398.0, "unit": "W/mK"},
            {"value": 8.96, "unit": "g/cm³"},
            {"value": 148.0, "unit": "W/mK"},
            {"value": 2.33, "unit": "g/cm³"},
            {"value": 30.5, "unit": "W/mK"},
            {"value": 3.95, "unit": "g/cm³"},
        ],
        "relational_measurements": [
            {"entity": "SiC-NW", "property_name": "thermal conductivity", "value": 12.5, "unit": "W/mK"},
            {"entity": "Cu-OFHC", "property_name": "Conductivity", "value": 398.0, "unit": "W/mK"},
            {"entity": "Cu-OFHC", "property_name": "Density", "value": 8.96, "unit": "g/cm³"},
            {"entity": "Si-Mono", "property_name": "Conductivity", "value": 148.0, "unit": "W/mK"},
            {"entity": "Si-Mono", "property_name": "Density", "value": 2.33, "unit": "g/cm³"},
            {"entity": "Al2O3-99", "property_name": "Conductivity", "value": 30.5, "unit": "W/mK"},
            {"entity": "Al2O3-99", "property_name": "Density", "value": 3.95, "unit": "g/cm³"},
        ],
        "citations": ["[1]", "[2]"],
    },
    "mineru_sample.json": {
        "doc_id": "adapter_mineru_sample",
        "adapter_fn": "from_mineru_json",
        "reference_text": (
            "Single-Atom Catalysis Enthalpy and Kinetic Stability\n"
            "1. Microcalorimetry and Reactor Conditions\n"
            "Pt1-CeO2 reaction enthalpy reached -42.8 kJ/mol at operating pressure of 2.4 MPa and flow rate of 45.0 mL/min [1, 2].\n"
            "Table 1: Catalytic enthalpy and selectivity across oxide supports.\n"
            "Catalyst Operando Performance Enthalpy (kJ/mol) Operando Performance Selectivity (%)\n"
            "Pt1-CeO2 -42.8 96.4\n"
            "Pd1-Al2O3 -36.5 91.2\n"
            "Rh1-ZrO2 -49.1 94.8\n"
            "2. Active-Site Stability\n"
            "Ir1-MgO maintained 93.1% selectivity across 320–450 K during 120.0 h stream operation [3]."
        ),
        "ordered_anchors": [
            "Single-Atom Catalysis Enthalpy",
            "1. Microcalorimetry and Reactor Conditions",
            "-42.8 kJ/mol",
            "Pt1-CeO2",
            "2. Active-Site Stability",
            "Ir1-MgO",
        ],
        "headings": [
            [1, "Single-Atom Catalysis Enthalpy and Kinetic Stability"],
            [2, "1. Microcalorimetry and Reactor Conditions"],
            [2, "2. Active-Site Stability"],
        ],
        "tables": [
            [
                ["Catalyst", "Operando Performance Enthalpy (kJ/mol)", "Operando Performance Selectivity (%)"],
                ["Pt1-CeO2", "-42.8", "96.4"],
                ["Pd1-Al2O3", "-36.5", "91.2"],
                ["Rh1-ZrO2", "-49.1", "94.8"],
            ]
        ],
        "si_quantities": [
            {"value": -42.8, "unit": "kJ/mol"},
            {"value": 2.4, "unit": "MPa"},
            {"value": 45.0, "unit": "mL/min"},
            {"value": -42.8, "unit": "kJ/mol"},
            {"value": 96.4, "unit": "%"},
            {"value": -36.5, "unit": "kJ/mol"},
            {"value": 91.2, "unit": "%"},
            {"value": -49.1, "unit": "kJ/mol"},
            {"value": 94.8, "unit": "%"},
            {"value": 93.1, "unit": "%"},
            {"value": 385.0, "unit": "K", "range_min": 320.0, "range_max": 450.0},
            {"value": 120.0, "unit": "h"},
        ],
        "relational_measurements": [
            {"entity": "Pt1-CeO2", "property_name": "reaction enthalpy", "value": -42.8, "unit": "kJ/mol"},
            {"entity": "Pt1-CeO2", "property_name": "Enthalpy", "value": -42.8, "unit": "kJ/mol"},
            {"entity": "Pt1-CeO2", "property_name": "Selectivity", "value": 96.4, "unit": "%"},
            {"entity": "Pd1-Al2O3", "property_name": "Enthalpy", "value": -36.5, "unit": "kJ/mol"},
            {"entity": "Pd1-Al2O3", "property_name": "Selectivity", "value": 91.2, "unit": "%"},
            {"entity": "Rh1-ZrO2", "property_name": "Enthalpy", "value": -49.1, "unit": "kJ/mol"},
            {"entity": "Rh1-ZrO2", "property_name": "Selectivity", "value": 94.8, "unit": "%"},
            {"entity": "Ir1-MgO", "property_name": "selectivity", "value": 93.1, "unit": "%"},
        ],
        "citations": ["[1]", "[2]", "[3]"],
    },
    "marker_sample.json": {
        "doc_id": "adapter_marker_sample",
        "adapter_fn": "from_marker_json",
        "reference_text": (
            "1. Cathode Rate Capability and Interphase Kinetics\n"
            "NMC-811 discharge capacity reached 214.5 mAh/g at 1.5 mA/cm² and scan rate of 20.0 mV/s [1, 2].\n"
            "Table 1: Layered and olivine cathode electrochemical performance.\n"
            "Cathode Capacity (mAh/g) Capacitance (F/g)\n"
            "NMC-811 214.5 340.0\n"
            "NCA-80 204.2 312.5\n"
            "LFP-C 162.0 285.0"
        ),
        "ordered_anchors": [
            "1. Cathode Rate Capability",
            "214.5 mAh/g",
            "NMC-811",
            "LFP-C",
        ],
        "headings": [[1, "1. Cathode Rate Capability and Interphase Kinetics"]],
        "tables": [
            [
                ["Cathode", "Capacity (mAh/g)", "Capacitance (F/g)"],
                ["NMC-811", "214.5", "340.0"],
                ["NCA-80", "204.2", "312.5"],
                ["LFP-C", "162.0", "285.0"],
            ]
        ],
        "si_quantities": [
            {"value": 214.5, "unit": "mAh/g"},
            {"value": 1.5, "unit": "mA/cm²"},
            {"value": 20.0, "unit": "mV/s"},
            {"value": 214.5, "unit": "mAh/g"},
            {"value": 340.0, "unit": "F/g"},
            {"value": 204.2, "unit": "mAh/g"},
            {"value": 312.5, "unit": "F/g"},
            {"value": 162.0, "unit": "mAh/g"},
            {"value": 285.0, "unit": "F/g"},
        ],
        "relational_measurements": [
            {"entity": "NMC-811", "property_name": "discharge capacity", "value": 214.5, "unit": "mAh/g"},
            {"entity": "NMC-811", "property_name": "Capacity", "value": 214.5, "unit": "mAh/g"},
            {"entity": "NMC-811", "property_name": "Capacitance", "value": 340.0, "unit": "F/g"},
            {"entity": "NCA-80", "property_name": "Capacity", "value": 204.2, "unit": "mAh/g"},
            {"entity": "NCA-80", "property_name": "Capacitance", "value": 312.5, "unit": "F/g"},
            {"entity": "LFP-C", "property_name": "Capacity", "value": 162.0, "unit": "mAh/g"},
            {"entity": "LFP-C", "property_name": "Capacitance", "value": 285.0, "unit": "F/g"},
        ],
        "citations": ["[1]", "[2]"],
    },
}


def ru_maxrss_to_mb(ru_maxrss: int | float, platform: str | None = None) -> float:
    """Convert ``resource.getrusage(...).ru_maxrss`` to megabytes accurately per OS.

    macOS (``darwin``) reports ``ru_maxrss`` in bytes; Linux reports kilobytes.
    """
    plat = sys.platform if platform is None else platform
    if plat == "darwin":
        return float(ru_maxrss) / (1024.0 * 1024.0)
    return float(ru_maxrss) / 1024.0


def _serialize_item(obj: Any) -> dict[str, Any]:
    if isinstance(obj, dict):
        return dict(obj)
    if is_dataclass(obj) and not isinstance(obj, type):
        return asdict(obj)
    out: dict[str, Any] = {}
    for attr in (
        "raw",
        "value",
        "unit",
        "canonical",
        "entity",
        "property_name",
        "condition",
        "uncertainty",
        "range_min",
        "range_max",
        "page",
        "bbox",
        "confidence",
        "source",
        "marker",
        "kind",
    ):
        if hasattr(obj, attr):
            out[attr] = getattr(obj, attr)
    return out


def _run_superextract_v1(
    pdf_path: Path,
    mode_arg: str,
    *,
    cmap_decrypt: bool = False,
    phase3: bool = False,
    phase4: bool = False,
) -> dict[str, Any]:
    from superextract.pipeline import Pipeline

    init_params = inspect.signature(Pipeline.__init__).parameters
    init_kwargs: dict[str, Any] = {"backend": "auto"}
    if "mode" in init_params:
        init_kwargs["mode"] = "auto"
    if "cmap_decrypt" in init_params:
        # v1.0 rows keep ``cmap_decrypt`` off so the locked baseline reproduces
        # v1 text-layer behavior; ``superextract_v2`` opts in explicitly.
        init_kwargs["cmap_decrypt"] = bool(cmap_decrypt)
    if "excise_vector_plots" in init_params:
        init_kwargs["excise_vector_plots"] = bool(phase3)
    if "use_visibility_tables" in init_params:
        init_kwargs["use_visibility_tables"] = bool(phase3)
    if "physics_factor_decode" in init_params:
        init_kwargs["physics_factor_decode"] = bool(phase4)
    if "closed_loop_pv_repair" in init_params:
        init_kwargs["closed_loop_pv_repair"] = bool(phase4)

    verify_val: Any = "off"
    if mode_arg == "verify_auto":
        verify_val = "auto"
    elif mode_arg == "verify_all":
        verify_val = "all"

    if "verify_numbers" in init_params:
        init_kwargs["verify_numbers"] = verify_val

    pipe = Pipeline(**init_kwargs)
    run_params = inspect.signature(pipe.run).parameters
    run_kwargs: dict[str, Any] = {}
    if "si_normalize" in run_params:
        run_kwargs["si_normalize"] = True
    if "verify_numbers" in run_params and "verify_numbers" not in init_params:
        run_kwargs["verify_numbers"] = verify_val

    res = pipe.run(pdf_path, **run_kwargs)
    graph = getattr(res, "graph", None)

    pred_md = res.markdown or (graph.to_markdown() if graph is not None else "")
    pred_tables = list(res.tables) if getattr(res, "tables", None) else (
        list(graph.raw_tables) if graph is not None else []
    )

    raw_meas = getattr(res, "measurements", None) or (
        getattr(graph, "measurements", None) if graph is not None else None
    )
    raw_quants = getattr(res, "quantities", None) or []
    measurements = [_serialize_item(m) for m in (raw_meas or [])]
    quantities = [_serialize_item(q) for q in (raw_meas if raw_meas else raw_quants)]

    raw_blocks = (
        getattr(graph, "nodes", None) if graph is not None else None
    ) or getattr(res, "blocks", None) or []
    blocks = [_serialize_item(b) for b in raw_blocks]

    raw_cits = getattr(res, "citations", None) or (
        getattr(graph, "citations", None) if graph is not None else []
    )
    citations = [
        (c.get("marker") if isinstance(c, dict) else getattr(c, "marker", str(c)))
        for c in (raw_cits or [])
    ]

    cmap_repair = None
    if graph is not None:
        cmap_repair = (getattr(graph, "metadata", None) or {}).get("cmap_repair")

    return {
        "markdown": pred_md,
        "tables": pred_tables,
        "quantities": quantities,
        "measurements": measurements,
        "blocks": blocks,
        "citations": citations,
        "cmap_repair": cmap_repair,
    }


def _run_extractor_in_process(extractor: str, pdf_path: Path, mode_arg: str) -> dict[str, Any]:
    """Execute one ``(extractor, pdf_path, mode_arg)`` inside the current process."""
    if extractor == "pymupdf":
        import pymupdf

        doc = pymupdf.open(str(pdf_path))
        try:
            md = "\n\n".join(page.get_text("text") for page in doc)
        finally:
            doc.close()
        return {
            "markdown": md,
            "tables": [],
            "quantities": None,
            "measurements": [],
            "blocks": [],
            "citations": [],
        }

    if extractor == "pdfplumber":
        import pdfplumber

        pages_txt: list[str] = []
        tables: list[list[list[str]]] = []
        with pdfplumber.open(str(pdf_path)) as pdf:
            for page in pdf.pages:
                pages_txt.append(page.extract_text() or "")
                for tbl in page.extract_tables() or []:
                    cleaned = [
                        ["" if c is None else str(c).strip() for c in row]
                        for row in tbl
                    ]
                    if len(cleaned) >= 2:
                        tables.append(cleaned)
        return {
            "markdown": "\n\n".join(pages_txt),
            "tables": tables,
            "quantities": None,
            "measurements": [],
            "blocks": [],
            "citations": [],
        }

    if extractor == "pdftotext":
        exe = shutil.which("pdftotext")
        if not exe:
            raise RuntimeError("pdftotext executable not found on PATH")
        proc = subprocess.run(
            [exe, "-layout", str(pdf_path), "-"],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=60,
            check=False,
        )
        if proc.returncode != 0:
            raise RuntimeError(proc.stderr or f"pdftotext failed with code {proc.returncode}")
        return {
            "markdown": proc.stdout,
            "tables": [],
            "quantities": None,
            "measurements": [],
            "blocks": [],
            "citations": [],
        }

    if extractor == "pymupdf4llm":
        with contextlib.redirect_stdout(io.StringIO()):
            import pymupdf4llm

            md = str(pymupdf4llm.to_markdown(str(pdf_path)))
        tables = parse_markdown_tables(md)
        return {
            "markdown": md,
            "tables": tables,
            "quantities": None,
            "measurements": [],
            "blocks": [],
            "citations": [],
            "cmap_repair": None,
        }

    if extractor in {
        "superextract_v1",
        "superextract_v1_verify_auto",
        "superextract_v1_verify_all",
    }:
        return _run_superextract_v1(pdf_path, mode_arg)
    if extractor == "superextract_v2":
        return _run_superextract_v1(pdf_path, mode_arg, cmap_decrypt=True)
    if extractor == "superextract_v1_phase3":
        return _run_superextract_v1(pdf_path, mode_arg, phase3=True)
    if extractor == "superextract_v1_phase4":
        return _run_superextract_v1(pdf_path, mode_arg, phase3=True, phase4=True)

    raise ValueError(f"Unknown extractor: {extractor!r}")


def _worker_entrypoint(extractor: str, pdf_path: Path, mode_arg: str) -> int:
    """Worker mode entrypoint executed in an isolated child Python process."""
    t0 = time.perf_counter()
    # Keep fd 1 (stdout) exclusively for the final JSON payload so C++/third-party logs go to stderr.
    sys.stdout.flush()
    saved_stdout_fd = os.dup(1)
    try:
        os.dup2(2, 1)
        with contextlib.redirect_stdout(sys.stderr):
            try:
                payload = _run_extractor_in_process(extractor, pdf_path, mode_arg)
                dt = time.perf_counter() - t0
                status = "ok"
                error_msg = None
            except Exception as exc:
                dt = time.perf_counter() - t0
                payload = {
                    "markdown": "",
                    "tables": [],
                    "quantities": None,
                    "measurements": [],
                    "blocks": [],
                    "citations": [],
                }
                status = "error"
                error_msg = str(exc)
    finally:
        sys.stdout.flush()
        os.dup2(saved_stdout_fd, 1)
        os.close(saved_stdout_fd)

    self_rss = ru_maxrss_to_mb(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    child_rss = ru_maxrss_to_mb(resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss)
    peak_rss_mb = max(self_rss, child_rss)

    out = {
        "status": status,
        "error": error_msg,
        "extractor": extractor,
        "mode_arg": mode_arg,
        "time_s": dt,
        "peak_rss_mb": peak_rss_mb,
        "self_rss_mb": self_rss,
        "children_rss_mb": child_rss,
        **payload,
    }
    sys.stdout.write(json.dumps(out, ensure_ascii=False) + "\n")
    sys.stdout.flush()
    return 0 if status == "ok" else 1


def run_worker_subprocess(
    extractor: str,
    pdf_path: Path,
    mode_arg: str,
    *,
    timeout: int = 120,
) -> dict[str, Any]:
    """Spawn a fresh Python subprocess via ``--worker`` to isolate memory and runtime."""
    cmd = [
        sys.executable,
        str(Path(__file__).resolve()),
        "--worker",
        extractor,
        str(pdf_path),
        mode_arg,
    ]
    proc = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=timeout,
        check=False,
    )
    stdout_lines = [ln.strip() for ln in (proc.stdout or "").splitlines() if ln.strip()]
    if not stdout_lines:
        return {
            "status": "error",
            "error": (proc.stderr or f"Worker exited {proc.returncode} with empty stdout").strip(),
            "extractor": extractor,
            "mode_arg": mode_arg,
            "time_s": 0.0,
            "peak_rss_mb": 0.0,
            "markdown": "",
            "tables": [],
            "quantities": None,
            "measurements": [],
            "blocks": [],
            "citations": [],
            "cmap_repair": None,
        }
    try:
        return json.loads(stdout_lines[-1])
    except json.JSONDecodeError as exc:
        return {
            "status": "error",
            "error": f"Invalid JSON from worker: {exc} | stderr={proc.stderr.strip()}",
            "extractor": extractor,
            "mode_arg": mode_arg,
            "time_s": 0.0,
            "peak_rss_mb": 0.0,
            "markdown": "",
            "tables": [],
            "quantities": None,
            "measurements": [],
            "blocks": [],
            "citations": [],
        }


def _match_measurements_correctness(
    measurements: Sequence[dict[str, Any]],
    gt_si: Sequence[dict[str, Any]],
) -> tuple[list[float], list[bool]]:
    """Return ``(confidences, correctness)`` via 1-to-1 optimal SI value+unit matching."""
    confs: list[float] = []
    valid_meas: list[tuple[float, str]] = []
    for m in measurements:
        conf = m.get("confidence")
        raw_val = m.get("value")
        if raw_val is None and m.get("range_min") is not None and m.get("range_max") is not None:
            raw_val = 0.5 * (float(m["range_min"]) + float(m["range_max"]))
        if conf is None or raw_val is None:
            continue
        confs.append(float(conf))
        valid_meas.append((float(raw_val), _canonicalize_unit(str(m.get("unit", "")))))

    if not confs:
        return [], []
    if not gt_si:
        return confs, [False] * len(confs)

    gt_pairs: list[tuple[float, str]] = []
    for g in gt_si:
        gv = g.get("value")
        if gv is None and g.get("range_min") is not None and g.get("range_max") is not None:
            gv = 0.5 * (float(g["range_min"]) + float(g["range_max"]))
        if gv is not None:
            gt_pairs.append((float(gv), _canonicalize_unit(str(g.get("unit", "")))))

    weights = [
        [
            1.0 if (mu == gu and math.isclose(mv, gv, rel_tol=1e-3, abs_tol=1e-6)) else 0.0
            for gv, gu in gt_pairs
        ]
        for mv, mu in valid_meas
    ]
    matched_idx = {i for i, j in _max_weight_matching(weights) if weights[i][j] > 0.0}
    correctness = [i in matched_idx for i in range(len(valid_meas))]
    return confs, correctness


def _evaluate_prediction(
    worker_out: dict[str, Any],
    gt: dict[str, Any],
) -> tuple[dict[str, Any], list[float], list[bool]]:
    pred_md = str(worker_out.get("markdown", ""))
    pred_tables = list(worker_out.get("tables", []))
    pred_quants = worker_out.get("quantities")
    measurements = list(worker_out.get("measurements", []))
    blocks = list(worker_out.get("blocks", []))
    citations = list(worker_out.get("citations", []))

    classic = evaluate_document(
        pred_md,
        pred_tables,
        gt,
        pred_quantities=pred_quants,
    )

    gt_rel = gt.get("relational_measurements") or []
    rel_res = relational_measurement_f1(measurements, gt_rel) if gt_rel else None

    gt_cits = gt.get("citations") or []
    cit_res = citation_link_f1(citations, gt_cits) if gt_cits else None

    prov_items = measurements if measurements else blocks
    prov = provenance_coverage(prov_items)

    confs, corrs = _match_measurements_correctness(measurements, gt.get("si_quantities", []))
    doc_ece = expected_calibration_error(confs, corrs) if confs else None

    rec = dict(classic)
    rec.update(
        {
            "status": worker_out.get("status", "ok"),
            "error": worker_out.get("error"),
            "extractor": worker_out.get("extractor"),
            "rel_meas_f1": rel_res["f1"] if rel_res else None,
            "rel_meas_precision": rel_res["precision"] if rel_res else None,
            "rel_meas_recall": rel_res["recall"] if rel_res else None,
            "rel_value_unit_f1": rel_res["value_unit_f1"] if rel_res else None,
            "citation_f1": cit_res["f1"] if cit_res else None,
            "page_provenance": prov["page_coverage"],
            "bbox_provenance": prov["bbox_coverage"],
            "ece": doc_ece,
            "time_s": float(worker_out.get("time_s", 0.0)),
            "peak_rss_mb": float(worker_out.get("peak_rss_mb", 0.0)),
        }
    )
    return rec, confs, corrs


def _macro_mean(values: Sequence[float | None]) -> float | None:
    valid = [float(v) for v in values if v is not None and math.isfinite(float(v))]
    if not valid:
        return None
    return sum(valid) / len(valid)


def _aggregate_records(
    per_doc: list[dict[str, Any]],
    all_confs: list[float],
    all_corrs: list[bool],
) -> dict[str, Any]:
    keys = [
        "normalized_edit_similarity",
        "token_f1",
        "reading_order_tau",
        "reading_order_tau_v2",
        "anchor_coverage",
        "heading_f1",
        "table_f1",
        "table_teds",
        "si_f1",
        "rel_meas_f1",
        "citation_f1",
        "page_provenance",
        "bbox_provenance",
        "negative_preservation_rate",
        "time_s",
    ]
    macro: dict[str, Any] = {k: _macro_mean([d.get(k) for d in per_doc]) for k in keys}
    macro["ece"] = expected_calibration_error(all_confs, all_corrs) if all_confs else None
    macro["peak_rss_mb"] = max((float(d.get("peak_rss_mb", 0.0)) for d in per_doc), default=0.0)
    macro["mean_rss_mb"] = _macro_mean([d.get("peak_rss_mb") for d in per_doc])
    macro["error_count"] = sum(1 for d in per_doc if d.get("status") != "ok")
    return macro


def evaluate_adapter_suite(fixtures_dir: Path) -> dict[str, Any]:
    """Evaluate external IR JSON adapters (Docling, MinerU, Marker) on fixture samples."""
    try:
        from superextract.graph import adapters as adapters_mod
        from superextract.pipeline import Pipeline
    except ImportError as exc:
        return {"status": "unavailable", "error": str(exc), "per_fixture": [], "macro_metrics": {}}

    pipe = Pipeline(verify_numbers="off")
    per_fixture: list[dict[str, Any]] = []
    all_confs: list[float] = []
    all_corrs: list[bool] = []

    for fname, gt in ADAPTER_FIXTURE_GROUND_TRUTH.items():
        fpath = fixtures_dir / fname
        if not fpath.is_file():
            per_fixture.append({"doc_id": gt["doc_id"], "status": "missing_fixture", "fixture": str(fpath)})
            continue

        fn_name = gt["adapter_fn"]
        fn = getattr(adapters_mod, fn_name, None)
        if fn is None:
            per_fixture.append({"doc_id": gt["doc_id"], "status": f"missing_fn:{fn_name}"})
            continue

        t0 = time.perf_counter()
        raw_obj = json.loads(fpath.read_text(encoding="utf-8"))
        try:
            graph = fn(raw_obj)
        except TypeError:
            graph = fn(fpath)
        res = pipe.run_on_graph(graph)
        dt = time.perf_counter() - t0
        g = res.graph or graph

        worker_like = {
            "status": "ok",
            "extractor": fn_name,
            "markdown": res.markdown or g.to_markdown(),
            "tables": list(res.tables) if res.tables else list(g.raw_tables),
            "quantities": [_serialize_item(m) for m in (res.measurements or res.quantities)],
            "measurements": [_serialize_item(m) for m in res.measurements],
            "blocks": [_serialize_item(n) for n in g.nodes],
            "citations": [c.marker for c in res.citations],
            "time_s": dt,
            "peak_rss_mb": 0.0,
        }
        rec, confs, corrs = _evaluate_prediction(worker_like, gt)
        rec["fixture"] = fname
        per_fixture.append(rec)
        all_confs.extend(confs)
        all_corrs.extend(corrs)

    ok_recs = [r for r in per_fixture if r.get("status") == "ok"]
    return {
        "status": "ok" if ok_recs else "error",
        "per_fixture": per_fixture,
        "macro_metrics": _aggregate_records(ok_recs, all_confs, all_corrs) if ok_recs else {},
    }


def _fmt(val: float | None, digits: int = 3) -> str:
    if val is None:
        return "N/A"
    return f"{val:.{digits}f}"


def format_markdown_report(payload: dict[str, Any]) -> str:
    lines = [
        "# SuperExtract v1.0.0 Isolated-Subprocess Benchmark Report",
        "",
        "Each `(extractor, document)` runs in a fresh child Python subprocess; Peak RSS is measured via `resource.getrusage(RUSAGE_SELF).ru_maxrss` (plus `RUSAGE_CHILDREN` for CLI tools).",
        "",
        "| Suite | Extractor | Edit Sim | Token F1 | Order τ | Head F1 | Table F1 | TEDS | SI F1 | Rel Meas F1 | Citation F1 | Page Prov | BBox Prov | Neg Ctrl | ECE | Time (s) | Peak RSS (MB) |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for suite_key, suite_data in payload.get("suites", {}).items():
        for ext_key, ext_data in suite_data.get("extractors", {}).items():
            m = ext_data.get("macro_metrics", {})
            label = ext_data.get("label", ext_key)
            lines.append(
                "| "
                + " | ".join(
                    [
                        suite_key,
                        label,
                        _fmt(m.get("normalized_edit_similarity")),
                        _fmt(m.get("token_f1")),
                        _fmt(m.get("reading_order_tau")),
                        _fmt(m.get("heading_f1")),
                        _fmt(m.get("table_f1")),
                        _fmt(m.get("table_teds")),
                        _fmt(m.get("si_f1")),
                        _fmt(m.get("rel_meas_f1")),
                        _fmt(m.get("citation_f1")),
                        _fmt(m.get("page_provenance")),
                        _fmt(m.get("bbox_provenance")),
                        _fmt(m.get("negative_preservation_rate")),
                        _fmt(m.get("ece")),
                        _fmt(m.get("time_s")),
                        _fmt(m.get("peak_rss_mb"), 1),
                    ]
                )
                + " |"
            )

    adapter_suite = payload.get("adapter_suite", {})
    if adapter_suite.get("status") == "ok" and adapter_suite.get("per_fixture"):
        lines.extend(
            [
                "",
                "## External IR Adapter Suite",
                "",
                "| Fixture | Adapter | Edit Sim | Token F1 | Head F1 | Table F1 | TEDS | SI F1 | Rel Meas F1 | Citation F1 | Page Prov | BBox Prov | ECE |",
                "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        for r in adapter_suite["per_fixture"]:
            lines.append(
                "| "
                + " | ".join(
                    [
                        str(r.get("fixture", "")),
                        str(r.get("extractor", "")),
                        _fmt(r.get("normalized_edit_similarity")),
                        _fmt(r.get("token_f1")),
                        _fmt(r.get("heading_f1")),
                        _fmt(r.get("table_f1")),
                        _fmt(r.get("table_teds")),
                        _fmt(r.get("si_f1")),
                        _fmt(r.get("rel_meas_f1")),
                        _fmt(r.get("citation_f1")),
                        _fmt(r.get("page_provenance")),
                        _fmt(r.get("bbox_provenance")),
                        _fmt(r.get("ece")),
                    ]
                )
                + " |"
            )
    elif adapter_suite:
        lines.extend(
            [
                "",
                f"## External IR Adapter Suite\n\nStatus: `{adapter_suite.get('status')}` ({adapter_suite.get('error', '')})",
            ]
        )

    lines.append("")
    return "\n".join(lines)


def format_latex_table(payload: dict[str, Any]) -> str:
    lines = [
        "\\begin{table*}[t]",
        "\\centering",
        "\\caption{SuperExtract v1.0.0 isolated-subprocess benchmark comparison across Scientific Corpora.}",
        "\\label{tab:superextract_v1_benchmark}",
        "\\begin{tabular}{llrrrrrrrrrrrrrrr}",
        "\\toprule",
        "Suite & Extractor & Edit & Tok F1 & $\\tau$ & Head & Tbl F1 & TEDS & SI F1 & Rel F1 & Cite F1 & Pg Prov & BBox & Neg & ECE & Time & RSS (MB) \\\\",
        "\\midrule",
    ]
    for suite_key, suite_data in payload.get("suites", {}).items():
        s_tex = suite_key.replace("_", "\\_")
        for ext_key, ext_data in suite_data.get("extractors", {}).items():
            m = ext_data.get("macro_metrics", {})
            lbl_tex = str(ext_data.get("label", ext_key)).replace("_", "\\_")
            lines.append(
                f"{s_tex} & {lbl_tex} & "
                f"{_fmt(m.get('normalized_edit_similarity'))} & "
                f"{_fmt(m.get('token_f1'))} & "
                f"{_fmt(m.get('reading_order_tau'))} & "
                f"{_fmt(m.get('heading_f1'))} & "
                f"{_fmt(m.get('table_f1'))} & "
                f"{_fmt(m.get('table_teds'))} & "
                f"{_fmt(m.get('si_f1'))} & "
                f"{_fmt(m.get('rel_meas_f1'))} & "
                f"{_fmt(m.get('citation_f1'))} & "
                f"{_fmt(m.get('page_provenance'))} & "
                f"{_fmt(m.get('bbox_provenance'))} & "
                f"{_fmt(m.get('negative_preservation_rate'))} & "
                f"{_fmt(m.get('ece'))} & "
                f"{_fmt(m.get('time_s'))} & "
                f"{_fmt(m.get('peak_rss_mb'), 1)} \\\\"
            )
    lines.extend(["\\bottomrule", "\\end{tabular}", "\\end{table*}", ""])
    return "\n".join(lines)


def run_benchmark_v1(
    *,
    suite: str = "all",
    extractors: list[str] | None = None,
    synthetic_dir: Path = Path("benchmarks/corpus"),
    challenge_dir: Path = Path("benchmarks/challenge_corpus"),
    pdflatex_dir: Path = Path("benchmarks/pdflatex_corpus"),
    fixtures_dir: Path = Path("benchmarks/fixtures"),
    out_dir: Path = Path("results"),
    include_adapters: bool = True,
    timeout: int = 120,
) -> dict[str, Any]:
    """Run isolated-subprocess head-to-head benchmarks and write JSON/MD/TeX reports."""
    suite_map: dict[str, tuple[Path, Any]] = {
        "synthetic": (synthetic_dir, generate_corpus),
        "challenge": (challenge_dir, generate_hard_challenge_corpus),
        "pdflatex": (pdflatex_dir, generate_pdflatex_corpus),
    }
    selected_suites = (
        ["synthetic", "challenge", "pdflatex"]
        if suite == "all"
        else [suite]
    )
    for sk in selected_suites:
        if sk not in suite_map:
            raise ValueError(f"Unknown suite {sk!r}; expected all|synthetic|challenge|pdflatex")

    active_specs = (
        [s for s in EXTRACTOR_SPECS if s[0] in set(extractors)]
        if extractors
        else list(EXTRACTOR_SPECS)
    )

    suites_out: dict[str, Any] = {}
    all_macro_per_ext: dict[str, tuple[list[dict[str, Any]], list[float], list[bool], str]] = {
        ext: ([], [], [], lbl) for ext, _, lbl in active_specs
    }

    for sk in selected_suites:
        corpus_dir, gen_fn = suite_map[sk]
        index_path = corpus_dir / "index.json"
        if not index_path.is_file():
            gen_fn(corpus_dir)
        manifest = json.loads(index_path.read_text(encoding="utf-8"))

        suite_extractors: dict[str, Any] = {}
        for ext_name, mode_arg, label in active_specs:
            per_doc: list[dict[str, Any]] = []
            confs_suite: list[float] = []
            corrs_suite: list[bool] = []
            for doc_entry in manifest["documents"]:
                pdf_path = corpus_dir / doc_entry["pdf"]
                gt_path = corpus_dir / doc_entry["gt"]
                gt = json.loads(gt_path.read_text(encoding="utf-8"))
                w_out = run_worker_subprocess(ext_name, pdf_path, mode_arg, timeout=timeout)
                rec, doc_confs, doc_corrs = _evaluate_prediction(w_out, gt)
                per_doc.append(rec)
                confs_suite.extend(doc_confs)
                corrs_suite.extend(doc_corrs)

            suite_extractors[ext_name] = {
                "label": label,
                "mode_arg": mode_arg,
                "macro_metrics": _aggregate_records(per_doc, confs_suite, corrs_suite),
                "per_doc": per_doc,
            }
            all_macro_per_ext[ext_name][0].extend(per_doc)
            all_macro_per_ext[ext_name][1].extend(confs_suite)
            all_macro_per_ext[ext_name][2].extend(corrs_suite)

        suites_out[sk] = {
            "corpus_dir": str(corpus_dir),
            "doc_count": len(manifest["documents"]),
            "extractors": suite_extractors,
        }

    if len(selected_suites) > 1:
        combined_ext: dict[str, Any] = {}
        for ext_name, _, label in active_specs:
            docs_all, confs_all, corrs_all, _ = all_macro_per_ext[ext_name]
            combined_ext[ext_name] = {
                "label": label,
                "macro_metrics": _aggregate_records(docs_all, confs_all, corrs_all),
            }
        suites_out["macro_all_suites"] = {
            "doc_count": sum(s["doc_count"] for s in suites_out.values()),
            "extractors": combined_ext,
        }

    adapter_res = evaluate_adapter_suite(fixtures_dir) if include_adapters else {}
    payload: dict[str, Any] = {
        "version": "1.0.0",
        "platform": sys.platform,
        "suites": suites_out,
        "adapter_suite": adapter_res,
    }

    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "benchmark_v1_results.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    md_report = format_markdown_report(payload)
    (out_dir / "BENCHMARK_V1_REPORT.md").write_text(md_report, encoding="utf-8")
    tex_table = format_latex_table(payload)
    (out_dir / "benchmark_v1_table.tex").write_text(tex_table, encoding="utf-8")
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description="SuperExtract v1.0.0 isolated-subprocess benchmark.")
    parser.add_argument(
        "--worker",
        nargs=3,
        metavar=("EXTRACTOR", "PDF_PATH", "MODE_ARG"),
        default=None,
        help="Run a single extractor on a single PDF in an isolated process and emit JSON.",
    )
    parser.add_argument(
        "--suite",
        choices=["all", "synthetic", "challenge", "pdflatex"],
        default="all",
        help="Benchmark suite to run (default: all).",
    )
    parser.add_argument(
        "--extractors",
        nargs="*",
        default=None,
        help="Optional subset of extractor names to evaluate.",
    )
    parser.add_argument("--synthetic-dir", type=Path, default=Path("benchmarks/corpus"))
    parser.add_argument("--challenge-dir", type=Path, default=Path("benchmarks/challenge_corpus"))
    parser.add_argument("--pdflatex-dir", type=Path, default=Path("benchmarks/pdflatex_corpus"))
    parser.add_argument("--fixtures-dir", type=Path, default=Path("benchmarks/fixtures"))
    parser.add_argument("--out-dir", type=Path, default=Path("results"))
    parser.add_argument("--skip-adapters", action="store_true")
    parser.add_argument("--timeout", type=int, default=120)
    args = parser.parse_args()

    if args.worker is not None:
        ext_name, pdf_str, mode_arg = args.worker
        sys.exit(_worker_entrypoint(ext_name, Path(pdf_str), mode_arg))

    payload = run_benchmark_v1(
        suite=args.suite,
        extractors=args.extractors,
        synthetic_dir=args.synthetic_dir,
        challenge_dir=args.challenge_dir,
        pdflatex_dir=args.pdflatex_dir,
        fixtures_dir=args.fixtures_dir,
        out_dir=args.out_dir,
        include_adapters=not args.skip_adapters,
        timeout=args.timeout,
    )
    print(format_markdown_report(payload))


if __name__ == "__main__":
    main()
