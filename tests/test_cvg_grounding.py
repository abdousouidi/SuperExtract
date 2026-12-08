"""CVG (cell-level visual grounding) tests.

The deterministic ink check: measurements whose bbox points at an empty page
region (binding-inversion residue) are flagged ``bbox_ink_missing``, penalized,
and barred from auto-acceptance; measurements over real content are untouched.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from superextract import Pipeline  # noqa: E402
from superextract.graph.model import DocumentGraph, MeasurementRecord  # noqa: E402
from superextract.metrology.verifier import calibrate_and_verify_graph  # noqa: E402

_L1 = Path(__file__).resolve().parent.parent / "benchmarks" / "pdflatex_corpus" / "L1_physics_thermal_twocol.pdf"


def test_real_measurements_not_ink_flagged() -> None:
    res = Pipeline(preset="apex", calibrated_confidence=False).run(str(_L1), si_normalize=True)
    flagged = [m for m in res.measurements if "bbox_ink_missing" in (m.review_flags or [])]
    assert flagged == [], (
        f"real measurements must not be ink-flagged: {[(m.raw, m.bbox) for m in flagged]}"
    )


def test_empty_region_bbox_is_ink_flagged(tmp_path) -> None:
    """Fabricate a measurement whose bbox points at a blank page corner."""
    res = Pipeline(preset="apex", calibrated_confidence=False).run(str(_L1), si_normalize=True)
    real = next(
        (m for m in res.measurements if m.bbox is not None and m.page >= 1),
        None,
    )
    assert real is not None, "corpus doc should yield a bbox measurement"
    # blank corner: bottom-right of page 1, far from any content
    ghost = MeasurementRecord(
        raw="99.9 mg",
        value=99.9,
        unit="mg",
        canonical="99.9 mg",
        page=1,
        bbox=(500.0, 780.0, 560.0, 800.0),  # bottom-right margin (blank)
        node_id=real.node_id,
        entity="Ghost",
        property_name="ghost mass",
        source="table_cell",
        confidence=0.9,
        start=0,
        end=7,
    )
    g2 = DocumentGraph(source_path=res.graph.source_path, backend=res.graph.backend)
    g2.nodes = list(res.graph.nodes)
    g2.tables = list(res.graph.tables)
    g2.measurements = [ghost]
    calibrate_and_verify_graph(
        g2,
        pdf_path=str(_L1),
        verify_numbers="off",
        apply_calibration_map=False,
    )
    assert "bbox_ink_missing" in (ghost.review_flags or [])
    assert ghost.auto_accept is False
    assert ghost.confidence < 0.9


def test_ink_flag_confidence_penalty_direction() -> None:
    """The penalty is multiplicative (×0.70) — a high-base ghost stays below
    its uncalibrated base but above the floor."""
    res = Pipeline(preset="apex", calibrated_confidence=False).run(str(_L1), si_normalize=True)
    real = next(m for m in res.measurements if m.bbox is not None and m.page >= 1)
    ghost = MeasurementRecord(
        raw="99.9 mg",
        value=99.9,
        unit="mg",
        canonical="99.9 mg",
        page=1,
        bbox=(500.0, 780.0, 560.0, 800.0),
        node_id=real.node_id,
        entity="Ghost",
        property_name="ghost mass",
        source="table_cell",
        confidence=0.9,
        start=0,
        end=7,
    )
    g2 = DocumentGraph(source_path=res.graph.source_path, backend=res.graph.backend)
    g2.nodes = list(res.graph.nodes)
    g2.tables = list(res.graph.tables)
    g2.measurements = [ghost]
    calibrate_and_verify_graph(
        g2,
        pdf_path=str(_L1),
        verify_numbers="off",
        apply_calibration_map=False,
    )
    # ghost confidence must be well below the real measurement's (penalized)
    assert ghost.confidence < real.confidence
