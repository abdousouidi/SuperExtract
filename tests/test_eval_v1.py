"""Tests for SuperExtract v1.0.0 evaluation metrics, pdflatex/challenge corpora, fixtures, and isolated RSS."""

from __future__ import annotations

import json
from pathlib import Path
import sys

_ROOT = str(Path(__file__).resolve().parent.parent)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

import pymupdf
import pytest

from benchmarks.benchmark_v1 import (
    ru_maxrss_to_mb,
    run_benchmark_v1,
    run_worker_subprocess,
)
from benchmarks.hard_challenge_corpus import generate_hard_challenge_corpus
from benchmarks.pdflatex_corpus import find_pdflatex, generate_pdflatex_corpus
from superextract.eval import (
    citation_link_f1,
    expected_calibration_error,
    provenance_coverage,
    relational_measurement_f1,
    si_quantity_f1,
)
from superextract.graph.model import CitationLink, GraphNode, MeasurementRecord


def test_expected_calibration_error_edges_and_exact_math() -> None:
    assert expected_calibration_error([], []) == 0.0

    with pytest.raises(ValueError):
        expected_calibration_error([0.5], [True, False])
    with pytest.raises(ValueError):
        expected_calibration_error([0.5], [True], n_bins=0)

    # Perfectly calibrated bin: 1/4 positive at 0.25 confidence -> ECE = 0.0
    assert expected_calibration_error(
        [0.25, 0.25, 0.25, 0.25],
        [True, False, False, False],
        n_bins=10,
    ) == pytest.approx(0.0)

    # Clamping out-of-bounds confidences [-0.5 -> 0.0, 1.4 -> 1.0]
    assert expected_calibration_error([-0.5, 1.4], [0, 1], n_bins=10) == pytest.approx(0.0)

    # Known two-bin miscalibration:
    # Bin 1 ([0.1, 0.2)): 2 items @ 0.15, 1 positive -> |0.5 - 0.15| = 0.35
    # Bin 8 ([0.8, 0.9)): 2 items @ 0.85, 1 positive -> |0.5 - 0.85| = 0.35
    ece = expected_calibration_error([0.15, 0.15, 0.85, 0.85], [True, False, True, False], n_bins=10)
    assert ece == pytest.approx(0.35)
    assert 0.0 <= ece <= 1.0


def test_relational_measurement_f1_matching_units_and_dataclasses() -> None:
    assert relational_measurement_f1([], []) == {
        "f1": 1.0,
        "precision": 1.0,
        "recall": 1.0,
        "value_unit_f1": 1.0,
    }
    assert relational_measurement_f1([{"entity": "A", "property_name": "P", "value": 1.0, "unit": "m"}], []) == {
        "f1": 0.0,
        "precision": 0.0,
        "recall": 0.0,
        "value_unit_f1": 0.0,
    }

    gt = [
        {"entity": "Cu-OFHC", "property_name": "Thermal Conductivity", "value": 398.0, "unit": "W/mK"},
        {"entity": "Stage", "property_name": "Acceleration", "value": 9.81, "unit": "m/s²"},
        {"entity": "Al2O3", "property_name": "Thickness", "value": 12.5, "unit": "µm"},
    ]

    pred_records = [
        # Exact via MeasurementRecord + unit alias W/(m·K) + token containment "Conductivity"
        MeasurementRecord(
            raw="398.0 W/(m·K)",
            value=398.2,  # rel diff ~5e-4 <= 1e-3
            unit="W/(m·K)",
            canonical="398.2 W/mK",
            page=1,
            bbox=(10.0, 20.0, 80.0, 32.0),
            entity="Cu-OFHC",
            property_name="Conductivity",
        ),
        # Unit alias m/s^2 == m/s²
        MeasurementRecord(
            raw="9.81 m/s^2",
            value=9.81,
            unit="m/s^2",
            canonical="9.81 m/s²",
            page=1,
            bbox=(10.0, 40.0, 80.0, 52.0),
            entity="Stage",
            property_name="Acceleration",
        ),
        # Subscript normalization Al₂O₃ == Al2O3
        {
            "entity": "Al₂O₃",
            "property_name": "Thickness",
            "value": 12.5,
            "unit": "um",
        },
    ]
    res = relational_measurement_f1(pred_records, gt)
    assert res["precision"] == pytest.approx(1.0)
    assert res["recall"] == pytest.approx(1.0)
    assert res["f1"] == pytest.approx(1.0)
    assert res["value_unit_f1"] == pytest.approx(1.0)

    # Unlinked measurements (empty entity/property) must NOT score relational F1, only value_unit_f1
    unlinked = [{"entity": None, "property_name": None, "value": 398.0, "unit": "W/mK"}]
    res_unlinked = relational_measurement_f1(unlinked, gt[:1])
    assert res_unlinked["f1"] == pytest.approx(0.0)
    assert res_unlinked["value_unit_f1"] == pytest.approx(1.0)

    # Disjoint entity tokens sharing generic noun ("copper alloy" vs "titanium alloy") must not match
    res_disjoint = relational_measurement_f1(
        [{"entity": "Copper alloy", "property_name": "Density", "value": 8.96, "unit": "g/cm³"}],
        [{"entity": "Titanium alloy", "property_name": "Density", "value": 8.96, "unit": "g/cm³"}],
    )
    assert res_disjoint["f1"] == pytest.approx(0.0)
    assert res_disjoint["value_unit_f1"] == pytest.approx(1.0)


def test_citation_link_f1_normalization_and_multiset() -> None:
    assert citation_link_f1([], []) == {"precision": 1.0, "recall": 1.0, "f1": 1.0}
    assert citation_link_f1(["[1]"], []) == {"precision": 0.0, "recall": 0.0, "f1": 0.0}

    pred = ["[1, 2]", "[3–5]", "(Smith et al. 2023)", "Jones & Lee (2021)"]
    gt = ["[1]", "[2]", "[3]", "[4]", "[5]", "(Smith et al., 2023)", "[Jones and Lee, 2021]"]
    res = citation_link_f1(pred, gt)
    assert res["precision"] == pytest.approx(1.0)
    assert res["recall"] == pytest.approx(1.0)
    assert res["f1"] == pytest.approx(1.0)

    # Duplicate citation penalizes precision & works with CitationLink objects
    dup_res = citation_link_f1(
        [
            CitationLink(marker="[1]", page=1, node_id="n1"),
            CitationLink(marker="[1]", page=1, node_id="n2"),
        ],
        ["[1]"],
    )
    assert dup_res["precision"] == pytest.approx(0.5)
    assert dup_res["recall"] == pytest.approx(1.0)
    assert dup_res["f1"] == pytest.approx(2.0 / 3.0)


def test_provenance_coverage_validation() -> None:
    assert provenance_coverage([]) == {"page_coverage": 0.0, "bbox_coverage": 0.0}

    items = [
        MeasurementRecord(
            raw="12.5 µm",
            value=12.5,
            unit="µm",
            canonical="12.5 µm",
            page=1,
            bbox=(10.0, 20.0, 50.0, 32.0),
        ),
        GraphNode(node_id="n1", kind="paragraph", page=2, text="hi", bbox=(10.0, 20.0, 10.0, 32.0)),  # degenerate width=0
        {"page": 0, "bbox": (10.0, 20.0, 40.0, 30.0)},  # invalid page 0
        {"page": True, "bbox": (float("nan"), 20.0, 40.0, 30.0)},  # bool page & NaN bbox
    ]
    cov = provenance_coverage(items)
    assert cov["page_coverage"] == pytest.approx(2.0 / 4.0)
    assert cov["bbox_coverage"] == pytest.approx(2.0 / 4.0)


def test_pdflatex_and_challenge_corpora_compile_cleanly(tmp_path: Path) -> None:
    if find_pdflatex() is None:
        pytest.skip("pdflatex not installed in this environment")

    latex_dir_a = tmp_path / "pdflatex_a"
    latex_dir_b = tmp_path / "pdflatex_b"
    manifest_l = generate_pdflatex_corpus(latex_dir_a)
    generate_pdflatex_corpus(latex_dir_b)

    assert manifest_l["count"] == 6
    expected_l = [
        "L1_physics_thermal_twocol",
        "L2_biomed_pharmacology",
        "L3_electrochem_batteries",
        "L4_chemistry_catalysis_multipage",
        "L5_ml_systems_benchmarks",
        "L6_metrology_uncertainty",
    ]
    for stem in expected_l:
        pdf_p = latex_dir_a / f"{stem}.pdf"
        tex_p = latex_dir_a / f"{stem}.tex"
        gt_p = latex_dir_a / f"{stem}.gt.json"
        assert pdf_p.is_file() and pdf_p.stat().st_size > 1000
        assert tex_p.is_file()
        assert gt_p.is_file()
        # AST ground truth must be byte-for-byte deterministic
        assert gt_p.read_bytes() == (latex_dir_b / f"{stem}.gt.json").read_bytes()

        gt = json.loads(gt_p.read_text(encoding="utf-8"))
        assert gt["title"]
        assert len(gt["authors"]) >= 2
        assert gt["abstract"]
        assert gt["doi"]
        assert len(gt["tables"]) >= 1
        assert len(gt["si_quantities"]) >= 10
        assert len(gt["relational_measurements"]) >= 10
        assert len(gt["citations"]) >= 4
        assert len(gt["negative_controls"]) >= 3

        doc = pymupdf.open(str(pdf_p))
        assert len(doc) == gt["pages"]
        doc.close()

    # L4 must span 2 pages with stitched 6-row table
    gt_l4 = json.loads((latex_dir_a / "L4_chemistry_catalysis_multipage.gt.json").read_text(encoding="utf-8"))
    assert gt_l4["pages"] == 2
    assert len(gt_l4["tables"]) == 1
    assert len(gt_l4["tables"][0]) == 7  # 1 header + 6 catalyst rows

    # L1 must compile with concise uncertainty in PDF text and canonicalized unit in GT
    doc_l1 = pymupdf.open(str(latex_dir_a / "L1_physics_thermal_twocol.pdf"))
    l1_txt = "\n".join(p.get_text("text") for p in doc_l1)
    doc_l1.close()
    assert "12.5(3)" in l1_txt
    gt_l1 = json.loads((latex_dir_a / "L1_physics_thermal_twocol.gt.json").read_text(encoding="utf-8"))
    assert any(q["value"] == 12.5 and q["unit"] == "W/mK" and q.get("uncertainty") == 0.3 for q in gt_l1["si_quantities"])

    # L5 negative controls check
    gt_l5 = json.loads((latex_dir_a / "L5_ml_systems_benchmarks.gt.json").read_text(encoding="utf-8"))
    for token in ("4K", "A100", "2024", "ResNet-50", "Section 2A"):
        assert token in gt_l5["negative_controls"]

    # Check SI fallback & canonicalization on L1/L6 units
    si_res = si_quantity_f1("Thermal conductivity 12.5 W/(m·K) and expansion -3.4e-5 K^-1", [(12.5, "W/mK"), (-3.4e-5, "K⁻¹")])
    assert si_res["f1"] == pytest.approx(1.0)

    # Hard challenge corpus (H1..H6) with real pdflatex H1
    chal_dir = tmp_path / "challenge"
    manifest_h = generate_hard_challenge_corpus(chal_dir)
    assert manifest_h["count"] == 6
    assert (chal_dir / "H1_latex_siunitx_paper.tex").is_file()
    assert (chal_dir / "H1_latex_siunitx_paper.pdf").is_file()
    doc_h4 = pymupdf.open(str(chal_dir / "H4_scanned_table_and_prose_bbox.pdf"))
    assert doc_h4[0].get_text("text").strip() == ""
    doc_h4.close()


def test_adapter_fixtures_conform_to_external_schemas() -> None:
    fixtures_dir = Path(_ROOT) / "benchmarks" / "fixtures"

    docling = json.loads((fixtures_dir / "docling_sample.json").read_text(encoding="utf-8"))
    assert docling["schema_name"] == "DoclingDocument"
    assert docling["texts"][0]["prov"][0]["bbox"]["coord_origin"] == "BOTTOMLEFT"
    assert len(docling["tables"][0]["data"]["grid"]) == 4

    mineru = json.loads((fixtures_dir / "mineru_sample.json").read_text(encoding="utf-8"))
    assert isinstance(mineru, list)
    assert any(item["type"] == "table" and "colspan" in item["table_body"] for item in mineru)
    assert any(item["type"] == "equation" and "latex" in item for item in mineru)
    assert all("page_idx" in item for item in mineru)

    marker = json.loads((fixtures_dir / "marker_sample.json").read_text(encoding="utf-8"))
    assert marker["block_type"] == "Document"
    page_children = marker["children"][0]["children"]
    assert any(c["block_type"] == "Table" and "<table>" in c["html"] for c in page_children)
    assert all("bbox" in c for c in page_children)


def test_isolated_subprocess_rss_and_benchmark_v1_smoke(tmp_path: Path) -> None:
    assert ru_maxrss_to_mb(104_857_600, platform="darwin") == pytest.approx(100.0)
    assert ru_maxrss_to_mb(102_400, platform="linux") == pytest.approx(100.0)

    if find_pdflatex() is None:
        pytest.skip("pdflatex not installed in this environment")

    pdflatex_dir = tmp_path / "pdflatex"
    generate_pdflatex_corpus(pdflatex_dir)
    l1_pdf = pdflatex_dir / "L1_physics_thermal_twocol.pdf"

    w_res = run_worker_subprocess("pymupdf", l1_pdf, "default")
    assert w_res["status"] == "ok"
    assert w_res["peak_rss_mb"] > 5.0
    assert w_res["time_s"] >= 0.0
    assert "Phonon Thermal Transport" in w_res["markdown"]

    out_dir = tmp_path / "results"
    payload = run_benchmark_v1(
        suite="pdflatex",
        extractors=["pymupdf", "pdftotext"],
        pdflatex_dir=pdflatex_dir,
        out_dir=out_dir,
        include_adapters=False,
    )
    assert "pdflatex" in payload["suites"]
    assert (out_dir / "benchmark_v1_results.json").is_file()
    md_text = (out_dir / "BENCHMARK_V1_REPORT.md").read_text(encoding="utf-8")
    tex_text = (out_dir / "benchmark_v1_table.tex").read_text(encoding="utf-8")
    for col in ("Edit Sim", "Rel Meas F1", "Citation F1", "Page Prov", "BBox Prov", "ECE", "Peak RSS (MB)"):
        assert col in md_text
    assert "\\begin{tabular}" in tex_text
