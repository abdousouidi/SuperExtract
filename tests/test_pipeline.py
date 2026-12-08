"""Comprehensive tests for SuperExtract Phase 2 pipeline, fusion, and public API."""

from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

import pymupdf
import pytest

import superextract
from benchmarks.generate_corpus import generate_corpus
from superextract import (
    DocumentBlock,
    ExtractionResult,
    Pipeline,
    SIQuantity,
    __version__,
    extract,
    extract_batch,
)
from superextract.backends.base import PageExtraction, PageStats, TableBlock
from superextract.backends.docling_backend import DoclingBackend
from superextract.backends.mineru_backend import MinerUBackend
from superextract.backends.ocr_backend import OCRBackend
from superextract.backends.pdfplumber_backend import PdfPlumberBackend
from superextract.backends.pymupdf_backend import PyMuPDFBackend
from superextract.eval.metrics import evaluate_document, table_structural_f1, tables_macro_teds
from superextract.pipeline import (
    bbox_iou,
    table_cell_jaccard,
    table_quality_score,
    text_quality_score,
)


@pytest.fixture(scope="module")
def corpus_dir(tmp_path_factory: pytest.TempPathFactory) -> Path:
    target = tmp_path_factory.mktemp("corpus")
    generate_corpus(target)
    return target


def _load_gt(corpus_dir: Path, stem: str) -> dict:
    return json.loads((corpus_dir / f"{stem}.gt.json").read_text(encoding="utf-8"))


class TestValidationAndScoringHelpers:
    def test_init_validation_errors(self):
        with pytest.raises(ValueError, match="Invalid mode"):
            Pipeline(mode="turbo")
        with pytest.raises(ValueError, match="Invalid image_mode"):
            Pipeline(image_mode="svg")
        with pytest.raises(ValueError, match="Invalid decimal_comma"):
            Pipeline(decimal_comma="always")

    def test_bbox_iou_and_table_jaccard(self):
        assert bbox_iou(None, (0, 0, 10, 10)) == 0.0
        assert bbox_iou((0, 0, 10, 10), (20, 20, 30, 30)) == 0.0
        assert bbox_iou((0, 0, 10, 10), (0, 0, 10, 10)) == pytest.approx(1.0)
        assert bbox_iou((0, 0, 10, 10), (5, 0, 15, 10)) == pytest.approx(50.0 / 150.0)

        t1 = [["Metric", "Value"], ["Length", "1.25 m"]]
        t2 = [["Metric", "Value"], ["Length", "1.25 m"], ["Mass", "2.0 kg"]]
        assert table_cell_jaccard(t1, t1) == pytest.approx(1.0)
        assert table_cell_jaccard(t1, t2) == pytest.approx(5.0 / 8.0)
        assert table_cell_jaccard(t1, []) == 0.0

    def test_table_quality_score_rewards_and_penalties(self):
        good = [["Param", "Value"], ["Temp", "25 °C"], ["Pressure", "101 kPa"]]
        one_row = [["OnlyHeader", "Value"]]
        one_col = [["Col"], ["Val1"], ["Val2"]]
        giant_prose = [
            ["ColA", "ColB"],
            ["A " * 70, "B " * 70],
            ["C " * 70, "D " * 70],
        ]
        sparse = [["A", "B", "C"], ["1", "", ""], ["", "", ""]]

        s_good = table_quality_score(good)
        assert s_good == pytest.approx(1.0)
        assert table_quality_score([]) == 0.0
        assert table_quality_score(one_row) < 0.35
        assert table_quality_score(one_col) < 0.35
        assert table_quality_score(giant_prose) < 0.30
        assert table_quality_score(sparse) < s_good

    def test_text_quality_score_anti_gaming(self):
        clean_structured = (
            "# Title\n\n"
            "## 1. Methods\n\n"
            "Measurements recorded at 25 °C and 12.5 µm across three replicates.\n\n"
            "| Sample | Value |\n| --- | --- |\n| A1 | 10.0 |\n"
        )
        base64_bloat = "Tiny stub.\n\n![img](data:image/png;base64," + ("A" * 50_000) + ")"
        cid_garbage = "(cid:12)(cid:34)(cid:56)\ufffd" * 80
        flat_text = "Title\nMeasurements recorded at 25 C."

        assert text_quality_score("") == 0.0
        assert text_quality_score(clean_structured) > text_quality_score(flat_text)
        assert text_quality_score(clean_structured) > text_quality_score(base64_bloat)
        assert text_quality_score(clean_structured) > text_quality_score(cid_garbage)
        assert text_quality_score(cid_garbage) == 0.0


class TestCorpusEndToEndPipeline:
    def test_mixed_native_and_scanned_per_page_ocr(self, corpus_dir: Path, monkeypatch):
        if shutil.which("tesseract") is None:
            pytest.skip("tesseract binary not installed")

        pdf = corpus_dir / "04_mixed_native_and_scanned.pdf"
        seen_indices: list[list[int]] = []
        orig_extract_pages = OCRBackend.extract_pages

        def spy_extract_pages(self, path, page_indices, *args, **kwargs):
            seen_indices.append(list(page_indices))
            return orig_extract_pages(self, path, page_indices, *args, **kwargs)

        monkeypatch.setattr(OCRBackend, "extract_pages", spy_extract_pages)

        res = Pipeline(backend="auto", mode="auto").run(pdf)
        assert seen_indices == [[1]]  # ONLY 0-based page 1 (page 2); healthy page 1 skipped
        assert res.metadata["ocr_pages"] == [2]
        assert "ocr-tesseract" in res.backend
        assert res.pages[0].stats is not None and res.pages[0].stats.ocr_triggered is False
        assert res.pages[1].stats is not None and res.pages[1].stats.ocr_triggered is True
        assert "NATIVE_PAGE_1_ANCHOR" in res.markdown
        assert "SCANNED PAGE TWO" in res.markdown
        assert "15.0 kV" in res.markdown
        assert "300 nm" in res.markdown

    def test_two_column_paper_order_and_header_stripping(self, corpus_dir: Path):
        pdf = corpus_dir / "02_two_column_paper.pdf"
        gt = _load_gt(corpus_dir, "02_two_column_paper")
        res = Pipeline(backend="auto", mode="auto").run(pdf)
        ev = evaluate_document(res.markdown, res.tables, gt)

        assert ev["reading_order_tau"] >= 0.85
        assert ev["header_footer_leak_rate"] == 0.0
        assert res.metadata["columns_per_page"] == {1: 2, 2: 2, 3: 2}

    def test_tables_bordered_and_booktabs_fusion(self, corpus_dir: Path):
        pdf = corpus_dir / "03_tables_bordered_and_booktabs.pdf"
        gt = _load_gt(corpus_dir, "03_tables_bordered_and_booktabs")
        res = Pipeline(backend="auto", mode="auto").run(pdf)

        tbl_eval = table_structural_f1(res.tables, gt["tables"])
        teds = tables_macro_teds(res.tables, gt["tables"])
        assert tbl_eval["f1"] == pytest.approx(1.0)
        assert teds == pytest.approx(1.0)
        assert len(res.tables) == 2
        assert len(res.pages) == 2
        assert len(res.pages[0].tables) == 1
        assert len(res.pages[1].tables) == 1
        assert "| Alloy-A1 |" in res.pages[0].markdown
        assert "| Copper-OFHC |" in res.pages[1].markdown
        # Verify raw unformatted fragments of booktabs table are replaced, not duplicated.
        assert res.markdown.count("Copper-OFHC") == 1
        assert res.markdown.count("Alloy-A1") == 1

    def test_page_gated_pdfplumber_skipped_on_prose_docs(self, corpus_dir: Path, monkeypatch):
        plumber_calls: list[str | None] = []
        orig_extract = PdfPlumberBackend.extract

        def spy_extract(self, path, pages=None, **kwargs):
            plumber_calls.append(pages)
            return orig_extract(self, path, pages=pages, **kwargs)

        monkeypatch.setattr(PdfPlumberBackend, "extract", spy_extract)

        for stem in ("01_single_col_si", "02_two_column_paper"):
            res = Pipeline(backend="auto", mode="auto").run(corpus_dir / f"{stem}.pdf")
            assert res.metadata["pdfplumber_pages"] == []
            assert "pdfplumber" not in res.backend
        assert plumber_calls == []

    def test_noisy_encoding_scripts_and_table_header_inheritance(self, corpus_dir: Path):
        pdf = corpus_dir / "07_noisy_encoding_and_scripts.pdf"
        gt = _load_gt(corpus_dir, "07_noisy_encoding_and_scripts")

        res = Pipeline(backend="auto", mode="auto").run(pdf, si_normalize=True)
        for expected in (
            "1.5 × 10⁻³ m",
            "25 m²",
            "CO₂",
            "H₂O",
            "4.7 kΩ",
            "-5.2 °C",
            "10 Å",
            "3.3 V",
            "filter",
            "flow",
            "500 µm",
            "9.81 ± 0.02 m/s²",
            "10–20 °C",
        ):
            assert expected in res.markdown

        # All 5 negative controls preserved verbatim
        for neg in gt["negative_controls"]:
            assert neg in res.markdown

        inherited = [q for q in res.quantities if q.source == "table_header_inherited"]
        assert len(inherited) == 4
        assert [(q.value, q.unit, q.page) for q in inherited] == [
            (12.5, "µm", 2),
            (25.0, "°C", 2),
            (40.0, "µm", 2),
            (85.0, "°C", 2),
        ]
        for q in inherited:
            assert q.si_base_value is not None
            assert q.si_base_unit is not None
            assert q.dimension is not None
        assert inherited[0].si_base_value == pytest.approx(12.5e-6)
        assert inherited[0].dimension == "L"
        assert inherited[1].si_base_value == pytest.approx(298.15)
        assert inherited[1].dimension == "Θ"

        ev = evaluate_document(res.markdown, res.tables, gt, pred_quantities=res.quantities)
        assert ev["si_f1"] == pytest.approx(1.0)
        assert ev["negative_preservation_rate"] == pytest.approx(1.0)

    def test_scanned_two_column_ocr_reading_order_and_quantities(self, corpus_dir: Path):
        if shutil.which("tesseract") is None:
            pytest.skip("tesseract binary not installed")

        pdf = corpus_dir / "08_scanned_two_column.pdf"
        gt = _load_gt(corpus_dir, "08_scanned_two_column")
        res = Pipeline(backend="auto", mode="auto").run(pdf, si_normalize=True)

        assert res.metadata["ocr_pages"] == [1]
        assert res.metadata["columns_per_page"] == {1: 2}
        ev = evaluate_document(res.markdown, res.tables, gt, pred_quantities=res.quantities)
        min_tau = 0.55 if sys.platform == "linux" else 0.85
        assert ev["reading_order_tau"] >= min_tau
        if "SCAN_LEFT_2" in res.markdown and "SCAN_RIGHT_1" in res.markdown:
            assert res.markdown.index("SCAN_LEFT_2") < res.markdown.index("SCAN_RIGHT_1")
        else:
            # Ubuntu Tesseract 5.3 occasionally drops underscores in synthetic markers;
            # verify left-column prose still precedes right-column prose.
            assert res.markdown.index("24.5") < res.markdown.index("450")
        qty_pairs = {(round(q.value, 2), q.unit) for q in res.quantities}
        assert (24.5, "kV") in qty_pairs
        assert (450.0, "MHz") in qty_pairs

    def test_si_normalization_on_off_and_negative_controls(self, corpus_dir: Path, tmp_path: Path):
        pdf1 = corpus_dir / "01_single_col_si.pdf"
        gt1 = _load_gt(corpus_dir, "01_single_col_si")

        res_no_si = Pipeline(backend="auto").run(pdf1, si_normalize=False)
        assert res_no_si.quantities == []
        assert res_no_si.metadata["si_normalize"] is False

        res_si = Pipeline(backend="auto").run(pdf1, si_normalize=True)
        assert len(res_si.quantities) == len(gt1["si_quantities"])
        ev = evaluate_document(res_si.markdown, res_si.tables, gt1)
        assert ev["si_f1"] >= 0.95
        assert ev["negative_preservation_rate"] == pytest.approx(1.0)
        for neg in gt1["negative_controls"]:
            assert neg in res_si.markdown

        # Verify si_normalize=False keeps raw European commas/unspaced units untouched.
        raw_pdf = tmp_path / "raw_si.pdf"
        with pymupdf.open() as doc:
            p = doc.new_page()
            p.insert_text((72, 72), "Raw span 1,23 m and 500um.", fontsize=11)
            doc.save(raw_pdf)
        raw_res = Pipeline(backend="auto").run(raw_pdf, si_normalize=False)
        assert "1,23 m" in raw_res.markdown
        assert "500um" in raw_res.markdown
        assert raw_res.quantities == []

    def test_european_decimal_comma_auto_vs_force(self, corpus_dir: Path):
        pdf5 = corpus_dir / "05_european_decimal_datasheet.pdf"

        res_raw = Pipeline(backend="auto").run(pdf5, si_normalize=False)
        assert "1,25 m" in res_raw.markdown
        assert res_raw.tables[0][1][1] == "1,25"
        assert res_raw.quantities == []

        res_auto = Pipeline(backend="auto", decimal_comma="auto").run(pdf5, si_normalize=True)
        assert "1.25 m" in res_auto.markdown
        assert "0.05 µm" in res_auto.markdown
        assert res_auto.tables[0][1][1] == "1,25"

        res_force = Pipeline(backend="auto", decimal_comma="force").run(pdf5, si_normalize=True)
        assert "1.25 m" in res_force.markdown
        assert res_force.tables[0][1][1] == "1.25"
        assert res_force.tables[0][2][1] == "0.05"
        assert "| Baseline Length | 1.25 | m |" in res_force.markdown

    def test_page_slicing_does_not_leak_other_pages(self, corpus_dir: Path):
        pdf4 = corpus_dir / "04_mixed_native_and_scanned.pdf"
        res4 = Pipeline(backend="auto", mode="auto").run(pdf4, pages="1")
        assert res4.metadata["pages"] == 1
        assert len(res4.pages) == 1
        assert res4.metadata["ocr_pages"] == []
        assert "NATIVE_PAGE_1_ANCHOR" in res4.markdown
        assert "SCANNED PAGE TWO" not in res4.markdown

        pdf3 = corpus_dir / "03_tables_bordered_and_booktabs.pdf"
        res3 = Pipeline(backend="auto", mode="auto").run(pdf3, pages="1")
        assert res3.metadata["pages"] == 1
        assert len(res3.tables) == 1
        assert "Alloy-A1" in res3.markdown
        assert "Copper-OFHC" not in res3.markdown

    def test_modes_fast_and_ensemble_without_cli_backends(self, corpus_dir: Path, monkeypatch):
        pdf3 = corpus_dir / "03_tables_bordered_and_booktabs.pdf"
        fast_res = Pipeline(backend="auto", mode="fast").run(pdf3)
        assert fast_res.metadata["mode"] == "fast"
        assert "pdfplumber" not in fast_res.backend
        assert len(fast_res.tables) == 1  # bordered table only in fast mode

        monkeypatch.setattr(DoclingBackend, "available", lambda self: False)
        monkeypatch.setattr(MinerUBackend, "available", lambda self: False)
        ens_res = Pipeline(backend="auto", mode="ensemble").run(pdf3)
        assert ens_res.metadata["mode"] == "ensemble"
        assert ens_res.warnings == []
        assert len(ens_res.tables) == 2


class TestMockedTableFusionAndEnsemble:
    def test_matched_table_prefers_higher_scoring_pdfplumber(self, tmp_path: Path, monkeypatch):
        dummy = tmp_path / "dummy.pdf"
        dummy.write_bytes(b"%PDF-1.4\n")

        bad_rows = [["Metric | Value", ""]]
        good_rows = [["Metric", "Value"], ["Length", "1,25 m"], ["Mass", "2,0 kg"]]

        py_res = ExtractionResult(
            backend="pymupdf",
            markdown=f"Intro.\n\n| Metric \\| Value |  |\n| --- | --- |\n\nOutro.",
            tables=[bad_rows],
            table_blocks=[TableBlock(page=1, rows=bad_rows, bbox=(50.0, 100.0, 300.0, 200.0), source_backend="pymupdf")],
            pages=[
                PageExtraction(
                    page=1,
                    markdown="Intro.\n\n| Metric \\| Value |  |\n| --- | --- |\n\nOutro.",
                    tables=[TableBlock(page=1, rows=bad_rows, bbox=(50.0, 100.0, 300.0, 200.0), source_backend="pymupdf")],
                    stats=PageStats(1, "pymupdf", 120, 1.0, 0.0, table_count=1),
                )
            ],
        )
        pl_res = ExtractionResult(
            backend="pdfplumber",
            markdown="",
            tables=[good_rows],
            table_blocks=[TableBlock(page=1, rows=good_rows, bbox=(52.0, 102.0, 298.0, 198.0), source_backend="pdfplumber")],
            pages=[],
        )

        monkeypatch.setattr(PyMuPDFBackend, "available", lambda self: True)
        monkeypatch.setattr(PyMuPDFBackend, "extract", lambda self, *a, **kw: py_res)
        monkeypatch.setattr(PdfPlumberBackend, "available", lambda self: True)
        monkeypatch.setattr(PdfPlumberBackend, "extract", lambda self, *a, **kw: pl_res)
        monkeypatch.setattr(OCRBackend, "available", lambda self: False)

        res = Pipeline(backend="auto", mode="auto").run(dummy)
        assert len(res.tables) == 1
        assert res.tables[0] == [["Metric", "Value"], ["Length", "1.25 m"], ["Mass", "2.0 kg"]]
        assert res.markdown.index("Intro.") < res.markdown.index("| Length | 1.25 m |") < res.markdown.index("Outro.")
        assert res.table_blocks[0].score == pytest.approx(1.0)

    def test_unmatched_pdfplumber_table_replaces_prose_and_stays_on_page(self, tmp_path: Path, monkeypatch):
        dummy = tmp_path / "two_pages.pdf"
        dummy.write_bytes(b"%PDF-1.4\n")

        p1_tbl = [["Material", "Conductivity"], ["Copper", "398 W/mK"], ["Silicon", "148 W/mK"]]
        p1_only_tbl = [["Ion", "Charge"], ["Na", "+1"], ["Ca", "+2"]]

        py_res = ExtractionResult(
            backend="pymupdf",
            markdown="",
            tables=[],
            table_blocks=[],
            pages=[
                PageExtraction(
                    page=1,
                    markdown=(
                        "# Results\n\n"
                        "Material Conductivity\nCopper 398 W/mK\nSilicon 148 W/mK\n\n"
                        "Trailing paragraph on page one with long enough narrative text."
                    ),
                    tables=[],
                    stats=PageStats(1, "pymupdf", 140, 1.0, 0.0),
                ),
                PageExtraction(
                    page=2,
                    markdown="# Conclusion\n\nFinal summary text on page two with sufficient length.",
                    tables=[],
                    stats=PageStats(2, "pymupdf", 120, 1.0, 0.0),
                ),
            ],
        )
        pl_res = ExtractionResult(
            backend="pdfplumber",
            markdown="",
            tables=[p1_tbl, p1_only_tbl],
            table_blocks=[
                TableBlock(page=1, rows=p1_tbl, bbox=(50.0, 100.0, 300.0, 180.0), source_backend="pdfplumber"),
                TableBlock(page=1, rows=p1_only_tbl, bbox=(50.0, 220.0, 300.0, 280.0), source_backend="pdfplumber"),
            ],
            pages=[],
        )

        monkeypatch.setattr(PyMuPDFBackend, "available", lambda self: True)
        monkeypatch.setattr(PyMuPDFBackend, "extract", lambda self, *a, **kw: py_res)
        monkeypatch.setattr(PdfPlumberBackend, "available", lambda self: True)
        monkeypatch.setattr(PdfPlumberBackend, "extract", lambda self, *a, **kw: pl_res)
        monkeypatch.setattr(OCRBackend, "available", lambda self: False)

        res = Pipeline(backend="auto", mode="auto").run(dummy)
        p1_md = res.pages[0].markdown
        p2_md = res.pages[1].markdown
        assert "| Material | Conductivity |" in p1_md
        assert "| Ion | Charge |" in p1_md
        assert p1_md.index("| Material | Conductivity |") < p1_md.index("Trailing paragraph") < p1_md.index("| Ion | Charge |")
        assert "| Material |" not in p2_md
        assert "| Ion |" not in p2_md
        assert p1_md.count("Copper") == 1

    def test_ensemble_prefers_cleaner_docling_and_fuses_missing_table(self, tmp_path: Path, monkeypatch):
        # Cascade has flat/no-heading text + a high-scoring table; Docling has clean heading AST.
        dummy = tmp_path / "ens.pdf"
        dummy.write_bytes(b"%PDF-1.4\n")

        tbl1 = [["Specimen", "Modulus (GPa)"], ["Alloy-A1", "71.5"], ["Alloy-B2", "114.0"]]
        tbl2 = [["Material", "Conductivity (W/mK)"], ["Copper-OFHC", "398.0"], ["Alumina-99", "30.5"]]

        py_res = ExtractionResult(
            backend="pymupdf",
            markdown=(
                "Experimental Material Properties\n\n"
                "Specimen table follows below.\n\n"
                "| Specimen | Modulus (GPa) |\n| --- | --- |\n| Alloy-A1 | 71.5 |\n| Alloy-B2 | 114.0 |\n"
            ),
            tables=[tbl1],
            table_blocks=[TableBlock(page=1, rows=tbl1, bbox=(50.0, 100.0, 300.0, 200.0), source_backend="pymupdf")],
            pages=[
                PageExtraction(
                    page=1,
                    markdown=(
                        "Experimental Material Properties\n\n"
                        "Specimen table follows below.\n\n"
                        "| Specimen | Modulus (GPa) |\n| --- | --- |\n| Alloy-A1 | 71.5 |\n| Alloy-B2 | 114.0 |\n"
                    ),
                    tables=[TableBlock(page=1, rows=tbl1, bbox=(50.0, 100.0, 300.0, 200.0), source_backend="pymupdf")],
                    stats=PageStats(1, "pymupdf", 140, 1.0, 0.0, table_count=1),
                )
            ],
        )
        pl_res = ExtractionResult(
            backend="pdfplumber",
            markdown="",
            tables=[tbl2],
            table_blocks=[TableBlock(page=1, rows=tbl2, bbox=(50.0, 260.0, 300.0, 360.0), source_backend="pdfplumber")],
            pages=[],
        )
        docling_md = (
            "# Experimental Material Properties\n\n"
            "## 1. Tensile Specimen Measurements\n\n"
            "### 1.1 Specimen Summary\n\n"
            "Specimen table follows below with full experimental details and calibration checks.\n\n"
            "| Specimen | Modulus (GPa) |\n"
            "| --- | --- |\n"
            "| Alloy-A1 | 71.5 |\n"
            "| Alloy-B2 | 114.0 |\n\n"
            "## 2. Thermal Conductivity Calibration\n\n"
            "Thermal conductivity measurements were acquired across multiple solid samples.\n"
        )
        docling_res = ExtractionResult(
            backend="docling",
            markdown=docling_md,
            tables=[],
            metadata={"pages": 1},
        )

        monkeypatch.setattr(PyMuPDFBackend, "available", lambda self: True)
        monkeypatch.setattr(PyMuPDFBackend, "extract", lambda self, *a, **kw: py_res)
        monkeypatch.setattr(PdfPlumberBackend, "available", lambda self: True)
        monkeypatch.setattr(PdfPlumberBackend, "extract", lambda self, *a, **kw: pl_res)
        monkeypatch.setattr(OCRBackend, "available", lambda self: False)
        monkeypatch.setattr(DoclingBackend, "available", lambda self: True)
        monkeypatch.setattr(DoclingBackend, "extract", lambda self, *a, **kw: docling_res)
        monkeypatch.setattr(MinerUBackend, "available", lambda self: True)
        monkeypatch.setattr(
            MinerUBackend,
            "extract",
            lambda self, *a, **kw: (_ for _ in ()).throw(RuntimeError("mineru crash")),
        )

        res = Pipeline(backend="auto", mode="ensemble").run(dummy)
        assert "docling" in res.backend
        assert any("mineru: mineru crash" in w for w in res.warnings)
        # tbl1 was already in docling_md (must NOT duplicate); tbl2 fused from cascade.
        assert len(res.tables) == 2
        assert res.markdown.count("Alloy-A1") == 1
        assert "Copper-OFHC" in res.markdown

    def test_ensemble_rejects_bloated_or_garbled_cli_output(self, corpus_dir: Path, monkeypatch):
        pdf = corpus_dir / "01_single_col_si.pdf"
        bloated_docling = ExtractionResult(
            backend="docling",
            markdown="Stub (cid:12)(cid:13)\ufffd\n\n![img](data:image/png;base64," + ("A" * 50_000) + ")",
            tables=[],
        )
        monkeypatch.setattr(DoclingBackend, "available", lambda self: True)
        monkeypatch.setattr(DoclingBackend, "extract", lambda self, *a, **kw: bloated_docling)
        monkeypatch.setattr(MinerUBackend, "available", lambda self: False)

        res = Pipeline(backend="auto", mode="ensemble").run(pdf)
        assert "auto-cascade" in res.backend
        assert "Metrology Characterization" in res.markdown


class TestPublicAPIAndExplicitBackends:
    def test_public_extract_and_explicit_pymupdf_images(self, corpus_dir: Path, tmp_path: Path):
        assert __version__ == "1.0.0"
        assert superextract.extract is extract
        assert superextract.extract_batch is extract_batch
        assert superextract.DocumentBlock is DocumentBlock
        assert superextract.SIQuantity is SIQuantity
        assert issubclass(ExtractionResult, object)

        pdf6 = corpus_dir / "06_figures_rgb_cmyk.pdf"
        img_dir = tmp_path / "figs"
        res = extract(pdf6, backend="pymupdf", image_mode="files", images_dir=img_dir)
        assert res.backend == "pymupdf"
        assert len(res.images) == 3  # shared logo deduped + RGB chart + CMYK chart
        assert all(Path(img.path).exists() for img in res.images if img.path)
        assert len(res.quantities) == 2

    def test_provenance_document_blocks_and_bboxes(self, corpus_dir: Path):
        pdf = corpus_dir / "07_noisy_encoding_and_scripts.pdf"
        res = Pipeline(backend="auto", mode="auto").run(pdf, si_normalize=True)
        assert len(res.blocks) > 0
        assert all(isinstance(b, DocumentBlock) for b in res.blocks)
        kinds = {b.kind for b in res.blocks}
        assert "heading" in kinds
        assert "paragraph" in kinds
        assert "table" in kinds
        for blk in res.blocks:
            assert blk.page in (1, 2)
            assert blk.bbox is not None and len(blk.bbox) == 4
            assert blk.bbox[2] > blk.bbox[0] and blk.bbox[3] > blk.bbox[1]
        # Normalized text inside provenance blocks
        assert any("4.7 kΩ" in b.text and "3.3 V" in b.text for b in res.blocks)

        res_raw = Pipeline(backend="auto", mode="auto").run(pdf, si_normalize=False)
        assert any("3.3V" in b.text for b in res_raw.blocks)

    def test_multipage_table_stitching_toggle(self, tmp_path: Path):
        pdf = tmp_path / "split_table.pdf"
        header = ["Specimen", "Length (mm)", "Mass (g)"]
        rows_p1 = [header, ["S1", "10.0", "5.0"], ["S2", "12.0", "6.0"]]
        rows_p2 = [header, ["S3", "14.0", "7.0"], ["S4", "16.0", "8.0"]]

        def _draw_grid(page, x0, y0, col_ws, row_h, rows):
            tot_w = sum(col_ws)
            tot_h = len(rows) * row_h
            for r_i, row in enumerate(rows):
                cx = x0
                for c_i, cell in enumerate(row):
                    page.insert_text((cx + 6, y0 + r_i * row_h + row_h * 0.68), cell, fontsize=10)
                    cx += col_ws[c_i]
            for r_i in range(len(rows) + 1):
                ry = y0 + r_i * row_h
                page.draw_line((x0, ry), (x0 + tot_w, ry), width=0.8)
            cx = x0
            for cw in col_ws:
                page.draw_line((cx, y0), (cx, y0 + tot_h), width=0.8)
                cx += cw
            page.draw_line((cx, y0), (cx, y0 + tot_h), width=0.8)

        with pymupdf.open() as doc:
            p1 = doc.new_page(width=612, height=792)
            p1.insert_text((64, 80), "Multi-page specimen inventory with long intro narrative text.", fontsize=11)
            # Bottom of page 1: y1 = 680 + 3*30 = 770 >= 0.72 * 792 (570.24)
            _draw_grid(p1, 64, 680, [140, 140, 140], 30, rows_p1)

            p2 = doc.new_page(width=612, height=792)
            # Top of page 2: y0 = 50 <= 0.28 * 792 (221.76)
            _draw_grid(p2, 64, 50, [140, 140, 140], 30, rows_p2)
            p2.insert_text((64, 200), "Concluding summary paragraph on page two with sufficient length.", fontsize=11)
            doc.save(pdf)

        stitched = Pipeline(backend="auto", stitch_tables=True).run(pdf)
        assert stitched.metadata["stitched_tables"] == 1
        assert len(stitched.tables) == 1
        assert len(stitched.tables[0]) == 5  # 1 header + 4 data rows

        unstitched = Pipeline(backend="auto", stitch_tables=False).run(pdf)
        assert unstitched.metadata["stitched_tables"] == 0
        assert len(unstitched.tables) == 2

    def test_batch_extraction_preserves_order_and_isolates_errors(self, corpus_dir: Path, tmp_path: Path):
        pdf1 = corpus_dir / "01_single_col_si.pdf"
        missing = tmp_path / "does_not_exist.pdf"
        pdf2 = corpus_dir / "02_two_column_paper.pdf"

        pipe_results = Pipeline(backend="auto").run_batch([pdf1, missing, pdf2], max_workers=2)
        assert [p for p, _ in pipe_results] == [pdf1, missing, pdf2]
        assert isinstance(pipe_results[0][1], ExtractionResult)
        assert isinstance(pipe_results[1][1], Exception)
        assert isinstance(pipe_results[2][1], ExtractionResult)
        assert "12.5 µm" in pipe_results[0][1].markdown
        assert "LEFT_ANCHOR_1" in pipe_results[2][1].markdown

        api_results = extract_batch([pdf1, pdf2], max_workers=2)
        assert [p for p, _ in api_results] == [pdf1, pdf2]
        assert all(isinstance(r, ExtractionResult) for _, r in api_results)
        assert extract_batch([]) == []

    def test_encrypted_pdf_password_handling(self, tmp_path: Path):
        enc_pdf = tmp_path / "encrypted.pdf"
        with pymupdf.open() as doc:
            page = doc.new_page()
            page.insert_text(
                (72, 72),
                "Confidential metrology measurement: 42.5 kPa across a 10 mm stainless nozzle.",
                fontsize=11,
            )
            doc.save(
                str(enc_pdf),
                encryption=pymupdf.PDF_ENCRYPT_AES_256,
                user_pw="secret123",
                owner_pw="owner456",
            )

        with pytest.raises(ValueError, match="encrypted"):
            Pipeline(backend="auto").run(enc_pdf)
        with pytest.raises(ValueError, match="encrypted"):
            Pipeline(backend="auto").run(enc_pdf, password="wrong")

        res = Pipeline(backend="auto").run(enc_pdf, password="secret123")
        assert "42.5 kPa" in res.markdown
        assert any(q.value == pytest.approx(42.5) and q.unit == "kPa" for q in res.quantities)

        res_api = extract(enc_pdf, password="secret123")
        assert "42.5 kPa" in res_api.markdown

    def test_unified_graph_measurements_citations_and_adapters(self, corpus_dir: Path):
        with pytest.raises(ValueError, match="verify_numbers"):
            Pipeline(verify_numbers="invalid")

        pdf7 = corpus_dir / "07_noisy_encoding_and_scripts.pdf"
        res = Pipeline(backend="auto", mode="auto", verify_numbers="auto").run(pdf7)
        assert isinstance(res.graph, superextract.DocumentGraph)
        assert res.metadata["graph_engine"] is True
        assert res.metadata["verify_numbers"] == "auto"
        assert isinstance(res.measurements, list) and len(res.measurements) == len(res.quantities) == 14
        assert all(m.bbox is not None and m.page in (1, 2) for m in res.measurements)
        assert res.bib_metadata is not None
        assert res.graph.to_jats_xml().startswith("<?xml")

        fixtures_dir = Path("benchmarks/fixtures")
        for src in ("docling", "mineru", "marker"):
            payload = json.loads((fixtures_dir / f"{src}_sample.json").read_text(encoding="utf-8"))
            adapted = Pipeline().from_external_json(src, payload, source_path=f"{src}.json")
            assert isinstance(adapted.graph, superextract.DocumentGraph)
            assert adapted.backend == src
            assert len(adapted.tables) >= 1
            assert len(adapted.measurements) >= 6
            assert all(m.page >= 1 and m.bbox is not None for m in adapted.measurements)
            assert len(adapted.citations) >= 1
