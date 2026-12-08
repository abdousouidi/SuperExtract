"""Comprehensive tests for all upgraded PDF extraction backends."""

from __future__ import annotations

import importlib
import io
import shutil
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pymupdf
import pytest
from PIL import Image, ImageDraw, ImageFont

from superextract.backends import (
    ALL_BACKENDS,
    BaseBackend,
    ExtractionResult,
    _compute_page_stats,
    available_backends,
    get_backend,
)
from superextract.backends.docling_backend import DoclingBackend
from superextract.backends.mineru_backend import MinerUBackend
from superextract.backends.ocr_backend import OCRBackend
from superextract.backends.pdfplumber_backend import PdfPlumberBackend
from superextract.backends.pdftotext_backend import PdfToTextBackend
from superextract.backends.pymupdf_backend import PyMuPDFBackend


def _make_png_bytes(mode: str, size: tuple[int, int], color) -> bytes:
    img = Image.new(mode, size, color)
    buf = io.BytesIO()
    fmt = "JPEG" if mode == "CMYK" else "PNG"
    img.save(buf, format=fmt)
    return buf.getvalue()


def _draw_bordered_table(
    page: pymupdf.Page,
    x0: float,
    y0: float,
    col_widths: list[float],
    row_height: float,
    rows: list[list[str]],
    fontsize: float = 10.0,
) -> None:
    shape = page.new_shape()
    total_w = sum(col_widths)
    total_h = row_height * len(rows)
    y_cursor = y0
    for _ in range(len(rows) + 1):
        shape.draw_line((x0, y_cursor), (x0 + total_w, y_cursor))
        y_cursor += row_height
    x_cursor = x0
    for w in col_widths:
        shape.draw_line((x_cursor, y0), (x_cursor, y0 + total_h))
        x_cursor += w
    shape.draw_line((x0 + total_w, y0), (x0 + total_w, y0 + total_h))
    shape.finish(color=(0, 0, 0), width=1)
    shape.commit()

    for r_idx, row in enumerate(rows):
        x_cursor = x0
        for c_idx, val in enumerate(row):
            page.insert_text(
                (x_cursor + 6, y0 + r_idx * row_height + row_height * 0.68),
                val,
                fontsize=fontsize,
            )
            x_cursor += col_widths[c_idx]


class TestBackendRegistry:
    def test_exports_and_lookup(self):
        assert len(ALL_BACKENDS) == 6
        assert issubclass(PyMuPDFBackend, BaseBackend)
        assert isinstance(get_backend("pymupdf"), PyMuPDFBackend)
        assert isinstance(get_backend("pdfplumber"), PdfPlumberBackend)
        avail_names = {b.name for b in available_backends()}
        assert "pymupdf" in avail_names
        assert "pdfplumber" in avail_names
        with pytest.raises(ValueError, match="Unknown backend"):
            get_backend("nonexistent")


class TestPyMuPDFBackend:
    def test_headings_dehyphenation_and_no_fake_page_headers(self, tmp_path: Path):
        pdf = tmp_path / "headings.pdf"
        with pymupdf.open() as doc:
            p1 = doc.new_page()
            p1.insert_text((72, 72), "Main Document Title", fontname="hebo", fontsize=20)
            p1.insert_text((72, 110), "1 Introduction", fontname="hebo", fontsize=14)
            p1.insert_text((72, 138), "2.1 Experimental Setup", fontname="hebo", fontsize=11)
            p1.insert_text(
                (72, 165),
                "We examine electro-\nchemical behavior in detail across multiple\n"
                "trials with stable baseline parameters and long prose context.",
                fontname="helv",
                fontsize=11,
            )
            p2 = doc.new_page()
            p2.insert_text((72, 72), "References", fontname="hebo", fontsize=11)
            p2.insert_text(
                (72, 100),
                "Smith et al., Journal of Measurements, 2025. Additional body text "
                "ensuring body font size remains eleven points everywhere.",
                fontname="helv",
                fontsize=11,
            )
            doc.save(pdf)

        res = PyMuPDFBackend().extract(pdf)
        assert isinstance(res, ExtractionResult)
        assert "# Main Document Title" in res.markdown
        assert "## 1 Introduction" in res.markdown
        assert "### 2.1 Experimental Setup" in res.markdown
        assert "## References" in res.markdown
        assert "electrochemical" in res.markdown
        assert "<!--" not in res.markdown
        assert "## Page 1" not in res.markdown
        assert "## Page 2" not in res.markdown
        assert len(res.pages) == 2
        assert len(res.page_stats) == 2

    def test_h1_vs_h2_threshold_14_5pt_on_10pt_body(self, tmp_path: Path):
        pdf = tmp_path / "heading_ratios.pdf"
        with pymupdf.open() as doc:
            p = doc.new_page()
            p.insert_text((72, 72), "Paper Title Twenty Point", fontname="hebo", fontsize=20.0)
            p.insert_text((72, 110), "Abstract", fontname="hebo", fontsize=14.5)
            p.insert_text(
                (72, 132),
                "Summary paragraph in ten point body font establishing the baseline size.",
                fontname="helv",
                fontsize=10.0,
            )
            p.insert_text((72, 165), "1. Introduction", fontname="hebo", fontsize=14.5)
            p.insert_text(
                (72, 187),
                "Detailed introduction prose in ten point font so body font size is ten.",
                fontname="helv",
                fontsize=10.0,
            )
            doc.save(pdf)

        res = PyMuPDFBackend().extract(pdf)
        lines = [line.strip() for line in res.markdown.splitlines() if line.strip().startswith("#")]
        assert lines == [
            "# Paper Title Twenty Point",
            "## Abstract",
            "## 1. Introduction",
        ]

    def test_two_column_reading_order(self, tmp_path: Path):
        pdf = tmp_path / "two_col.pdf"
        with pymupdf.open() as doc:
            p = doc.new_page(width=612, height=792)
            p.insert_text((72, 70), "Spanning Paper Title Across Both Columns", fontname="hebo", fontsize=18)
            p.insert_text((50, 120), "Left column alpha paragraph first.", fontsize=11)
            p.insert_text((50, 160), "Left column beta paragraph second.", fontsize=11)
            p.insert_text((330, 120), "Right column gamma paragraph third.", fontsize=11)
            p.insert_text((330, 160), "Right column delta paragraph fourth.", fontsize=11)
            p.insert_text(
                (50, 260),
                "Spanning footer summary crossing the full width of the page below columns.",
                fontsize=11,
            )
            doc.save(pdf)

        res = PyMuPDFBackend().extract(pdf)
        md = res.markdown
        idx_title = md.index("Spanning Paper Title")
        idx_l1 = md.index("Left column alpha")
        idx_l2 = md.index("Left column beta")
        idx_r1 = md.index("Right column gamma")
        idx_r2 = md.index("Right column delta")
        idx_foot = md.index("Spanning footer summary")

        assert idx_title < idx_l1 < idx_l2 < idx_r1 < idx_r2 < idx_foot
        assert res.page_stats[0].columns_detected == 2

    def test_running_header_footer_stripping_three_plus_pages(self, tmp_path: Path):
        pdf = tmp_path / "headers_footers.pdf"
        with pymupdf.open() as doc:
            for page_num in range(1, 5):
                p = doc.new_page(width=612, height=792)
                # Top 8% (y <= 63) and bottom 8% (y >= 728)
                p.insert_text((72, 35), "Annual Physics Review", fontsize=9)
                p.insert_text((72, 120), f"Unique body content for page number {page_num}.", fontsize=11)
                p.insert_text((280, 760), f"Page {page_num}", fontsize=9)
            doc.save(pdf)

        stripped = PyMuPDFBackend().extract(pdf, strip_headers_footers=True)
        assert "Annual Physics Review" not in stripped.markdown
        assert "Page 1" not in stripped.markdown
        assert "Page 4" not in stripped.markdown
        for page_num in range(1, 5):
            assert f"Unique body content for page number {page_num}." in stripped.markdown

        kept = PyMuPDFBackend().extract(pdf, strip_headers_footers=False)
        assert "Annual Physics Review" in kept.markdown
        assert "Page 1" in kept.markdown

        # When fewer than 3 pages are selected, stripping does not run.
        two_pages = PyMuPDFBackend().extract(pdf, pages="1-2", strip_headers_footers=True)
        assert "Annual Physics Review" in two_pages.markdown

    def test_table_bbox_exclusion_and_no_si_normalization(self, tmp_path: Path):
        pdf = tmp_path / "tables.pdf"
        with pymupdf.open() as doc:
            p = doc.new_page()
            p.insert_text((72, 72), "Prose before the table.", fontsize=11)
            _draw_bordered_table(
                p,
                72,
                110,
                [120, 120],
                24,
                [["Metric", "Raw Value"], ["Length", "1,23 m"], ["Delay", "10µm"]],
            )
            p.insert_text((72, 230), "Prose after the table.", fontsize=11)
            doc.save(pdf)

        res = PyMuPDFBackend().extract(pdf)
        assert len(res.tables) == 1
        # Must NOT convert "1,23 m" -> "1.23 m" or "10µm" -> "10 µm" inside backends.
        assert res.tables[0] == [["Metric", "Raw Value"], ["Length", "1,23 m"], ["Delay", "10µm"]]
        assert len(res.table_blocks) == 1
        assert res.table_blocks[0].source_backend == "pymupdf"
        assert res.table_blocks[0].bbox is not None
        assert res.page_stats[0].table_count == 1
        assert res.page_stats[0].columns_detected == 1

        # Verify extract_tables=False skips table detection cleanly.
        no_tbl = PyMuPDFBackend().extract(pdf, extract_tables=False)
        assert no_tbl.tables == []
        assert no_tbl.table_blocks == []
        assert no_tbl.page_stats[0].table_count == 0

        # Verify table cells are NOT duplicated as raw prose lines outside the markdown table.
        non_table_lines = [
            line for line in res.markdown.splitlines() if line.strip() and not line.strip().startswith("|")
        ]
        non_table_text = "\n".join(non_table_lines)
        assert "Prose before the table." in non_table_text
        assert "Prose after the table." in non_table_text
        assert "1,23 m" not in non_table_text
        assert "| Length | 1,23 m |" in res.markdown
        assert res.markdown.index("Prose before") < res.markdown.index("| Length |") < res.markdown.index("Prose after")

    def test_table_failure_warns_without_html_comment(self, tmp_path: Path, monkeypatch):
        pdf = tmp_path / "simple.pdf"
        with pymupdf.open() as doc:
            p = doc.new_page()
            p.insert_text((72, 72), "Clean prose here.", fontsize=11)
            doc.save(pdf)

        backend = PyMuPDFBackend()

        def boom(page, page_idx, warnings):
            warnings.append(f"page {page_idx + 1} table extraction failed: synthetic boom")
            return []

        monkeypatch.setattr(backend, "_find_page_tables", boom)
        res = backend.extract(pdf)
        assert "Clean prose here." in res.markdown
        assert "<!--" not in res.markdown
        assert any("synthetic boom" in w for w in res.warnings)

    def test_images_cmyk_smask_tiny_dedup_and_modes(self, tmp_path: Path):
        pdf = tmp_path / "images.pdf"
        cmyk_bytes = _make_png_bytes("CMYK", (40, 40), (0, 255, 255, 0))
        rgba_bytes = _make_png_bytes("RGBA", (32, 32), (255, 0, 0, 128))
        tiny_bytes = _make_png_bytes("RGB", (8, 8), (0, 255, 0))

        with pymupdf.open() as doc:
            p1 = doc.new_page()
            p1.insert_text((72, 40), "Page 1 with CMYK, RGBA, tiny.", fontsize=11)
            xref_cmyk = p1.insert_image((72, 80, 130, 138), stream=cmyk_bytes)
            p1.insert_image((160, 80, 210, 130), stream=rgba_bytes)
            p1.insert_image((240, 80, 250, 90), stream=tiny_bytes)

            p2 = doc.new_page()
            p2.insert_text((72, 40), "Page 2 reusing CMYK xref.", fontsize=11)
            p2.insert_image((72, 80, 130, 138), xref=xref_cmyk)
            doc.save(pdf)

        backend = PyMuPDFBackend()
        with pytest.raises(ValueError, match="Invalid image_mode"):
            backend.extract(pdf, image_mode="invalid")

        # image_mode="none": no images extracted, no dirs created, stats still record count
        res_none = backend.extract(pdf, image_mode="none")
        assert res_none.images == []
        assert "data:image/png;base64" not in res_none.markdown
        assert "![" not in res_none.markdown
        assert not (tmp_path / "images_images").exists()
        assert res_none.page_stats[0].image_count == 2  # CMYK + RGBA (tiny skipped)
        assert res_none.page_stats[1].image_count == 0  # duplicate xref skipped

        # image_mode="files": CMYK converted cleanly without crash, files written
        img_out = tmp_path / "extracted_imgs"
        res_files = backend.extract(pdf, image_mode="files", images_dir=img_out)
        assert len(res_files.images) == 2
        assert all(Path(asset.path).exists() for asset in res_files.images if asset.path)
        assert "![image p1-1](" in res_files.markdown
        assert "![image p1-2](" in res_files.markdown
        assert "p2-" not in res_files.markdown  # deduped xref

        # image_mode="base64": embedded PNG URIs
        res_b64 = backend.extract(pdf, image_mode="base64")
        assert len(res_b64.images) == 2
        assert all(asset.data_uri and asset.data_uri.startswith("data:image/png;base64,") for asset in res_b64.images)
        assert "data:image/png;base64," in res_b64.markdown

    def test_page_stats_garbage_and_cid_accounting(self):
        stats = _compute_page_stats(1, "pymupdf", "abc\ufffd\x01(cid:42)")
        assert stats.char_count == 13
        assert stats.printable_ratio < 1.0
        # \ufffd (1) + \x01 (1) + (cid:42) (8) = 10 / 13
        assert stats.garbage_ratio == pytest.approx(10 / 13)

    def test_document_block_provenance_bboxes_and_page_heights(self, tmp_path: Path):
        pdf = tmp_path / "provenance.pdf"
        with pymupdf.open() as doc:
            p = doc.new_page(width=612, height=792)
            p.insert_text((72, 65), "Provenance Title Banner Across Page", fontname="hebo", fontsize=20)
            p.insert_text((50, 120), "Left column first paragraph block.", fontsize=11)
            p.insert_text((50, 155), "Left column second paragraph block.", fontsize=11)
            p.insert_text((330, 120), "Right column first paragraph block.", fontsize=11)
            p.insert_text((330, 155), "Right column second paragraph block.", fontsize=11)
            p.insert_text((195, 220), "E = mc^2  (1)", fontsize=11)
            p.insert_text((72, 260), "Table 1: Key metrics summary.", fontsize=10)
            _draw_bordered_table(
                p,
                72,
                280,
                [140, 140],
                24,
                [["Metric", "Value"], ["Latency", "12 ms"]],
            )
            doc.save(pdf)

        res = PyMuPDFBackend().extract(pdf)
        assert res.metadata["page_heights"] == {1: pytest.approx(792.0)}
        assert len(res.blocks) > 0
        assert res.blocks == res.pages[0].blocks

        kinds = {b.kind for b in res.blocks}
        assert {"heading", "paragraph", "equation", "caption", "table"}.issubset(kinds)

        heading_blocks = [b for b in res.blocks if b.kind == "heading"]
        assert heading_blocks[0].level == 1
        assert heading_blocks[0].bbox is not None
        assert heading_blocks[0].page == 1

        col_tags = {b.column for b in res.blocks if b.column is not None}
        assert col_tags == {1, 2}

        table_blocks = [b for b in res.blocks if b.kind == "table"]
        assert len(table_blocks) == 1
        assert table_blocks[0].bbox is not None

    def test_encrypted_pdf_password_handling(self, tmp_path: Path):
        pdf = tmp_path / "encrypted.pdf"
        with pymupdf.open() as doc:
            p = doc.new_page()
            p.insert_text((72, 80), "TOP_SECRET_PAYLOAD_42", fontsize=12)
            doc.save(
                str(pdf),
                encryption=pymupdf.PDF_ENCRYPT_AES_256,
                user_pw="open-sesame",
                owner_pw="owner-secret",
            )

        backend = PyMuPDFBackend()
        with pytest.raises(ValueError, match="encrypted"):
            backend.extract(pdf)
        with pytest.raises(ValueError, match="encrypted"):
            backend.extract(pdf, password="wrong-password")

        ok = backend.extract(pdf, password="open-sesame")
        assert "TOP_SECRET_PAYLOAD_42" in ok.markdown

        plumber_ok = PdfPlumberBackend().extract(pdf, password="open-sesame")
        assert "TOP_SECRET_PAYLOAD_42" in plumber_ok.markdown

    def test_per_page_fault_isolation(self, tmp_path: Path, monkeypatch):
        pdf = tmp_path / "fault_isolation.pdf"
        with pymupdf.open() as doc:
            for idx in range(1, 4):
                p = doc.new_page()
                p.insert_text((72, 80), f"ISOLATION_PAGE_{idx}_CONTENT", fontsize=11)
            doc.save(pdf)

        import superextract.backends.pymupdf_backend as pymupdf_mod

        real_extract_blocks = pymupdf_mod.extract_text_blocks
        call_count = {"n": 0}

        def flaky_extract_blocks(page_dict, page_width, **kwargs):
            call_count["n"] += 1
            if call_count["n"] == 2:
                raise RuntimeError("corrupt content stream on page 2")
            return real_extract_blocks(page_dict, page_width, **kwargs)

        monkeypatch.setattr(pymupdf_mod, "extract_text_blocks", flaky_extract_blocks)

        res = PyMuPDFBackend().extract(pdf)
        assert len(res.pages) == 3
        assert "ISOLATION_PAGE_1_CONTENT" in res.pages[0].markdown
        assert res.pages[1].markdown == ""
        assert res.pages[1].stats is not None
        assert res.pages[1].stats.char_count == 0
        assert "ISOLATION_PAGE_3_CONTENT" in res.pages[2].markdown
        assert any("page 2 extraction failed" in w and "corrupt content stream" in w for w in res.warnings)


class TestPdfPlumberBackend:
    def test_bordered_table_excludes_prose_duplication_and_no_si_norm(self, tmp_path: Path):
        pdf = tmp_path / "plumber_bordered.pdf"
        with pymupdf.open() as doc:
            p1 = doc.new_page()
            p1.insert_text((72, 72), "Page one header prose.", fontsize=11)
            _draw_bordered_table(
                p1,
                72,
                110,
                [120, 120],
                24,
                [["Metric", "Value"], ["Length", "1,23 m"], ["Mass", "4,5 kg"]],
            )
            p1.insert_text((72, 230), "Page one trailing prose.", fontsize=11)

            p2 = doc.new_page()
            p2.insert_text((72, 72), "Second page unique text.", fontsize=11)
            doc.save(pdf)

        res = PdfPlumberBackend().extract(pdf, pages="1")
        assert len(res.pages) == 1
        assert len(res.tables) == 1
        assert res.tables[0] == [["Metric", "Value"], ["Length", "1,23 m"], ["Mass", "4,5 kg"]]
        assert res.table_blocks[0].source_backend == "pdfplumber"
        assert res.page_stats[0].table_count == 1
        assert "Second page" not in res.markdown

        non_table_lines = [
            line for line in res.markdown.splitlines() if line.strip() and not line.strip().startswith("|")
        ]
        prose = "\n".join(non_table_lines)
        assert "Page one header prose." in prose
        assert "Page one trailing prose." in prose
        assert "1,23 m" not in prose
        assert "| Length | 1,23 m |" in res.markdown

    def test_booktabs_fallback_and_spurious_grid_filtering(self, tmp_path: Path):
        pdf = tmp_path / "plumber_booktabs.pdf"
        with pymupdf.open() as doc:
            # Page 1: legitimate booktabs table (horizontal rules only)
            p1 = doc.new_page()
            p1.insert_text((72, 70), "Prose above booktabs.", fontsize=11)
            shape = p1.new_shape()
            for y in (105, 122, 144, 166, 185):
                shape.draw_line((72, y), (400, y))
            shape.finish(color=(0, 0, 0), width=1)
            shape.commit()
            rows = [("Parameter", "Measured"), ("Voltage", "5,0 V"), ("Current", "120 mA"), ("Power", "600 mW")]
            for idx, (c0, c1) in enumerate(rows):
                p1.insert_text((78, 115 + idx * 22), c0, fontsize=10)
                p1.insert_text((220, 115 + idx * 22), c1, fontsize=10)
            p1.insert_text((72, 220), "Prose below booktabs.", fontsize=11)

            # Page 2: spurious 2-column long prose lines with horizontal rules (median > 80 chars)
            p2 = doc.new_page()
            shape2 = p2.new_shape()
            for y in (105, 122, 144, 166):
                shape2.draw_line((50, y), (560, y))
            shape2.finish(color=(0, 0, 0), width=1)
            shape2.commit()
            long_left = (
                "This is an intentionally very long narrative sentence spanning well beyond eighty characters in column one."
            )
            long_right = (
                "Another extremely long paragraph fragment exceeding eighty characters inside a spurious horizontal grid column."
            )
            for idx in range(3):
                p2.insert_text((55, 115 + idx * 22), long_left, fontsize=7)
                p2.insert_text((310, 115 + idx * 22), long_right, fontsize=7)
            doc.save(pdf)

        res = PdfPlumberBackend().extract(pdf)
        assert len(res.tables) == 1
        assert res.tables[0] == [
            ["Parameter", "Measured"],
            ["Voltage", "5,0 V"],
            ["Current", "120 mA"],
            ["Power", "600 mW"],
        ]
        assert res.page_stats[0].table_count == 1
        assert res.page_stats[1].table_count == 0


class TestPdfToTextBackend:
    def test_pages_subset_and_error_handling(self, tmp_path: Path, monkeypatch):
        pdf = tmp_path / "multi.pdf"
        with pymupdf.open() as doc:
            for idx in range(1, 4):
                p = doc.new_page()
                p.insert_text((72, 72), f"UNIQUE_PAGE_{idx}_MARKER")
            doc.save(pdf)

        backend = PdfToTextBackend()
        if not backend.available():
            pytest.skip("pdftotext binary not installed")

        res = backend.extract(pdf, pages="2")
        assert "UNIQUE_PAGE_2_MARKER" in res.markdown
        assert "UNIQUE_PAGE_1_MARKER" not in res.markdown
        assert "UNIQUE_PAGE_3_MARKER" not in res.markdown
        assert res.metadata["pages"] == 1

        res_multi = backend.extract(pdf, pages="1,3")
        assert "UNIQUE_PAGE_1_MARKER" in res_multi.markdown
        assert "UNIQUE_PAGE_3_MARKER" in res_multi.markdown
        assert "UNIQUE_PAGE_2_MARKER" not in res_multi.markdown

        # Nonzero exit code raises RuntimeError
        monkeypatch.setattr(
            "superextract.backends.pdftotext_backend.subprocess.run",
            lambda *a, **kw: SimpleNamespace(returncode=2, stdout="", stderr="pdftotext failure"),
        )
        with pytest.raises(RuntimeError, match="pdftotext failure"):
            backend.extract(pdf)

    def test_pdfinfo_fallback_when_pymupdf_unavailable(self, tmp_path: Path, monkeypatch):
        pdf = tmp_path / "fallback.pdf"
        with pymupdf.open() as doc:
            for idx in range(1, 3):
                p = doc.new_page()
                p.insert_text((72, 72), f"FALLBACK_PAGE_{idx}")
            doc.save(pdf)

        backend = PdfToTextBackend()
        if not backend.available() or shutil.which("pdfinfo") is None:
            pytest.skip("pdftotext/pdfinfo not installed")

        monkeypatch.setattr(
            "superextract.backends.pdftotext_backend._import_pymupdf",
            lambda: (_ for _ in ()).throw(ImportError("no pymupdf")),
        )
        res = backend.extract(pdf, pages="2")
        assert "FALLBACK_PAGE_2" in res.markdown
        assert "FALLBACK_PAGE_1" not in res.markdown


class TestOCRBackend:
    def test_lazy_import_safety_when_pymupdf_hidden(self, monkeypatch):
        import superextract.backends.ocr_backend as ocr_mod

        with monkeypatch.context() as m:
            m.setitem(sys.modules, "pymupdf", None)
            m.setitem(sys.modules, "fitz", None)
            reloaded = importlib.reload(ocr_mod)
            assert reloaded.OCRBackend().available() is False

        # Reload back with normal environment
        reloaded = importlib.reload(ocr_mod)
        assert reloaded.OCRBackend().available() == (shutil.which("tesseract") is not None)

    def test_real_ocr_on_rasterized_pdf(self, tmp_path: Path):
        backend = OCRBackend()
        if not backend.available():
            pytest.skip("tesseract not installed")

        pdf = tmp_path / "scanned.pdf"
        img = Image.new("RGB", (1200, 300), "white")
        draw = ImageDraw.Draw(img)
        font = ImageFont.load_default(size=48)
        draw.text((60, 80), "SUPEREXTRACT OCR 99", fill="black", font=font)
        buf = io.BytesIO()
        img.save(buf, format="PNG")

        with pymupdf.open() as doc:
            p1 = doc.new_page(width=600, height=150)
            p1.insert_image((0, 0, 600, 150), stream=buf.getvalue())
            p2 = doc.new_page(width=600, height=150)
            p2.insert_image((0, 0, 600, 150), stream=buf.getvalue())
            doc.save(pdf)

        per_page = backend.extract_pages(pdf, [1])
        assert list(per_page.keys()) == [1]
        assert "SUPEREXTRACT" in per_page[1].markdown
        assert per_page[1].stats is not None
        assert per_page[1].stats.ocr_triggered is True

        res = backend.extract(pdf, pages="1")
        assert "SUPEREXTRACT" in res.markdown
        assert len(res.pages) == 1
        assert res.page_stats[0].ocr_triggered is True

    def test_nonzero_returncode_records_warning(self, tmp_path: Path, monkeypatch):
        pdf = tmp_path / "scan_fail.pdf"
        with pymupdf.open() as doc:
            p = doc.new_page()
            p.insert_text((72, 72), "Hello")
            doc.save(pdf)

        monkeypatch.setattr(
            "superextract.backends.ocr_backend.subprocess.run",
            lambda *a, **kw: SimpleNamespace(returncode=1, stdout="", stderr="tesseract boom"),
        )
        res = OCRBackend().extract(pdf)
        assert res.markdown == ""
        assert len(res.warnings) == 1
        assert "tesseract boom" in res.warnings[0]
        assert res.page_stats[0].ocr_triggered is True

    def test_two_column_scanned_ocr_reading_order(self, tmp_path: Path):
        backend = OCRBackend()
        if not backend.available():
            pytest.skip("tesseract not installed")

        pdf = tmp_path / "scanned_two_col.pdf"
        img = Image.new("RGB", (1400, 1000), "white")
        draw = ImageDraw.Draw(img)
        title_font = ImageFont.load_default(size=44)
        body_font = ImageFont.load_default(size=36)

        # Spanning top header crossing center 45%..55%
        draw.text((220, 60), "SCANNED TWO COLUMN HEADER", fill="black", font=title_font)

        # Left column (x=80..560)
        draw.text((80, 260), "SCAN_LEFT_1", fill="black", font=body_font)
        draw.text((80, 340), "Alpha left body text", fill="black", font=body_font)
        draw.text((80, 560), "SCAN_LEFT_2", fill="black", font=body_font)
        draw.text((80, 640), "Beta left body text", fill="black", font=body_font)

        # Right column (x=800..1300) separated by a wide central gutter (~240 px)
        draw.text((800, 260), "SCAN_RIGHT_1", fill="black", font=body_font)
        draw.text((800, 340), "Gamma right body text", fill="black", font=body_font)
        draw.text((800, 560), "SCAN_RIGHT_2", fill="black", font=body_font)
        draw.text((800, 640), "Delta right body text", fill="black", font=body_font)

        buf = io.BytesIO()
        img.save(buf, format="PNG")

        with pymupdf.open() as doc:
            p = doc.new_page(width=700, height=500)
            p.insert_image((0, 0, 700, 500), stream=buf.getvalue())
            doc.save(pdf)

        res = backend.extract(pdf, dpi=200)
        md = res.markdown
        assert res.page_stats[0].ocr_triggered is True
        assert res.page_stats[0].columns_detected == 2
        idx_l1 = md.index("SCAN_LEFT_1")
        idx_l2 = md.index("SCAN_LEFT_2")
        idx_r1 = md.index("SCAN_RIGHT_1")
        idx_r2 = md.index("SCAN_RIGHT_2")
        assert idx_l1 < idx_l2 < idx_r1 < idx_r2


class TestExternalCLIBackends:
    @pytest.mark.parametrize(
        ("backend_cls", "out_flag"),
        [(MinerUBackend, "-o"), (DoclingBackend, "--output")],
    )
    def test_sorted_md_merge_page_slicing_and_zero_stray_dirs(
        self, tmp_path: Path, monkeypatch, backend_cls, out_flag
    ):
        pdf = tmp_path / "sample.pdf"
        with pymupdf.open() as doc:
            for i in range(1, 4):
                p = doc.new_page()
                p.insert_text((72, 72), f"Page {i}")
            doc.save(pdf)

        seen_cmds: list[list[str]] = []
        sliced_page_counts: list[int] = []

        def fake_run(cmd, **kwargs):
            seen_cmds.append(cmd)
            out_idx = cmd.index(out_flag) + 1
            out_dir = Path(cmd[out_idx])
            sub_dir = out_dir / "nested"
            sub_dir.mkdir(parents=True, exist_ok=True)
            # Write files in reverse order to verify deterministic sorting.
            (sub_dir / "02_second.md").write_text("Second section", encoding="utf-8")
            (sub_dir / "01_first.md").write_text("First section", encoding="utf-8")

            # Verify the sliced sub-PDF passed to the CLI contains only requested pages.
            pdf_arg = cmd[2] if out_flag == "-o" else cmd[1]
            with pymupdf.open(pdf_arg) as sliced:
                sliced_page_counts.append(len(sliced))
            return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

        mod_name = "mineru_backend" if backend_cls is MinerUBackend else "docling_backend"
        monkeypatch.setattr(f"superextract.backends.{mod_name}.subprocess.run", fake_run)

        backend = backend_cls()
        res = backend.extract(pdf, pages="2")
        assert res.markdown == "First section\n\nSecond section\n"
        assert sliced_page_counts == [1]
        assert res.metadata["pages"] == 1
        # Verify NO _mineru_out / _docling_out or other stray directories next to input PDF.
        siblings = {p.name for p in tmp_path.iterdir()}
        assert siblings == {"sample.pdf"}

        # Nonzero exit code raises RuntimeError without leaving stray dirs.
        def fail_run(cmd, **kwargs):
            return subprocess.CompletedProcess(cmd, 1, stdout="", stderr="cli error")

        monkeypatch.setattr(f"superextract.backends.{mod_name}.subprocess.run", fail_run)
        with pytest.raises(RuntimeError, match="cli error"):
            backend.extract(pdf)
        assert {p.name for p in tmp_path.iterdir()} == {"sample.pdf"}
