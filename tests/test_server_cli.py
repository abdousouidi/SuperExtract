"""Comprehensive tests for the hardened FastAPI server and upgraded Typer CLI."""

from __future__ import annotations

import inspect
import json
import shutil
import tempfile
from pathlib import Path

import pymupdf
import pytest
from fastapi.testclient import TestClient
from typer.testing import CliRunner

from benchmarks.generate_corpus import generate_corpus
from superextract.backends.base import ExtractionResult
from superextract.backends.docling_backend import DoclingBackend
from superextract.cli import app as cli_app
from superextract.pipeline import Pipeline
from superextract.server import create_app


@pytest.fixture(scope="module")
def corpus_dir(tmp_path_factory: pytest.TempPathFactory) -> Path:
    target = tmp_path_factory.mktemp("srv_cli_corpus")
    generate_corpus(target)
    return target


class TestFastAPIServer:
    def test_health_and_backends(self):
        app = create_app()
        extract_routes = [r for r in app.routes if getattr(r, "path", None) == "/extract"]
        assert len(extract_routes) == 1
        assert not inspect.iscoroutinefunction(extract_routes[0].endpoint)

        client = TestClient(app)
        r_health = client.get("/health")
        assert r_health.status_code == 200
        assert r_health.json() == {"status": "ok"}

        r_backends = client.get("/backends")
        assert r_backends.status_code == 200
        names = r_backends.json()["backends"]
        assert "pymupdf" in names
        assert "pdfplumber" in names

    def test_extract_markdown_and_json_with_options(self, corpus_dir: Path):
        client = TestClient(create_app())
        pdf5 = (corpus_dir / "05_european_decimal_datasheet.pdf").read_bytes()
        pdf2 = (corpus_dir / "02_two_column_paper.pdf").read_bytes()

        r_md = client.post(
            "/extract",
            files={"file": ("sheet.pdf", pdf5, "application/pdf")},
            data={"backend": "auto", "mode": "auto", "output_format": "markdown"},
        )
        assert r_md.status_code == 200
        assert "1.25 m" in r_md.text

        r_json = client.post(
            "/extract",
            files={"file": ("paper.pdf", pdf2, "application/pdf")},
            data={
                "backend": "auto",
                "mode": "auto",
                "pages": "1",
                "si_normalize": "true",
                "decimal_comma": "auto",
                "output_format": "json",
            },
        )
        assert r_json.status_code == 200
        body = r_json.json()
        assert body["metadata"]["pages"] == 1
        assert "LEFT_ANCHOR_1" in body["markdown"]
        assert "LEFT_ANCHOR_3" not in body["markdown"]
        assert len(body["page_stats"]) == 1
        assert isinstance(body["blocks"], list) and len(body["blocks"]) > 0
        assert isinstance(body["quantities"], list)
        assert isinstance(body["warnings"], list)

        pdf7 = (corpus_dir / "07_noisy_encoding_and_scripts.pdf").read_bytes()
        r_si = client.post(
            "/extract",
            files={"file": ("noisy.pdf", pdf7, "application/pdf")},
            data={"output_format": "json"},
        )
        assert r_si.status_code == 200
        si_body = r_si.json()
        assert len(si_body["blocks"]) > 0
        assert all("bbox" in b and "kind" in b and "page" in b for b in si_body["blocks"])
        assert len(si_body["quantities"]) == 14
        assert all(
            q["si_base_value"] is not None and q["dimension"] is not None
            for q in si_body["quantities"]
        )
        assert sum(1 for q in si_body["quantities"] if q["source"] == "table_header_inherited") == 4

        r_no_si = client.post(
            "/extract",
            files={"file": ("sheet.pdf", pdf5, "application/pdf")},
            data={"si_normalize": "false", "output_format": "json"},
        )
        assert r_no_si.status_code == 200
        assert r_no_si.json()["quantities"] == []
        assert "1,25 m" in r_no_si.json()["markdown"]

    def test_cors_and_encrypted_pdf_password(self, tmp_path: Path):
        app = create_app(cors_origins=["https://app.example.com"])
        client = TestClient(app)

        r_preflight = client.options(
            "/extract",
            headers={
                "Origin": "https://app.example.com",
                "Access-Control-Request-Method": "POST",
            },
        )
        assert r_preflight.status_code == 200
        assert r_preflight.headers.get("access-control-allow-origin") == "https://app.example.com"

        r_health = client.get("/health", headers={"Origin": "https://app.example.com"})
        assert r_health.headers.get("access-control-allow-origin") == "https://app.example.com"

        enc_pdf = tmp_path / "enc_srv.pdf"
        with pymupdf.open() as doc:
            page = doc.new_page()
            page.insert_text(
                (72, 72),
                "Protected optical calibration recorded at 632.8 nm helium-neon wavelength.",
                fontsize=11,
            )
            doc.save(
                str(enc_pdf),
                encryption=pymupdf.PDF_ENCRYPT_AES_256,
                user_pw="pw-srv-42",
                owner_pw="owner-srv",
            )
        enc_bytes = enc_pdf.read_bytes()

        r_fail = client.post(
            "/extract",
            files={"file": ("enc.pdf", enc_bytes, "application/pdf")},
            data={"output_format": "json"},
        )
        assert r_fail.status_code == 400

        r_ok = client.post(
            "/extract",
            files={"file": ("enc.pdf", enc_bytes, "application/pdf")},
            data={"output_format": "json", "password": "pw-srv-42", "stitch_tables": "false"},
        )
        assert r_ok.status_code == 200
        body = r_ok.json()
        assert "632.8 nm" in body["markdown"]
        assert len(body["blocks"]) > 0
        assert body["quantities"][0]["si_base_value"] == pytest.approx(632.8e-9)
        assert body["quantities"][0]["dimension"] == "L"

    def test_error_statuses_and_size_limit(self, corpus_dir: Path, monkeypatch):
        pdf_bytes = (corpus_dir / "01_single_col_si.pdf").read_bytes()

        small_client = TestClient(create_app(max_upload_bytes=128))
        r_big = small_client.post(
            "/extract",
            files={"file": ("big.pdf", pdf_bytes, "application/pdf")},
        )
        assert r_big.status_code == 413

        client = TestClient(create_app())
        r_non_pdf = client.post(
            "/extract",
            files={"file": ("notes.txt", b"not a pdf at all", "text/plain")},
        )
        assert r_non_pdf.status_code == 400

        r_empty = client.post(
            "/extract",
            files={"file": ("empty.pdf", b"", "application/pdf")},
        )
        assert r_empty.status_code == 400

        r_bad_backend = client.post(
            "/extract",
            files={"file": ("doc.pdf", pdf_bytes, "application/pdf")},
            data={"backend": "nonexistent"},
        )
        assert r_bad_backend.status_code == 400

        r_bad_pages = client.post(
            "/extract",
            files={"file": ("doc.pdf", pdf_bytes, "application/pdf")},
            data={"pages": "999"},
        )
        assert r_bad_pages.status_code == 400

        r_bad_fmt = client.post(
            "/extract",
            files={"file": ("doc.pdf", pdf_bytes, "application/pdf")},
            data={"output_format": "xml"},
        )
        assert r_bad_fmt.status_code == 400

        monkeypatch.setattr(DoclingBackend, "available", lambda self: False)
        r_unavail = client.post(
            "/extract",
            files={"file": ("doc.pdf", pdf_bytes, "application/pdf")},
            data={"backend": "docling"},
        )
        assert r_unavail.status_code == 503

    def test_no_temp_pdf_leak_on_pipeline_exception(self, corpus_dir: Path, monkeypatch):
        pdf_bytes = (corpus_dir / "01_single_col_si.pdf").read_bytes()
        tmp_dir = Path(tempfile.gettempdir())
        before = set(tmp_dir.glob("*.pdf"))

        seen_paths: list[Path] = []

        def boom_run(self, path, *args, **kwargs):
            seen_paths.append(Path(path))
            raise RuntimeError("synthetic pipeline failure")

        monkeypatch.setattr(Pipeline, "run", boom_run)
        client = TestClient(create_app(), raise_server_exceptions=False)
        resp = client.post(
            "/extract",
            files={"file": ("doc.pdf", pdf_bytes, "application/pdf")},
        )
        assert resp.status_code == 503
        assert len(seen_paths) == 1
        assert not seen_paths[0].exists()
        assert set(tmp_dir.glob("*.pdf")) <= before

        def unexpected_boom(self, path, *args, **kwargs):
            seen_paths.append(Path(path))
            raise ZeroDivisionError("unexpected crash")

        monkeypatch.setattr(Pipeline, "run", unexpected_boom)
        resp2 = client.post(
            "/extract",
            files={"file": ("doc.pdf", pdf_bytes, "application/pdf")},
        )
        assert resp2.status_code == 500
        assert len(seen_paths) == 2
        assert not seen_paths[1].exists()
        assert set(tmp_dir.glob("*.pdf")) <= before


class TestTyperCLI:
    def test_backends_command(self):
        runner = CliRunner()
        res = runner.invoke(cli_app, ["backends"])
        assert res.exit_code == 0
        assert "pymupdf" in res.stdout
        assert "pdfplumber" in res.stdout

    def test_extract_markdown_stdout_and_file(self, corpus_dir: Path, tmp_path: Path):
        runner = CliRunner()
        pdf1 = corpus_dir / "01_single_col_si.pdf"
        res_stdout = runner.invoke(cli_app, ["extract", str(pdf1)])
        assert res_stdout.exit_code == 0
        assert "12.5 µm" in res_stdout.stdout

        out_md = tmp_path / "out" / "doc.md"
        res_file = runner.invoke(cli_app, ["extract", str(pdf1), "-o", str(out_md), "-p", "1"])
        assert res_file.exit_code == 0
        assert out_md.exists()
        md_text = out_md.read_text(encoding="utf-8")
        assert "12.5 µm" in md_text
        assert "1.2 Electrical and Acoustic Response" not in md_text

    def test_extract_json_no_si_decimal_comma_and_images_dir(self, corpus_dir: Path, tmp_path: Path):
        runner = CliRunner()
        pdf5 = corpus_dir / "05_european_decimal_datasheet.pdf"
        res_json = runner.invoke(
            cli_app,
            ["extract", str(pdf5), "--format", "json", "--decimal-comma", "force"],
        )
        assert res_json.exit_code == 0
        data = json.loads(res_json.stdout)
        assert data["tables"][0][1][1] == "1.25"
        assert len(data["quantities"]) >= 4
        assert data["metadata"]["decimal_comma"] == "force"

        res_no_si = runner.invoke(
            cli_app,
            ["extract", str(pdf5), "--format", "json", "--no-si"],
        )
        assert res_no_si.exit_code == 0
        data_no_si = json.loads(res_no_si.stdout)
        assert data_no_si["quantities"] == []
        assert "1,25 m" in data_no_si["markdown"]

        pdf6 = corpus_dir / "06_figures_rgb_cmyk.pdf"
        img_dir = tmp_path / "cli_imgs"
        out_json = tmp_path / "fig.json"
        res_imgs = runner.invoke(
            cli_app,
            [
                "extract",
                str(pdf6),
                "--images-dir",
                str(img_dir),
                "--format",
                "json",
                "-o",
                str(out_json),
            ],
        )
        assert res_imgs.exit_code == 0
        assert out_json.exists()
        pngs = list(img_dir.glob("*.png"))
        assert len(pngs) == 3

    def test_extract_invalid_options_exit_1(self, corpus_dir: Path):
        runner = CliRunner()
        pdf1 = corpus_dir / "01_single_col_si.pdf"

        bad_backend = runner.invoke(cli_app, ["extract", str(pdf1), "--backend", "bogus"])
        assert bad_backend.exit_code == 1
        assert "Unknown backend" in bad_backend.stderr

        bad_format = runner.invoke(cli_app, ["extract", str(pdf1), "--format", "yaml"])
        assert bad_format.exit_code == 1
        assert "Invalid --format" in bad_format.stderr

    def test_extract_warnings_printed_to_stderr(self, corpus_dir: Path, monkeypatch):
        runner = CliRunner()
        pdf1 = corpus_dir / "01_single_col_si.pdf"
        monkeypatch.setattr(
            Pipeline,
            "run",
            lambda self, *a, **kw: ExtractionResult(
                backend="auto-cascade(pymupdf)",
                markdown="# Clean\n",
                warnings=["partial page warning"],
            ),
        )
        res = runner.invoke(cli_app, ["extract", str(pdf1)])
        assert res.exit_code == 0
        assert "# Clean" in res.stdout
        assert "partial page warning" in res.stderr
        assert "partial page warning" not in res.stdout

    def test_extract_batch_directory_and_empty_dir(self, corpus_dir: Path, tmp_path: Path):
        runner = CliRunner()
        batch_in = tmp_path / "batch_in"
        batch_in.mkdir()
        shutil.copy(corpus_dir / "01_single_col_si.pdf", batch_in / "a_si.pdf")
        shutil.copy(corpus_dir / "07_noisy_encoding_and_scripts.pdf", batch_in / "b_noisy.pdf")
        (batch_in / "c_broken.pdf").write_bytes(b"not a valid pdf")

        out_dir = tmp_path / "batch_out"
        res = runner.invoke(
            cli_app,
            ["extract", str(batch_in), "-o", str(out_dir), "--workers", "2", "--format", "json"],
        )
        assert res.exit_code == 0
        assert "Processed 2/3 PDFs" in res.stdout
        assert "c_broken.pdf" in res.stderr

        a_data = json.loads((out_dir / "a_si.json").read_text(encoding="utf-8"))
        b_data = json.loads((out_dir / "b_noisy.json").read_text(encoding="utf-8"))
        assert len(a_data["blocks"]) > 0
        assert len(b_data["blocks"]) > 0
        assert len(b_data["quantities"]) == 14

        empty_dir = tmp_path / "empty_in"
        empty_dir.mkdir()
        res_empty = runner.invoke(cli_app, ["extract", str(empty_dir)])
        assert res_empty.exit_code == 1
        assert "No PDF files found" in res_empty.stderr

    def test_extract_password_and_no_stitch_tables_cli(self, tmp_path: Path):
        runner = CliRunner()

        # Encrypted PDF via --password
        enc_pdf = tmp_path / "cli_enc.pdf"
        with pymupdf.open() as doc:
            p = doc.new_page()
            p.insert_text((72, 72), "CLI secret reading 99.5 kHz oscillator frequency.", fontsize=11)
            doc.save(
                str(enc_pdf),
                encryption=pymupdf.PDF_ENCRYPT_AES_256,
                user_pw="cli-pass",
                owner_pw="cli-owner",
            )

        res_bad = runner.invoke(cli_app, ["extract", str(enc_pdf)])
        assert res_bad.exit_code == 1

        res_ok = runner.invoke(
            cli_app,
            ["extract", str(enc_pdf), "--password", "cli-pass", "--format", "json"],
        )
        assert res_ok.exit_code == 0
        data = json.loads(res_ok.stdout)
        assert "99.5 kHz" in data["markdown"]
        assert len(data["blocks"]) > 0

        # Split multi-page table via --no-stitch-tables
        split_pdf = tmp_path / "cli_split.pdf"
        header = ["Item", "Length (mm)"]
        rows_p1 = [header, ["A", "10.0"], ["B", "20.0"]]
        rows_p2 = [header, ["C", "30.0"], ["D", "40.0"]]

        def _draw_grid(page, x0, y0, col_ws, row_h, rows):
            tot_w, tot_h = sum(col_ws), len(rows) * row_h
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
            p1.insert_text((64, 80), "Multi-page CLI table test narrative on page one.", fontsize=11)
            _draw_grid(p1, 64, 680, [160, 160], 30, rows_p1)
            p2 = doc.new_page(width=612, height=792)
            _draw_grid(p2, 64, 50, [160, 160], 30, rows_p2)
            p2.insert_text((64, 200), "Multi-page CLI table test conclusion on page two.", fontsize=11)
            doc.save(split_pdf)

        res_stitched = runner.invoke(cli_app, ["extract", str(split_pdf), "--format", "json"])
        assert res_stitched.exit_code == 0
        assert len(json.loads(res_stitched.stdout)["tables"]) == 1

        res_unstitched = runner.invoke(
            cli_app, ["extract", str(split_pdf), "--no-stitch-tables", "--format", "json"]
        )
        assert res_unstitched.exit_code == 0
        assert len(json.loads(res_unstitched.stdout)["tables"]) == 2

    def test_jats_verify_and_adapt_cli_and_server(self, corpus_dir: Path, tmp_path: Path):
        client = TestClient(create_app())
        pdf7 = (corpus_dir / "07_noisy_encoding_and_scripts.pdf").read_bytes()

        r_jats = client.post(
            "/extract",
            files={"file": ("noisy.pdf", pdf7, "application/pdf")},
            data={"output_format": "jats", "verify_numbers": "auto"},
        )
        assert r_jats.status_code == 200
        assert "application/xml" in r_jats.headers.get("content-type", "")
        assert "<article" in r_jats.text
        assert "<scigraph:measure" in r_jats.text

        r_json = client.post(
            "/extract",
            files={"file": ("noisy.pdf", pdf7, "application/pdf")},
            data={"output_format": "json", "verify_numbers": "auto"},
        )
        assert r_json.status_code == 200
        body = r_json.json()
        assert len(body["measurements"]) == 14
        assert "bib_metadata" in body
        assert "citations" in body

        runner = CliRunner()
        res_jats = runner.invoke(
            cli_app,
            ["extract", str(corpus_dir / "01_single_col_si.pdf"), "--format", "jats", "--verify-numbers", "auto"],
        )
        assert res_jats.exit_code == 0
        assert "<scigraph:measurements>" in res_jats.stdout

        out_adapt = tmp_path / "mineru_adapted.xml"
        res_adapt = runner.invoke(
            cli_app,
            [
                "adapt",
                "benchmarks/fixtures/mineru_sample.json",
                "--source",
                "mineru",
                "--format",
                "jats",
                "-o",
                str(out_adapt),
            ],
        )
        assert res_adapt.exit_code == 0
        assert out_adapt.exists()
        xml_txt = out_adapt.read_text(encoding="utf-8")
        assert "<scigraph:measure" in xml_txt
        assert "Pt1-CeO2" in xml_txt
