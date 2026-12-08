"""Typer CLI for SuperExtract v1.0."""

from __future__ import annotations

import dataclasses
import json
from pathlib import Path
from typing import Optional

import typer

from .backends import available_backends
from .backends.base import ExtractionResult
from .pipeline import Pipeline

app = typer.Typer(
    help="SuperExtract v1.0: unified graph-first scientific PDF extractor with SI metrology & adapters."
)

_VALID_FORMATS = frozenset({"markdown", "json", "jats"})
_VALID_ADAPT_SOURCES = frozenset({"docling", "mineru", "marker"})


def _serialize_result(result: ExtractionResult, output_format: str) -> str:
    if output_format == "jats":
        if result.graph is not None:
            return result.graph.to_jats_xml()
        from .graph import from_extraction_result

        return from_extraction_result(result).to_jats_xml()
    if output_format == "json":
        payload = {
            "backend": result.backend,
            "markdown": result.markdown,
            "tables": result.tables,
            "blocks": [dataclasses.asdict(b) for b in result.blocks],
            "quantities": [dataclasses.asdict(q) for q in result.quantities],
            "measurements": [m.to_dict() for m in result.measurements],
            "bib_metadata": (
                dataclasses.asdict(result.bib_metadata)
                if result.bib_metadata is not None
                else None
            ),
            "citations": [dataclasses.asdict(c) for c in result.citations],
            "edges": [dataclasses.asdict(e) for e in result.graph.edges]
            if result.graph is not None
            else [],
            "metadata": result.metadata,
            "page_stats": [dataclasses.asdict(s) for s in result.page_stats],
            "warnings": result.warnings,
        }
        if result.graph is not None and result.graph.device_scenarios:
            payload["device_scenarios"] = [s.to_dict() for s in result.graph.device_scenarios]
        return json.dumps(payload, indent=2, ensure_ascii=False)
    return result.markdown


@app.command()
def backends() -> None:
    """List available backends."""
    for b in available_backends():
        typer.echo(b.name)


@app.command()
def extract(
    input: Path = typer.Argument(..., exists=True, help="Input PDF/DOCX file or directory of documents"),
    output: Optional[Path] = typer.Option(None, "-o", "--output", help="Output file or directory"),
    backend: str = typer.Option(
        "auto",
        "--backend",
        help="Backend: auto, pymupdf, pdfplumber, pdftotext, ocr-tesseract, mineru, docling",
    ),
    mode: str = typer.Option(
        "auto",
        "--mode",
        help="Cascade mode: auto, fast, ensemble",
    ),
    format: str = typer.Option(
        "markdown",
        "--format",
        help="Output format: markdown, json, jats",
    ),
    pages: Optional[str] = typer.Option(None, "-p", "--pages", help="Page range e.g. 1-5,8"),
    images_dir: Optional[Path] = typer.Option(
        None,
        "--images-dir",
        help="Directory to save extracted images as PNG files",
    ),
    decimal_comma: str = typer.Option(
        "auto",
        "--decimal-comma",
        help="Decimal comma normalization: auto, off, force",
    ),
    verify_numbers: str = typer.Option(
        "off",
        "--verify-numbers",
        help="Visual OCR digit verification mode: off, auto, all",
    ),
    no_si: bool = typer.Option(False, "--no-si", help="Disable SI normalization"),
    no_equations: bool = typer.Option(False, "--no-equations", help="Disable equation LaTeX enrichment"),
    no_scholarly: bool = typer.Option(False, "--no-scholarly", help="Disable scholarly metadata & citation linking"),
    workers: int = typer.Option(
        4,
        "--workers",
        min=1,
        help="Parallel workers for batch directory extraction",
    ),
    password: Optional[str] = typer.Option(
        None,
        "--password",
        help="Password for encrypted PDFs",
    ),
    no_stitch_tables: bool = typer.Option(
        False,
        "--no-stitch-tables",
        help="Disable cross-page table stitching",
    ),
    cmap_decrypt: bool = typer.Option(
        False,
        "--cmap-decrypt/--no-cmap-decrypt",
        help="v2: repair corrupted /ToUnicode CMaps before text extraction (Phase 2)",
    ),
    excise_vector_plots: bool = typer.Option(
        False,
        "--excise-vector-plots",
        help="v2: quarantine vector plot glyphs (Phase 3)",
    ),
    use_visibility_tables: bool = typer.Option(
        False,
        "--use-visibility-tables",
        help="v2: use 4-way orthogonal visibility-graph table extractor (Phase 3)",
    ),
    physics_factor_decode: bool = typer.Option(
        False,
        "--physics-factor-decode",
        help="v2: run physics & dimensional-constraint factor-graph decoder (Phase 4)",
    ),
    compile_pv_scenarios: bool = typer.Option(
        False,
        "--compile-pv-scenarios",
        help="v2: compile device scenarios (Phase 1)",
    ),
    closed_loop_pv_repair: bool = typer.Option(
        False,
        "--closed-loop-pv-repair",
        help="v2: run closed-loop device repair (Phase 1/4)",
    ),
    use_visual_layout: bool = typer.Option(
        False,
        "--visual-layout",
        help="Enable dual-modality visual + vector layout fusion (pymupdf.layout)",
    ),
    universal: bool = typer.Option(
        False,
        "--universal",
        help="Enable universal preset (visual layout, SLANet_plus Table Jury, visibility tables, auto verify)",
    ),
    ultra: bool = typer.Option(
        False,
        "--ultra",
        help="Enable v3 ultra-lightweight neuro-geometric preset (low-memory MuPDF, vector grid solver, heading grammar, ONNX Jury)",
    ),
    apex: bool = typer.Option(
        False,
        "--apex",
        help="Enable zero-neural, zero-pdfplumber v4 Apex table & metrology preset",
    ),
) -> None:
    """Extract a PDF or DOCX (or directory) to Markdown, JSON, or JATS XML."""
    if format not in _VALID_FORMATS:
        typer.echo(
            f"Error: Invalid --format {format!r}; expected one of: markdown, json, jats",
            err=True,
        )
        raise typer.Exit(code=1)

    image_mode = "files" if images_dir is not None else "none"
    try:
        pipe = Pipeline(
            backend=backend,
            mode=mode,
            image_mode=image_mode,
            images_dir=images_dir,
            decimal_comma=decimal_comma,
            stitch_tables=not no_stitch_tables,
            verify_numbers=verify_numbers,
            extract_equations=not no_equations,
            extract_scholarly=not no_scholarly,
            cmap_decrypt=cmap_decrypt,
            excise_vector_plots=excise_vector_plots,
            use_visibility_tables=use_visibility_tables,
            physics_factor_decode=physics_factor_decode,
            compile_pv_scenarios=compile_pv_scenarios,
            closed_loop_pv_repair=closed_loop_pv_repair,
            use_visual_layout=use_visual_layout,
            preset="apex" if apex else ("ultra" if ultra else ("universal" if universal else None)),
        )
    except ValueError as exc:
        typer.echo(f"Error: {exc}", err=True)
        raise typer.Exit(code=1) from exc

    ext = ".json" if format == "json" else (".xml" if format == "jats" else ".md")

    if input.is_dir():
        pdfs = sorted(
            p for p in input.iterdir() if p.suffix.lower() in {".pdf", ".docx"}
        )
        if not pdfs:
            typer.echo(f"Error: No PDF files found (or DOCX) in {input}", err=True)
            raise typer.Exit(code=1)

        output_dir = output if output is not None else input.parent / f"{input.name}_extracted"
        output_dir.mkdir(parents=True, exist_ok=True)

        batch_results = pipe.run_batch(
            pdfs,
            pages=pages,
            si_normalize=not no_si,
            password=password,
            max_workers=workers,
        )
        succeeded = 0
        for pdf_path, outcome in batch_results:
            if isinstance(outcome, Exception):
                typer.echo(f"Error ({pdf_path.name}): {outcome}", err=True)
                continue
            for warning in outcome.warnings:
                typer.echo(f"Warning ({pdf_path.name}): {warning}", err=True)
            text = _serialize_result(outcome, format)
            out_text = f"{text}\n" if text and not text.endswith("\n") else text
            (output_dir / f"{pdf_path.stem}{ext}").write_text(out_text, encoding="utf-8")
            succeeded += 1

        typer.echo(f"Processed {succeeded}/{len(pdfs)} PDFs into {output_dir}")
        if succeeded == 0:
            raise typer.Exit(code=1)
        return

    try:
        result = pipe.run(input, pages=pages, si_normalize=not no_si, password=password)
    except (ValueError, RuntimeError, FileNotFoundError) as exc:
        typer.echo(f"Error: {exc}", err=True)
        raise typer.Exit(code=1) from exc

    for warning in result.warnings:
        typer.echo(f"Warning: {warning}", err=True)

    text = _serialize_result(result, format)
    if output:
        output.parent.mkdir(parents=True, exist_ok=True)
        out_text = f"{text}\n" if text and not text.endswith("\n") else text
        output.write_text(out_text, encoding="utf-8")
        typer.echo(f"Wrote {output} via {result.backend}")
    else:
        typer.echo(text)


@app.command()
def adapt(
    json_file: Path = typer.Argument(..., exists=True, help="External parser JSON file"),
    source: str = typer.Option(
        ...,
        "--source",
        help="External JSON source format: docling, mineru, marker",
    ),
    output: Optional[Path] = typer.Option(None, "-o", "--output", help="Output file path"),
    format: str = typer.Option(
        "json",
        "--format",
        help="Output format: markdown, json, jats",
    ),
    no_si: bool = typer.Option(False, "--no-si", help="Disable SI metrology extraction"),
) -> None:
    """Adapt Docling, MinerU, or Marker JSON into SuperExtract DocumentGraph & SI metrology."""
    if source not in _VALID_ADAPT_SOURCES:
        typer.echo(
            f"Error: Invalid --source {source!r}; expected one of: docling, mineru, marker",
            err=True,
        )
        raise typer.Exit(code=1)
    if format not in _VALID_FORMATS:
        typer.echo(
            f"Error: Invalid --format {format!r}; expected one of: markdown, json, jats",
            err=True,
        )
        raise typer.Exit(code=1)

    try:
        payload = json.loads(json_file.read_text(encoding="utf-8"))
        pipe = Pipeline()
        result = pipe.from_external_json(
            source,
            payload,
            source_path=str(json_file),
            si_normalize=not no_si,
        )
    except Exception as exc:
        typer.echo(f"Error: {exc}", err=True)
        raise typer.Exit(code=1) from exc

    text = _serialize_result(result, format)
    if output:
        output.parent.mkdir(parents=True, exist_ok=True)
        out_text = f"{text}\n" if text and not text.endswith("\n") else text
        output.write_text(out_text, encoding="utf-8")
        typer.echo(f"Wrote {output} adapted from {source}")
    else:
        typer.echo(text)


@app.command()
def serve(
    host: str = typer.Option("127.0.0.1", "--host"),
    port: int = typer.Option(8000, "--port"),
) -> None:
    """Start HTTP API server."""
    import uvicorn

    from .server import create_app

    uvicorn.run(create_app(), host=host, port=port)


if __name__ == "__main__":
    app()
