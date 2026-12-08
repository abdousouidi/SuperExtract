"""Hardened FastAPI server for SuperExtract v1.0."""

from __future__ import annotations

import dataclasses
import tempfile
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, PlainTextResponse, Response

from . import __version__
from .backends import available_backends
from .pipeline import Pipeline

_CHUNK_SIZE = 64 * 1024
_VALID_OUTPUT_FORMATS = frozenset({"markdown", "json", "jats"})


def create_app(
    max_upload_bytes: int = 50 * 1024 * 1024,
    cors_origins: list[str] | None = None,
) -> FastAPI:
    """Create and configure the SuperExtract FastAPI application."""
    if max_upload_bytes <= 0:
        raise ValueError(f"max_upload_bytes must be positive, got {max_upload_bytes}")

    app = FastAPI(title="SuperExtract", version=__version__)

    if cors_origins:
        origins = list(cors_origins)
        app.add_middleware(
            CORSMiddleware,
            allow_origins=origins,
            allow_credentials="*" not in origins,
            allow_methods=["*"],
            allow_headers=["*"],
        )

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/backends")
    def backends() -> dict[str, list[str]]:
        return {"backends": [b.name for b in available_backends()]}

    @app.post("/extract")
    def extract(
        file: UploadFile = File(...),
        backend: str = Form("auto"),
        mode: str = Form("auto"),
        pages: str | None = Form(None),
        si_normalize: bool = Form(True),
        decimal_comma: str = Form("auto"),
        output_format: str = Form("markdown"),
        password: str | None = Form(None),
        stitch_tables: bool = Form(True),
        verify_numbers: str = Form("off"),
        extract_equations: bool = Form(True),
        extract_scholarly: bool = Form(True),
        cmap_decrypt: bool = Form(False),
        excise_vector_plots: bool = Form(False),
        use_visibility_tables: bool = Form(False),
        physics_factor_decode: bool = Form(False),
        compile_pv_scenarios: bool = Form(False),
        closed_loop_pv_repair: bool = Form(False),
    ):
        if output_format not in _VALID_OUTPUT_FORMATS:
            raise HTTPException(
                status_code=400,
                detail=f"Invalid output_format {output_format!r}; expected 'markdown', 'json', or 'jats'",
            )

        try:
            pipe = Pipeline(
                backend=backend,
                mode=mode,
                decimal_comma=decimal_comma,
                stitch_tables=stitch_tables,
                verify_numbers=verify_numbers,
                extract_equations=extract_equations,
                extract_scholarly=extract_scholarly,
                cmap_decrypt=cmap_decrypt,
                excise_vector_plots=excise_vector_plots,
                use_visibility_tables=use_visibility_tables,
                physics_factor_decode=physics_factor_decode,
                compile_pv_scenarios=compile_pv_scenarios,
                closed_loop_pv_repair=closed_loop_pv_repair,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        is_docx = Path(file.filename or "").suffix.lower() == ".docx"
        tmp_path: str | None = None
        try:
            total_bytes = 0
            header = bytearray()
            with tempfile.NamedTemporaryFile(
                delete=False, suffix=".docx" if is_docx else ".pdf"
            ) as tmp:
                tmp_path = tmp.name
                while True:
                    chunk = file.file.read(_CHUNK_SIZE)
                    if not chunk:
                        break
                    total_bytes += len(chunk)
                    if total_bytes > max_upload_bytes:
                        raise HTTPException(
                            status_code=413,
                            detail=f"Upload exceeds limit of {max_upload_bytes} bytes",
                        )
                    if len(header) < 1024:
                        header.extend(chunk[: 1024 - len(header)])
                    tmp.write(chunk)

            if total_bytes == 0:
                raise HTTPException(status_code=400, detail="Uploaded file is empty")
            head_bytes = bytes(header)
            if is_docx:
                if not head_bytes.startswith(b"PK\x03\x04"):
                    raise HTTPException(
                        status_code=400,
                        detail="Uploaded file is not a valid DOCX (missing ZIP magic header)",
                    )
            elif b"%PDF-" not in head_bytes:
                raise HTTPException(
                    status_code=400,
                    detail="Uploaded file is not a valid PDF (missing %PDF- magic header)",
                )

            result = pipe.run(
                tmp_path,
                pages=pages,
                si_normalize=si_normalize,
                password=password,
            )
        except HTTPException:
            raise
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except RuntimeError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        finally:
            if tmp_path is not None:
                Path(tmp_path).unlink(missing_ok=True)

        if output_format == "markdown":
            return PlainTextResponse(result.markdown)

        if output_format == "jats":
            if result.graph is not None:
                xml_payload = result.graph.to_jats_xml()
            else:
                from .graph import from_extraction_result

                xml_payload = from_extraction_result(result).to_jats_xml()
            return Response(content=xml_payload, media_type="application/xml")

        return JSONResponse(
            {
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
                **(
                    {
                        "device_scenarios": [
                            s.to_dict() for s in result.graph.device_scenarios
                        ]
                    }
                    if result.graph is not None and result.graph.device_scenarios
                    else {}
                ),
            }
        )

    return app
