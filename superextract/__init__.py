"""SuperExtract public API."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Sequence

from .backends.base import DocumentBlock, ExtractionResult, SIQuantity
from .graph import (
    BibMetadata,
    CitationLink,
    DeviceScenario,
    DocumentGraph,
    FigureRegion,
    GraphNode,
    InterfaceSpec,
    LayerSpec,
    MeasurementRecord,
    PhysicsResidual,
    TableNode,
    ValueHypothesis,
    from_docling_json,
    from_docx_ooxml,
    from_markdown,
    from_marker_json,
    from_mineru_json,
)
from .pipeline import Pipeline

__version__ = "1.0.0"


def extract(
    path: str | Path,
    *,
    backend: str = "auto",
    pages: str | None = None,
    si_normalize: bool = True,
    mode: str = "auto",
    password: str | None = None,
    verify_numbers: str | bool = "off",
    **kwargs: Any,
) -> ExtractionResult:
    """Extract Markdown, DocumentGraph, structured tables, citations, and SI measurements from a PDF."""
    pipeline = Pipeline(backend=backend, mode=mode, verify_numbers=verify_numbers, **kwargs)
    return pipeline.run(path, pages=pages, si_normalize=si_normalize, password=password)


def extract_batch(
    paths: Sequence[str | Path],
    *,
    backend: str = "auto",
    pages: str | None = None,
    si_normalize: bool = True,
    mode: str = "auto",
    max_workers: int = 4,
    password: str | None = None,
    verify_numbers: str | bool = "off",
    **kwargs: Any,
) -> list[tuple[Path, ExtractionResult | Exception]]:
    """Extract multiple PDFs concurrently while preserving order and isolating per-file errors."""
    pipeline = Pipeline(backend=backend, mode=mode, verify_numbers=verify_numbers, **kwargs)
    return pipeline.run_batch(
        paths,
        pages=pages,
        si_normalize=si_normalize,
        password=password,
        max_workers=max_workers,
    )


__all__ = [
    "__version__",
    "Pipeline",
    "ExtractionResult",
    "DocumentBlock",
    "SIQuantity",
    "DocumentGraph",
    "GraphNode",
    "TableNode",
    "MeasurementRecord",
    "ValueHypothesis",
    "FigureRegion",
    "LayerSpec",
    "InterfaceSpec",
    "PhysicsResidual",
    "DeviceScenario",
    "BibMetadata",
    "CitationLink",
    "from_docling_json",
    "from_docx_ooxml",
    "from_mineru_json",
    "from_marker_json",
    "from_markdown",
    "extract",
    "extract_batch",
]
