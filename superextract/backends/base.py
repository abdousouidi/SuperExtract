"""Shared extraction data contracts and backend base class."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from ..graph.model import BibMetadata, CitationLink, DocumentGraph, MeasurementRecord

BBox = tuple[float, float, float, float]


@dataclass
class SIQuantity:
    """A normalized physical quantity extracted from scientific text or tables."""

    raw: str
    value: float
    unit: str
    canonical: str
    start: int
    end: int
    uncertainty: float | None = None
    range_min: float | None = None
    range_max: float | None = None
    si_base_value: float | None = None
    si_base_unit: str | None = None
    dimension: str | None = None
    page: int | None = None
    source: str = "prose"


@dataclass
class DocumentBlock:
    """A provenance-grounded structural block with PDF bounding-box coordinates."""

    page: int
    kind: str  # "heading" | "paragraph" | "table" | "image" | "equation" | "caption"
    text: str
    bbox: BBox | None = None
    level: int | None = None
    column: int | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class TableBlock:
    """A structured table extracted from a specific page and bounding box."""

    page: int
    rows: list[list[str]]
    bbox: BBox | None = None
    source_backend: str = ""
    score: float = 0.0
    header_rows: int = 1
    col_headers: list[str] = field(default_factory=list)
    cell_bboxes: list[list[BBox]] = field(default_factory=list)
    cell_spans: dict[tuple[int, int], tuple[int, int]] = field(default_factory=dict)


@dataclass
class ImageAsset:
    """An image extracted from a PDF page."""

    page: int
    index: int
    xref: int | None = None
    width: int = 0
    height: int = 0
    mime: str = "image/png"
    path: str | None = None
    data_uri: str | None = None


@dataclass
class PageStats:
    """Per-page extraction quality and layout telemetry."""

    page: int
    backend: str
    char_count: int
    printable_ratio: float
    garbage_ratio: float
    ocr_triggered: bool = False
    table_count: int = 0
    image_count: int = 0
    columns_detected: int = 1


@dataclass
class PageExtraction:
    """Extracted content and metadata for a single page."""

    page: int
    markdown: str
    tables: list[TableBlock] = field(default_factory=list)
    images: list[ImageAsset] = field(default_factory=list)
    stats: PageStats | None = None
    blocks: list[DocumentBlock] = field(default_factory=list)


@dataclass
class ExtractionResult:
    """Unified extraction result returned by backends and the pipeline."""

    backend: str
    markdown: str
    tables: list[list[list[str]]] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)
    table_blocks: list[TableBlock] = field(default_factory=list)
    pages: list[PageExtraction] = field(default_factory=list)
    images: list[ImageAsset] = field(default_factory=list)
    quantities: list[SIQuantity] = field(default_factory=list)
    page_stats: list[PageStats] = field(default_factory=list)
    blocks: list[DocumentBlock] = field(default_factory=list)
    graph: DocumentGraph | None = None
    measurements: list[MeasurementRecord] = field(default_factory=list)
    bib_metadata: BibMetadata | None = None
    citations: list[CitationLink] = field(default_factory=list)


class BaseBackend(ABC):
    """Abstract interface implemented by all extraction backends."""

    name: str = "base"

    @abstractmethod
    def available(self) -> bool:
        """Return True if this backend's runtime dependencies are available."""
        ...

    @abstractmethod
    def extract(self, path: str | Path, pages: str | None = None, **kwargs: Any) -> ExtractionResult:
        """Extract document content from ``path`` optionally restricted to ``pages``."""
        ...
