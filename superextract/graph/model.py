"""Typed Document Graph intermediate representation (IR) for SuperExtract v1.0.

Unlike string-first pipelines that assemble Markdown early and patch it via regex or
token overlap, SuperExtract represents every document element (spans, blocks,
tables, cells, images, equations, captions, citations, and relational measurements)
as a node with exact PDF page and bounding-box coordinates ``(x0, y0, x1, y1)``,
quality/confidence scores, and typed relational edges. Markdown, JSON AST, and JATS XML
are purely downstream serializations of this graph.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field, fields
from typing import TYPE_CHECKING, Any

from .contracts_v2 import (
    LAYER_ROLES,
    SCENARIO_REGIMES,
    DeviceScenario,
    FigureRegion,
    InterfaceSpec,
    LayerSpec,
    PhysicsResidual,
    ValueHypothesis,
)
from ..utils.geometry import (
    BBox,
    bbox_containment,
    bbox_iou,
    coerce_bbox as _coerce_bbox,
    union_bboxes,
)

if TYPE_CHECKING:
    from ..backends.base import DocumentBlock, SIQuantity


def _field_names(cls: type) -> frozenset[str]:
    """Return the declared dataclass field names for tolerant ``from_dict`` construction."""
    return frozenset(f.name for f in fields(cls))


def _citation_link_from_dict(data: dict[str, Any]) -> CitationLink:
    """Rebuild a citation link, restoring its bbox tuple."""
    payload = {k: v for k, v in data.items() if k in _field_names(CitationLink)}
    payload["bbox"] = _coerce_bbox(payload.get("bbox"))
    return CitationLink(**payload)


def _bib_reference_from_dict(data: dict[str, Any]) -> BibReference:
    """Rebuild a bibliography reference, restoring its bbox tuple."""
    payload = {k: v for k, v in data.items() if k in _field_names(BibReference)}
    payload["bbox"] = _coerce_bbox(payload.get("bbox"))
    return BibReference(**payload)


@dataclass
class SpanNode:
    """A leaf text span with exact PDF coordinates, character offsets, and typography."""

    text: str
    page: int
    bbox: BBox
    char_start: int = 0
    char_end: int = 0
    font: str = ""
    size: float = 10.0
    is_bold: bool = False
    is_italic: bool = False
    is_mono: bool = False
    script: str | None = None  # "super" | "sub" | None
    confidence: float = 1.0


@dataclass
class TableCellNode:
    """A single cell inside a structured TableNode with its own bbox and row/col coordinates."""

    row: int
    col: int
    text: str
    bbox: BBox | None = None
    is_header: bool = False
    colspan: int = 1
    rowspan: int = 1
    confidence: float = 1.0
    page: int | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class TableNode:
    """A structured 2D table in the document graph with cell-level geometry and linked caption."""

    node_id: str
    page: int
    rows: list[list[str]]
    bbox: BBox | None = None
    cells: list[TableCellNode] = field(default_factory=list)
    caption: str | None = None
    caption_node_id: str | None = None
    source_backend: str = "pymupdf"
    confidence: float = 1.0
    stitched_pages: list[int] = field(default_factory=list)
    header_rows: int = 1
    col_headers: list[str] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)

    def flattened_rows(self) -> list[list[str]]:
        """Return rows with multi-row headers collapsed into a single flattened header row."""
        if not self.rows:
            return []
        width = max((len(r) for r in self.rows), default=0)
        if width == 0:
            return []
        padded = [list(r) + [""] * (width - len(r)) for r in self.rows]
        if self.col_headers and len(self.col_headers) == width and self.header_rows > 1:
            body_start = min(self.header_rows, len(padded))
            return [list(self.col_headers)] + padded[body_start:]
        return padded

    def to_markdown(self) -> str:
        """Render this TableNode as a GitHub-Flavored Markdown table."""
        flat = self.flattened_rows()
        if not flat:
            return ""
        width = max((len(r) for r in flat), default=0)
        if width == 0:
            return ""

        def _esc(val: str | None) -> str:
            if val is None:
                return ""
            s = str(val).replace("\r\n", " ").replace("\r", " ").replace("\n", " ").strip()
            return s.replace("|", "\\|")

        header = flat[0]
        sep = ["---"] * width
        lines = [
            "| " + " | ".join(_esc(c) for c in header) + " |",
            "| " + " | ".join(sep) + " |",
        ]
        for row in flat[1:]:
            lines.append("| " + " | ".join(_esc(c) for c in row) + " |")
        return "\n".join(lines)


@dataclass
class GraphNode:
    """A structural block node in the DocumentGraph."""

    node_id: str
    kind: str  # "heading" | "paragraph" | "table" | "image" | "equation" | "caption" | "header" | "footer"
    page: int
    text: str
    bbox: BBox | None = None
    level: int | None = None
    column: int | None = None
    reading_order: int = 0
    confidence: float = 1.0
    source_backend: str = "pymupdf"
    spans: list[SpanNode] = field(default_factory=list)
    table: TableNode | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def locate_char_span_bbox(self, start: int, end: int) -> BBox | None:
        """Project a character slice ``[start, end)`` within ``self.text`` to an exact PDF BBox."""
        if not self.spans:
            return self.bbox
        matched: list[BBox] = []
        for sp in self.spans:
            if sp.char_end > start and sp.char_start < end and sp.bbox is not None:
                matched.append(sp.bbox)
        if matched:
            return union_bboxes(matched)
        # Fallback: proportional horizontal interpolation across the block bbox
        if self.bbox is not None and len(self.text) > 0:
            x0, y0, x1, y1 = self.bbox
            n = max(len(self.text), 1)
            r0 = max(0.0, min(1.0, start / n))
            r1 = max(r0, min(1.0, end / n))
            return (x0 + (x1 - x0) * r0, y0, x0 + (x1 - x0) * r1, y1)
        return self.bbox


@dataclass
class GraphEdge:
    """A directed semantic or reading-order relationship between two GraphNodes."""

    source_id: str
    target_id: str
    relation: str  # "reading_next" | "caption_of" | "continued_table" | "measured_in" | "cites"
    confidence: float = 1.0


@dataclass(frozen=True, slots=True)
class BindingAnchor:
    """Source cell defining a measurement scope."""

    row: int
    col: int
    page: int
    bbox: BBox | None
    text: str


@dataclass(frozen=True, slots=True)
class MeasurementBinding:
    """Resolved header and row evidence, or fields withheld by the binder."""

    header: tuple[BindingAnchor, ...] = ()
    row_header: BindingAnchor | None = None
    unresolved_fields: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> MeasurementBinding:
        def anchor(raw: dict[str, Any]) -> BindingAnchor:
            return BindingAnchor(raw["row"], raw["col"], raw["page"], _coerce_bbox(raw["bbox"]), raw["text"])

        row = data.get("row_header")
        return cls(
            tuple(anchor(item) for item in data.get("header", ())),
            anchor(row) if row else None,
            tuple(data.get("unresolved_fields", ())),
        )


@dataclass
class MeasurementRecord:
    """A complete scientific measurement record with entity, property, condition, and PDF provenance."""

    raw: str
    value: float
    unit: str
    canonical: str
    page: int
    bbox: BBox | None
    node_id: str = ""
    entity: str | None = None
    property_name: str | None = None
    condition: str | None = None
    uncertainty: float | None = None
    range_min: float | None = None
    range_max: float | None = None
    si_base_value: float | None = None
    si_base_unit: str | None = None
    dimension: str | None = None
    source: str = "prose"  # "prose" | "table_cell" | "table_header_inherited"
    confidence: float = 1.0
    verified_by_ocr: bool | None = None
    verification_status: str = "unverified"  # "unverified" | "verified" | "mismatch" | "skipped"
    start: int = 0
    end: int = 0
    regime: str | None = None
    scenario_id: str | None = None
    hypotheses: list[ValueHypothesis] = field(default_factory=list)
    repair_audit: dict[str, Any] | None = None
    review_flags: list[str] = field(default_factory=list)
    auto_accept: bool | None = None
    binding: MeasurementBinding | None = None
    observation_id: str | None = None
    source_row: int | None = None
    source_col: int | None = None
    column_property: bool = True
    structural_key: tuple[BindingAnchor, ...] = ()
    structural_context: tuple[BindingAnchor, ...] = ()
    conditions: tuple[dict[str, Any], ...] = ()
    entity_basis: str | None = None
    polarity_margin: float = 0.0
    witness_ids: tuple[str, ...] = ()
    unresolved_fields: tuple[str, ...] = ()

    def invalidate_verification_for_repair(self) -> None:
        """Keep verification evidence attached to the reading it evaluated."""
        audit = dict(self.repair_audit or {})
        audit["prior_readings"] = [
            *audit.get("prior_readings", []),
            {
                "value": self.value,
                "unit": self.unit,
                "verified_by_ocr": self.verified_by_ocr,
                "verification_status": self.verification_status,
            },
        ]
        self.repair_audit = audit
        self.verified_by_ocr = None
        self.verification_status = "unverified"

    def to_dict(self) -> dict[str, Any]:
        """Serialize this measurement record to a JSON-compatible dictionary.

        v2-only fields are omitted while empty so v1 records keep their exact v1
        JSON shape; readers tolerate both forms through :meth:`from_dict`.
        """
        data = asdict(self)
        for key in ("regime", "scenario_id", "hypotheses", "repair_audit", "review_flags"):
            if not data.get(key):
                data.pop(key, None)
        if data.get("auto_accept") is None:
            data.pop("auto_accept", None)
        if self.binding is None:
            data.pop("binding", None)
        for key in ("observation_id", "source_row", "source_col", "structural_key", "structural_context",
                    "conditions", "entity_basis", "witness_ids", "unresolved_fields"):
            if data.get(key) is None or data.get(key) == ():
                data.pop(key, None)
        return data

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> MeasurementRecord:
        """Build a measurement record from a serialized dictionary, ignoring unknown keys."""
        payload = {k: v for k, v in data.items() if k in _field_names(cls)}
        payload["bbox"] = _coerce_bbox(payload.get("bbox"))
        payload["hypotheses"] = [
            ValueHypothesis.from_dict(h) if isinstance(h, dict) else h
            for h in (payload.get("hypotheses") or [])
        ]
        if isinstance(payload.get("binding"), dict):
            payload["binding"] = MeasurementBinding.from_dict(payload["binding"])
        for key in ("structural_key", "structural_context"):
            payload[key] = tuple(BindingAnchor(**{**a, "bbox": _coerce_bbox(a.get("bbox"))})
                                 if isinstance(a, dict) else a for a in payload.get(key, ()))
        for key in ("conditions", "witness_ids", "unresolved_fields"):
            payload[key] = tuple(payload.get(key, ()))
        return cls(**payload)


@dataclass
class CitationLink:
    """An inline citation marker linked to bibliography entries with PDF provenance."""

    marker: str
    page: int
    node_id: str
    target_ref_ids: list[str] = field(default_factory=list)
    bbox: BBox | None = None
    style: str = "numeric"  # "numeric" | "author_year"


@dataclass
class BibReference:
    """A parsed bibliography/reference entry with PDF provenance."""

    ref_id: str
    raw: str
    page: int
    bbox: BBox | None = None
    doi: str | None = None
    year: int | None = None


@dataclass
class BibMetadata:
    """Structured scholarly metadata extracted from document front and back matter."""

    title: str | None = None
    authors: list[str] = field(default_factory=list)
    abstract: str | None = None
    doi: str | None = None
    references: list[BibReference] = field(default_factory=list)


@dataclass
class PageGraphSummary:
    """Per-page telemetry and layout summary in the DocumentGraph."""

    page: int
    width: float
    height: float
    backend: str
    char_count: int
    printable_ratio: float
    garbage_ratio: float
    ocr_triggered: bool = False
    columns_detected: int = 1
    table_count: int = 0
    measurement_count: int = 0
    mean_confidence: float = 1.0


@dataclass
class DocumentGraph:
    """Complete typed Document Graph with nodes, edges, tables, citations, and grounded measurements."""

    source_path: str
    backend: str = "superextract-auto"
    nodes: list[GraphNode] = field(default_factory=list)
    edges: list[GraphEdge] = field(default_factory=list)
    tables: list[TableNode] = field(default_factory=list)
    measurements: list[MeasurementRecord] = field(default_factory=list)
    page_summaries: list[PageGraphSummary] = field(default_factory=list)
    bib_metadata: BibMetadata | None = None
    citations: list[CitationLink] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)
    figure_regions: list[FigureRegion] = field(default_factory=list)
    device_scenarios: list[DeviceScenario] = field(default_factory=list)
    # Deliberately excluded from the explicit graph serialization contract.
    runtime_stats: dict[str, Any] = field(default_factory=dict, repr=False, compare=False)

    @property
    def raw_tables(self) -> list[list[list[str]]]:
        """Return 2D row matrices (flattened multi-row headers) for downstream compatibility."""
        return [t.flattened_rows() for t in self.tables]

    def sorted_nodes(self) -> list[GraphNode]:
        """Return active nodes ordered by page and reading_order."""
        return sorted(self.nodes, key=lambda n: (n.page, n.reading_order))

    def to_si_quantities(self) -> list[SIQuantity]:
        """Convert grounded MeasurementRecord entries into backwards-compatible SIQuantity objects."""
        from ..backends.base import SIQuantity

        out: list[SIQuantity] = []
        for m in self.measurements:
            out.append(
                SIQuantity(
                    raw=m.raw,
                    value=m.value,
                    unit=m.unit,
                    canonical=m.canonical,
                    start=m.start,
                    end=m.end,
                    uncertainty=m.uncertainty,
                    range_min=m.range_min,
                    range_max=m.range_max,
                    si_base_value=m.si_base_value,
                    si_base_unit=m.si_base_unit,
                    dimension=m.dimension,
                    page=m.page,
                    source=m.source,
                )
            )
        return out

    def to_document_blocks(self, *, include_headers_footers: bool = False) -> list[DocumentBlock]:
        """Convert GraphNode entries into backwards-compatible DocumentBlock objects."""
        from ..backends.base import DocumentBlock

        blocks: list[DocumentBlock] = []
        for n in self.sorted_nodes():
            if not include_headers_footers and n.kind in {"header", "footer"}:
                continue
            text = n.table.to_markdown() if (n.kind == "table" and n.table is not None) else n.text
            meta = dict(n.metadata)
            meta.setdefault("node_id", n.node_id)
            meta.setdefault("confidence", round(n.confidence, 4))
            meta.setdefault("source_backend", n.source_backend)
            blocks.append(
                DocumentBlock(
                    page=n.page,
                    kind=n.kind,
                    text=text,
                    bbox=n.bbox,
                    level=n.level,
                    column=n.column,
                    metadata=meta,
                )
            )
        return blocks

    def to_markdown(self, *, include_headers_footers: bool = False) -> str:
        """Deterministically render the DocumentGraph to clean Markdown."""
        parts: list[str] = []
        for node in self.sorted_nodes():
            if not include_headers_footers and node.kind in {"header", "footer"}:
                continue
            if node.kind == "heading":
                lvl = max(1, min(6, node.level or 2))
                clean = node.text.lstrip("#").strip()
                if clean:
                    parts.append(f"{'#' * lvl} {clean}")
            elif node.kind == "table" and node.table is not None:
                md_tbl = node.table.to_markdown()
                if md_tbl:
                    parts.append(md_tbl)
            elif node.kind == "equation":
                latex = node.metadata.get("latex")
                txt = str(latex).strip() if latex else node.text.strip()
                if txt:
                    parts.append(txt)
            else:
                txt = node.text.strip()
                if txt:
                    parts.append(txt)
        out = "\n\n".join(p for p in parts if p).strip()
        return f"{out}\n" if out else ""

    def to_dict(self) -> dict[str, Any]:
        """Serialize the entire DocumentGraph to a JSON-compatible dictionary."""
        data: dict[str, Any] = {
            "source_path": self.source_path,
            "backend": self.backend,
            "markdown": self.to_markdown(),
            "nodes": [
                {
                    "node_id": n.node_id,
                    "kind": n.kind,
                    "page": n.page,
                    "text": n.text,
                    "bbox": n.bbox,
                    "level": n.level,
                    "column": n.column,
                    "reading_order": n.reading_order,
                    "confidence": round(n.confidence, 4),
                    "source_backend": n.source_backend,
                    "metadata": n.metadata,
                }
                for n in self.sorted_nodes()
            ],
            "edges": [asdict(e) for e in self.edges],
            "tables": [
                {
                    "node_id": t.node_id,
                    "page": t.page,
                    "bbox": t.bbox,
                    "caption": t.caption,
                    "caption_node_id": t.caption_node_id,
                    "source_backend": t.source_backend,
                    "confidence": round(t.confidence, 4),
                    "stitched_pages": t.stitched_pages,
                    "header_rows": t.header_rows,
                    "col_headers": t.col_headers,
                    "rows": t.rows,
                    **(
                        {"cells": [asdict(c) for c in t.cells]}
                        if any(
                            c.colspan > 1 or c.rowspan > 1 or c.metadata for c in t.cells
                        )
                        else {}
                    ),
                    **({"metadata": t.metadata} if t.metadata else {}),
                }
                for t in self.tables
            ],
            "measurements": [m.to_dict() for m in self.measurements],
            "citations": [asdict(c) for c in self.citations],
            "bib_metadata": asdict(self.bib_metadata) if self.bib_metadata is not None else None,
            "page_summaries": [asdict(p) for p in self.page_summaries],
            "metadata": self.metadata,
            "warnings": self.warnings,
        }
        # Emit v2 containers only when populated so v1 graphs serialize unchanged.
        if self.figure_regions:
            data["figure_regions"] = [r.to_dict() for r in self.figure_regions]
        if self.device_scenarios:
            data["device_scenarios"] = [s.to_dict() for s in self.device_scenarios]
        return data

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> DocumentGraph:
        """Rebuild a graph from :meth:`to_dict` output, tolerating missing or unknown keys."""
        node_payloads = data.get("nodes") or []
        nodes: list[GraphNode] = []
        for item in node_payloads:
            if not isinstance(item, dict):
                continue
            node_data = {k: v for k, v in item.items() if k in _field_names(GraphNode)}
            node_data["bbox"] = _coerce_bbox(node_data.get("bbox"))
            nodes.append(GraphNode(**node_data))

        tables: list[TableNode] = []
        for item in data.get("tables") or []:
            if not isinstance(item, dict):
                continue
            table_data = {k: v for k, v in item.items() if k in _field_names(TableNode)}
            table_data["bbox"] = _coerce_bbox(table_data.get("bbox"))
            raw_cells = table_data.get("cells")
            if isinstance(raw_cells, list):
                cells: list[TableCellNode] = []
                for raw_cell in raw_cells:
                    if not isinstance(raw_cell, dict):
                        continue
                    cell_data = {
                        k: v for k, v in raw_cell.items() if k in _field_names(TableCellNode)
                    }
                    cell_data["bbox"] = _coerce_bbox(cell_data.get("bbox"))
                    cells.append(TableCellNode(**cell_data))
                table_data["cells"] = cells
            tables.append(TableNode(**table_data))

        # ``to_dict`` serializes table nodes and tables separately; restore the link
        # so downstream consumers can walk ``node.table`` after a JSON round-trip.
        table_by_id = {t.node_id: t for t in tables}
        for node in nodes:
            if node.kind == "table" and node.table is None:
                node.table = table_by_id.get(node.node_id)

        bm_payload = data.get("bib_metadata")
        bib_metadata: BibMetadata | None = None
        if isinstance(bm_payload, dict):
            refs = [
                _bib_reference_from_dict(r)
                for r in (bm_payload.get("references") or [])
                if isinstance(r, dict)
            ]
            bib_metadata = BibMetadata(
                title=bm_payload.get("title"),
                authors=list(bm_payload.get("authors") or []),
                abstract=bm_payload.get("abstract"),
                doi=bm_payload.get("doi"),
                references=refs,
            )

        return cls(
            source_path=str(data.get("source_path") or ""),
            backend=str(data.get("backend") or "superextract-auto"),
            nodes=nodes,
            edges=[
                GraphEdge(**{k: v for k, v in e.items() if k in _field_names(GraphEdge)})
                for e in (data.get("edges") or [])
                if isinstance(e, dict)
            ],
            tables=tables,
            measurements=[
                MeasurementRecord.from_dict(m)
                for m in (data.get("measurements") or [])
                if isinstance(m, dict)
            ],
            page_summaries=[
                PageGraphSummary(**{k: v for k, v in p.items() if k in _field_names(PageGraphSummary)})
                for p in (data.get("page_summaries") or [])
                if isinstance(p, dict)
            ],
            bib_metadata=bib_metadata,
            citations=[
                _citation_link_from_dict(c)
                for c in (data.get("citations") or [])
                if isinstance(c, dict)
            ],
            metadata=dict(data.get("metadata") or {}),
            warnings=list(data.get("warnings") or []),
            figure_regions=[
                FigureRegion.from_dict(r)
                for r in (data.get("figure_regions") or [])
                if isinstance(r, dict)
            ],
            device_scenarios=[
                DeviceScenario.from_dict(s)
                for s in (data.get("device_scenarios") or [])
                if isinstance(s, dict)
            ],
        )

    def to_jats_xml(self) -> str:
        """Render the DocumentGraph as a JATS-inspired scientific XML document."""
        from .jats import document_graph_to_jats

        return document_graph_to_jats(self)
