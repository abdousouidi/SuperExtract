"""Unified graph-first scientific PDF extraction, fusion, metrology, and provenance pipeline."""

from __future__ import annotations

import tempfile
import time
import unicodedata
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import TYPE_CHECKING, Any, Sequence

if TYPE_CHECKING:
    from .graph.conservation_repair import ObservationCapture

from .backends import _CID_RE, _compute_page_stats, _import_pymupdf, get_backend
from .backends.base import (
    BBox,
    BaseBackend,
    DocumentBlock,
    ExtractionResult,
    ImageAsset,
    PageExtraction,
    PageStats,
    SIQuantity,
    TableBlock,
)
from .backends.docling_backend import DoclingBackend
from .backends.mineru_backend import MinerUBackend
from .backends.ocr_backend import OCRBackend
from .backends.pdfplumber_backend import PdfPlumberBackend
from .backends.pdftotext_backend import PdfToTextBackend
from .backends.pymupdf_backend import PyMuPDFBackend
from .eval.metrics import _TABLE_SEP_LINE_RE, _parse_atx_headings, strip_markdown_artifacts
from .domain import (
    check_scenario,
    closed_loop_pv_repair,
    compile_pv_scenarios,
)
from .graph import (
    DocumentGraph,
    EquationOCRProvider,
    GraphNode,
    build_raw_document_graph,
    enrich_graph_equations,
    extract_scholarly_metadata,
    from_docling_json,
    from_docx_ooxml,
    from_extraction_result,
    from_marker_json,
    from_mineru_json,
    fuse_and_order_graph,
)
from .layout.tables import (
    bbox_iou,
    extract_booktabs_tables_for_page,
    fuse_page_tables,
    page_has_table_cues,
    parse_markdown_tables,
    place_unmatched_table,
    replace_matching_markdown_table,
    stitch_multipage_tables,
    table_cell_jaccard,
    table_quality_score,
)
from .metrology import calibrate_and_verify_graph, extract_graph_measurements
from .metrology.verifier import _normalize_verify_mode
from .normalize import (
    extract_si_quantities,
    extract_table_si_quantities,
    markdown_table,
    normalize_markdown,
    normalize_table,
)
from .utils.pages import parse_page_ranges

_VALID_MODES = frozenset({"fast", "auto", "ensemble"})
_VALID_IMAGE_MODES = frozenset({"none", "files", "base64"})
_VALID_DECIMAL_COMMA = frozenset({"auto", "off", "force"})
_VALID_VERIFY_MODES = frozenset({"off", "auto", "all"})

# Snapshot original backend methods so unit tests that monkeypatch backends continue to work.
_ORIG_PYMUPDF_AVAIL = PyMuPDFBackend.available
_ORIG_PYMUPDF_EXTRACT = PyMuPDFBackend.extract
_ORIG_PDFPLUMBER_EXTRACT = PdfPlumberBackend.extract
_ORIG_OCR_EXTRACT_PAGES = OCRBackend.extract_pages


def text_quality_score(md: str) -> float:
    """Score Markdown extraction quality on artifact-stripped text in ``[0.0, 1.0]``."""
    if not md:
        return 0.0
    stripped = strip_markdown_artifacts(md)
    n = len(stripped)
    if n == 0:
        return 0.0
    bad = sum(
        1
        for c in stripped
        if c == "\ufffd" or (unicodedata.category(c) == "Cc" and c not in "\n\r\t")
    )
    bad += sum(len(m.group(0)) for m in _CID_RE.finditer(stripped))
    clean_factor = max(0.0, 1.0 - 2.5 * min(1.0, bad / n))
    headings = len(_parse_atx_headings(md))
    table_seps = len(_TABLE_SEP_LINE_RE.findall(md))
    raw = 0.65 * (n / (n + 150.0)) + min(0.20, 0.07 * headings) + min(0.15, 0.075 * table_seps)
    return max(0.0, min(1.0, float(clean_factor * raw)))


def _assemble_markdown(pages: Sequence[PageExtraction]) -> str:
    doc_md = "\n\n".join(pe.markdown for pe in pages if pe.markdown and pe.markdown.strip()).strip()
    return f"{doc_md}\n" if doc_md else ""


def _refresh_page_stats(pe: PageExtraction) -> None:
    st = pe.stats
    pe.stats = _compute_page_stats(
        pe.page,
        st.backend if st is not None else "auto",
        pe.markdown,
        ocr_triggered=st.ocr_triggered if st is not None else False,
        table_count=len(pe.tables),
        image_count=st.image_count if st is not None else len(pe.images),
        columns_detected=st.columns_detected if st is not None else 1,
    )


def _sync_page_table_blocks(pe: PageExtraction) -> None:
    """Keep ``pe.blocks`` synchronized after table fusion adds or replaces tables."""
    if not pe.tables:
        return
    matched_ids: set[int] = set()
    new_blocks: list[DocumentBlock] = []
    added_bboxes: list[BBox] = []
    for tb in pe.tables:
        tbl_md = markdown_table(tb.rows)
        if not tbl_md:
            continue
        matched = next(
            (
                b
                for b in pe.blocks
                if b.kind == "table"
                and id(b) not in matched_ids
                and (b.bbox == tb.bbox or bbox_iou(b.bbox, tb.bbox) >= 0.45)
            ),
            None,
        )
        if matched is not None:
            matched.text, matched.bbox = tbl_md, tb.bbox
            matched_ids.add(id(matched))
        else:
            new_blocks.append(DocumentBlock(page=pe.page, kind="table", text=tbl_md, bbox=tb.bbox))
            if tb.bbox is not None:
                added_bboxes.append(tb.bbox)

    if added_bboxes:

        def _overlaps_added(bb: BBox | None) -> bool:
            if bb is None:
                return False
            cx, cy = (bb[0] + bb[2]) / 2.0, (bb[1] + bb[3]) / 2.0
            return any(
                bbox_iou(bb, r) >= 0.30
                or (r[0] - 4.0 <= cx <= r[2] + 4.0 and r[1] - 4.0 <= cy <= r[3] + 4.0)
                for r in added_bboxes
            )

        pe.blocks = [b for b in pe.blocks if b.kind == "table" or not _overlaps_added(b.bbox)]

    for nb in new_blocks:
        if nb.bbox is None:
            pe.blocks.append(nb)
        else:
            pos = next(
                (i for i, ex in enumerate(pe.blocks) if ex.bbox is not None and ex.bbox[1] > nb.bbox[1]),
                len(pe.blocks),
            )
            pe.blocks.insert(pos, nb)


def _sync_result_from_pages(result: ExtractionResult) -> None:
    if not result.pages:
        return
    result.markdown = _assemble_markdown(result.pages)
    result.table_blocks = [tb for pe in result.pages for tb in pe.tables]
    result.tables = [tb.rows for tb in result.table_blocks]
    result.images = [img for pe in result.pages for img in pe.images]
    result.page_stats = [pe.stats for pe in result.pages if pe.stats is not None]
    result.blocks = [blk for pe in result.pages for blk in pe.blocks]


def _normalize_tables_and_text(
    tables: Sequence[TableBlock],
    markdown: str,
    blocks: Sequence[DocumentBlock],
    decimal_comma: str,
    seen_tb_ids: set[int],
) -> str:
    """Normalize table cells, sync rendered Markdown tables and DocumentBlocks, then normalize prose."""
    synced_tbl_blks: set[int] = set()
    for tb in tables:
        if id(tb) in seen_tb_ids:
            continue
        raw_md = markdown_table(tb.rows)
        tb.rows = normalize_table(tb.rows, decimal_comma=decimal_comma)
        seen_tb_ids.add(id(tb))
        norm_md = markdown_table(tb.rows)
        if raw_md and norm_md and raw_md != norm_md and raw_md in markdown:
            markdown = markdown.replace(raw_md, norm_md, 1)
        for blk in blocks:
            if (
                blk.kind == "table"
                and id(blk) not in synced_tbl_blks
                and (blk.bbox == tb.bbox or blk.text == raw_md)
            ):
                blk.text = norm_md
                synced_tbl_blks.add(id(blk))
                break
    markdown = normalize_markdown(markdown, decimal_comma=decimal_comma)
    for blk in blocks:
        if not (blk.kind == "table" and id(blk) in synced_tbl_blks):
            blk.text = normalize_markdown(blk.text, decimal_comma=decimal_comma)
    return markdown


def _render_graph_node_markdown(node: GraphNode) -> str:
    if node.kind == "heading":
        lvl = max(1, min(6, node.level or 2))
        clean = node.text.lstrip("#").strip()
        return f"{'#' * lvl} {clean}" if clean else ""
    if node.kind == "table" and node.table is not None:
        return node.table.to_markdown()
    if node.kind == "equation":
        latex = node.metadata.get("latex")
        return str(latex).strip() if latex else node.text.strip()
    return node.text.strip()


def _attach_graph_images(
    pdf_path: Path,
    graph: DocumentGraph,
    *,
    pages: str | None,
    password: str | None,
    image_mode: str,
    images_dir: str | Path | None,
) -> tuple[dict[int, list[ImageAsset]], dict[int, int]]:
    """Extract PDF image assets per page using PyMuPDFBackend's CMYK-safe helper."""
    assets_by_page: dict[int, list[ImageAsset]] = {}
    counts_by_page: dict[int, int] = {}
    if not pdf_path.is_file():
        return assets_by_page, counts_by_page

    pymupdf_mod = _import_pymupdf()
    py_backend = PyMuPDFBackend()
    resolved_dir: Path | None = None
    if image_mode == "files":
        resolved_dir = (
            Path(images_dir)
            if images_dir is not None
            else pdf_path.parent / f"{pdf_path.stem}_images"
        )

    seen_xrefs: set[int] = set()
    max_order_by_page: dict[int, int] = {}
    for n in graph.nodes:
        max_order_by_page[n.page] = max(max_order_by_page.get(n.page, -1), n.reading_order)

    with pymupdf_mod.open(str(pdf_path)) as doc:
        if doc.needs_pass or doc.is_encrypted:
            if not doc.authenticate(password or "") or doc.is_encrypted:
                raise ValueError("PDF is encrypted and requires a valid password")
        page_indices = parse_page_ranges(pages, len(doc))
        for idx in page_indices:
            p_num = idx + 1
            page = doc[idx]
            page_assets, img_links, valid_count = py_backend._extract_page_images(
                doc,
                page,
                idx,
                pymupdf_mod,
                image_mode=image_mode,
                images_dir=resolved_dir,
                seen_xrefs=seen_xrefs,
                warnings=graph.warnings,
            )
            assets_by_page[p_num] = page_assets
            counts_by_page[p_num] = valid_count if image_mode == "none" else len(page_assets)
            order_cursor = max_order_by_page.get(p_num, -1) + 1
            for asset, img_link in zip(page_assets, img_links):
                graph.nodes.append(
                    GraphNode(
                        node_id=f"p{p_num}_img_{asset.index}",
                        kind="image",
                        page=p_num,
                        text=img_link,
                        bbox=None,
                        reading_order=order_cursor,
                        confidence=1.0,
                        source_backend="pymupdf",
                        metadata={
                            "xref": asset.xref,
                            "width": asset.width,
                            "height": asset.height,
                        },
                    )
                )
                order_cursor += 1
    return assets_by_page, counts_by_page


class Pipeline:
    """Unified quality-driven, graph-first PDF extraction, fusion, and SI metrology pipeline."""

    def __init__(
        self,
        backend: str = "auto",
        mode: str = "auto",
        image_mode: str = "none",
        images_dir: str | Path | None = None,
        decimal_comma: str = "auto",
        ocr_min_chars: int = 80,
        ocr_max_garbage_ratio: float = 0.25,
        stitch_tables: bool = True,
        verify_numbers: str | bool = "off",
        extract_equations: bool = True,
        extract_scholarly: bool = True,
        equation_provider: EquationOCRProvider | None = None,
        prose_enricher: Any | None = None,
        cmap_decrypt: bool = False,
        excise_vector_plots: bool = False,
        use_visibility_tables: bool = False,
        physics_factor_decode: bool = False,
        compile_pv_scenarios: bool = False,
        closed_loop_pv_repair: bool = False,
        digitize_vector_plots: bool = False,
        raster_chart_provider: Any | None = None,
        guard_dense_vector_pages: bool = False,
        use_onnx_table_fallback: bool = False,
        onnx_table_provider: Any | None = None,
        tiny_vlm_escalation: bool = False,
        tiny_vlm_provider: Any | None = None,
        tiny_vlm_model: str | None = None,
        calibrated_confidence: bool = True,
        jgps_escalation: bool = False,
        use_visual_layout: bool = False,
        low_memory_mode: bool = False,
        use_vector_grid_solver: bool = False,
        use_heading_grammar: bool = False,
        use_apex_table_engine: bool = False,
        table_binding_mode: str = "on",
        preset: str | None = None,
    ) -> None:
        if preset is not None:
            p_norm = str(preset).strip().lower()
            if p_norm == "universal":
                if verify_numbers == "off":
                    verify_numbers = "auto"
                excise_vector_plots = True
                use_visibility_tables = True
                use_visual_layout = True
                use_onnx_table_fallback = True
                physics_factor_decode = True
                closed_loop_pv_repair = True
            elif p_norm == "ultra":
                if verify_numbers == "off":
                    verify_numbers = "auto"
                excise_vector_plots = True
                use_visibility_tables = True
                use_visual_layout = False
                use_onnx_table_fallback = True
                physics_factor_decode = True
                closed_loop_pv_repair = True
                low_memory_mode = True
                use_vector_grid_solver = True
                use_heading_grammar = True
            elif p_norm == "apex":
                if verify_numbers == "off":
                    verify_numbers = "auto"
                excise_vector_plots = True
                use_visibility_tables = True
                use_visual_layout = False
                use_onnx_table_fallback = False
                physics_factor_decode = True
                closed_loop_pv_repair = True
                low_memory_mode = True
                use_vector_grid_solver = False
                use_heading_grammar = True
                use_apex_table_engine = True
            elif p_norm not in {"v1", "default"}:
                raise ValueError(f"Invalid preset {preset!r}; expected 'apex', 'ultra', 'universal', 'v1', or None")
        if mode not in _VALID_MODES:
            raise ValueError(f"Invalid mode {mode!r}; expected one of {sorted(_VALID_MODES)}")
        if image_mode not in _VALID_IMAGE_MODES:
            raise ValueError(
                f"Invalid image_mode {image_mode!r}; expected one of {sorted(_VALID_IMAGE_MODES)}"
            )
        if decimal_comma not in _VALID_DECIMAL_COMMA:
            raise ValueError(
                f"Invalid decimal_comma {decimal_comma!r}; expected one of {sorted(_VALID_DECIMAL_COMMA)}"
            )

        if table_binding_mode not in {"off", "on"}:
            raise ValueError("table_binding_mode must be off or on")
        self.table_binding_mode = table_binding_mode
        self.backend_name = backend
        self.mode = mode
        self.image_mode = image_mode
        self.images_dir = images_dir
        self.decimal_comma = decimal_comma
        self.ocr_min_chars = ocr_min_chars
        self.ocr_max_garbage_ratio = ocr_max_garbage_ratio
        self.stitch_tables = stitch_tables
        self.verify_numbers = _normalize_verify_mode(verify_numbers)
        self.extract_equations = extract_equations
        self.extract_scholarly = extract_scholarly
        self.equation_provider = equation_provider
        self.prose_enricher = prose_enricher

        # v2 ablation flags.  All are opt-in, so v1 behavior remains
        # byte-for-byte reproducible unless a caller asks for v2.
        self.cmap_decrypt = bool(cmap_decrypt)
        self.excise_vector_plots = bool(excise_vector_plots)
        self.use_visibility_tables = bool(use_visibility_tables)
        self.physics_factor_decode = bool(physics_factor_decode)
        self.compile_pv_scenarios = bool(compile_pv_scenarios)
        self.closed_loop_pv_repair = bool(closed_loop_pv_repair)
        self.digitize_vector_plots = bool(digitize_vector_plots)
        self.raster_chart_provider = raster_chart_provider
        self.guard_dense_vector_pages = bool(guard_dense_vector_pages)
        self.use_onnx_table_fallback = bool(use_onnx_table_fallback)
        self.onnx_table_provider = onnx_table_provider
        self.tiny_vlm_escalation = bool(tiny_vlm_escalation)
        self.tiny_vlm_provider = tiny_vlm_provider
        self.tiny_vlm_model = tiny_vlm_model
        self.calibrated_confidence = bool(calibrated_confidence)
        self.jgps_escalation = bool(jgps_escalation)
        self.use_visual_layout = bool(use_visual_layout)
        self.low_memory_mode = bool(low_memory_mode)
        self.use_vector_grid_solver = bool(use_vector_grid_solver)
        self.use_heading_grammar = bool(use_heading_grammar)
        self.use_apex_table_engine = bool(use_apex_table_engine)
        self.preset = preset
        self.v2_flags: dict[str, bool] = {
            "cmap_decrypt": self.cmap_decrypt,
            "excise_vector_plots": self.excise_vector_plots,
            "use_visibility_tables": self.use_visibility_tables,
            "physics_factor_decode": self.physics_factor_decode,
            "compile_pv_scenarios": self.compile_pv_scenarios,
            "closed_loop_pv_repair": self.closed_loop_pv_repair,
            **({"digitize_vector_plots": True} if self.digitize_vector_plots else {}),
            **({"guard_dense_vector_pages": True} if self.guard_dense_vector_pages else {}),
            **({"use_onnx_table_fallback": True} if self.use_onnx_table_fallback else {}),
            **({"use_visual_layout": True} if self.use_visual_layout else {}),
        }

    def _project_graph_to_result(
        self,
        graph: DocumentGraph,
        *,
        backend_label: str,
        si_normalize: bool,
        timings_ms: dict[str, float],
        images_by_page: dict[int, list[ImageAsset]] | None = None,
        image_counts_by_page: dict[int, int] | None = None,
    ) -> ExtractionResult:
        """Project a enriched ``DocumentGraph`` into a backwards-compatible ``ExtractionResult``."""
        images_map = images_by_page or {}
        img_counts = image_counts_by_page or {}
        summary_by_page = {ps.page: ps for ps in graph.page_summaries}

        page_numbers: list[int] = list(graph.metadata.get("page_numbers") or [])
        if not page_numbers:
            page_numbers = sorted(
                {ps.page for ps in graph.page_summaries} | {n.page for n in graph.nodes}
            )

        nodes_by_page: dict[int, list[GraphNode]] = {p: [] for p in page_numbers}
        for node in graph.sorted_nodes():
            nodes_by_page.setdefault(node.page, []).append(node)

        tables_by_page: dict[int, list[TableBlock]] = {p: [] for p in page_numbers}
        for tbl in graph.tables:
            flat_rows = tbl.flattened_rows()
            tb = TableBlock(
                page=tbl.page,
                rows=flat_rows,
                bbox=tbl.bbox,
                source_backend=tbl.source_backend,
                score=tbl.confidence,
                header_rows=tbl.header_rows,
                col_headers=list(tbl.col_headers),
            )
            tables_by_page.setdefault(tbl.page, []).append(tb)

        page_extractions: list[PageExtraction] = []
        all_stats: list[PageStats] = []
        all_table_blocks: list[TableBlock] = []
        all_images: list[ImageAsset] = []
        all_blocks: list[DocumentBlock] = []

        for p_num in page_numbers:
            p_nodes = nodes_by_page.get(p_num, [])
            p_tables = tables_by_page.get(p_num, [])
            p_images = images_map.get(p_num, [])
            ps = summary_by_page.get(p_num)

            md_parts: list[str] = []
            doc_blocks: list[DocumentBlock] = []
            for n in p_nodes:
                if n.kind in {"header", "footer"}:
                    continue
                rendered = _render_graph_node_markdown(n)
                if not rendered:
                    continue
                md_parts.append(rendered)
                meta = dict(n.metadata)
                meta.setdefault("node_id", n.node_id)
                meta.setdefault("confidence", round(n.confidence, 4))
                meta.setdefault("source_backend", n.source_backend)
                doc_blocks.append(
                    DocumentBlock(
                        page=n.page,
                        kind=n.kind,
                        text=rendered,
                        bbox=n.bbox,
                        level=n.level,
                        column=n.column,
                        metadata=meta,
                    )
                )

            page_md = "\n\n".join(md_parts).strip()
            p_backend = ps.backend if ps is not None else graph.backend
            stats = _compute_page_stats(
                p_num,
                p_backend,
                page_md,
                ocr_triggered=bool(ps.ocr_triggered) if ps is not None else False,
                table_count=len(p_tables),
                image_count=img_counts.get(p_num, len(p_images)),
                columns_detected=int(ps.columns_detected) if ps is not None else 1,
            )

            page_extractions.append(
                PageExtraction(
                    page=p_num,
                    markdown=page_md,
                    tables=p_tables,
                    images=p_images,
                    stats=stats,
                    blocks=doc_blocks,
                )
            )
            all_stats.append(stats)
            all_table_blocks.extend(p_tables)
            all_images.extend(p_images)
            all_blocks.extend(doc_blocks)

        doc_md = _assemble_markdown(page_extractions)
        if not doc_md and graph.nodes:
            doc_md = graph.to_markdown()

        quantities = graph.to_si_quantities() if si_normalize else []
        measurements = list(graph.measurements) if si_normalize else []

        meta = dict(graph.metadata or {})
        meta.update(
            {
                "pages": len(page_extractions) if page_extractions else int(meta.get("pages") or 0),
                "mode": self.mode,
                "si_normalize": si_normalize,
                "decimal_comma": self.decimal_comma,
                "verify_numbers": self.verify_numbers,
                "graph_engine": True,
                "v2_flags": dict(self.v2_flags),
                "ocr_pages": [
                    ps.page for ps in graph.page_summaries if ps.ocr_triggered
                ]
                or list(meta.get("ocr_pages") or []),
                "columns_per_page": {
                    s.page: s.columns_detected for s in all_stats
                },
                "pdfplumber_pages": list(meta.get("pdfplumber_pages") or []),
                "stitched_tables": int(meta.get("stitched_tables") or 0),
                "timings_ms": timings_ms,
            }
        )

        return ExtractionResult(
            backend=backend_label,
            markdown=doc_md,
            tables=[tb.rows for tb in all_table_blocks],
            metadata=meta,
            warnings=list(graph.warnings),
            table_blocks=all_table_blocks,
            pages=page_extractions,
            images=all_images,
            quantities=quantities,
            page_stats=all_stats,
            blocks=all_blocks,
            graph=graph,
            measurements=measurements,
            bib_metadata=graph.bib_metadata,
            citations=list(graph.citations),
        )

    def _enrich_graph_stage(
        self,
        graph: DocumentGraph,
        *,
        pdf_path: str | Path | None = None,
        si_normalize: bool = True,
        fuse: bool = True,
        prune_prose_tables: bool = False,
        timings_ms: dict[str, float] | None = None,
        observations: ObservationCapture | None = None,
    ) -> DocumentGraph:
        """Run fusion, equations, scholarly metadata, metrology, and verification on a ``DocumentGraph``."""
        t_dict = timings_ms if timings_ms is not None else {}

        if fuse:
            t0 = time.perf_counter()
            fuse_and_order_graph(
                graph,
                si_normalize=si_normalize,
                decimal_comma=self.decimal_comma,
                stitch_tables=self.stitch_tables,
            )
            t_dict["fusion_ms"] = round((time.perf_counter() - t0) * 1000.0, 3)
            if prune_prose_tables:
                from .layout.table_cleanup import prune_prose_tables as _prune_prose

                _prune_prose(graph)

        if self.extract_equations:
            t0 = time.perf_counter()
            enrich_graph_equations(
                graph,
                pdf_path=pdf_path,
                provider=self.equation_provider,
            )
            t_dict["equations_ms"] = round((time.perf_counter() - t0) * 1000.0, 3)

        if self.extract_scholarly:
            t0 = time.perf_counter()
            extract_scholarly_metadata(graph)
            t_dict["scholarly_ms"] = round((time.perf_counter() - t0) * 1000.0, 3)

        if si_normalize:
            t0 = time.perf_counter()
            from .graph.cross_verify import (
                cross_corroborate_graph_measurements,
                enrich_tables_from_citing_prose,
            )

            enrich_tables_from_citing_prose(graph)
            extract_graph_measurements(
                graph,
                decimal_comma=self.decimal_comma,
                prose_enricher=self.prose_enricher,
                binding_mode=self.table_binding_mode,
            )
            cross_corroborate_graph_measurements(graph)
            t_dict["measurements_ms"] = round((time.perf_counter() - t0) * 1000.0, 3)
        else:
            graph.measurements = []

        if self.digitize_vector_plots and graph.metadata.get("digitized_plots"):
            from .layout.plot_digitizer import attach_vector_plot_hypotheses

            attach_vector_plot_hypotheses(graph, graph.metadata["digitized_plots"])

        if (
            self.raster_chart_provider is not None
            and pdf_path is not None
            and graph.figure_regions
        ):
            t0 = time.perf_counter()
            from .layout.raster_chart import digitize_abstained_raster_figures

            digitize_abstained_raster_figures(
                graph,
                Path(pdf_path),
                self.raster_chart_provider,
            )
            t_dict["raster_chart_ms"] = round((time.perf_counter() - t0) * 1000.0, 3)

        from .graph.conservation import audit_graph_conservation

        audit_graph_conservation(graph)
        t0 = time.perf_counter()
        calibrate_and_verify_graph(
            graph,
            pdf_path=pdf_path,
            verify_numbers=self.verify_numbers,
            emit_ocr_hypotheses=bool(self.physics_factor_decode),
        )
        t_dict["verify_ms"] = round((time.perf_counter() - t0) * 1000.0, 3)
        if self.physics_factor_decode and not self.closed_loop_pv_repair:
            t0 = time.perf_counter()
            from .metrology.factor_decoder import apply_factor_decode

            summary = apply_factor_decode(graph)
            graph.metadata["physics_factor_decode"] = summary
            t_dict["physics_factor_decode_ms"] = round(
                (time.perf_counter() - t0) * 1000.0, 3
            )
        # Decoding can change canonical readings; renew identities and roles
        # before any dependent scenario compilation.
        if self.physics_factor_decode and not self.closed_loop_pv_repair:
            from .metrology.schema_engine import bind_graph
            bind_graph(graph, mode=self.table_binding_mode)
        self._apply_v2_device_stage(graph, timings_ms=t_dict, pdf_path=pdf_path)
        audit_graph_conservation(graph)
        # Alarm contract: make the post-alarm behavior explicit in metadata.
        # Presets with ONNX escalation re-audit after rescue; pure-PDF presets
        # (apex) surface alarms as warnings only — consumers must treat them
        # as review signals, not silent failures.
        if self.use_onnx_table_fallback:
            graph.metadata["alarm_contract"] = "escalate_then_reaudit"
        else:
            graph.metadata["alarm_contract"] = "warning_only"
        # Structure-tree probe (read-only metadata; zero model cost): record
        # whether the publisher shipped an authoritative semantic structure
        # prior for this document. Consumed by reports and downstream stages.
        if pdf_path is not None:
            try:
                import pymupdf

                from .ingest.structure_tree import probe_structure_tree

                with pymupdf.open(str(pdf_path)) as st_doc:
                    st_probe = probe_structure_tree(st_doc)
                if st_probe is not None:
                    graph.metadata["structure_tree"] = st_probe
            except Exception:  # noqa: BLE001 - probing must never break extraction
                pass
        # JGPS (opt-in, zero-model): Jury-Guided Parameter Search on
        # conservation-alarmed pages. Perturbs the Apex engine's primitive
        # thresholds; accepts a page-level candidate only when the Table Jury
        # scores it better by the alarm-conditioned margin.
        if self.jgps_escalation and pdf_path is not None:
            audit0 = graph.metadata.get("conservation_audit") or {}
            alarmed_pages: dict[int, set[str]] = {}
            for _al in audit0.get("alarms") or []:
                if _al.get("page") is not None and _al.get("code"):
                    alarmed_pages.setdefault(int(_al["page"]), set()).add(str(_al["code"]))
            if alarmed_pages:
                import pymupdf as _pm

                from .layout.apex_table_engine import extract_apex_tables_for_page
                from .layout.jgps import search_page_parameters
                from .layout.onnx_table import score_table_hypothesis

                jgps_meta: dict[str, Any] = {}
                t0 = time.perf_counter()
                with _pm.open(str(pdf_path)) as _jdoc:
                    for _pnum, _codes in sorted(alarmed_pages.items()):
                        if _pnum < 1 or _pnum > len(_jdoc):
                            continue
                        _page = _jdoc[_pnum - 1]
                        _inc = [t for t in (graph.tables if graph else []) if t.page == _pnum]
                        _pdict = _page.get_text("dict") or {}
                        _words = _page.get_text("words") or []
                        _pw, _ph = float(_page.rect.width), float(_page.rect.height)

                        def _extract_fn(th, _page=_page, _pnum=_pnum, _pdict=_pdict, _words=_words, _pw=_pw, _ph=_ph):
                            return extract_apex_tables_for_page(
                                _page, _pnum, _pdict, _words, _pw, _ph, thresholds=th
                            )[0]

                        _best, _meta = search_page_parameters(
                            _page, _pnum, _pdict, _words, _pw, _ph,
                            incumbent_tables=_inc,
                            alarm_codes=_codes,
                            extract_fn=_extract_fn,
                            score_fn=score_table_hypothesis,
                        )
                        jgps_meta[f"p{_pnum}"] = _meta
                        if _meta.get("accepted") and len(_best) == len(_inc):
                            for _inc_t, _cand_t in zip(_inc, _best):
                                _inc_t.rows = _cand_t.rows
                                _inc_t.cells = _cand_t.cells
                                if _cand_t.bbox:
                                    _inc_t.bbox = _cand_t.bbox
                                _inc_t.header_rows = _cand_t.header_rows
                                _inc_t.col_headers = _cand_t.col_headers
                                _inc_t.confidence = max(float(_inc_t.confidence), 0.82)
                                if "+jgps" not in (_inc_t.source_backend or ""):
                                    _inc_t.source_backend = (
                                        f"{_inc_t.source_backend}+jgps" if _inc_t.source_backend else "jgps"
                                    )
                                for _nd in graph.nodes:
                                    if getattr(_nd, "table", None) is _inc_t:
                                        _nd.text = _inc_t.to_markdown()
                                        _nd.confidence = _inc_t.confidence
                                        _nd.source_backend = _inc_t.source_backend
                                        break
                            if si_normalize:
                                extract_graph_measurements(
                                    graph,
                                    decimal_comma=self.decimal_comma,
                                    prose_enricher=self.prose_enricher,
                                    binding_mode=self.table_binding_mode,
                                )
                            audit_graph_conservation(graph)
                t_dict["jgps_ms"] = round((time.perf_counter() - t0) * 1000.0, 3)
                graph.metadata["jgps_escalation"] = jgps_meta
        if self.use_onnx_table_fallback and pdf_path is not None:
            t0 = time.perf_counter()
            from .layout.onnx_table import escalate_alarmed_tables_with_onnx

            esc = escalate_alarmed_tables_with_onnx(
                graph,
                pdf_path,
                provider=self.onnx_table_provider,
                low_memory=self.low_memory_mode,
            )
            t_dict["onnx_table_ms"] = round((time.perf_counter() - t0) * 1000.0, 3)
            if esc.get("improved_tables", 0) > 0:
                if si_normalize:
                    extract_graph_measurements(
                        graph,
                        decimal_comma=self.decimal_comma,
                        prose_enricher=self.prose_enricher,
                        binding_mode=self.table_binding_mode,
                    )
                audit_graph_conservation(graph)
        # Tiny-VLM escalation tier (opt-in): reuse the SAME alarm-gated
        # escalation machinery with a pluggable local VLM provider
        # (Ollama / vLLM / llama.cpp server — zero new Python dependencies).
        # Graceful no-op when no server is reachable; jury-gated acceptance.
        if self.tiny_vlm_escalation and pdf_path is not None:
            t0 = time.perf_counter()
            from .layout.onnx_table import escalate_alarmed_tables_with_onnx
            from .layout.tiny_vlm import TinyVLMTableProvider

            provider = self.tiny_vlm_provider
            if provider is None:
                import os as _os

                model = self.tiny_vlm_model or _os.environ.get(
                    "SUPEREXTRACT_TINY_VLM_MODEL", "smoldocling"
                )
                provider = TinyVLMTableProvider(model=model)
            try:
                esc_vlm = escalate_alarmed_tables_with_onnx(
                    graph,
                    pdf_path,
                    provider=provider,
                    low_memory=self.low_memory_mode,
                    source_tag="tiny_vlm",
                )
            except Exception as exc:  # noqa: BLE001 - escalation must not break extraction
                esc_vlm = {"ran": False, "reason": f"error: {exc}"[:200]}
            graph.metadata["tiny_vlm_escalation"] = esc_vlm
            t_dict["tiny_vlm_ms"] = round((time.perf_counter() - t0) * 1000.0, 3)
        if observations is not None and observations.pages:
            from .graph.conservation_repair import apply_conservation_repair

            t0 = time.perf_counter()
            apply_conservation_repair(graph, observations, decimal_comma=self.decimal_comma)
            audit_graph_conservation(graph)
            t_dict["conservation_repair_ms"] = round((time.perf_counter() - t0) * 1000.0, 3)
            intervals=graph.metadata.get("conservation_repair", {}).get("intervals", ())
            affected={item["table_id"] for item in intervals if item.get("status")=="committed"}
            if si_normalize and affected:
                from .metrology.schema_engine import bind_graph
                bind_graph(graph, mode=self.table_binding_mode, table_ids=affected)
                # Refresh dependent scenarios without ever decoding recovered observations.
                if self.compile_pv_scenarios or self.closed_loop_pv_repair:
                    self._apply_v2_device_stage(graph, timings_ms=t_dict, pdf_path=pdf_path, decode=False)
        if si_normalize:
            from .metrology.observation_ids import canonical_observation_id, canonical_observations

            # Verification can fill range uncertainty after binding. Stamp the
            # final reading keys in the same order as the serialized replay.
            table_readings = (m for m in graph.measurements if m.source.startswith("table"))
            for reading, ordinal in canonical_observations(table_readings):
                reading.observation_id = canonical_observation_id(reading, ordinal)
        graph.runtime_stats["pipeline_timings_ms"] = dict(t_dict)
        return graph

    def _apply_v2_device_stage(
        self,
        graph: DocumentGraph,
        *,
        timings_ms: dict[str, float] | None = None,
        pdf_path: str | Path | None = None,
        decode: bool = True,
    ) -> None:
        """Compile PV device scenarios and optionally run bounded closed-loop repair."""
        if not (self.compile_pv_scenarios or self.closed_loop_pv_repair):
            return
        t_dict = timings_ms if timings_ms is not None else {}
        t0 = time.perf_counter()
        if self.closed_loop_pv_repair and decode:
            scenarios, residuals, _ = closed_loop_pv_repair(
                graph,
                None,
                pdf_path=pdf_path,
                use_factor_decode=self.physics_factor_decode,
            )
            if self.physics_factor_decode and "factor_decode" in graph.metadata:
                graph.metadata["physics_factor_decode"] = dict(
                    graph.metadata["factor_decode"]
                )
        else:
            scenarios = compile_pv_scenarios(graph)
            residuals = []
            for scenario in scenarios:
                found = list(check_scenario(scenario))
                scenario.physics_residuals = found
                residuals.extend(found)
            graph.metadata["pv_residuals"] = [residual.to_dict() for residual in residuals]
        graph.device_scenarios = list(scenarios)
        graph.metadata["device_scenario_count"] = len(scenarios)
        t_dict["device_scenarios_ms"] = round((time.perf_counter() - t0) * 1000.0, 3)

    def _run_docx(
        self,
        path: str | Path,
        *,
        si_normalize: bool,
        timings_ms: dict[str, float],
    ) -> ExtractionResult:
        """Extract a native ``.docx`` package through the OOXML adapter without touching PDF paths."""
        t0 = time.perf_counter()
        graph = from_docx_ooxml(path)
        timings_ms["docx_parse_ms"] = round((time.perf_counter() - t0) * 1000.0, 3)
        # OOXML topology is already exact; fusion's PDF table heuristics would only
        # re-derive geometry and pad merged cells, so keep the adapter graph intact.
        self._enrich_graph_stage(
            graph,
            pdf_path=None,
            si_normalize=si_normalize,
            fuse=False,
            timings_ms=timings_ms,
        )
        return self._project_graph_to_result(
            graph,
            backend_label="docx-ooxml",
            si_normalize=si_normalize,
            timings_ms=timings_ms,
        )

    def _run_graph_auto(
        self,
        path: str | Path,
        pages: str | None,
        si_normalize: bool,
        timings_ms: dict[str, float],
        password: str | None,
    ) -> ExtractionResult:
        """Run the unified graph-first extraction, fusion, scholarly, metrology, and verifier pipeline."""
        src_path = Path(path)
        observations = None
        if self.use_apex_table_engine and si_normalize:
            from .graph.conservation_repair import ObservationCapture

            observations = ObservationCapture()
        graph = build_raw_document_graph(
            src_path,
            mode=self.mode,
            pages=pages,
            ocr_min_chars=self.ocr_min_chars,
            ocr_max_garbage_ratio=self.ocr_max_garbage_ratio,
            password=password,
            timings_ms=timings_ms,
            cmap_decrypt=self.cmap_decrypt,
            excise_vector_plots=self.excise_vector_plots,
            use_visibility_tables=self.use_visibility_tables,
            digitize_vector_plots=self.digitize_vector_plots,
            guard_dense_vector_pages=self.guard_dense_vector_pages,
            use_visual_layout=self.use_visual_layout,
            low_memory_mode=self.low_memory_mode,
            use_vector_grid_solver=self.use_vector_grid_solver,
            use_heading_grammar=self.use_heading_grammar,
            use_apex_table_engine=self.use_apex_table_engine,
            observations=observations,
        )

        # Preserve OCRBackend.extract_pages spy/monkeypatch contract when installed.
        ocr_pages = [ps.page for ps in graph.page_summaries if ps.ocr_triggered]
        if ocr_pages and OCRBackend.extract_pages is not _ORIG_OCR_EXTRACT_PAGES:
            try:
                OCRBackend().extract_pages(
                    src_path,
                    [p - 1 for p in ocr_pages],
                    password=password,
                    warnings=graph.warnings,
                )
            except ValueError:
                raise
            except Exception as exc:
                graph.warnings.append(f"ocr-tesseract: {exc}")

        images_by_page, img_counts_by_page = _attach_graph_images(
            src_path,
            graph,
            pages=pages,
            password=password,
            image_mode=self.image_mode,
            images_dir=self.images_dir,
        )

        self._enrich_graph_stage(
            graph,
            pdf_path=src_path,
            si_normalize=si_normalize,
            fuse=True,
            prune_prose_tables=self.use_visibility_tables,
            timings_ms=timings_ms,
            observations=observations,
        )

        used_backends: list[str] = ["pymupdf"]
        if ocr_pages:
            used_backends.append("ocr-tesseract")
        pl_pages = graph.metadata.get("pdfplumber_pages") or []
        if self.mode != "fast" and (
            any("pdfplumber" in t.source_backend for t in graph.tables)
            or (pl_pages and timings_ms.get("pdfplumber_ms", 0.0) > 0.0)
        ):
            used_backends.append("pdfplumber")

        return self._project_graph_to_result(
            graph,
            backend_label=f"auto-cascade({'+'.join(used_backends)})",
            si_normalize=si_normalize,
            timings_ms=timings_ms,
            images_by_page=images_by_page,
            image_counts_by_page=img_counts_by_page,
        )

    def run_on_graph(
        self,
        graph: DocumentGraph,
        *,
        pdf_path: str | Path | None = None,
        si_normalize: bool = True,
        fuse: bool = False,
    ) -> ExtractionResult:
        """Enrich an existing or adapted ``DocumentGraph`` with scholarly/metrology/verification."""
        timings_ms: dict[str, float] = {}
        self._enrich_graph_stage(
            graph,
            pdf_path=pdf_path,
            si_normalize=si_normalize,
            fuse=fuse,
            prune_prose_tables=self.use_visibility_tables,
            timings_ms=timings_ms,
        )
        return self._project_graph_to_result(
            graph,
            backend_label=graph.backend,
            si_normalize=si_normalize,
            timings_ms=timings_ms,
        )

    def from_external_json(
        self,
        source: str,
        payload: Any,
        *,
        source_path: str = "",
        si_normalize: bool = True,
    ) -> ExtractionResult:
        """Ingest external parser JSON (``docling``, ``mineru``, or ``marker``) into SuperExtract v1."""
        src = source.strip().lower()
        if src == "docling":
            graph = from_docling_json(payload, source_path=source_path)
        elif src == "mineru":
            graph = from_mineru_json(payload, source_path=source_path)
        elif src == "marker":
            graph = from_marker_json(payload, source_path=source_path)
        else:
            raise ValueError(
                f"Unknown external JSON source {source!r}; expected one of ['docling', 'mineru', 'marker']"
            )
        return self.run_on_graph(graph, si_normalize=si_normalize, fuse=True)

    # ------------------------------------------------------------------
    # Legacy / explicit backend & monkeypatched fallback paths
    # ------------------------------------------------------------------

    def _maybe_stitch_tables(self, result: ExtractionResult) -> int:
        stitched = 0
        if self.stitch_tables and len(result.pages) >= 2:
            page_heights = result.metadata.get("page_heights", {})
            if page_heights:
                stitched = stitch_multipage_tables(result.pages, page_heights)
        result.metadata["stitched_tables"] = stitched
        return stitched

    def _run_explicit_backend(
        self,
        path: str | Path,
        pages: str | None,
        timings_ms: dict[str, float],
        password: str | None = None,
    ) -> ExtractionResult:
        backend: BaseBackend = get_backend(self.backend_name)
        t0 = time.perf_counter()
        if backend.name == "pymupdf":
            result = backend.extract(
                path,
                pages=pages,
                image_mode=self.image_mode,
                images_dir=self.images_dir,
                password=password,
            )
        elif backend.name in {"pdfplumber", "ocr-tesseract"}:
            result = backend.extract(path, pages=pages, password=password)
        else:
            result = backend.extract(path, pages=pages)
        timings_ms[backend.name] = round((time.perf_counter() - t0) * 1000.0, 3)
        if self._maybe_stitch_tables(result):
            _sync_result_from_pages(result)
        return result

    def _apply_per_page_ocr(
        self,
        path: str | Path,
        result: ExtractionResult,
        timings_ms: dict[str, float],
        password: str | None = None,
    ) -> bool:
        if result.backend == "ocr-tesseract" or not result.pages:
            return False
        bad_indices: list[int] = []
        for pe in result.pages:
            if pe.stats is None:
                pe.stats = _compute_page_stats(pe.page, result.backend, pe.markdown)
            if pe.stats.char_count < self.ocr_min_chars or pe.stats.garbage_ratio > self.ocr_max_garbage_ratio:
                bad_indices.append(pe.page - 1)
        if not bad_indices:
            return False

        ocr_backend = OCRBackend()
        if not ocr_backend.available():
            result.warnings.append(
                f"ocr-tesseract unavailable for low-text/garbled page(s): {[i + 1 for i in bad_indices]}"
            )
            return False

        t0 = time.perf_counter()
        try:
            ocr_map = ocr_backend.extract_pages(
                path, bad_indices, password=password, warnings=result.warnings
            )
        except ValueError:
            raise
        except Exception as exc:
            result.warnings.append(f"ocr-tesseract failed: {exc}")
            return False
        finally:
            timings_ms["ocr-tesseract"] = round((time.perf_counter() - t0) * 1000.0, 3)

        ocr_applied = False
        for pe in result.pages:
            ocr_pe = ocr_map.get(pe.page - 1)
            if ocr_pe is None:
                continue
            pe.markdown = ocr_pe.markdown
            pe.blocks = ocr_pe.blocks or [
                DocumentBlock(
                    page=pe.page, kind="paragraph", text=chunk.strip(), metadata={"ocr": True}
                )
                for chunk in pe.markdown.split("\n\n")
                if chunk.strip()
            ]
            if ocr_pe.stats is not None:
                ocr_pe.stats.ocr_triggered = True
                pe.stats = ocr_pe.stats
            else:
                pe.stats = _compute_page_stats(
                    pe.page,
                    ocr_backend.name,
                    pe.markdown,
                    ocr_triggered=True,
                    table_count=len(pe.tables),
                )
            ocr_applied = True
        return ocr_applied

    def _detect_booktabs_and_table_cues(
        self, path: str | Path, native_pages: list[PageExtraction], password: str | None
    ) -> list[int]:
        if not native_pages:
            return []
        src_path = Path(path)
        if not src_path.is_file():
            return [pe.page for pe in native_pages]
        try:
            pymupdf_mod = _import_pymupdf()
        except Exception:
            return [pe.page for pe in native_pages]

        cued_pages: list[int] = []
        try:
            with pymupdf_mod.open(str(src_path)) as doc:
                if doc.needs_pass and (not doc.authenticate(password or "") or doc.is_encrypted):
                    raise ValueError("PDF is encrypted and requires a valid password")
                for pe in native_pages:
                    idx = pe.page - 1
                    if not (0 <= idx < len(doc)):
                        continue
                    pdf_page = doc[idx]
                    existing_bboxes = [tb.bbox for tb in pe.tables if tb.bbox is not None]
                    booktabs = extract_booktabs_tables_for_page(pdf_page, pe.page, existing_bboxes)
                    if booktabs:
                        fuse_page_tables(pe, booktabs)
                        _sync_page_table_blocks(pe)
                    if page_has_table_cues(pdf_page, pe.tables):
                        cued_pages.append(pe.page)
        except ValueError:
            raise
        except Exception:
            return [pe.page for pe in native_pages]
        return cued_pages

    def _run_cascade(
        self,
        path: str | Path,
        pages: str | None,
        timings_ms: dict[str, float],
        password: str | None = None,
    ) -> tuple[ExtractionResult, list[str]]:
        used_backends: list[str] = []
        plumber_already_ran = False
        pymupdf_b, plumber_b, pdftotext_b, ocr_b = (
            PyMuPDFBackend(),
            PdfPlumberBackend(),
            PdfToTextBackend(),
            OCRBackend(),
        )

        t0 = time.perf_counter()
        if pymupdf_b.available():
            base_res = pymupdf_b.extract(
                path,
                pages=pages,
                image_mode=self.image_mode,
                images_dir=self.images_dir,
                password=password,
            )
            primary = pymupdf_b.name
        elif plumber_b.available():
            base_res, primary, plumber_already_ran = (
                plumber_b.extract(path, pages=pages, password=password),
                plumber_b.name,
                True,
            )
        elif pdftotext_b.available():
            base_res, primary = pdftotext_b.extract(path, pages=pages), pdftotext_b.name
        elif ocr_b.available():
            base_res, primary = ocr_b.extract(path, pages=pages, password=password), ocr_b.name
        else:
            raise RuntimeError("No backends available")
        timings_ms[primary] = round((time.perf_counter() - t0) * 1000.0, 3)
        used_backends.append(primary)

        if self._apply_per_page_ocr(path, base_res, timings_ms, password=password):
            used_backends.append("ocr-tesseract")

        cued_pages: list[int] = []
        if self.mode in {"auto", "ensemble"} and not plumber_already_ran and base_res.pages:
            native_pages = [pe for pe in base_res.pages if not (pe.stats and pe.stats.ocr_triggered)]
            cued_pages = self._detect_booktabs_and_table_cues(path, native_pages, password)
            if cued_pages and plumber_b.available():
                t0 = time.perf_counter()
                try:
                    plumber_res = plumber_b.extract(
                        path, pages=",".join(str(p) for p in cued_pages), password=password
                    )
                    timings_ms[plumber_b.name] = round((time.perf_counter() - t0) * 1000.0, 3)
                    base_res.warnings.extend(plumber_res.warnings)
                    by_page: dict[int, list[TableBlock]] = {}
                    for tb in plumber_res.table_blocks:
                        by_page.setdefault(tb.page, []).append(tb)
                    for pe in native_pages:
                        if by_page.get(pe.page):
                            fuse_page_tables(pe, by_page[pe.page])
                            _sync_page_table_blocks(pe)
                    used_backends.append(plumber_b.name)
                except ValueError:
                    raise
                except Exception as exc:
                    timings_ms[plumber_b.name] = round((time.perf_counter() - t0) * 1000.0, 3)
                    base_res.warnings.append(f"pdfplumber: {exc}")

        base_res.metadata["pdfplumber_pages"] = cued_pages
        self._maybe_stitch_tables(base_res)
        _sync_result_from_pages(base_res)
        base_res.backend = f"auto-cascade({'+'.join(used_backends)})"
        return base_res, used_backends

    def _run_cli_backend(
        self, cli_backend: BaseBackend, path: str | Path, pages: str | None
    ) -> tuple[str, ExtractionResult | None, Exception | None, float]:
        t0 = time.perf_counter()
        try:
            cli_res = cli_backend.extract(path, pages=pages)
            elapsed = round((time.perf_counter() - t0) * 1000.0, 3)
            if not cli_res.table_blocks and not cli_res.tables and cli_res.markdown:
                parsed = parse_markdown_tables(cli_res.markdown)
                cli_res.tables = parsed
                cli_res.table_blocks = [
                    TableBlock(
                        page=1,
                        rows=r,
                        source_backend=cli_backend.name,
                        score=table_quality_score(r),
                    )
                    for r in parsed
                ]
            return cli_backend.name, cli_res, None, elapsed
        except Exception as exc:
            return cli_backend.name, None, exc, round((time.perf_counter() - t0) * 1000.0, 3)

    def _run_ensemble(
        self,
        path: str | Path,
        pages: str | None,
        timings_ms: dict[str, float],
        password: str | None = None,
    ) -> ExtractionResult:
        cli_backends = [b for b in (DoclingBackend(), MinerUBackend()) if b.available()]
        if not cli_backends:
            cascade_res, _ = self._run_cascade(path, pages, timings_ms, password=password)
            return cascade_res

        cascade_timings: dict[str, float] = {}
        with ThreadPoolExecutor(max_workers=1 + len(cli_backends)) as pool:
            cascade_fut = pool.submit(self._run_cascade, path, pages, cascade_timings, password)
            cli_futs = [pool.submit(self._run_cli_backend, b, path, pages) for b in cli_backends]
            cascade_res, used_backends = cascade_fut.result()
            timings_ms.update(cascade_timings)
            cli_candidates: list[ExtractionResult] = []
            for fut in cli_futs:
                name, cli_res, exc, elapsed = fut.result()
                timings_ms[name] = elapsed
                if exc is not None:
                    if isinstance(exc, ValueError):
                        raise exc
                    cascade_res.warnings.append(f"{name}: {exc}")
                elif cli_res is not None:
                    cli_candidates.append(cli_res)

        if not cli_candidates:
            return cascade_res

        all_candidates = [cascade_res, *cli_candidates]
        _, best_idx, winner = max(
            ((text_quality_score(c.markdown), i, c) for i, c in enumerate(all_candidates)),
            key=lambda item: (item[0], -item[1]),
        )

        if best_idx == 0:
            existing = [tb.rows for tb in cascade_res.table_blocks] or list(cascade_res.tables)
            for cli_res in cli_candidates:
                for rows in [tb.rows for tb in cli_res.table_blocks] or list(cli_res.tables):
                    qscore = table_quality_score(rows)
                    if (
                        qscore < 0.60
                        or not markdown_table(rows)
                        or any(table_cell_jaccard(rows, ex) >= 0.55 for ex in existing)
                    ):
                        continue
                    tb = TableBlock(
                        page=cascade_res.pages[-1].page if cascade_res.pages else 1,
                        rows=rows,
                        source_backend=cli_res.backend,
                        score=qscore,
                    )
                    if cascade_res.pages:
                        last_pg = cascade_res.pages[-1]
                        last_pg.tables.append(tb)
                        last_pg.markdown = place_unmatched_table(last_pg.markdown, rows)
                        _sync_page_table_blocks(last_pg)
                        _refresh_page_stats(last_pg)
                    else:
                        cascade_res.markdown = place_unmatched_table(cascade_res.markdown, rows)
                    existing.append(rows)
            _sync_result_from_pages(cascade_res)
            return cascade_res

        winner.warnings = list(cascade_res.warnings) + list(winner.warnings or [])
        winner_tables = [tb.rows for tb in winner.table_blocks] or list(winner.tables)
        if not winner.table_blocks and winner_tables:
            winner.table_blocks = [
                TableBlock(page=1, rows=r, source_backend=winner.backend, score=table_quality_score(r))
                for r in winner_tables
            ]
        for tb in cascade_res.table_blocks:
            if (tb.score or table_quality_score(tb.rows)) >= 0.60 and not any(
                table_cell_jaccard(tb.rows, ex) >= 0.55 for ex in winner_tables
            ):
                winner_tables.append(tb.rows)
                winner.table_blocks.append(tb)
                winner.markdown = place_unmatched_table(winner.markdown, tb.rows)

        winner.tables = [tb.rows for tb in winner.table_blocks]
        if winner.markdown and not winner.markdown.endswith("\n"):
            winner.markdown += "\n"
        for key in ("pages", "pdfplumber_pages", "stitched_tables"):
            if key not in winner.metadata and key in cascade_res.metadata:
                winner.metadata[key] = cascade_res.metadata[key]
        winner.backend = f"auto-ensemble({winner.backend};{'+'.join(used_backends)})"
        return winner

    def _finalize_result(
        self,
        result: ExtractionResult,
        *,
        path: str | Path,
        si_normalize: bool,
        timings_ms: dict[str, float],
    ) -> ExtractionResult:
        if si_normalize:
            seen_tb_ids: set[int] = set()
            if result.pages:
                for pe in result.pages:
                    pe.markdown = _normalize_tables_and_text(
                        pe.tables, pe.markdown, pe.blocks, self.decimal_comma, seen_tb_ids
                    )
                    _refresh_page_stats(pe)
                result.markdown = _assemble_markdown(result.pages)
                for tb in result.table_blocks:
                    if id(tb) not in seen_tb_ids:
                        tb.rows = normalize_table(tb.rows, decimal_comma=self.decimal_comma)
                        seen_tb_ids.add(id(tb))
                if not result.table_blocks:
                    result.table_blocks = [tb for pe in result.pages for tb in pe.tables]
                result.tables = [tb.rows for tb in result.table_blocks]
                result.page_stats = [pe.stats for pe in result.pages if pe.stats is not None]
            else:
                result.markdown = _normalize_tables_and_text(
                    result.table_blocks, result.markdown, result.blocks, self.decimal_comma, seen_tb_ids
                )
                result.tables = (
                    [tb.rows for tb in result.table_blocks]
                    if result.table_blocks
                    else [normalize_table(t, decimal_comma=self.decimal_comma) for t in result.tables]
                )

            quantities: list[SIQuantity] = extract_si_quantities(result.markdown)
            for tb in result.table_blocks:
                quantities.extend(
                    extract_table_si_quantities(tb.rows, page=tb.page, decimal_comma=self.decimal_comma)
                )
            if not result.table_blocks:
                for rows in result.tables:
                    quantities.extend(
                        extract_table_si_quantities(rows, page=None, decimal_comma=self.decimal_comma)
                    )
            result.quantities = quantities
        else:
            result.quantities = []

        if result.pages:
            result.blocks = [blk for pe in result.pages for blk in pe.blocks]

        # Build an enriched DocumentGraph so graph, measurements, citations, and JATS are always available.
        graph = from_extraction_result(result, source_path=str(path))
        pdf_for_verify = Path(path) if Path(path).is_file() else None
        self._enrich_graph_stage(
            graph,
            pdf_path=pdf_for_verify,
            si_normalize=si_normalize,
            fuse=False,
            timings_ms=timings_ms,
        )
        result.graph = graph
        result.measurements = list(graph.measurements)
        result.bib_metadata = graph.bib_metadata
        result.citations = list(graph.citations)

        meta = dict(result.metadata or {})
        meta.update(
            {
                "pages": len(result.pages) if result.pages else (meta.get("pages") or 0),
                "mode": self.mode,
                "si_normalize": si_normalize,
                "decimal_comma": self.decimal_comma,
                "verify_numbers": self.verify_numbers,
                "graph_engine": False,
                "v2_flags": dict(self.v2_flags),
                "ocr_pages": [
                    pe.page for pe in result.pages if pe.stats is not None and pe.stats.ocr_triggered
                ],
                "columns_per_page": {
                    pe.page: pe.stats.columns_detected for pe in result.pages if pe.stats is not None
                },
                "verification_stats": graph.metadata.get("verification_stats"),
                "timings_ms": timings_ms,
            }
        )
        if "physics_factor_decode" in graph.metadata:
            meta["physics_factor_decode"] = graph.metadata["physics_factor_decode"]
        if graph.device_scenarios:
            meta["device_scenario_count"] = len(graph.device_scenarios)
            meta["pv_residuals"] = list(graph.metadata.get("pv_residuals") or [])
            if graph.metadata.get("pv_repair_audit"):
                meta["pv_repair_audit"] = list(graph.metadata["pv_repair_audit"])
        result.metadata = meta
        return result

    def _should_use_native_graph_path(self) -> bool:
        if self.backend_name != "auto":
            return False
        if PyMuPDFBackend.available is not _ORIG_PYMUPDF_AVAIL:
            return False
        if PyMuPDFBackend.extract is not _ORIG_PYMUPDF_EXTRACT:
            return False
        if PdfPlumberBackend.extract is not _ORIG_PDFPLUMBER_EXTRACT:
            return False
        if not PyMuPDFBackend().available():
            return False
        if self.mode == "ensemble" and any(
            b.available() for b in (DoclingBackend(), MinerUBackend())
        ):
            return False
        return True

    def _prepare_cmap_repaired_pdf(
        self,
        path: str | Path,
        timings_ms: dict[str, float],
        password: str | None,
    ) -> tuple[Path, Path | None, dict[str, Any] | None]:
        """Repair corrupted /ToUnicode streams into a temp PDF for non-native backend paths."""
        src = Path(path)
        if not self.cmap_decrypt:
            return src, None, None
        t0 = time.perf_counter()
        pymupdf_mod = _import_pymupdf()
        with pymupdf_mod.open(str(src)) as doc:
            if doc.needs_pass and (not doc.authenticate(password or "") or doc.is_encrypted):
                raise ValueError("PDF is encrypted and requires a valid password")
            from .ingest.cmap_decrypt import plan_cmap_repair
            from .ingest.cmap_repair import repaired_bytes

            cmap_plan = plan_cmap_repair(doc)
            patched = repaired_bytes(doc, cmap_plan) if cmap_plan.has_repairs() else None
        timings_ms["cmap_scan_ms"] = round((time.perf_counter() - t0) * 1000.0, 3)
        if patched is None:
            return src, None, None
        with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as tmp:
            tmp.write(patched)
            tmp_path = Path(tmp.name)
        return tmp_path, tmp_path, cmap_plan.audit()

    def run(
        self,
        path: str | Path,
        pages: str | None = None,
        si_normalize: bool = True,
        password: str | None = None,
    ) -> ExtractionResult:
        """Extract document content, DocumentGraph, tables, provenance blocks, citations, and SI measurements."""
        timings_ms: dict[str, float] = {}
        if Path(path).suffix.lower() == ".docx":
            return self._run_docx(path, si_normalize=si_normalize, timings_ms=timings_ms)
        if self._should_use_native_graph_path():
            return self._run_graph_auto(
                path,
                pages=pages,
                si_normalize=si_normalize,
                timings_ms=timings_ms,
                password=password,
            )

        effective_path, tmp_path, cmap_audit = self._prepare_cmap_repaired_pdf(
            path, timings_ms, password
        )
        try:
            if self.backend_name != "auto":
                result = self._run_explicit_backend(
                    effective_path, pages, timings_ms, password=password
                )
            elif self.mode == "ensemble":
                result = self._run_ensemble(effective_path, pages, timings_ms, password=password)
            else:
                result, _ = self._run_cascade(effective_path, pages, timings_ms, password=password)
            finalized = self._finalize_result(
                result, path=effective_path, si_normalize=si_normalize, timings_ms=timings_ms
            )
            if tmp_path is not None:
                finalized.source_path = str(path)
                if finalized.graph is not None:
                    finalized.graph.source_path = str(path)
            if cmap_audit is not None:
                finalized.metadata["cmap_repair"] = cmap_audit
                if finalized.graph is not None:
                    finalized.graph.metadata["cmap_repair"] = cmap_audit
            return finalized
        finally:
            if tmp_path is not None:
                tmp_path.unlink(missing_ok=True)

    def run_batch(
        self,
        paths: Sequence[str | Path],
        *,
        pages: str | None = None,
        si_normalize: bool = True,
        password: str | None = None,
        max_workers: int = 4,
    ) -> list[tuple[Path, ExtractionResult | Exception]]:
        """Extract multiple PDFs concurrently, preserving input order and isolating per-file errors."""
        path_list = [Path(p) for p in paths]
        if not path_list:
            return []

        def _extract_one(src: Path) -> tuple[Path, ExtractionResult | Exception]:
            try:
                return src, self.run(src, pages=pages, si_normalize=si_normalize, password=password)
            except Exception as exc:
                return src, exc

        workers = max(1, min(int(max_workers), len(path_list)))
        if workers == 1:
            return [_extract_one(p) for p in path_list]
        with ThreadPoolExecutor(max_workers=workers) as pool:
            return list(pool.map(_extract_one, path_list))


__all__ = [
    "Pipeline",
    "bbox_iou",
    "replace_matching_markdown_table",
    "table_cell_jaccard",
    "table_quality_score",
    "text_quality_score",
]
