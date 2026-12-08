"""Phase 3 regression tests for figure quarantine and visibility-grid tables."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pymupdf
import pytest

from superextract.graph import (
    DocumentGraph,
    GraphEdge,
    GraphNode,
    TableCellNode,
    TableNode,
    build_raw_document_graph,
)
from superextract.layout.plot_excisor import (
    detect_figure_regions,
    filter_text_blocks,
    link_caption_nodes,
)
from superextract.layout.table_cleanup import prune_prose_tables
from superextract.layout.table_grid import (
    Span,
    VisibilityEdge,
    VisibilityGraph,
    _align_grouped_headers,
    _assign_columns,
)
from superextract.layout.table_footnotes import cell_id_for
from superextract.layout.visibility_grid import (
    Rule,
    _split_blocked_rows,
    _vertical_dividers,
    attach_footnotes,
    build_visibility_graph,
    collect_spans,
    merge_visibility_tables,
    recover_tables,
)


def _assert_grid_invariants(table) -> None:
    """Strict ownership invariants for every emitted TableCellNode."""
    n_rows = len(table.rows)
    n_cols = max((len(r) for r in table.rows), default=0)
    assert n_rows > 0 and n_cols > 0
    occupied: set[tuple[int, int]] = set()
    for cell in table.cells:
        assert cell.row >= 0 and cell.col >= 0
        assert cell.row + cell.rowspan <= n_rows
        assert 0 <= cell.col < n_cols
        assert cell.col + cell.colspan <= n_cols
        if cell.is_header:
            assert cell.row + cell.rowspan <= max(1, table.header_rows)
        coords = {
            (rr, cc)
            for rr in range(cell.row, cell.row + cell.rowspan)
            for cc in range(cell.col, cell.col + cell.colspan)
        }
        assert coords, f"zero-area span at ({cell.row}, {cell.col})"
        assert not (coords & occupied), f"overlapping span at ({cell.row}, {cell.col})"
        occupied |= coords
from superextract.pipeline import Pipeline


def _plot_page() -> pymupdf.Page:
    doc = pymupdf.open()
    page = doc.new_page(width=612, height=792)
    page.draw_line((150, 420), (450, 420), width=1.0)
    page.draw_line((150, 120), (150, 420), width=1.0)
    for k in range(25):
        x = 150.0 + 12.0 * k
        page.draw_line((x, 420), (x, 426), width=0.8)
        y = 420.0 - 11.0 * k
        page.draw_line((144, y), (150, y), width=0.8)
    for k in range(24):
        x0 = 150.0 + 12.0 * k
        y0 = 380.0 - 7.0 * ((k * 7) % 19)
        page.draw_line((x0, y0), (x0 + 12.0, y0 + 6.0 - 4.0 * (k % 5)), width=1.2)
    page.insert_text((154, 390), "0.0", fontsize=8)
    page.insert_text((154, 340), "0.5", fontsize=8)
    page.insert_text((154, 290), "1.0", fontsize=8)
    page.insert_text((240, 410), "Sweep index", fontsize=8)
    page.insert_text((150, 444), "Fig. 1 Signal versus sweep.", fontsize=9)
    return page


def _booktabs_page() -> tuple[pymupdf.Page, tuple[float, float, float, float]]:
    doc = pymupdf.open()
    page = doc.new_page(width=612, height=792)
    page.insert_text((72, 100), "Table 1 Measured transport properties.", fontsize=10)
    for y in (130.0, 170.0, 210.0, 250.0):
        page.draw_line((72, y), (430, y), width=0.8)
    rows = [
        ("Material", "Temperature (K)", "Signal"),
        ("A", "300", "12.5"),
        ("B", "310", "13.1"),
        ("C", "320", "13.9"),
    ]
    for r, row in enumerate(rows):
        for c, value in enumerate(row):
            page.insert_text((78 + 140 * c, 152 + 40 * r), value, fontsize=9)
    return page, (72.0, 130.0, 430.0, 250.0)


def _filled_ruled_page() -> pymupdf.Page:
    doc = pymupdf.open()
    page = doc.new_page(width=612, height=792)
    page.insert_text((72, 100), "Table 2 Ruled comparison grid.", fontsize=10)
    for r in range(4):
        for c in range(3):
            rect = pymupdf.Rect(72 + 136 * c, 120 + 32 * r, 208 + 136 * c, 152 + 32 * r)
            page.draw_rect(rect, fill=(0.95, 0.95, 0.95), color=(0.6, 0.6, 0.6))
    rows = [
        ("Sample", "Temperature", "Signal"),
        ("A", "300", "12.5"),
        ("B", "310", "13.1"),
        ("C", "320", "13.9"),
    ]
    for r, row in enumerate(rows):
        for c, value in enumerate(row):
            page.insert_text((78 + 136 * c, 144 + 32 * r), value, fontsize=9)
    return page


def _borderless_page() -> pymupdf.Page:
    doc = pymupdf.open()
    page = doc.new_page(width=612, height=792)
    page.insert_text((72, 80), "Table 1 Measured transport properties.", fontsize=9)
    page.insert_text((72, 100), "Sample", fontsize=9)
    page.insert_text((220, 100), "Measured properties", fontsize=9)
    page.insert_text((440, 100), "Reference", fontsize=9)
    page.insert_text((72, 115), "ID", fontsize=9)
    page.insert_text((200, 115), "Temperature (K)", fontsize=9)
    page.insert_text((330, 115), "Signal", fontsize=9)
    page.insert_text((430, 115), "Uncertainty (%)", fontsize=9)
    y = 140.0
    for i in range(5):
        page.insert_text((72, y), f"{i + 1}.{i + 1} wt%", fontsize=9)
        page.insert_text((200, y), f"{300 + i}", fontsize=9)
        page.insert_text(
            (330, y),
            f"{12.5 + 0.4 * i:.1f}" + ("a" if i in (0, 1) else ""),
            fontsize=9,
        )
        page.insert_text((430, y), f"{0.1 * (i + 1):.1f}", fontsize=9)
        page.insert_text((72, y + 11), "CCA@rGO/PDMS", fontsize=9)
        y += 26
    page.insert_text((72, 310), "a Calibrated against the primary standard reference material.", fontsize=8)
    return page


def test_vector_plot_quarantine_and_figure_region_round_trip() -> None:
    page = _plot_page()
    regions = detect_figure_regions(page, 1)
    assert len(regions) == 1
    region = regions[0]
    assert region.kind == "plot"
    assert region.page == 1
    quarantined = {span.text for span in region.quarantined_spans}
    assert {"0.0", "0.5", "1.0", "Sweep index"} <= quarantined
    assert "Fig. 1 Signal versus sweep." not in quarantined
    assert region.bbox[3] < 444.0

    caption = GraphNode(
        node_id="caption_1",
        kind="caption",
        page=1,
        text="Fig. 1 Signal versus sweep.",
        bbox=(150.0, 440.0, 400.0, 452.0),
    )
    inside = GraphNode(
        node_id="body_1",
        kind="paragraph",
        page=1,
        text="Sweep index",
        bbox=(240.0, 402.0, 300.0, 414.0),
    )
    outside = GraphNode(
        node_id="body_2",
        kind="paragraph",
        page=1,
        text="Body prose outside the figure.",
        bbox=(72.0, 600.0, 300.0, 614.0),
    )
    kept = filter_text_blocks([caption, inside, outside], regions)
    assert [node.node_id for node in kept] == ["caption_1", "body_2"]
    link_caption_nodes(regions, [caption])
    assert region.caption_node_id == "caption_1"

    graph = DocumentGraph(
        source_path="synthetic.pdf",
        backend="test",
        nodes=[caption, outside],
        figure_regions=regions,
    )
    payload = graph.to_dict()
    restored = DocumentGraph.from_dict(json.loads(json.dumps(payload)))
    assert len(restored.figure_regions) == 1
    restored_region = restored.figure_regions[0]
    assert restored_region.region_id == region.region_id
    assert restored_region.kind == "plot"
    assert restored_region.caption_node_id == "caption_1"
    assert [span.text for span in restored_region.quarantined_spans] == [
        span.text for span in region.quarantined_spans
    ]
    assert restored_region.bbox == region.bbox


def test_ruled_and_booktabs_tables_are_not_excised() -> None:
    page, table_bbox = _booktabs_page()
    assert detect_figure_regions(page, 1) == []
    assert detect_figure_regions(page, 1, protected_bboxes=[table_bbox]) == []

    filled = _filled_ruled_page()
    assert detect_figure_regions(filled, 1) == []
    assert detect_figure_regions(filled, 1, protected_bboxes=[(72.0, 120.0, 480.0, 248.0)]) == []

    blocks = [
        GraphNode(node_id="cap", kind="caption", page=1, text="Table 1 Measured values.", bbox=(72.0, 90.0, 300.0, 104.0)),
        GraphNode(node_id="cell", kind="paragraph", page=1, text="12.5", bbox=(300.0, 150.0, 330.0, 162.0)),
    ]
    assert [node.node_id for node in filter_text_blocks(blocks, [])] == ["cap", "cell"]


def test_borderless_table_spanning_headers_wrapped_cells_and_footnotes() -> None:
    page = _borderless_page()
    tables = recover_tables(page, 1)
    assert len(tables) == 1
    table = tables[0]
    flat = table.flattened_rows()
    assert table.header_rows == 2
    assert len(table.col_headers) == 4
    assert "Sample" in table.col_headers[0] and "ID" in table.col_headers[0]
    assert table.col_headers[1] == "Measured properties: Temperature (K)"
    assert table.col_headers[2] == "Measured properties: Signal"
    assert "Reference" in table.col_headers[3]
    assert "Uncertainty (%)" in table.col_headers[3]
    spanning = [c for c in table.cells if c.colspan == 2]
    assert len(spanning) == 1
    assert spanning[0].row == 0 and spanning[0].col == 1
    assert spanning[0].text == "Measured properties"
    _assert_grid_invariants(table)
    assert flat[0] == table.col_headers
    assert len(flat) == 6
    assert all(len(row) == 4 for row in flat)
    assert flat[1] == ["1.1 wt% CCA@rGO/PDMS", "300", "12.5a", "0.1"]
    assert flat[2][0] == "2.2 wt% CCA@rGO/PDMS"
    assert flat[2][2] == "12.9a"

    edges = attach_footnotes(table, collect_spans(page, 1), 1)
    assert len(edges) == 2
    assert {edge["marker"] for edge in edges} == {"a"}
    assert {(edge["row"], edge["col"]) for edge in edges} == {(2, 2), (3, 2)}
    assert all(edge["relation"] == "annotated_by" for edge in edges)
    assert table.metadata["footnotes"][0]["marker"] == "a"
    assert table.metadata["footnote_edges"][0]["relation"] == "annotated_by"
    bound = [
        cell
        for cell in table.cells
        if cell.metadata.get("footnotes")
    ]
    assert len(bound) == 2
    assert {cell.text for cell in bound} == {"12.5a", "12.9a"}
    assert all(cell.metadata["footnotes"] == ["a"] for cell in bound)

    graph = DocumentGraph(
        source_path="synthetic.pdf", backend="test", tables=[table]
    )
    payload = graph.to_dict()
    assert payload["tables"][0]["metadata"]["footnote_edges"][0]["marker"] == "a"
    serialized_cells = payload["tables"][0]["cells"]
    assert any(cell["colspan"] == 2 for cell in serialized_cells)
    restored = DocumentGraph.from_dict(json.loads(json.dumps(payload)))
    assert restored.tables[0].metadata["footnotes"][0]["marker"] == "a"
    restored_span = [c for c in restored.tables[0].cells if c.colspan == 2]
    assert len(restored_span) == 1
    assert restored_span[0].text == "Measured properties"


def test_flag_off_output_is_byte_identical(tmp_path: Path) -> None:
    doc = pymupdf.open()
    page = doc.new_page(width=612, height=792)
    page.insert_text((72, 72), "1. Metrology baseline", fontsize=13)
    page.insert_text(
        (72, 100),
        "Sample SC-1 achieved thermal conductivity of 12.5 W/mK at 300 K.",
        fontsize=10,
    )
    page.insert_text((72, 118), "Sample SC-2 achieved 13.1 W/mK at 310 K.", fontsize=10)
    pdf_path = tmp_path / "flag_off.pdf"
    doc.save(str(pdf_path))
    doc.close()

    default = build_raw_document_graph(pdf_path, mode="fast")
    explicit_off = build_raw_document_graph(
        pdf_path,
        mode="fast",
        excise_vector_plots=False,
        use_visibility_tables=False,
    )
    default_json = json.dumps(default.to_dict(), sort_keys=True)
    off_json = json.dumps(explicit_off.to_dict(), sort_keys=True)
    assert default_json == off_json
    assert "figure_regions" not in json.loads(default_json)
    for table in json.loads(default_json)["tables"]:
        assert "metadata" not in table

    pipeline_default = Pipeline(verify_numbers="off").run(pdf_path)
    pipeline_off = Pipeline(
        verify_numbers="off",
        excise_vector_plots=False,
        use_visibility_tables=False,
    ).run(pdf_path)
    assert pipeline_default.markdown == pipeline_off.markdown
    assert json.dumps(pipeline_default.graph.to_dict(), sort_keys=True) == json.dumps(
        pipeline_off.graph.to_dict(), sort_keys=True
    )


def test_merge_rejects_uncaptioned_fragments_and_keeps_captioned_table() -> None:
    doc = pymupdf.open()
    page = doc.new_page(width=612, height=792)
    page.insert_text((72, 80), "Supplementary Information The online version", fontsize=9)
    page.insert_text((330, 80), "contains supplementary material at", fontsize=9)
    page.insert_text((72, 95), "https://doi.org/10.1007/s40820-021-00624-4.", fontsize=9)
    page.insert_text((330, 95), "The publisher approves this note.", fontsize=9)
    page.insert_text((72, 110), "Additional files are available online.", fontsize=9)
    page.insert_text((330, 110), "Please consult the journal website.", fontsize=9)
    assert merge_visibility_tables(page, 1, []) == []

    page.insert_text((72, 180), "Table 2 Transport measurements.", fontsize=9)
    rows = [
        ("Sample", "Temperature (K)", "Signal"),
        ("A", "300", "12.5"),
        ("B", "310", "13.1"),
        ("C", "320", "13.9"),
    ]
    for r, row in enumerate(rows):
        for c, value in enumerate(row):
            page.insert_text((80 + 140 * c, 208 + 24 * r), value, fontsize=9)
    merged = merge_visibility_tables(page, 1, [])
    assert len(merged) == 1
    assert merged[0].source_backend == "visibility-grid"
    assert merged[0].rows[0][0] == "Sample"


def test_prose_table_pruning_removes_nodes_and_edges() -> None:
    junk = TableNode(
        node_id="junk",
        page=1,
        rows=[
            ["Supplementary Information The", "online version contains"],
            ["supplementary material available", "at the journal website"],
            ["Additional files are available", "for interested readers"],
        ],
        bbox=(72.0, 72.0, 400.0, 120.0),
        source_backend="pdfplumber-booktabs",
    )
    good = TableNode(
        node_id="good",
        page=1,
        rows=[["Sample", "Value"], ["A", "1.5"], ["B", "2.5"]],
        bbox=(72.0, 200.0, 300.0, 260.0),
        source_backend="pymupdf",
    )
    junk_node = GraphNode(node_id="n_junk", kind="table", page=1, text="", table=junk)
    good_node = GraphNode(node_id="n_good", kind="table", page=1, text="", table=good)
    graph = DocumentGraph(
        source_path="synthetic.pdf",
        backend="test",
        nodes=[junk_node, good_node],
        edges=[GraphEdge("n_junk", "n_good", "reading_next")],
        tables=[junk, good],
    )
    assert prune_prose_tables(graph) == 1
    assert [t.node_id for t in graph.tables] == ["good"]
    assert [n.node_id for n in graph.nodes] == ["n_good"]
    assert graph.edges == []


def test_raster_regions_keep_text_blocks_but_quarantine_short_labels() -> None:
    doc = pymupdf.open()
    page = doc.new_page(width=612, height=792)
    pix = pymupdf.Pixmap(pymupdf.csRGB, pymupdf.IRect(0, 0, 20, 20), 0)
    pix.clear_with(170)
    page.insert_image(pymupdf.Rect(50, 50, 300, 400), pixmap=pix)
    page.insert_text((60, 120), "A", fontsize=9)
    prose = "This is a long prose sentence that must survive the raster quarantine."
    page.insert_text((60, 200), prose, fontsize=9)

    regions = detect_figure_regions(page, 1)
    assert len(regions) == 1
    assert regions[0].kind == "raster"
    quarantined = {span.text for span in regions[0].quarantined_spans}
    assert "A" in quarantined
    assert prose not in quarantined

    long_block = SimpleNamespace(text=prose, bbox=(60.0, 190.0, 295.0, 205.0))
    short_block = SimpleNamespace(text="A", bbox=(58.0, 112.0, 66.0, 124.0))
    caption = SimpleNamespace(
        text="Figure 1. Raster caption.", bbox=(60.0, 420.0, 250.0, 434.0)
    )
    kept = filter_text_blocks([long_block, short_block, caption], regions)
    assert [block.text for block in kept] == [prose, "A", caption.text]


def test_visibility_graph_drives_columns_spans_and_blocked_row_splits(monkeypatch) -> None:
    # Narrow columns with a tight gap: only the vertical rule can separate them.
    rows = [
        [Span("A", (60.0, 100.0, 67.0, 112.0)), Span("1", (70.0, 100.0, 75.0, 112.0))],
        [Span("B", (60.0, 115.0, 67.0, 127.0)), Span("2", (70.0, 115.0, 75.0, 127.0))],
        [Span("C", (60.0, 130.0, 67.0, 142.0)), Span("3", (70.0, 130.0, 75.0, 142.0))],
    ]
    flat = [span for row in rows for span in row]
    vertical = Rule((69.0, 95.0, 70.0, 150.0), "v")
    graph = build_visibility_graph(flat, [vertical])
    assert any(e.blocked_by_rule and e.direction == "E" for e in graph.edges)
    dividers = _vertical_dividers(graph, rows, 20.0)
    assert dividers and abs(dividers[0] - 69.5) < 3.0
    columns_without, _ = _assign_columns(rows, 20.0)
    columns_with, _ = _assign_columns(rows, 20.0, dividers=dividers)
    assert len(columns_with) == 2
    assert len(columns_without) < 2

    # A horizontal rule between body rows must cut the run even when the gap is tight.
    split_rows = [
        [Span("A", (60.0, 100.0, 67.0, 112.0)), Span("1", (70.0, 100.0, 75.0, 112.0))],
        [Span("B", (60.0, 115.0, 67.0, 127.0)), Span("2", (70.0, 115.0, 75.0, 127.0))],
        [Span("C", (60.0, 130.0, 67.0, 142.0)), Span("3", (70.0, 130.0, 75.0, 142.0))],
        [Span("D", (60.0, 145.0, 67.0, 157.0)), Span("4", (70.0, 145.0, 75.0, 157.0))],
    ]
    horizontal = Rule((55.0, 143.0, 90.0, 144.0), "h")
    split_graph = build_visibility_graph(
        [span for row in split_rows for span in row], [horizontal]
    )
    assert any(e.blocked_by_rule and e.direction == "S" for e in split_graph.edges)
    groups = _split_blocked_rows(split_rows, split_graph, 12.0)
    assert len(groups) == 2
    assert [
        [[s.text for s in row] for row in group] for group in groups
    ] == [
        [["A", "1"], ["B", "2"], ["C", "3"]],
        [["D", "4"]],
    ]

    # With graph construction disabled, header adjacency vanishes: no colspan.
    import superextract.layout.visibility_grid as visibility_grid

    def _empty_graph(spans, rules=(), **kwargs):
        return VisibilityGraph(spans=list(spans), rules=list(rules))

    monkeypatch.setattr(visibility_grid, "build_visibility_graph", _empty_graph)
    tables = recover_tables(_borderless_page(), 1)
    assert len(tables) == 1
    assert not any(cell.colspan > 1 for cell in tables[0].cells)
    assert tables[0].col_headers[2] == "Signal"


def test_footnote_symbols_shared_markers_and_existing_ruled_tables() -> None:
    table = TableNode(
        node_id="ruled",
        page=1,
        rows=[["THRI*", "Signal*", "Voc†"], ["A", "12.5*", "0.4†"]],
        bbox=(72.0, 100.0, 360.0, 150.0),
        cells=[
            TableCellNode(0, 0, "THRI*", is_header=True),
            TableCellNode(0, 1, "Signal*", is_header=True),
            TableCellNode(0, 2, "Voc†", is_header=True),
            TableCellNode(1, 0, "A"),
            TableCellNode(1, 1, "12.5*"),
            TableCellNode(1, 2, "0.4†"),
        ],
        source_backend="pymupdf",
    )
    spans = [
        Span("* Heat resistance index.", (72.0, 160.0, 300.0, 172.0)),
        Span("† Calibrated against the reference.", (72.0, 176.0, 340.0, 188.0)),
    ]
    edges = attach_footnotes(table, spans, 1)
    assert len(edges) == 5
    assert all(edge["relation"] == "annotated_by" for edge in edges)
    assert {(edge["marker"], edge["row"], edge["col"]) for edge in edges} == {
        ("*", 0, 0), ("*", 0, 1), ("*", 1, 1),
        ("†", 0, 2), ("†", 1, 2),
    }
    marked = [cell for cell in table.cells if cell.metadata.get("footnotes")]
    assert len(marked) == 5
    _assert_grid_invariants(table)
    merged = merge_visibility_tables(_borderless_page(), 1, [table])
    assert merged[0].metadata["footnote_edges"]
    assert merged[0].cells[0].metadata["footnotes"] == ["*"]
    _assert_grid_invariants(merged[0])


def test_caption_link_prefers_real_caption_over_narrative_prose() -> None:
    region = SimpleNamespace(
        region_id="r1", page=1, bbox=(72.0, 72.0, 300.0, 200.0), caption_node_id=None
    )
    narrative = GraphNode(
        node_id="prose",
        kind="paragraph",
        page=1,
        text="Figure 1 shows the signal sweep across the sample.",
        bbox=(72.0, 206.0, 380.0, 218.0),
    )
    caption = GraphNode(
        node_id="caption",
        kind="paragraph",
        page=1,
        text="Fig. 1 Signal versus sweep.",
        bbox=(72.0, 224.0, 300.0, 236.0),
    )
    link_caption_nodes([region], [narrative, caption])
    assert region.caption_node_id == "caption"


def test_dense_vectors_never_evict_raster_evidence() -> None:
    doc = pymupdf.open()
    page = doc.new_page(width=612, height=792)
    for k in range(6100):
        x = 40.0 + (k % 122) * 4.0
        y = 40.0 + (k // 122) * 8.0
        page.draw_line((x, y), (x + 2.0, y + 1.0), width=0.3)
    pix = pymupdf.Pixmap(pymupdf.csRGB, pymupdf.IRect(0, 0, 20, 20), 0)
    pix.clear_with(180)
    page.insert_image(pymupdf.Rect(350, 500, 550, 700), pixmap=pix)
    regions = detect_figure_regions(page, 1)
    assert any(region.kind == "raster" for region in regions)


def test_pipeline_preserves_visibility_table_spans_and_footnotes(tmp_path: Path) -> None:
    page = _borderless_page()
    pdf_path = tmp_path / "visibility_round_trip.pdf"
    page.parent.save(str(pdf_path))
    result = Pipeline(
        verify_numbers="off",
        excise_vector_plots=True,
        use_visibility_tables=True,
    ).run(pdf_path)
    table = next(
        t for t in result.graph.tables if "visibility" in t.source_backend
    )
    assert table.col_headers[1] == "Measured properties: Temperature (K)"
    assert table.col_headers[2] == "Measured properties: Signal"
    assert any(cell.colspan == 2 for cell in table.cells)
    _assert_grid_invariants(table)
    assert table.metadata["footnote_edges"][0]["relation"] == "annotated_by"
    assert any(edge.relation == "annotated_by" for edge in result.graph.edges)

    payload = json.loads(json.dumps(result.graph.to_dict()))
    restored = DocumentGraph.from_dict(payload)
    restored_table = next(
        t for t in restored.tables if "visibility" in t.source_backend
    )
    assert any(cell.colspan == 2 for cell in restored_table.cells)
    _assert_grid_invariants(restored_table)
    assert restored_table.metadata["footnote_edges"][0]["relation"] == "annotated_by"
    assert any(edge.relation == "annotated_by" for edge in restored.edges)

    # Starting from each marked cell, resolve its annotated_by edge to the note.
    edge_by_source = {e.source_id: e for e in restored.edges}
    for rr in (2, 3):
        cell_id = cell_id_for(restored_table.node_id, rr, 2)
        edge = edge_by_source.get(cell_id)
        assert edge is not None and edge.relation == "annotated_by"
        note_node = next(n for n in restored.nodes if n.node_id == edge.target_id)
        assert "calibrated against the primary standard" in note_node.text.lower()


def test_compact_header_alignment_requires_one_connected_indexed_family() -> None:
    def tier(labels):
        return {i: [Span(label, (i * 40, 0, i * 40 + 20, 10))]
                for i, label in enumerate(labels) if label}

    parents = tier(["Device", "Response", "Average", "Error"])
    children = tier(["", "R10", "R20", "R30"])
    rows = [parents, children]
    links = {(1, 2), (2, 3)}
    aligned, spans = _align_grouped_headers(rows, 2, 6, links)
    assert spans == {(0, 1): 3}
    assert aligned[0] == {0: parents[0], 1: parents[1], 4: parents[2], 5: parents[3]}
    assert aligned[1] == children
    assert _align_grouped_headers(rows, 2, 6, {(1, 2)}) == (rows, {})
    unrelated = [parents, tier(["", "R10", "S20", "R30"])]
    assert _align_grouped_headers(unrelated, 2, 6, links) == (unrelated, {})


def test_pmc8006522_table_1_header_and_thri_distinct_from_t30() -> None:
    pdf_path = Path("benchmarks/external_corpus/pmc/PMC8006522/article.pdf")
    if not pdf_path.is_file():
        pytest.skip("Optional third-party corpus not present in public release")
    result = Pipeline(
        verify_numbers="off",
        excise_vector_plots=True,
        use_visibility_tables=True,
    ).run(pdf_path)
    graph = DocumentGraph.from_dict(json.loads(json.dumps(result.graph.to_dict())))
    tables = [t for t in graph.tables if "p14_tbl_visibility_0" in t.node_id]
    assert len(tables) == 1
    table = tables[0]
    _assert_grid_invariants(table)
    pdms = next(row for row in table.rows if row[0] == "PDMS")
    assert list(zip(table.col_headers[2:], pdms[2:], strict=True)) == [
        ("Weight loss temperature (oC): T5", "292.3"),
        ("Weight loss temperature (oC): T30", "362.5"),
        ("THRI* (oC)", "163.9"),
    ]
    group = next(c for c in table.cells if c.text == "Weight loss temperature (oC)")
    assert (group.row, group.col, group.colspan) == (0, 2, 2)
