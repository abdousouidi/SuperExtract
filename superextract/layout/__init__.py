"""Modular document layout analysis: scientific typography, XY-cut columns, and tables."""

from __future__ import annotations

from .columns import (
    LayoutItem,
    extract_text_blocks,
    order_layout_items_xycut,
    split_line_across_gap,
)
from .raster_chart import (
    OpenAICompatibleChartProvider,
    RasterChartProvider,
    RasterChartResult,
    parse_vlm_chart_table,
)
from .tables import (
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
from .typography import (
    LineData,
    TextBlock,
    _LineData,
    _TextBlock,
    build_line_data,
    classify_block_kind,
    dehyphenate,
    is_margin_candidate,
    is_standalone_page_number,
    make_text_block,
    render_text_block,
    render_text_block_with_meta,
    spans_to_line_text,
    union_bboxes,
)

__all__ = [
    # typography
    "LineData",
    "TextBlock",
    "_LineData",
    "_TextBlock",
    "build_line_data",
    "classify_block_kind",
    "dehyphenate",
    "is_margin_candidate",
    "is_standalone_page_number",
    "make_text_block",
    "render_text_block",
    "render_text_block_with_meta",
    "spans_to_line_text",
    "union_bboxes",
    # columns
    "LayoutItem",
    "extract_text_blocks",
    "order_layout_items_xycut",
    "split_line_across_gap",
    # raster_chart
    "OpenAICompatibleChartProvider",
    "RasterChartProvider",
    "RasterChartResult",
    "parse_vlm_chart_table",
    # tables
    "bbox_iou",
    "extract_booktabs_tables_for_page",
    "fuse_page_tables",
    "page_has_table_cues",
    "parse_markdown_tables",
    "place_unmatched_table",
    "replace_matching_markdown_table",
    "stitch_multipage_tables",
    "table_cell_jaccard",
    "table_quality_score",
]
