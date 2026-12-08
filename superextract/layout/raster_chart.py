"""Zero-dependency RasterChartProvider protocol and OpenAI/Ollama VLM chart escalation.

Triggered *only* when deterministic vector-plot digitization abstains on a figure
region, keeping core ``superextract`` pure-CPU with zero eager dependencies while
allowing opt-in escalation to local or remote VLM endpoints (e.g. LightOnOCR-3,
GLM-OCR, Qwen2.5-VL via Ollama/vLLM).
"""

from __future__ import annotations

import base64
from dataclasses import dataclass
from html.parser import HTMLParser
import json
from pathlib import Path
import re
from typing import Any, Protocol, runtime_checkable
import urllib.request

from ..backends import _import_pymupdf
from ..graph.model import BBox, DocumentGraph, GraphEdge, TableCellNode, TableNode
from .tables import parse_markdown_tables

_DEFAULT_CHART_PROMPT = (
    "Extract the plotted data series from this scientific figure as a clean table. "
    "Return ONLY an HTML <table> (or Markdown pipe table) with axis labels + units "
    "in the header row and numeric data points in subsequent rows. If the figure "
    "contains no quantitative chart data, return an empty string."
)


@dataclass
class RasterChartResult:
    """Structured table and metadata returned by a :class:`RasterChartProvider`."""

    rows: list[list[str]]
    title: str = ""
    x_label: str = ""
    y_label: str = ""
    confidence: float = 0.8
    provider: str = "vlm"
    raw_response: str = ""


@runtime_checkable
class RasterChartProvider(Protocol):
    """Pluggable protocol for raster scientific chart/figure digitization."""

    def digitize_chart(
        self,
        image_png: bytes,
        *,
        caption: str = "",
        page: int = 1,
        bbox: BBox | None = None,
    ) -> RasterChartResult | None:
        """Return a :class:`RasterChartResult` or ``None`` if the figure has no chart data."""
        ...


class _HTMLTableParser(HTMLParser):
    """Minimal stdlib HTML ``<table>`` parser for LightOnOCR-3 / VLM table outputs."""

    def __init__(self) -> None:
        super().__init__()
        self.tables: list[list[list[str]]] = []
        self._in_table = False
        self._in_row = False
        self._in_cell = False
        self._cur_table: list[list[str]] = []
        self._cur_row: list[str] = []
        self._cur_cell: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        del attrs
        t = tag.lower()
        if t == "table":
            self._in_table = True
            self._cur_table = []
        elif t == "tr" and self._in_table:
            self._in_row = True
            self._cur_row = []
        elif t in {"td", "th"} and self._in_row:
            self._in_cell = True
            self._cur_cell = []

    def handle_endtag(self, tag: str) -> None:
        t = tag.lower()
        if t in {"td", "th"} and self._in_cell:
            self._cur_row.append(" ".join("".join(self._cur_cell).split()))
            self._in_cell = False
        elif t == "tr" and self._in_row:
            if any(c for c in self._cur_row):
                self._cur_table.append(self._cur_row)
            self._in_row = False
        elif t == "table" and self._in_table:
            if self._cur_table:
                self.tables.append(self._cur_table)
            self._in_table = False

    def handle_data(self, data: str) -> None:
        if self._in_cell:
            self._cur_cell.append(data)


def parse_vlm_chart_table(text: str) -> list[list[str]]:
    """Parse HTML ``<table>``, Markdown pipe tables, or JSON arrays into 2D string rows."""
    raw = str(text or "").strip()
    if not raw:
        return []

    if "<table" in raw.lower():
        parser = _HTMLTableParser()
        parser.feed(raw)
        if parser.tables:
            best = max(parser.tables, key=len)
            width = max((len(r) for r in best), default=0)
            return [r + [""] * (width - len(r)) for r in best]

    md_tables = parse_markdown_tables(raw)
    if md_tables:
        best_md = max(md_tables, key=len)
        width = max((len(r) for r in best_md), default=0)
        return [r + [""] * (width - len(r)) for r in best_md]

    fenced = re.search(r"```(?:json)?\s*(\{.*?\}|\[.*?\])\s*```", raw, re.DOTALL)
    json_cand = fenced.group(1) if fenced else raw
    if json_cand.startswith(("{", "[")):
        try:
            obj = json.loads(json_cand)
        except json.JSONDecodeError:
            obj = None
        if isinstance(obj, dict):
            headers = [str(h) for h in (obj.get("headers") or obj.get("columns") or [])]
            body = obj.get("rows") or obj.get("data") or []
            if isinstance(body, list):
                rows = [[str(c) for c in r] for r in body if isinstance(r, list)]
                if headers:
                    rows = [headers, *rows]
                if rows:
                    width = max(len(r) for r in rows)
                    return [r + [""] * (width - len(r)) for r in rows]
        elif isinstance(obj, list) and all(isinstance(r, list) for r in obj):
            rows = [[str(c) for c in r] for r in obj]
            if rows:
                width = max(len(r) for r in rows)
                return [r + [""] * (width - len(r)) for r in rows]

    return []


class OpenAICompatibleChartProvider:
    """Stdlib ``urllib`` VLM client for Ollama / vLLM / OpenAI ``/v1/chat/completions``."""

    def __init__(
        self,
        model: str,
        *,
        base_url: str = "http://localhost:11434/v1",
        api_key: str | None = None,
        timeout: float = 30.0,
        provider_name: str = "openai_vlm",
        prompt: str = _DEFAULT_CHART_PROMPT,
    ) -> None:
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.timeout = float(timeout)
        self.provider_name = provider_name
        self.prompt = prompt

    def digitize_chart(
        self,
        image_png: bytes,
        *,
        caption: str = "",
        page: int = 1,
        bbox: BBox | None = None,
    ) -> RasterChartResult | None:
        del page, bbox
        b64 = base64.b64encode(image_png).decode("ascii")
        user_text = f"{self.prompt}\nCaption: {caption}" if caption else self.prompt
        payload = {
            "model": self.model,
            "temperature": 0.0,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": user_text},
                        {
                            "type": "image_url",
                            "image_url": {"url": f"data:image/png;base64,{b64}"},
                        },
                    ],
                }
            ],
        }
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        req = urllib.request.Request(
            f"{self.base_url}/chat/completions",
            data=json.dumps(payload).encode("utf-8"),
            headers=headers,
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=self.timeout) as resp:
            resp_data = json.loads(resp.read().decode("utf-8"))
        choices = resp_data.get("choices") or []
        content = ""
        if choices:
            content = str((choices[0].get("message") or {}).get("content") or "")
        rows = parse_vlm_chart_table(content)
        if len(rows) < 2 or max((len(r) for r in rows), default=0) < 2:
            return None
        return RasterChartResult(
            rows=rows,
            confidence=0.80,
            provider=self.provider_name,
            raw_response=content,
        )


def digitize_abstained_raster_figures(
    graph: DocumentGraph,
    pdf_path: Path,
    provider: RasterChartProvider,
    *,
    dpi: int = 200,
) -> list[dict[str, Any]]:
    """Escalate only figure regions where deterministic vector digitization abstained."""
    if not graph.figure_regions or not pdf_path.is_file():
        return []

    vector_done = {
        str(dp.get("region_id"))
        for dp in (graph.metadata.get("digitized_plots") or [])
        if dp.get("region_id")
    }
    abstained = [fr for fr in graph.figure_regions if fr.region_id not in vector_done]
    if not abstained:
        return []

    node_by_id = {n.node_id: n for n in graph.nodes}
    pymupdf_mod = _import_pymupdf()
    summaries: list[dict[str, Any]] = []

    with pymupdf_mod.open(str(pdf_path)) as doc:
        for fig in abstained:
            if fig.page < 1 or fig.page > len(doc):
                continue
            page_obj = doc[fig.page - 1]
            clip = pymupdf_mod.Rect(*fig.bbox)
            if clip.is_empty or clip.width < 12.0 or clip.height < 12.0:
                continue
            png_bytes = page_obj.get_pixmap(clip=clip, dpi=dpi, alpha=False).tobytes("png")
            caption_txt = str(getattr(fig, "caption_text", None) or "")
            if not caption_txt and fig.caption_node_id and fig.caption_node_id in node_by_id:
                caption_txt = node_by_id[fig.caption_node_id].text

            res = provider.digitize_chart(
                png_bytes,
                caption=caption_txt,
                page=fig.page,
                bbox=fig.bbox,
            )
            if res is None or len(res.rows) < 2 or max((len(r) for r in res.rows), default=0) < 2:
                continue

            tbl_id = f"p{fig.page}_raster_{fig.region_id}"
            conf = max(0.05, min(1.0, float(res.confidence)))
            cells = [
                TableCellNode(
                    row=r_idx,
                    col=c_idx,
                    text=cell_txt,
                    is_header=(r_idx == 0),
                    confidence=conf,
                    page=fig.page,
                )
                for r_idx, row in enumerate(res.rows)
                for c_idx, cell_txt in enumerate(row)
            ]
            tbl = TableNode(
                node_id=tbl_id,
                page=fig.page,
                rows=[list(r) for r in res.rows],
                cells=cells,
                bbox=fig.bbox,
                caption=caption_txt or res.title or None,
                caption_node_id=fig.caption_node_id,
                confidence=conf,
                source_backend=f"raster_chart_{res.provider}",
                header_rows=1,
                col_headers=list(res.rows[0]),
            )
            graph.tables.append(tbl)
            graph.edges.append(
                GraphEdge(
                    source_id=tbl.node_id,
                    target_id=fig.region_id,
                    relation="digitized_from",
                    confidence=conf,
                )
            )
            summaries.append(
                {
                    "region_id": fig.region_id,
                    "page": fig.page,
                    "table_node_id": tbl.node_id,
                    "rows": len(res.rows),
                    "cols": len(res.rows[0]),
                    "provider": res.provider,
                    "confidence": round(conf, 4),
                }
            )

    if summaries:
        graph.metadata["raster_digitized_charts"] = summaries
    return summaries


__all__ = [
    "OpenAICompatibleChartProvider",
    "RasterChartProvider",
    "RasterChartResult",
    "digitize_abstained_raster_figures",
    "parse_vlm_chart_table",
]
