"""Tiny-VLM table escalation provider (zero new dependencies at rest).

Plugs a local OpenAI-compatible vision LLM (Ollama / vLLM / llama.cpp server
hosting a SmolDocling-256M / Granite-Docling-258M / PaddleOCR-VL-0.9B class
model) into the existing ONNX escalation machinery
(``onnx_table.escalate_alarmed_tables_with_onnx`` accepts any provider).

Contract notes (2026-11-27 senior-coder debate):
- The escalation path snaps NATIVE PyMuPDF words into predicted cells, so a
  provider MUST return ``cell_bboxes`` (normalized 0–1 per cell, matching
  ``decode_slanet_structure``) — structure-only output receives zero words
  and the jury then rejects the candidate (honest no-op).
- VLM cell geometry is approximate. This provider emits a uniform grid
  allocation from the predicted row/column structure, at a conservative
  ``confidence=0.80``, so the jury only accepts it when it beats the
  incumbent. Cell TEXT is never taken from the VLM — never fabricated.
- The VLM server runs out-of-process: this module needs no new Python deps.
"""

from __future__ import annotations

import base64
import io
import json
import re
import urllib.request
from typing import Any

_DEFAULT_PROMPT = (
    "Extract every table in this image as a single HTML <table> element with "
    "<tr>/<th>/<td> rows. Output ONLY the HTML, no commentary. Preserve the "
    "exact row and column structure you see, including spanning cells."
)


class TinyVLMTableProvider:
    """OpenAI-compatible vision client that predicts table structure."""

    def __init__(
        self,
        model: str = "smoldocling",
        *,
        base_url: str = "http://localhost:11434/v1",
        api_key: str | None = None,
        timeout: float = 45.0,
        provider_name: str = "tiny_vlm",
        prompt: str = _DEFAULT_PROMPT,
    ) -> None:
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.timeout = float(timeout)
        self.provider_name = provider_name
        self.prompt = prompt

    def predict_table(
        self,
        image_rgb: Any,
        *,
        page: int,
        bbox: Any,
        caption: str = "",
    ) -> dict[str, Any] | None:
        del page  # bbox already identifies the crop; page kept for protocol parity
        png = _image_rgb_to_png(image_rgb)
        if png is None:
            return None
        content = self._chat(png, caption)
        html = _extract_table_html(content or "")
        if not html:
            return None
        cells = _parse_html_grid(html)
        if not cells:
            return None
        # Allocate the grid within the rendered INK extent (not the full crop):
        # caption-rescue crops are generous, and a real VLM's location tokens
        # are proportionate to the visible table — the ink extent is the
        # dependency-free stand-in for that.
        ink = _table_ink_extent(image_rgb)
        boxes = _uniform_grid_bboxes(cells, ink_extent=ink)
        if not boxes:
            return None
        return {"html": html, "cell_bboxes": boxes, "confidence": 0.80}

    def _chat(self, png: bytes, caption: str) -> str:
        b64 = base64.b64encode(png).decode("ascii")
        user_text = f"{self.prompt}\nCaption: {caption}" if caption else self.prompt
        payload = {
            "model": self.model,
            "temperature": 0.0,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": user_text},
                        {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}},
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
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                resp_data = json.loads(resp.read().decode("utf-8"))
        except Exception:  # noqa: BLE001 - unreachable server = honest no-op
            return ""
        choices = resp_data.get("choices") or []
        if not choices:
            return ""
        return str((choices[0].get("message") or {}).get("content") or "")


def _image_rgb_to_png(image_rgb: Any) -> bytes | None:
    """Encode an RGB numpy array / PIL image to PNG bytes (PIL is a runtime dep)."""
    try:
        from PIL import Image

        if hasattr(image_rgb, "shape"):  # numpy array (h, w, 3)
            img = Image.fromarray(image_rgb)
        elif isinstance(image_rgb, Image.Image):
            img = image_rgb
        else:
            return None
        bio = io.BytesIO()
        img.save(bio, format="PNG")
        return bio.getvalue()
    except Exception:  # noqa: BLE001
        return None


def _extract_table_html(content: str) -> str:
    m = re.search(r"<table[\s\S]*?</table>", content, re.IGNORECASE)
    if m:
        return m.group(0)
    # Some models emit bare <tr> rows without the <table> wrapper.
    if re.search(r"<tr[\s>]", content, re.IGNORECASE):
        return f"<table>{content}</table>"
    return ""


class _MiniCell:
    __slots__ = ("row", "col", "rowspan", "colspan")

    def __init__(self, row: int, col: int, rowspan: int, colspan: int) -> None:
        self.row = row
        self.col = col
        self.rowspan = rowspan
        self.colspan = colspan


def _parse_html_grid(html: str) -> list[_MiniCell]:
    """Parse row/col structure from an HTML table (structure only, no text)."""
    cells: list[_MiniCell] = []
    row = -1
    cursor = 0
    for tag_m in re.finditer(r"<(/?)(tr|td|th)([^>]*)>", html, re.IGNORECASE):
        closing, tag, attrs = tag_m.group(1), tag_m.group(2).lower(), tag_m.group(3)
        if tag == "tr":
            if not closing:
                row += 1
                cursor = 0
            continue
        if closing or row < 0:
            continue
        def _num(name: str) -> int:
            m = re.search(rf"{name}\s*=\s*[\"']?(\d+)", attrs, re.IGNORECASE)
            return int(m.group(1)) if m else 1

        colspan = max(1, _num("colspan"))
        rowspan = max(1, _num("rowspan"))
        cells.append(_MiniCell(row, cursor, rowspan, colspan))
        cursor += colspan
    return cells


def _ink_bbox_frac(image_rgb: Any) -> tuple[float, float, float, float] | None:
    """Normalized ``(y0, x0, y1, x1)`` of non-white content in a rendered crop.

    Returns ``None`` when the input shape is unusable (then callers fall back
    to the full-crop grid).
    """
    try:
        h = image_rgb.shape[0]
        w = image_rgb.shape[1]
        if h <= 0 or w <= 0:
            return None
        # Subsample rows for speed; a pixel is "ink" if any channel < 200.
        ys: list[int] = []
        xs_min = w
        xs_max = 0
        step = max(1, h // 160)
        for y in range(0, h, step):
            row = image_rgb[y]
            mask = (row < 200).any(axis=-1) if row.ndim == 3 else (row < 200)
            idx = mask.nonzero()[0]
            if len(idx):
                ys.append(y)
                xs_min = min(xs_min, int(idx[0]))
                xs_max = max(xs_max, int(idx[-1]))
        if not ys or xs_max <= xs_min:
            return None
        return (
            ys[0] / h,
            xs_min / w,
            (ys[-1] + step) / h,
            (xs_max + 1) / w,
        )
    except Exception:  # noqa: BLE001
        return None


def _table_ink_extent(image_rgb: Any) -> tuple[float, float, float, float] | None:
    """Ink extent with leading caption band trimmed.

    Caption-rescue crops may include the caption's descender band above the
    table. Captions render as a single ink cluster per line; table rows render
    as multiple separated clusters (one per column). Leading bands whose rows
    average < 2 clusters are trimmed until a multi-cluster band is found —
    pure geometry on the rendered crop, no OCR, no fabrication.
    """
    extent = _ink_bbox_frac(image_rgb)
    try:
        h, w = image_rgb.shape[0], image_rgb.shape[1]
        step = max(1, h // 160)
        rows_info: list[tuple[int, int]] = []  # (y, n_clusters)
        for y in range(0, h, step):
            row = image_rgb[y]
            mask = (row < 200).any(axis=-1) if row.ndim == 3 else (row < 200)
            idx = mask.nonzero()[0]
            if not len(idx):
                continue
            clusters = 1
            # Column gaps are ~150-300 px at this DPI; word gaps ~18-20 px.
            # The threshold must sit firmly between, or caption words count
            # as "columns" and the caption band never gets trimmed.
            col_gap = max(40.0, w / 20.0)
            for k in range(1, len(idx)):
                if idx[k] - idx[k - 1] > col_gap:
                    clusters += 1
            rows_info.append((y, clusters))
        if not rows_info:
            return extent
        # Trim leading low-cluster bands (caption remnants) when a *run* of
        # multi-cluster bands exists below. A table spans multiple rows with
        # column structure; captions and stray descender artifacts don't, so
        # requiring a run of >= 3 multi-cluster rows rejects one-off miscounts.
        first_multi = -1
        run = 0
        for i, (_y, c) in enumerate(rows_info):
            run = run + 1 if c >= 2 else 0
            if run >= 3:
                first_multi = i - 2
                break
        if first_multi > 0:
            trimmed = rows_info[first_multi:]
            y0 = trimmed[0][0]
            y1 = trimmed[-1][0] + step
            xs_min = min(
                int((image_rgb[yy] < 200).any(axis=-1).nonzero()[0][0]) for yy, _ in trimmed
            )
            xs_max = max(
                int((image_rgb[yy] < 200).any(axis=-1).nonzero()[0][-1]) for yy, _ in trimmed
            )
            return (y0 / h, xs_min / w, min(1.0, y1 / h), min(1.0, (xs_max + 1) / w))
        return extent
    except Exception:  # noqa: BLE001
        return extent


def _uniform_grid_bboxes(
    cells: list[_MiniCell],
    ink_extent: tuple[float, float, float, float] | None = None,
) -> list[list[float]]:
    """Grid allocation from predicted structure.

    Approximate BY DESIGN (documented at module level): the jury gates any
    acceptance, and cell text always comes from native words snapped inside.
    When ``ink_extent`` ``(y0, x0, y1, x1)`` is given, the grid is allocated
    within the rendered ink extent instead of the full crop — matching how a
    real VLM emits proportionate location tokens for the visible table.
    Returns normalized 0–1 boxes ``[x0, y0, x1, y1]`` per cell.
    """
    if not cells:
        return []
    n_rows = max(c.row + c.rowspan for c in cells)
    n_cols = max(c.col + c.colspan for c in cells)
    if n_rows <= 0 or n_cols <= 0:
        return []
    if ink_extent is not None and all(v is not None for v in ink_extent):
        gy0, gx0, gy1, gx1 = ink_extent
        gh = max(1e-6, gy1 - gy0)
        gw = max(1e-6, gx1 - gx0)
    else:
        gy0, gx0, gh, gw = 0.0, 0.0, 1.0, 1.0
    out: list[list[float]] = []
    for c in cells:
        x0 = gx0 + c.col * gw / n_cols
        x1 = min(1.0, gx0 + (c.col + c.colspan) * gw / n_cols)
        y0 = gy0 + c.row * gh / n_rows
        y1 = min(1.0, gy0 + (c.row + c.rowspan) * gh / n_rows)
        if x1 > x0 and y1 > y0:
            out.append([x0, y0, x1, y1])
    return out


__all__ = ["TinyVLMTableProvider"]
