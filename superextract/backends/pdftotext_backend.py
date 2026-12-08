"""pdftotext backend (poppler)."""

from __future__ import annotations

import re
import shutil
import subprocess
from pathlib import Path

from . import _compute_page_stats, _import_pymupdf
from .base import BaseBackend, ExtractionResult, PageExtraction, PageStats
from ..utils.pages import contiguous_ranges, parse_page_ranges

_PDFINFO_PAGES_RE = re.compile(r"^Pages:\s*(\d+)", re.MULTILINE)


class PdfToTextBackend(BaseBackend):
    """PDF extraction backend wrapping poppler's ``pdftotext``."""

    name = "pdftotext"

    def available(self) -> bool:
        return shutil.which("pdftotext") is not None

    def _get_total_pages(self, path: str | Path) -> int:
        try:
            pymupdf_mod = _import_pymupdf()
            with pymupdf_mod.open(str(path)) as doc:
                return len(doc)
        except Exception:
            pass

        if shutil.which("pdfinfo") is not None:
            proc = subprocess.run(
                ["pdfinfo", str(path)],
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=30,
            )
            if proc.returncode == 0:
                match = _PDFINFO_PAGES_RE.search(proc.stdout)
                if match:
                    return int(match.group(1))
        raise RuntimeError(f"Unable to determine page count for {path}")

    def _run_pdftotext(self, cmd: list[str], warnings: list[str]) -> str:
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=60,
        )
        if proc.returncode != 0:
            raise RuntimeError((proc.stderr or "").strip() or f"pdftotext failed with code {proc.returncode}")
        stderr = (proc.stderr or "").strip()
        if stderr:
            warnings.append(stderr)
        return proc.stdout or ""

    @staticmethod
    def _split_form_feeds(stdout: str) -> list[str]:
        parts = stdout.split("\x0c")
        if len(parts) > 1 and parts[-1] == "":
            parts.pop()
        return parts

    def extract(self, path: str | Path, pages: str | None = None) -> ExtractionResult:
        src = str(path)
        warnings: list[str] = []
        page_extractions: list[PageExtraction] = []
        all_stats: list[PageStats] = []

        if pages is not None and str(pages).strip():
            total_pages = self._get_total_pages(src)
            page_indices = parse_page_ranges(pages, total_pages)
            ranges = contiguous_ranges(page_indices)

            for start, end in ranges:
                cmd = ["pdftotext", "-layout", "-f", str(start), "-l", str(end), src, "-"]
                out = self._run_pdftotext(cmd, warnings)
                chunks = self._split_form_feeds(out)
                expected = end - start + 1
                for offset in range(expected):
                    page_num = start + offset
                    chunk_text = chunks[offset].strip("\r\n") if offset < len(chunks) else ""
                    stats = _compute_page_stats(page_num, self.name, chunk_text)
                    all_stats.append(stats)
                    page_extractions.append(
                        PageExtraction(page=page_num, markdown=chunk_text, stats=stats)
                    )

            page_count: int | None = len(page_indices)
        else:
            out = self._run_pdftotext(["pdftotext", "-layout", src, "-"], warnings)
            chunks = self._split_form_feeds(out)
            for idx, raw_chunk in enumerate(chunks):
                page_num = idx + 1
                chunk_text = raw_chunk.strip("\r\n")
                stats = _compute_page_stats(page_num, self.name, chunk_text)
                all_stats.append(stats)
                page_extractions.append(
                    PageExtraction(page=page_num, markdown=chunk_text, stats=stats)
                )
            page_count = len(chunks) if chunks else None

        markdown = "\n\n".join(p.markdown for p in page_extractions if p.markdown.strip()).strip()
        if markdown:
            markdown += "\n"

        return ExtractionResult(
            backend=self.name,
            markdown=markdown,
            tables=[],
            metadata={"pages": page_count},
            warnings=warnings,
            pages=page_extractions,
            page_stats=all_stats,
        )
