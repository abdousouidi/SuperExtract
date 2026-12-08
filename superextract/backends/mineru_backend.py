"""Optional MinerU backend wrapper."""

from __future__ import annotations

import shutil
import subprocess
import tempfile
from pathlib import Path

from . import _collect_sorted_markdown, _slice_pdf_pages
from .base import BaseBackend, ExtractionResult


class MinerUBackend(BaseBackend):
    """PDF extraction backend wrapping the ``mineru`` CLI."""

    name = "mineru"

    def available(self) -> bool:
        return shutil.which("mineru") is not None

    def extract(self, path: str | Path, pages: str | None = None) -> ExtractionResult:
        with tempfile.TemporaryDirectory(prefix="superextract_mineru_") as tmp_dir:
            tmp_path = Path(tmp_dir)
            out_dir = tmp_path / "out"
            out_dir.mkdir(parents=True, exist_ok=True)

            input_pdf, page_indices = _slice_pdf_pages(path, pages, tmp_path)
            cmd = ["mineru", "-p", str(input_pdf), "-o", str(out_dir)]
            if pages is not None and str(pages).strip() and page_indices is None:
                cmd += ["--pages", str(pages)]

            proc = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=300,
            )
            if proc.returncode != 0:
                raise RuntimeError(
                    (proc.stderr or proc.stdout or f"mineru failed with exit code {proc.returncode}").strip()
                )

            text, file_count = _collect_sorted_markdown(out_dir)
            stderr = (proc.stderr or "").strip()
            return ExtractionResult(
                backend=self.name,
                markdown=text,
                tables=[],
                metadata={
                    "pages": len(page_indices) if page_indices is not None else None,
                    "files": file_count,
                },
                warnings=[stderr] if stderr else [],
            )
