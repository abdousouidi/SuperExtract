"""Page-range parsing and contiguous range conversion utilities."""

from __future__ import annotations

import re

_INT_RE = re.compile(r"^\d+$")


def parse_page_ranges(pages: str | None, total_pages: int) -> list[int]:
    """Parse a 1-based page specification like ``'1-3,5'`` into sorted 0-based indices.

    Supports open-ended ranges such as ``'-3'`` (1..3) and ``'5-'`` (5..total_pages),
    and whitespace around commas and hyphens. Raises ``ValueError`` on malformed specs,
    non-positive page numbers, reversed ranges, or valid specs that select no pages
    when ``total_pages > 0``.
    """
    if total_pages < 0:
        raise ValueError(f"total_pages must be non-negative, got {total_pages}")

    if pages is None or not str(pages).strip():
        return list(range(total_pages))

    raw = str(pages).strip()
    parts = [p.strip() for p in raw.split(",")]
    if any(not p for p in parts):
        raise ValueError(f"Invalid empty segment in page range specification: {pages!r}")

    selected: set[int] = set()
    for part in parts:
        if "-" in part:
            pieces = part.split("-")
            if len(pieces) != 2:
                raise ValueError(f"Invalid page range token: {part!r}")
            left, right = pieces[0].strip(), pieces[1].strip()
            if not left and not right:
                raise ValueError(f"Invalid open page range token: {part!r}")
            if left and not _INT_RE.match(left):
                raise ValueError(f"Invalid start page in range {part!r}")
            if right and not _INT_RE.match(right):
                raise ValueError(f"Invalid end page in range {part!r}")

            start = int(left) if left else 1
            end = int(right) if right else total_pages

            if start < 1:
                raise ValueError(f"Page numbers must be >= 1, got {start} in {part!r}")
            if right and end < 1:
                raise ValueError(f"Page numbers must be >= 1, got {end} in {part!r}")
            if right and start > end:
                raise ValueError(f"Reversed page range {part!r}")

            if total_pages > 0 and start <= total_pages:
                clamped_end = min(total_pages, end)
                for p in range(start, clamped_end + 1):
                    selected.add(p - 1)
        else:
            if not _INT_RE.match(part):
                raise ValueError(f"Invalid page number token: {part!r}")
            page_num = int(part)
            if page_num < 1:
                raise ValueError(f"Page numbers must be >= 1, got {page_num}")
            if total_pages > 0 and page_num <= total_pages:
                selected.add(page_num - 1)

    if total_pages > 0 and not selected:
        raise ValueError(
            f"Page specification {pages!r} selected no pages within document of {total_pages} page(s)"
        )

    return sorted(selected)


def contiguous_ranges(indices: list[int]) -> list[tuple[int, int]]:
    """Convert 0-based page indices into sorted 1-based inclusive ``(start, end)`` pairs."""
    if not indices:
        return []

    unique_sorted = sorted(set(indices))
    if unique_sorted[0] < 0:
        raise ValueError(f"Page indices must be >= 0, got {unique_sorted[0]}")

    ranges: list[tuple[int, int]] = []
    run_start = unique_sorted[0] + 1
    run_end = run_start
    for idx in unique_sorted[1:]:
        page_num = idx + 1
        if page_num == run_end + 1:
            run_end = page_num
        else:
            ranges.append((run_start, run_end))
            run_start = page_num
            run_end = page_num
    ranges.append((run_start, run_end))
    return ranges
