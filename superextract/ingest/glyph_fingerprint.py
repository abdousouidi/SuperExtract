"""Deterministic glyph fingerprinting for corrupted-``/ToUnicode`` repair.

The fingerprint is a tight 24x24 normalized bitmap descriptor: Euler number,
hole count and centroid, ink aspect ratio and density, 8x8 row/column
projections, and an 8x8 DCT.  It is compared against a compact canonical
prototype table rendered once from the base-14 fonts shipped with PyMuPDF.

Everything here is CPU-only, deterministic, and bounded: no network, no GPU,
no model files.  A single glyph costs one small ``get_pixmap`` clip plus a
24x24 DCT.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from functools import lru_cache
from typing import Sequence

# Symbols the CMap repair path is allowed to reason about.  Digits plus the
# operators that silently change a number's value.
DIGITS = "0123456789"
OPERATORS = ".-+"
SPACE = " "
ALPHABET = DIGITS + OPERATORS

_DESCRIPTOR_SIZE = 24
_DESCRIPTOR_BOX = 20
_RENDER_DPI = 500
_INK_THRESHOLD = 150
_MIN_COMPONENT_PX = 4


@dataclass(frozen=True)
class GlyphSignature:
    """Compact, font-scale-independent glyph descriptor."""

    euler: int
    holes: int
    hole_centroid: tuple[float, float]
    aspect: float
    ink: float
    projections: tuple[float, ...]
    dct: tuple[float, ...]


def _render_mask(page, bbox: Sequence[float]) -> list[list[float]] | None:
    import pymupdf

    rect = pymupdf.Rect(bbox)
    if rect.is_empty or rect.width <= 0.0 or rect.height <= 0.0:
        return None
    pix = page.get_pixmap(
        clip=rect,
        dpi=_RENDER_DPI,
        colorspace=pymupdf.csGRAY,
        alpha=False,
    )
    width, height = pix.width, pix.height
    if width <= 0 or height <= 0 or width * height > 512 * 512:
        return None
    samples = pix.samples
    return [
        [1.0 if samples[y * width + x] < _INK_THRESHOLD else 0.0 for x in range(width)]
        for y in range(height)
    ]


def _crop_to_ink(grid: list[list[float]]) -> list[list[float]] | None:
    rows = [y for y, row in enumerate(grid) if any(row)]
    if not rows:
        return None
    cols = [x for x in range(len(grid[0])) if any(row[x] for row in grid)]
    if not cols:
        return None
    return [row[cols[0] : cols[-1] + 1] for row in grid[rows[0] : rows[-1] + 1]]


def _resize(grid: list[list[float]]) -> tuple[list[list[float]], float]:
    """Scale the ink box into a 20x20 box, preserving aspect, centred in 24x24."""
    height, width = len(grid), len(grid[0])
    scale = _DESCRIPTOR_BOX / max(height, width)
    target_w = max(1, round(width * scale))
    target_h = max(1, round(height * scale))
    small = [[0.0] * target_w for _ in range(target_h)]
    for oy in range(target_h):
        y0, y1 = oy * height / target_h, (oy + 1) * height / target_h
        for ox in range(target_w):
            x0, x1 = ox * width / target_w, (ox + 1) * width / target_w
            total = 0.0
            count = 0
            for y in range(int(y0), min(height, int(math.ceil(y1)))):
                for x in range(int(x0), min(width, int(math.ceil(x1)))):
                    total += grid[y][x]
                    count += 1
            small[oy][ox] = total / count if count else 0.0
    canvas = [[0.0] * _DESCRIPTOR_SIZE for _ in range(_DESCRIPTOR_SIZE)]
    oy0 = (_DESCRIPTOR_SIZE - target_h) // 2
    ox0 = (_DESCRIPTOR_SIZE - target_w) // 2
    for y in range(target_h):
        for x in range(target_w):
            canvas[oy0 + y][ox0 + x] = small[y][x]
    return canvas, width / height


def _components(binary: list[list[int]]) -> list[list[tuple[int, int]]]:
    height, width = len(binary), len(binary[0])
    seen = [[False] * width for _ in range(height)]
    found: list[list[tuple[int, int]]] = []
    for y in range(height):
        for x in range(width):
            if not binary[y][x] or seen[y][x]:
                continue
            stack = [(y, x)]
            seen[y][x] = True
            pixels: list[tuple[int, int]] = []
            while stack:
                cy, cx = stack.pop()
                pixels.append((cy, cx))
                for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                    ny, nx = cy + dy, cx + dx
                    if 0 <= ny < height and 0 <= nx < width and binary[ny][nx] and not seen[ny][nx]:
                        seen[ny][nx] = True
                        stack.append((ny, nx))
            found.append(pixels)
    return found


def _clean_binary(binary: list[list[int]]) -> list[list[int]]:
    """Drop antialias specks and fill pinhole gaps so Euler numbers stay stable."""
    height, width = len(binary), len(binary[0])
    out = [row[:] for row in binary]
    for pixels in _components(out):
        if len(pixels) < _MIN_COMPONENT_PX:
            for y, x in pixels:
                out[y][x] = 0
    background = [[1 - out[y][x] for x in range(width)] for y in range(height)]
    for pixels in _components(background):
        touches = any(y in (0, height - 1) or x in (0, width - 1) for y, x in pixels)
        if not touches and len(pixels) < _MIN_COMPONENT_PX:
            for y, x in pixels:
                out[y][x] = 1
    return out


def _topology(binary: list[list[int]]) -> tuple[int, int, tuple[float, float]]:
    height, width = len(binary), len(binary[0])
    ink_components = len(_components(binary))
    background = [[1 - binary[y][x] for x in range(width)] for y in range(height)]
    holes = 0
    hole_x = hole_y = 0.0
    hole_px = 0
    for pixels in _components(background):
        if any(y in (0, height - 1) or x in (0, width - 1) for y, x in pixels):
            continue
        holes += 1
        for y, x in pixels:
            hole_y += y
            hole_x += x
            hole_px += 1
    if hole_px:
        centroid = (hole_x / hole_px / width, hole_y / hole_px / height)
    else:
        centroid = (0.5, 0.5)
    return ink_components - holes, holes, centroid


def _dct2(grid: list[list[float]]) -> tuple[float, ...]:
    n = len(grid)
    cosine = [
        [math.cos(math.pi * (2 * x + 1) * u / (2 * n)) for x in range(n)]
        for u in range(n)
    ]
    rows = [
        [sum(cosine[u][x] * grid[y][x] for x in range(n)) for u in range(n)]
        for y in range(n)
    ]
    norm = 2.0 / n
    values: list[float] = []
    for v in range(8):
        for u in range(8):
            value = sum(cosine[v][y] * rows[y][u] for y in range(n)) * norm
            if u == 0:
                value *= 0.5
            if v == 0:
                value *= 0.5
            values.append(value)
    return tuple(values)


def describe_grid(
    grid: list[list[float]],
    aspect: float,
) -> GlyphSignature:
    """Describe an already-thresholded ink bitmap."""
    small, measured_aspect = _resize(grid)
    binary = _clean_binary([[1 if value >= 0.5 else 0 for value in row] for row in small])
    euler, holes, centroid = _topology(binary)
    ink = sum(sum(row) for row in small) / (_DESCRIPTOR_SIZE * _DESCRIPTOR_SIZE)
    row_profile = [sum(small[y]) / _DESCRIPTOR_SIZE for y in range(_DESCRIPTOR_SIZE)]
    col_profile = [
        sum(small[y][x] for y in range(_DESCRIPTOR_SIZE)) / _DESCRIPTOR_SIZE
        for x in range(_DESCRIPTOR_SIZE)
    ]
    projections = tuple(
        sum(row_profile[i * 3 : i * 3 + 3]) / 3 for i in range(8)
    ) + tuple(sum(col_profile[i * 3 : i * 3 + 3]) / 3 for i in range(8))
    return GlyphSignature(
        euler=euler,
        holes=holes,
        hole_centroid=centroid,
        aspect=min(8.0, measured_aspect if aspect <= 0 else aspect),
        ink=ink,
        projections=projections,
        dct=_dct2(small),
    )


def describe_glyph(page, bbox: Sequence[float]) -> GlyphSignature | None:
    """Render one glyph bbox and describe it.  Returns ``None`` for blank ink."""
    mask = _render_mask(page, bbox)
    if mask is None:
        return None
    cropped = _crop_to_ink(mask)
    if cropped is None:
        return None
    return describe_grid(cropped, 0.0)


def signature_distance(left: GlyphSignature, right: GlyphSignature) -> float:
    """Weighted L1 distance.  Topology is cheap but brittle, DCT carries shape."""
    distance = 0.0
    distance += 0.55 if left.euler != right.euler else 0.0
    distance += 0.20 if left.holes != right.holes else 0.0
    if left.holes and right.holes:
        distance += 0.45 * math.dist(left.hole_centroid, right.hole_centroid)
    distance += 0.40 * min(1.0, abs(left.aspect - right.aspect) / 1.5)
    distance += 0.50 * min(1.0, abs(left.ink - right.ink) / 0.20)
    distance += sum(abs(a - b) for a, b in zip(left.projections, right.projections)) / len(
        left.projections
    )
    distance += sum(abs(a - b) for a, b in zip(left.dct, right.dct)) / len(left.dct)
    return distance


@lru_cache(maxsize=1)
def canonical_prototypes() -> dict[str, tuple[GlyphSignature, ...]]:
    """Load the build-time canonical glyph table (no font rasterization at import)."""
    from .glyph_prototypes import GLYPH_PROTOTYPES

    table: dict[str, tuple[GlyphSignature, ...]] = {}
    for symbol, entries in GLYPH_PROTOTYPES.items():
        signatures: list[GlyphSignature] = []
        for payload in entries:
            signatures.append(
                GlyphSignature(
                    euler=int(payload[0]),
                    holes=int(payload[1]),
                    hole_centroid=(payload[2], payload[3]),
                    aspect=payload[4],
                    ink=payload[5],
                    projections=tuple(payload[6:22]),
                    dct=tuple(payload[22:86]),
                )
            )
        if signatures:
            table[symbol] = tuple(signatures)
    return table


def best_symbol(
    signature: GlyphSignature,
    symbols: str = ALPHABET,
    prototypes: dict[str, tuple[GlyphSignature, ...]] | None = None,
) -> tuple[str, float, float]:
    """Return ``(symbol, best_distance, runner_up_distance)``."""
    table = prototypes or canonical_prototypes()
    scored = sorted(
        (
            min(signature_distance(signature, proto) for proto in table[symbol]),
            symbol,
        )
        for symbol in symbols
        if symbol in table
    )
    if not scored:
        return "", math.inf, math.inf
    best = scored[0]
    runner_up = scored[1][0] if len(scored) > 1 else math.inf
    return best[1], best[0], runner_up


def symbol_distance(
    signature: GlyphSignature,
    symbol: str,
    prototypes: dict[str, tuple[GlyphSignature, ...]] | None = None,
) -> float:
    table = prototypes or canonical_prototypes()
    candidates = table.get(symbol)
    if not candidates:
        return math.inf
    return min(signature_distance(signature, proto) for proto in candidates)


def solve_assignment(cost: Sequence[Sequence[float]]) -> list[int]:
    """Minimum-cost assignment for a rectangular matrix (Hungarian, O(n^3)).

    Returns one column index per input row.  The matrix is padded to square
    with a constant larger than any real cost so padding never wins.
    """
    rows = len(cost)
    if rows == 0:
        return []
    cols = len(cost[0])
    if cols == 0:
        return [-1] * rows
    if rows > cols:
        transposed = [[cost[r][c] for r in range(rows)] for c in range(cols)]
        inner = solve_assignment(transposed)
        result = [-1] * rows
        for c, r in enumerate(inner):
            if r >= 0:
                result[r] = c
        return result

    size = cols
    finite = [value for row in cost for value in row if math.isfinite(value)]
    pad = (max(finite) + 1.0) if finite else 1.0
    matrix = [
        [cost[r][c] if r < rows else pad for c in range(size)]
        for r in range(size)
    ]

    u = [0.0] * (size + 1)
    v = [0.0] * (size + 1)
    p = [0] * (size + 1)
    way = [0] * (size + 1)
    for i in range(1, size + 1):
        p[0] = i
        j0 = 0
        minv = [math.inf] * (size + 1)
        used = [False] * (size + 1)
        while True:
            used[j0] = True
            i0 = p[j0]
            delta = math.inf
            j1 = 0
            for j in range(1, size + 1):
                if used[j]:
                    continue
                cur = matrix[i0 - 1][j - 1] - u[i0] - v[j]
                if cur < minv[j]:
                    minv[j] = cur
                    way[j] = j0
                if minv[j] < delta:
                    delta = minv[j]
                    j1 = j
            for j in range(size + 1):
                if used[j]:
                    u[p[j]] += delta
                    v[j] -= delta
                else:
                    minv[j] -= delta
            j0 = j1
            if p[j0] == 0:
                break
        while True:
            j1 = way[j0]
            p[j0] = p[j1]
            j0 = j1
            if j0 == 0:
                break
    assignment = [-1] * rows
    for j in range(1, size + 1):
        if p[j] and p[j] <= rows:
            assignment[p[j] - 1] = j - 1
    return assignment
