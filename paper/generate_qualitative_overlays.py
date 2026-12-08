#!/usr/bin/env python3
"""Generate 400-DPI IJDAR-style qualitative PDF-crop overlays from MIT-licensed
author-generated fixtures (L1_physics_thermal_twocol.pdf and C1_cmap_sign_flip.pdf)
using PyMuPDF and Pillow.
"""

from __future__ import annotations

import pathlib
import pymupdf
from PIL import Image, ImageDraw

from superextract.pipeline import Pipeline

ROOT = pathlib.Path(__file__).resolve().parent.parent
FIG_DIR = ROOT / "paper" / "ijdar" / "figures"
OUT_A = FIG_DIR / "fig5a_booktabs_overlay.png"
OUT_B = FIG_DIR / "fig5b_cmap_signflip.png"

L1_PDF = ROOT / "benchmarks" / "pdflatex_corpus" / "L1_physics_thermal_twocol.pdf"
C1_PDF = ROOT / "benchmarks" / "cmap_corpus" / "C1_cmap_sign_flip.pdf"

# Okabe-Ito colorblind-safe RGB tuples
C_BLUE = (0, 114, 178)
C_ORANGE = (213, 94, 0)
C_GREEN = (0, 158, 115)
RENDER_DPI = 400


def render_crop(pdf_path: pathlib.Path, page_num_1idx: int, rect: tuple[float, float, float, float], dpi: int = RENDER_DPI):
    doc = pymupdf.open(pdf_path)
    page = doc[page_num_1idx - 1]
    clip = pymupdf.Rect(*rect)
    pix = page.get_pixmap(dpi=dpi, clip=clip, alpha=False)
    img = Image.frombytes("RGB", [pix.width, pix.height], pix.samples).convert("RGBA")
    scale = dpi / 72.0
    return img, clip, scale, page


def draw_rect_alpha(base: Image.Image, box: tuple[float, float, float, float], rgb: tuple[int, int, int], fill_alpha: int = 28, width: int = 3):
    overlay = Image.new("RGBA", base.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)
    x0, y0, x1, y1 = [int(round(v)) for v in box]
    draw.rectangle([x0, y0, x1, y1], fill=(*rgb, fill_alpha), outline=(*rgb, 235), width=width)
    return Image.alpha_composite(base, overlay)


def main() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    # 1. L1 booktabs table reconstruction overlay
    res_l1 = Pipeline(preset="apex").run(str(L1_PDF))
    l1_tables = list(res_l1.graph.tables)
    if not l1_tables:
        raise RuntimeError(f"No tables found in {L1_PDF}")
    t_l1 = l1_tables[0]
    p_l1 = getattr(t_l1, "page", 1)
    bx0, by0, bx1, by1 = t_l1.bbox
    crop_l1 = (max(0, bx0 - 10.0), max(0, by0 - 24.0), bx1 + 10.0, by1 + 10.0)
    img_l1, clip_l1, s1, page_l1 = render_crop(L1_PDF, p_l1, crop_l1)

    # Overlay detected cell bounding boxes in Okabe-Ito blue
    cells_l1 = getattr(t_l1, "cells", None) or []
    drawn_cells = 0
    for c in cells_l1:
        cb = getattr(c, "bbox", None)
        if cb and len(cb) == 4:
            box = ((cb[0] - clip_l1.x0) * s1, (cb[1] - clip_l1.y0) * s1, (cb[2] - clip_l1.x0) * s1, (cb[3] - clip_l1.y0) * s1)
            img_l1 = draw_rect_alpha(img_l1, box, C_BLUE, fill_alpha=24, width=3)
            drawn_cells += 1
    if drawn_cells == 0:
        # Highlight extracted table word spans inside reconstructed table bbox
        for w in page_l1.get_text("words", clip=pymupdf.Rect(bx0, by0, bx1, by1)):
            box = ((w[0] - clip_l1.x0 - 1) * s1, (w[1] - clip_l1.y0 - 1) * s1, (w[2] - clip_l1.x0 + 1) * s1, (w[3] - clip_l1.y0 + 1) * s1)
            img_l1 = draw_rect_alpha(img_l1, box, C_BLUE, fill_alpha=24, width=3)
            drawn_cells += 1

    # Overlay detected horizontal PDF rules in Okabe-Ito orange
    draw1 = ImageDraw.Draw(img_l1)
    rules_drawn = 0
    for d in page_l1.get_drawings():
        r = d.get("rect")
        if r and (r.y1 - r.y0) <= 3.5 and (r.x1 - r.x0) >= 40.0 and clip_l1.intersects(r):
            y_mid = int(round(((r.y0 + r.y1) / 2.0 - clip_l1.y0) * s1))
            x_a = int(round((r.x0 - clip_l1.x0) * s1))
            x_b = int(round((r.x1 - clip_l1.x0) * s1))
            draw1.line([(x_a, y_mid), (x_b, y_mid)], fill=(*C_ORANGE, 240), width=7)
            rules_drawn += 1

    # Outer table bounding box
    tbox = ((bx0 - clip_l1.x0) * s1, (by0 - clip_l1.y0) * s1, (bx1 - clip_l1.x0) * s1, (by1 - clip_l1.y0) * s1)
    img_l1 = draw_rect_alpha(img_l1, tbox, C_ORANGE, fill_alpha=0, width=5)
    img_l1.convert("RGB").save(OUT_A, dpi=(RENDER_DPI, RENDER_DPI))

    # 2. C1 corrupted /ToUnicode sign-flip table overlay
    res_c1 = Pipeline(preset="apex", cmap_decrypt=True).run(str(C1_PDF))
    c1_tables = list(res_c1.graph.tables)
    if not c1_tables:
        raise RuntimeError(f"No tables found in {C1_PDF}")
    t_c1 = c1_tables[0]
    p_c1 = getattr(t_c1, "page", 1)
    cx0, cy0, cx1, cy1 = t_c1.bbox
    crop_c1 = (max(0, cx0 - 38.0), max(0, cy0 - 24.0), cx1 + 38.0, cy1 + 10.0)
    img_c1, clip_c1, s2, page_c1 = render_crop(C1_PDF, p_c1, crop_c1)

    raw_c1_words = [
        w for w in page_c1.get_text("words", clip=pymupdf.Rect(cx0, cy0, cx1, cy1))
        if w[4].startswith(("+", "-", "−")) and any(ch.isdigit() for ch in w[4])
    ]
    for w in raw_c1_words:
        box = ((w[0] - clip_c1.x0 - 2) * s2, (w[1] - clip_c1.y0 - 2) * s2, (w[2] - clip_c1.x0 + 2) * s2, (w[3] - clip_c1.y0 + 2) * s2)
        img_c1 = draw_rect_alpha(img_c1, box, C_GREEN, fill_alpha=36, width=5)

    tbox2 = ((cx0 - clip_c1.x0) * s2, (cy0 - clip_c1.y0) * s2, (cx1 - clip_c1.x0) * s2, (cy1 - clip_c1.y0) * s2)
    img_c1 = draw_rect_alpha(img_c1, tbox2, C_BLUE, fill_alpha=0, width=4)
    img_c1.convert("RGB").save(OUT_B, dpi=(RENDER_DPI, RENDER_DPI))

    rep_vals = [c.strip() for r in t_c1.rows[1:] for c in r if any(ch.isdigit() for ch in c) and ("-" in c or "−" in c)]
    print(f"Wrote {OUT_A} ({img_l1.size}) — L1 rows={len(t_l1.rows)}x{len(t_l1.rows[0])}, cells={drawn_cells}, rules={rules_drawn}")
    print(f"Wrote {OUT_B} ({img_c1.size}) — C1 raw={[w[4] for w in raw_c1_words]}, repaired={rep_vals}")


if __name__ == "__main__":
    main()
