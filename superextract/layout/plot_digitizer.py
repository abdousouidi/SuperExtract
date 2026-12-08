"""Deterministic vector-plot digitizer and PV J-V cross-check (opt-in).

Inverts vector PDF curves (polylines, cubic Beziers, and scatter centroids)
inside calibrated linear or log10 axis frames into typed ``TableNode`` series,
strictly abstaining on raster figures, dual-y axes, broken axes, or R^2 < 0.999.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import re
from typing import Any, Sequence

from ..graph.model import BBox, DocumentGraph, TableNode
from ..utils.geometry import bbox_containment, bbox_iou

_NUMERIC_TICK_RE = re.compile(r"^[+\-−]?\d+(?:\.\d+)?(?:[eE][+\-]?\d+)?$")
_UNIT_PAREN_RE = re.compile(r"[\(\[]\s*([^\)\]]+?)\s*[\)\]]")


@dataclass
class DigitizedPlot:
    """Calibrated vector plot with inverted data series and typed ``TableNode``."""

    region_id: str
    page: int
    bbox: BBox
    x_label: str
    y_label: str
    x_unit: str
    y_unit: str
    x_scale: str
    y_scale: str
    x_r2: float
    y_r2: float
    series: list[dict[str, Any]]
    table: TableNode
    jv_metrics: dict[str, float] | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "region_id": self.region_id,
            "page": self.page,
            "bbox": list(self.bbox),
            "x_label": self.x_label,
            "y_label": self.y_label,
            "x_unit": self.x_unit,
            "y_unit": self.y_unit,
            "x_scale": self.x_scale,
            "y_scale": self.y_scale,
            "x_r2": round(self.x_r2, 6),
            "y_r2": round(self.y_r2, 6),
            "series_count": len(self.series),
            "point_counts": [len(s["points"]) for s in self.series],
            "jv_metrics": dict(self.jv_metrics) if self.jv_metrics else None,
            "table_node_id": self.table.node_id,
        }


def _parse_tick_float(text: str) -> float | None:
    s = str(text or "").strip().replace("\u2212", "-")
    if not _NUMERIC_TICK_RE.fullmatch(s):
        return None
    try:
        v = float(s)
        return v if math.isfinite(v) else None
    except ValueError:
        return None


def _fit_axis_map(
    ticks: list[tuple[float, float]],
) -> tuple[str, float, float, float] | None:
    """Fit linear or log10 ``px -> data`` mapping; require monotonicity and R^2 >= 0.999."""
    if len(ticks) < 3:
        return None
    pxs = [p for p, _ in ticks]
    vals = [v for _, v in ticks]
    if len(set(round(p, 2) for p in pxs)) < 3:
        return None
    diffs = [vals[i + 1] - vals[i] for i in range(len(vals) - 1)]
    if not (all(d > 0 for d in diffs) or all(d < 0 for d in diffs)):
        return None

    def _ols(xs: Sequence[float], ys: Sequence[float]) -> tuple[float, float, float] | None:
        n = len(xs)
        mx = sum(xs) / n
        my = sum(ys) / n
        sxx = sum((x - mx) ** 2 for x in xs)
        syy = sum((y - my) ** 2 for y in ys)
        if sxx <= 1e-12 or syy <= 1e-12:
            return None
        sxy = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
        slope = sxy / sxx
        intercept = my - slope * mx
        ss_res = sum((y - (slope * x + intercept)) ** 2 for x, y in zip(xs, ys))
        r2 = max(0.0, 1.0 - ss_res / syy)
        return slope, intercept, r2

    best: tuple[str, float, float, float] | None = None
    lin = _ols(pxs, vals)
    if lin is not None:
        best = ("linear", lin[0], lin[1], lin[2])
    if all(v > 0.0 for v in vals):
        log_fit = _ols(pxs, [math.log10(v) for v in vals])
        if log_fit is not None and (best is None or log_fit[2] > best[3]):
            best = ("log", log_fit[0], log_fit[1], log_fit[2])
    if best is None or best[3] < 0.999:
        return None
    return best


def _eval_axis(axis_fit: tuple[str, float, float, float], px: float) -> float:
    scale, slope, intercept, _ = axis_fit
    y = slope * px + intercept
    if scale == "log":
        return float(10.0 ** max(-30.0, min(30.0, y)))
    return float(y)


def _dedup_ticks(
    items: list[tuple[float, float]], *, tol: float = 4.0
) -> list[tuple[float, float]]:
    ordered = sorted(items, key=lambda it: it[0])
    out: list[tuple[float, float]] = []
    for px, val in ordered:
        if out and abs(px - out[-1][0]) <= tol:
            continue
        out.append((px, val))
    return out


def _fit_axis_with_baseline_filter(
    ticks_3: list[tuple[float, float, float]], *, tol: float = 5.0
) -> tuple[tuple[str, float, float, float], list[tuple[float, float]]] | None:
    """Fit axis ticks directly, or select the largest collinear tick baseline."""
    direct = _dedup_ticks([(p, v) for p, _, v in ticks_3])
    fit = _fit_axis_map(direct)
    if fit is not None:
        return fit, direct
    if len(ticks_3) < 4:
        return None
    clusters: list[list[tuple[float, float, float]]] = []
    for item in sorted(ticks_3, key=lambda it: it[1]):
        if clusters and abs(item[1] - clusters[-1][0][1]) <= tol:
            clusters[-1].append(item)
        else:
            clusters.append([item])
    for cluster in sorted(clusters, key=len, reverse=True):
        if len(cluster) < 3:
            break
        deduped = _dedup_ticks([(p, v) for p, _, v in cluster])
        fit_c = _fit_axis_map(deduped)
        if fit_c is not None:
            return fit_c, deduped
    return None


def _detect_candidate_frames(
    drawings: Sequence[dict[str, Any]], region_bbox: BBox
) -> list[BBox]:
    """Return candidate plot frames inside ``region_bbox`` sorted smallest-area first."""
    rx0, ry0, rx1, ry1 = region_bbox
    rw = max(1.0, rx1 - rx0)
    rh = max(1.0, ry1 - ry0)
    candidates: list[BBox] = []
    h_rules: list[BBox] = []
    v_rules: list[BBox] = []

    for d in drawings:
        rect = d.get("rect")
        if rect is None:
            continue
        bx0, by0, bx1, by1 = float(rect.x0), float(rect.y0), float(rect.x1), float(rect.y1)
        if bx1 < rx0 - 6 or bx0 > rx1 + 6 or by1 < ry0 - 6 or by0 > ry1 + 6:
            continue
        for item in d.get("items", []):
            kind = item[0]
            if kind == "re":
                r = item[1]
                w, h = float(r.width), float(r.height)
                if w >= max(35.0, 0.20 * rw) and h >= max(35.0, 0.20 * rh) and w <= rw + 8 and h <= rh + 8:
                    candidates.append((float(r.x0), float(r.y0), float(r.x1), float(r.y1)))
            elif kind == "l":
                p0, p1 = item[1], item[2]
                dx, dy = abs(p0.x - p1.x), abs(p0.y - p1.y)
                box = (min(p0.x, p1.x), min(p0.y, p1.y), max(p0.x, p1.x), max(p0.y, p1.y))
                if dx >= max(35.0, 0.25 * rw) and dy <= 2.5:
                    h_rules.append(box)
                elif dy >= max(35.0, 0.25 * rh) and dx <= 2.5:
                    v_rules.append(box)

    if h_rules and v_rules:
        bottom = max(h_rules, key=lambda b: b[1])
        top = min(h_rules, key=lambda b: b[1])
        left = min(v_rules, key=lambda b: b[0])
        right = max(v_rules, key=lambda b: b[0])
        fx0 = max(rx0, left[0])
        fx1 = min(rx1, right[2] if right[0] > left[0] + 30 else bottom[2])
        fy0 = max(ry0, top[1] if bottom[1] > top[1] + 30 else left[1])
        fy1 = min(ry1, bottom[3])
        if fx1 - fx0 >= 35.0 and fy1 - fy0 >= 35.0:
            candidates.append((fx0, fy0, fx1, fy1))

    # Sort smallest-area first so inner axes frames beat outer canvas borders.
    candidates.sort(key=lambda b: (b[2] - b[0]) * (b[3] - b[1]))
    deduped: list[BBox] = []
    for cand in candidates:
        if any(bbox_iou(cand, prev) >= 0.85 for prev in deduped):
            continue
        deduped.append(cand)
    return deduped


def _detect_plot_frame(
    drawings: Sequence[dict[str, Any]], region_bbox: BBox
) -> BBox | None:
    cands = _detect_candidate_frames(drawings, region_bbox)
    return cands[0] if cands else None


def _color_key(col: Any) -> Any:
    if isinstance(col, (tuple, list)):
        return tuple(round(float(c), 2) for c in col)
    return col


def _sample_interior_curves(
    drawings: Sequence[dict[str, Any]], frame: BBox
) -> list[dict[str, Any]]:
    fx0, fy0, fx1, fy1 = frame
    fw = max(1.0, fx1 - fx0)
    fh = max(1.0, fy1 - fy0)
    grouped: dict[tuple[Any, str], list[tuple[float, float]]] = {}
    scatter_grouped: dict[Any, list[tuple[float, float]]] = {}

    for d in drawings:
        rect = d.get("rect")
        if rect is None:
            continue
        if rect.x1 < fx0 - 2 or rect.x0 > fx1 + 2 or rect.y1 < fy0 - 2 or rect.y0 > fy1 + 2:
            continue
        stroke_col = d.get("color")
        fill_col = d.get("fill")
        if stroke_col is None and fill_col is not None:
            rw, rh = float(rect.width), float(rect.height)
            if 1.5 <= rw <= 10.0 and 1.5 <= rh <= 10.0:
                cx, cy = 0.5 * (rect.x0 + rect.x1), 0.5 * (rect.y0 + rect.y1)
                if fx0 + 2 <= cx <= fx1 - 2 and fy0 + 2 <= cy <= fy1 - 2:
                    scatter_grouped.setdefault(_color_key(fill_col), []).append((float(cx), float(cy)))
            continue

        pts: list[tuple[float, float]] = []
        for item in d.get("items", []):
            kind = item[0]
            if kind == "l":
                p0, p1 = item[1], item[2]
                dx, dy = abs(p0.x - p1.x), abs(p0.y - p1.y)
                if max(dx, dy) <= 8.0 and (dx <= 1.0 or dy <= 1.0):
                    continue  # tick mark
                if (dy <= 1.5 and dx >= 0.85 * fw) or (dx <= 1.5 and dy >= 0.85 * fh):
                    continue  # axis rule or gridline
                if not pts or math.hypot(p0.x - pts[-1][0], p0.y - pts[-1][1]) > 0.5:
                    pts.append((float(p0.x), float(p0.y)))
                pts.append((float(p1.x), float(p1.y)))
            elif kind == "c":
                p0, p1, p2, p3 = item[1], item[2], item[3], item[4]
                for step in range(5):
                    t = step / 4.0
                    u = 1.0 - t
                    x = (u**3) * p0.x + 3 * (u**2) * t * p1.x + 3 * u * (t**2) * p2.x + (t**3) * p3.x
                    y = (u**3) * p0.y + 3 * (u**2) * t * p1.y + 3 * u * (t**2) * p2.y + (t**3) * p3.y
                    if not pts or math.hypot(x - pts[-1][0], y - pts[-1][1]) > 0.5:
                        pts.append((float(x), float(y)))
        in_pts = [
            (x, y)
            for x, y in pts
            if fx0 - 2.0 <= x <= fx1 + 2.0 and fy0 - 2.0 <= y <= fy1 + 2.0
        ]
        if len(in_pts) < 4:
            if len(d.get("items", [])) >= 1 and 1.5 <= rect.width <= 10.0 and 1.5 <= rect.height <= 10.0:
                cx, cy = 0.5 * (rect.x0 + rect.x1), 0.5 * (rect.y0 + rect.y1)
                if fx0 + 2 <= cx <= fx1 - 2 and fy0 + 2 <= cy <= fy1 - 2:
                    scatter_grouped.setdefault(_color_key(stroke_col or fill_col), []).append((float(cx), float(cy)))
            continue
        dash_key = str(d.get("dashes") or "")
        grouped.setdefault((_color_key(stroke_col), dash_key), []).extend(in_pts)

    polyline_colors = {ck for ck, _ in grouped.keys()}
    for col_k, s_pts in scatter_grouped.items():
        if col_k not in polyline_colors and len(s_pts) >= 4:
            grouped[(col_k, "scatter")] = sorted(s_pts, key=lambda p: p[0])

    out: list[dict[str, Any]] = []
    for idx, ((col_key, dash_key), raw_pts) in enumerate(grouped.items()):
        if len(raw_pts) < 4:
            continue
        if len(raw_pts) > 50:
            step = (len(raw_pts) - 1) / 49.0
            raw_pts = [raw_pts[round(i * step)] for i in range(50)]
        out.append({"name": f"series_{idx + 1}", "color": col_key, "dashes": dash_key, "px_points": raw_pts})
    return out


def _extract_label_and_unit(
    spans: Sequence[Any], default_label: str, *, vertical: bool = False
) -> tuple[str, str]:
    items = [sp for sp in spans if str(getattr(sp, "text", "") or "").strip()]
    if vertical and len(items) >= 2:
        cys = [0.5 * (sp.bbox[1] + sp.bbox[3]) for sp in items if getattr(sp, "bbox", None)]
        cxs = [0.5 * (sp.bbox[0] + sp.bbox[2]) for sp in items if getattr(sp, "bbox", None)]
        if cys and cxs and (max(cys) - min(cys)) > (max(cxs) - min(cxs)):
            items = sorted(
                items,
                key=lambda sp: (-0.5 * (sp.bbox[1] + sp.bbox[3]), sp.bbox[0]) if sp.bbox else (0.0, 0.0),
            )
    joined = " ".join(str(getattr(sp, "text", "") or "").strip() for sp in items)
    if not joined:
        return default_label, ""
    m = _UNIT_PAREN_RE.search(joined)
    unit = m.group(1).strip() if m else ""
    return joined, unit


def _match_legend_labels(
    drawings: Sequence[dict[str, Any]],
    spans: Sequence[Any],
    frame: BBox,
    series_out: list[dict[str, Any]],
) -> None:
    """Rename ``series_out`` entries when a colored horizontal legend swatch pairs with text."""
    if not series_out:
        return
    fx0, fy0, fx1, fy1 = frame
    swatches: list[tuple[Any, float, float, float]] = []
    for d in drawings:
        rect = d.get("rect")
        if rect is None or d.get("color") is None:
            continue
        if rect.x1 < fx0 - 4 or rect.x0 > fx1 + 4 or rect.y1 < fy0 - 4 or rect.y0 > fy1 + 4:
            continue
        for item in d.get("items", []):
            if item[0] == "l":
                p0, p1 = item[1], item[2]
                dx, dy = abs(p0.x - p1.x), abs(p0.y - p1.y)
                if 4.0 <= dx <= 28.0 and dy <= 2.0:
                    swatches.append((_color_key(d.get("color")), max(p0.x, p1.x), 0.5 * (p0.y + p1.y), dx))
    if not swatches:
        return
    for s in series_out:
        s_col = s.get("color")
        if s_col is None:
            continue
        for sw_col, sw_x1, sw_cy, _ in swatches:
            if sw_col != s_col:
                continue
            cand_texts: list[tuple[float, str]] = []
            for sp in spans:
                sb = getattr(sp, "bbox", None)
                txt = str(getattr(sp, "text", "") or "").strip()
                if sb is None or not txt or _parse_tick_float(txt) is not None:
                    continue
                sp_cy = 0.5 * (sb[1] + sb[3])
                if 0.0 <= (sb[0] - sw_x1) <= 22.0 and abs(sp_cy - sw_cy) <= 6.0:
                    cand_texts.append((sb[0], txt))
            if cand_texts:
                cand_texts.sort(key=lambda t: t[0])
                s["name"] = " ".join(t[1] for t in cand_texts)
                break


def extract_jv_metrics_from_points(
    points: Sequence[tuple[float, float]], x_unit: str, y_unit: str
) -> dict[str, float] | None:
    """Compute geometric ``Voc``, ``Jsc``, ``FF``, and ``efficiency`` from an inverted J-V curve."""
    xu = x_unit.strip().lower().replace(" ", "")
    yu = y_unit.strip().lower().replace(" ", "")
    x_scale = 1e-3 if xu == "mv" else (1.0 if xu in {"v", ""} else None)
    if yu in {"ma/cm2", "ma/cm²", "ma·cm⁻²"}:
        y_scale_a_m2 = 10.0
    elif yu in {"a/cm2", "a/cm²"}:
        y_scale_a_m2 = 10000.0
    elif yu in {"a/m2", "a/m²"}:
        y_scale_a_m2 = 1.0
    else:
        return None
    if x_scale is None or len(points) < 4:
        return None

    pts = sorted((float(x) * x_scale, float(y) * y_scale_a_m2) for x, y in points)
    jsc: float | None = None
    for i in range(len(pts) - 1):
        v0, j0 = pts[i]
        v1, j1 = pts[i + 1]
        if v0 <= 0.0 <= v1 and v1 > v0:
            t = (0.0 - v0) / (v1 - v0)
            jsc = abs(j0 + t * (j1 - j0))
            break
    if jsc is None and abs(pts[0][0]) <= 0.05:
        jsc = abs(pts[0][1])
    if jsc is None or jsc <= 1.0:
        return None

    j_at_zero = pts[0][1]
    sign0 = 1 if j_at_zero >= 0 else -1
    voc: float | None = None
    for i in range(len(pts) - 1):
        v0, j0 = pts[i]
        v1, j1 = pts[i + 1]
        if v1 <= 0.0:
            continue
        if j0 * j1 <= 0.0 and (j0 != 0.0 or j1 != 0.0):
            if abs(j1 - j0) > 1e-12:
                v_cross = v0 + (0.0 - j0) * (v1 - v0) / (j1 - j0)
            else:
                v_cross = 0.5 * (v0 + v1)
            if v_cross > 0.05:
                voc = float(v_cross)
                break
    if voc is None and len(pts) >= 2:
        v_prev, j_prev = pts[-2]
        v_last, j_last = pts[-1]
        if v_last > 0.05 and abs(j_last) <= 0.05 * jsc and abs(j_prev) > abs(j_last) and abs(j_prev - j_last) > 1e-12:
            v_ext = v_last + (0.0 - j_last) * (v_last - v_prev) / (j_last - j_prev)
            if v_last <= v_ext <= v_last + 0.1:
                voc = float(v_ext)
    if voc is None or voc <= 0.05:
        return None

    p_max = 0.0
    for v, j in pts:
        if 0.0 <= v <= voc and j * sign0 >= 0.0:
            p_max = max(p_max, v * abs(j))
    if p_max <= 0.0:
        return None
    ff = min(1.0, p_max / (voc * jsc))
    eta_pct = (p_max / 1000.0) * 100.0
    return {
        "voc": round(voc, 5),
        "jsc_a_m2": round(jsc, 4),
        "jsc_ma_cm2": round(jsc / 10.0, 4),
        "fill_factor_pct": round(ff * 100.0, 3),
        "efficiency_pct": round(eta_pct, 3),
    }


def _digitize_single_frame(
    page: Any,
    drawings: Sequence[dict[str, Any]],
    spans: Sequence[Any],
    page_spans: Sequence[Any],
    frame: BBox,
    region_bbox: BBox,
    region_id: str,
    *,
    page_number: int,
) -> DigitizedPlot | None:
    fx0, fy0, fx1, fy1 = frame
    raw_x_ticks: list[tuple[float, float, float]] = []
    raw_y_left: list[tuple[float, float, float]] = []
    raw_y_right: list[tuple[float, float, float]] = []
    x_label_spans: list[Any] = []
    y_label_spans: list[Any] = []

    for sp in spans:
        sb = getattr(sp, "bbox", None)
        if sb is None:
            continue
        cx, cy = 0.5 * (sb[0] + sb[2]), 0.5 * (sb[1] + sb[3])
        val = _parse_tick_float(getattr(sp, "text", ""))
        if val is not None:
            if fy1 - 4.0 <= cy <= fy1 + 28.0 and fx0 - 14.0 <= cx <= fx1 + 14.0:
                raw_x_ticks.append((cx, cy, val))
                continue
            if fx0 - 54.0 <= cx <= fx0 + 4.0 and fy0 - 14.0 <= cy <= fy1 + 14.0:
                raw_y_left.append((cy, sb[2], val))
                continue
            if fx1 - 4.0 <= cx <= fx1 + 54.0 and fy0 - 14.0 <= cy <= fy1 + 14.0:
                raw_y_right.append((cy, sb[0], val))
                continue
        else:
            if cy >= fy1 + 8.0 and fx0 - 20.0 <= cx <= fx1 + 20.0:
                x_label_spans.append(sp)
            elif cx <= fx0 - 12.0 and fy0 - 10.0 <= cy <= fy1 + 10.0:
                y_label_spans.append(sp)

    if not x_label_spans or not y_label_spans:
        for sp in page_spans:
            sb = getattr(sp, "bbox", None)
            if sb is None or _parse_tick_float(getattr(sp, "text", "")) is not None:
                continue
            cx, cy = 0.5 * (sb[0] + sb[2]), 0.5 * (sb[1] + sb[3])
            if not x_label_spans and fy1 + 14.0 <= cy <= fy1 + 48.0 and fx0 - 20.0 <= cx <= fx1 + 20.0:
                if not re.match(r"^\s*(?:FIG|Fig)", str(getattr(sp, "text", ""))):
                    x_label_spans.append(sp)
            elif not y_label_spans and fx0 - 70.0 <= cx <= fx0 - 8.0 and fy0 - 10.0 <= cy <= fy1 + 10.0:
                y_label_spans.append(sp)

    x_res = _fit_axis_with_baseline_filter(raw_x_ticks)
    y_res = _fit_axis_with_baseline_filter(raw_y_left)
    if x_res is None or y_res is None:
        return None
    x_fit, _x_ticks = x_res
    y_fit, y_ticks = y_res

    y_right_res = _fit_axis_with_baseline_filter(raw_y_right)
    if y_right_res is not None:
        left_vals = [v for _, v in y_ticks]
        right_vals = [v for _, v in y_right_res[1]]
        if left_vals != right_vals:
            return None

    sampled = _sample_interior_curves(drawings, frame)
    if not sampled:
        return None

    x_label, x_unit = _extract_label_and_unit(x_label_spans, "x", vertical=False)
    y_label, y_unit = _extract_label_and_unit(y_label_spans, "y", vertical=True)

    series_out: list[dict[str, Any]] = []
    for s in sampled:
        pts = [(_eval_axis(x_fit, px), _eval_axis(y_fit, py)) for px, py in s["px_points"]]
        series_out.append({"name": s["name"], "color": s["color"], "points": pts})
    _match_legend_labels(drawings, spans, frame, series_out)

    rows: list[list[str]] = [
        [x_label, *[f"{y_label} ({s['name']})" if (len(series_out) > 1 or s["name"] != "series_1") else y_label for s in series_out]]
    ]
    max_len = max(len(s["points"]) for s in series_out)
    for row_i in range(max_len):
        x_val_str = f"{series_out[0]['points'][row_i][0]:.6g}" if row_i < len(series_out[0]["points"]) else ""
        row = [x_val_str]
        for s in series_out:
            row.append(f"{s['points'][row_i][1]:.6g}" if row_i < len(s["points"]) else "")
        rows.append(row)

    jv = None
    if x_unit.lower() in {"v", "mv"} or "volt" in x_label.lower():
        if "j" in y_label.lower() or "current" in y_label.lower() or "a/cm" in y_unit.lower() or "a/m" in y_unit.lower():
            jv = extract_jv_metrics_from_points(series_out[0]["points"], x_unit or "V", y_unit or "mA/cm²")

    table = TableNode(
        node_id=f"{region_id}_digitized",
        page=page_number,
        rows=rows,
        bbox=region_bbox,
        caption=None,
        source_backend="vector_plot_digitizer",
        confidence=round(min(x_fit[3], y_fit[3]), 4),
        header_rows=1,
        col_headers=list(rows[0]),
        metadata={
            "region_id": region_id,
            "x_scale": x_fit[0],
            "y_scale": y_fit[0],
            "x_r2": round(x_fit[3], 6),
            "y_r2": round(y_fit[3], 6),
            "jv_metrics": jv,
        },
    )
    return DigitizedPlot(
        region_id=region_id,
        page=page_number,
        bbox=region_bbox,
        x_label=x_label,
        y_label=y_label,
        x_unit=x_unit,
        y_unit=y_unit,
        x_scale=x_fit[0],
        y_scale=y_fit[0],
        x_r2=x_fit[3],
        y_r2=y_fit[3],
        series=series_out,
        table=table,
        jv_metrics=jv,
    )


def digitize_figure_region_panels(
    page: Any, region: Any, *, page_number: int
) -> list[DigitizedPlot]:
    """Digitize one or more calibrated sub-panels inside a vector ``FigureRegion``."""
    if getattr(region, "kind", "") == "raster":
        return []
    bbox = tuple(float(v) for v in region.bbox)
    if bbox[2] - bbox[0] < 40.0 or bbox[3] - bbox[1] < 40.0:
        return []

    try:
        drawings = page.get_drawings() or []
    except Exception:
        return []
    frames = _detect_candidate_frames(drawings, bbox)
    if not frames:
        return []

    try:
        from .visibility_grid import collect_spans

        page_spans = collect_spans(page, page_number)
    except Exception:
        page_spans = []

    q_spans = list(getattr(region, "quarantined_spans", None) or [])
    if not q_spans:
        q_spans = [
            sp
            for sp in page_spans
            if sp.bbox is not None
            and bbox[0] - 4 <= 0.5 * (sp.bbox[0] + sp.bbox[2]) <= bbox[2] + 4
            and bbox[1] - 4 <= 0.5 * (sp.bbox[1] + sp.bbox[3]) <= bbox[3] + 4
        ]

    panels: list[DigitizedPlot] = []
    accepted_frames: list[BBox] = []
    for frame in frames:
        if any(bbox_containment(frame, prev) >= 0.50 or bbox_containment(prev, frame) >= 0.50 for prev in accepted_frames):
            continue
        rid = region.region_id if not panels else f"{region.region_id}_p{len(panels) + 1}"
        dig = _digitize_single_frame(
            page,
            drawings,
            q_spans,
            page_spans,
            frame,
            bbox,
            rid,
            page_number=page_number,
        )
        if dig is not None:
            panels.append(dig)
            accepted_frames.append(frame)
    return panels


def digitize_figure_region(
    page: Any, region: Any, *, page_number: int
) -> DigitizedPlot | None:
    """Digitize the primary calibrated panel in one vector ``FigureRegion``."""
    panels = digitize_figure_region_panels(page, region, page_number=page_number)
    return panels[0] if panels else None


def attach_vector_plot_hypotheses(
    graph: DocumentGraph, digitized_plots: Sequence[dict[str, Any]]
) -> int:
    """Attach ``vector_plot`` ``ValueHypothesis`` candidates from digitized J-V plots."""
    from ..graph.contracts_v2 import ValueHypothesis
    from ..metrology.hypotheses import _parse_exponents, canonical_property

    jv_list = [p.get("jv_metrics") for p in digitized_plots if isinstance(p, dict) and p.get("jv_metrics")]
    if not jv_list or not graph.measurements:
        return 0
    jv = jv_list[0]
    attached = 0
    for rec in graph.measurements:
        canon = canonical_property(rec.property_name, rec.entity, rec.unit)
        cand_val: float | None = None
        if canon == "voc" and "voc" in jv:
            cand_val = float(jv["voc"]) * (1000.0 if rec.unit.strip().lower() == "mv" else 1.0)
        elif canon == "jsc" and "jsc_ma_cm2" in jv:
            u_low = rec.unit.strip().lower()
            cand_val = float(jv["jsc_a_m2"]) if u_low in {"a/m2", "a/m²"} else float(jv["jsc_ma_cm2"])
        elif canon == "fill_factor" and "fill_factor_pct" in jv:
            cand_val = float(jv["fill_factor_pct"]) / (100.0 if rec.unit.strip() != "%" else 1.0)
        elif canon == "efficiency" and "efficiency_pct" in jv:
            cand_val = float(jv["efficiency_pct"]) / (100.0 if rec.unit.strip() != "%" else 1.0)
        if cand_val is None or abs(cand_val - float(rec.value)) <= 1e-6 * max(1.0, abs(cand_val)):
            continue
        kept = [h for h in (rec.hypotheses or []) if getattr(h, "origin", "") != "vector_plot"]
        kept.append(
            ValueHypothesis(
                value=cand_val,
                unit=str(rec.unit or ""),
                si_dim=_parse_exponents(rec.unit or ""),
                origin="vector_plot",
                log_p_geo=-0.20,
                log_p_phys=0.0,
                raw_text=f"vector_plot:{cand_val:.4g} {rec.unit}".strip(),
            )
        )
        rec.hypotheses = kept
        attached += 1
    return attached


__all__ = [
    "DigitizedPlot",
    "attach_vector_plot_hypotheses",
    "digitize_figure_region",
    "digitize_figure_region_panels",
    "extract_jv_metrics_from_points",
]
