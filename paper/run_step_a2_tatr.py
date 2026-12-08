#!/usr/bin/env python3
"""Phase A2 (Comparator 2): Microsoft Table Transformer (TATR v1.1-all) on Frozen Pub-Eval (v12_pub).

Canonical born-digital PDF evaluation protocol (Smock et al., CVPR 2022 / ICDAR 2023):
  - Table detection: microsoft/table-transformer-detection (threshold=0.7) on 150-DPI page renders
  - Table structure recognition: microsoft/table-transformer-structure-recognition-v1.1-all (threshold=0.6)
  - Cell text assignment: native PDF words (PyMuPDF) assigned to (row, col) cells by max intersection,
    with span-preserved HTML (rowspan/colspan) from `table spanning cell` predictions.
  - Persistent warm single-process worker measuring init_s, per-paper elapsed_s, and OS peak RSS.
"""

from __future__ import annotations

import html as html_lib
import json
import os
import pathlib
import resource
import statistics
import subprocess
import sys
import tempfile
import time
from typing import Any

ROOT = pathlib.Path(__file__).resolve().parent.parent
PUB_DIR = ROOT / "results" / "milestone_6_4_v12_pub"
V12_DIR = ROOT / "benchmarks" / "v12_pub"
V9_DIR = ROOT / "benchmarks" / "v9_unseen"
OUT_DIR = ROOT / "experiments" / "phase_a" / "a2_comparators"
CACHE_DIR = OUT_DIR / "cache" / "tatr_v1_1"

DOCLING_PY = os.environ.get("DOCLING_PYTHON") or sys.executable
DPI = 150.0
SCALE = DPI / 72.0

sys.path[:0] = [str(ROOT), str(V9_DIR), str(ROOT / "benchmarks"), str(ROOT / "paper"), str(PUB_DIR)]


def _rss_mib() -> float:
    raw = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if sys.platform == "darwin":
        return raw / (1024.0 * 1024.0)
    return raw / 1024.0


def _resolve_pdf(paper: dict) -> pathlib.Path:
    rel = V12_DIR / "sources" / paper["pmcid"] / "article.pdf"
    if rel.exists():
        return rel
    return pathlib.Path(paper["pdf_path"])


def _nms_1d(intervals: list[tuple[float, float, float]], iou_thresh: float = 0.5) -> list[tuple[float, float]]:
    """NMS over 1D intervals (start, end, score), sorted by start."""
    ordered = sorted(intervals, key=lambda x: x[2], reverse=True)
    kept: list[tuple[float, float]] = []
    for s, e, _sc in ordered:
        if e <= s:
            continue
        overlap = False
        for ks, ke in kept:
            inter = max(0.0, min(e, ke) - max(s, ks))
            union = max(e, ke) - min(s, ks)
            if union > 0 and (inter / union) > iou_thresh:
                overlap = True
                break
        if not overlap:
            kept.append((s, e))
    kept.sort(key=lambda x: x[0])
    return kept


def _build_tatr_table_html_and_rows(
    row_boxes: list[tuple[float, float]],
    col_boxes: list[tuple[float, float]],
    header_y1: float | None,
    span_boxes: list[tuple[float, float, float, float]],
    words_in_crop: list[tuple[float, float, float, float, str]],
) -> tuple[str, list[list[str]]]:
    """Assemble span-preserved HTML and expanded row grid from TATR boxes + native words."""
    n_r = len(row_boxes)
    n_c = len(col_boxes)
    if n_r == 0 or n_c == 0:
        return "", []

    # Assign each word to the (r, c) cell with maximum intersection area
    cell_words: list[list[list[tuple[float, float, str]]]] = [[[] for _ in range(n_c)] for _ in range(n_r)]
    for wx0, wy0, wx1, wy1, txt in words_in_crop:
        best_r, best_c, best_area = -1, -1, 0.0
        for r_i, (ry0, ry1) in enumerate(row_boxes):
            iy = min(wy1, ry1) - max(wy0, ry0)
            if iy <= 0:
                continue
            for c_i, (cx0, cx1) in enumerate(col_boxes):
                ix = min(wx1, cx1) - max(wx0, cx0)
                if ix <= 0:
                    continue
                area = ix * iy
                if area > best_area:
                    best_area = area
                    best_r, best_c = r_i, c_i
        if best_r >= 0:
            cell_words[best_r][best_c].append((wy0, wx0, txt))

    raw_grid = [[""] * n_c for _ in range(n_r)]
    for r_i in range(n_r):
        for c_i in range(n_c):
            ws = sorted(cell_words[r_i][c_i], key=lambda w: (round(w[0] / 4.0), w[1]))
            raw_grid[r_i][c_i] = " ".join(w[2] for w in ws).strip()

    # Resolve spanning cells
    span_map: dict[tuple[int, int], tuple[int, int]] = {}  # (r0, c0) -> (rs, cs)
    covered: set[tuple[int, int]] = set()
    for sx0, sy0, sx1, sy1 in span_boxes:
        r_indices = [
            i for i, (ry0, ry1) in enumerate(row_boxes)
            if (min(sy1, ry1) - max(sy0, ry0)) > 0.4 * max(1.0, ry1 - ry0)
        ]
        c_indices = [
            j for j, (cx0, cx1) in enumerate(col_boxes)
            if (min(sx1, cx1) - max(sx0, cx0)) > 0.4 * max(1.0, cx1 - cx0)
        ]
        if len(r_indices) >= 1 and len(c_indices) >= 1 and (len(r_indices) > 1 or len(c_indices) > 1):
            r0, r1 = min(r_indices), max(r_indices)
            c0, c1 = min(c_indices), max(c_indices)
            coords = [(rr, cc) for rr in range(r0, r1 + 1) for cc in range(c0, c1 + 1)]
            if any(pt in covered for pt in coords):
                continue
            merged_words = []
            for rr, cc in coords:
                merged_words.extend(cell_words[rr][cc])
                covered.add((rr, cc))
            merged_words.sort(key=lambda w: (round(w[0] / 4.0), w[1]))
            merged_txt = " ".join(w[2] for w in merged_words).strip()
            span_map[(r0, c0)] = (r1 - r0 + 1, c1 - c0 + 1)
            for rr, cc in coords:
                raw_grid[rr][cc] = merged_txt

    # Emit HTML
    tr_parts = []
    for r_i in range(n_r):
        ry0, ry1 = row_boxes[r_i]
        is_hdr = (r_i == 0) or (header_y1 is not None and (ry0 + ry1) * 0.5 <= header_y1)
        tag = "th" if is_hdr else "td"
        td_parts = []
        for c_i in range(n_c):
            if (r_i, c_i) in covered and (r_i, c_i) not in span_map:
                continue
            attrs = ""
            if (r_i, c_i) in span_map:
                rs, cs = span_map[(r_i, c_i)]
                if rs > 1:
                    attrs += f' rowspan="{rs}"'
                if cs > 1:
                    attrs += f' colspan="{cs}"'
            td_parts.append(f"<{tag}{attrs}>{html_lib.escape(raw_grid[r_i][c_i])}</{tag}>")
        if td_parts:
            tr_parts.append("<tr>" + "".join(td_parts) + "</tr>")

    if not tr_parts or not any(any(c for c in r) for r in raw_grid):
        return "", []
    return "<table>" + "".join(tr_parts) + "</table>", raw_grid


def _tatr_worker(jobs_path: str, out_path: str) -> None:
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"

    import pypdfium2 as pdfium
    import torch
    from transformers import AutoImageProcessor, TableTransformerForObjectDetection

    jobs = json.loads(pathlib.Path(jobs_path).read_text(encoding="utf-8"))
    t0 = time.perf_counter()
    det_id = "microsoft/table-transformer-detection"
    tsr_id = "microsoft/table-transformer-structure-recognition-v1.1-all"
    det_proc = AutoImageProcessor.from_pretrained(det_id, local_files_only=True, size={"shortest_edge": 800, "longest_edge": 1000})
    det_model = TableTransformerForObjectDetection.from_pretrained(det_id, local_files_only=True)
    det_model.eval()
    tsr_proc = AutoImageProcessor.from_pretrained(tsr_id, local_files_only=True, size={"shortest_edge": 800, "longest_edge": 1000})
    tsr_model = TableTransformerForObjectDetection.from_pretrained(tsr_id, local_files_only=True)
    tsr_model.eval()
    init_s = time.perf_counter() - t0
    print(f"[tatr-v1.1] Loaded DET + TSR in {init_s:.2f}s (device=cpu)", file=sys.stderr, flush=True)

    results = {}
    with torch.no_grad():
        for job in jobs:
            pmc = job["pmcid"]
            cache_file = CACHE_DIR / f"{pmc}.json"
            if cache_file.is_file():
                results[pmc] = json.loads(cache_file.read_text(encoding="utf-8"))
                continue

            ts = time.perf_counter()
            pdf = pdfium.PdfDocument(job["pdf_path"])
            html_tables: list[str] = []
            row_tables: list[list[list[str]]] = []

            for p_idx in range(len(pdf)):
                page = pdf[p_idx]
                pil_img = page.render(scale=SCALE).to_pil().convert("RGB")
                w_img, h_img = pil_img.size

                # 1. Table detection
                inputs = det_proc(images=pil_img, return_tensors="pt")
                outputs = det_model(**inputs)
                target_sizes = torch.tensor([[h_img, w_img]])
                det_res = det_proc.post_process_object_detection(outputs, threshold=0.7, target_sizes=target_sizes)[0]

                boxes = det_res["boxes"].tolist()
                scores = det_res["scores"].tolist()
                labels = det_res["labels"].tolist()
                if not boxes:
                    continue

                # Sort detected tables top-to-bottom
                det_items = sorted(zip(boxes, scores, labels), key=lambda x: (x[0][1], x[0][0]))
                page_words = job["words_by_page"][p_idx]  # list of [x0, y0, x1, y1, text] in PDF pts

                for box, _sc, _lbl in det_items:
                    pad = 15.0
                    x0 = max(0.0, box[0] - pad)
                    y0 = max(0.0, box[1] - pad)
                    x1 = min(float(w_img), box[2] + pad)
                    y1 = min(float(h_img), box[3] + pad)
                    if (x1 - x0) < 30 or (y1 - y0) < 30:
                        continue
                    crop = pil_img.crop((int(x0), int(y0), int(x1), int(y1)))
                    cw, ch = crop.size
                    tsr_in = tsr_proc(images=crop, return_tensors="pt")
                    tsr_out = tsr_model(**tsr_in)
                    tsr_res = tsr_proc.post_process_object_detection(
                        tsr_out, threshold=0.6, target_sizes=torch.tensor([[ch, cw]])
                    )[0]

                    row_cands = []
                    col_cands = []
                    span_boxes = []
                    hdr_y1s = []
                    for tb, tsc, tlbl in zip(
                        tsr_res["boxes"].tolist(), tsr_res["scores"].tolist(), tsr_res["labels"].tolist()
                    ):
                        lname = tsr_model.config.id2label[int(tlbl)]
                        if lname == "table row":
                            row_cands.append((tb[1], tb[3], float(tsc)))
                        elif lname == "table column":
                            col_cands.append((tb[0], tb[2], float(tsc)))
                        elif lname == "table column header":
                            hdr_y1s.append(tb[3])
                        elif lname == "table spanning cell":
                            span_boxes.append((tb[0], tb[1], tb[2], tb[3]))

                    row_boxes = _nms_1d(row_cands, iou_thresh=0.5)
                    col_boxes = _nms_1d(col_cands, iou_thresh=0.5)
                    if len(row_boxes) < 1 or len(col_boxes) < 1:
                        continue

                    # Collect native words inside this table crop (converted to crop-local 150-DPI px)
                    words_crop = []
                    for wx0, wy0, wx1, wy1, wtxt in page_words:
                        px0, py0, px1, py1 = wx0 * SCALE, wy0 * SCALE, wx1 * SCALE, wy1 * SCALE
                        cx, cy = 0.5 * (px0 + px1), 0.5 * (py0 + py1)
                        if x0 <= cx <= x1 and y0 <= cy <= y1:
                            words_crop.append((px0 - x0, py0 - y0, px1 - x0, py1 - y0, wtxt))

                    header_y1 = max(hdr_y1s) if hdr_y1s else None
                    h_s, r_s = _build_tatr_table_html_and_rows(row_boxes, col_boxes, header_y1, span_boxes, words_crop)
                    if h_s and r_s:
                        html_tables.append(h_s)
                        row_tables.append(r_s)

            pdf.close()
            elapsed_s = time.perf_counter() - ts
            rec = {
                "status": "ok",
                "elapsed_s": round(elapsed_s, 3),
                "html_tables": html_tables,
                "row_tables": row_tables,
            }
            CACHE_DIR.mkdir(parents=True, exist_ok=True)
            cache_file.write_text(json.dumps(rec, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
            results[pmc] = rec
            print(f"[tatr-v1.1] {pmc}: {elapsed_s:.2f}s tables={len(row_tables)}", file=sys.stderr, flush=True)

    payload = {
        "init_s": round(init_s, 4),
        "peak_rss_mib": round(_rss_mib(), 2),
        "results": results,
    }
    pathlib.Path(out_path).write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")


def main() -> None:
    if len(sys.argv) == 4 and sys.argv[1] == "--worker-tatr":
        _tatr_worker(sys.argv[2], sys.argv[3])
        return

    import pymupdf
    import score as scoring
    import posthoc_sensitivity as phs
    import compute_ijdar_stats_and_grits as grits_mod
    from superextract.graph.adapters import _parse_html_table

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    manifest = json.loads((V12_DIR / "manifest.json").read_text(encoding="utf-8"))["papers"]
    gold = json.loads((V12_DIR / "gold.json").read_text(encoding="utf-8"))
    bc_v12 = json.loads((PUB_DIR / "baselines_comparison.json").read_text(encoding="utf-8"))
    grits_v12 = json.loads((PUB_DIR / "ijdar_stats_and_grits.json").read_text(encoding="utf-8"))

    # Pre-extract native PDF words via PyMuPDF
    jobs = []
    for p in manifest:
        pmc = p["pmcid"]
        pdf_path = _resolve_pdf(p)
        words_by_page = []
        with pymupdf.open(str(pdf_path)) as doc:
            for pg in doc:
                ws = [[round(w[0], 2), round(w[1], 2), round(w[2], 2), round(w[3], 2), str(w[4])] for w in pg.get_text("words")]
                words_by_page.append(ws)
        jobs.append({"pmcid": pmc, "pdf_path": str(pdf_path), "words_by_page": words_by_page})

    env = os.environ.copy()
    env["HF_HUB_OFFLINE"] = "1"
    env["TRANSFORMERS_OFFLINE"] = "1"
    with tempfile.TemporaryDirectory(prefix="phase_a2_tatr_") as tmp_s:
        tmp_dir = pathlib.Path(tmp_s)
        jobs_file = tmp_dir / "tatr_jobs.json"
        out_file = tmp_dir / "tatr_out.json"
        jobs_file.write_text(json.dumps(jobs), encoding="utf-8")
        subprocess.run(
            [DOCLING_PY, str(pathlib.Path(__file__).resolve()), "--worker-tatr", str(jobs_file), str(out_file)],
            check=True,
            env=env,
        )
        worker_out = json.loads(out_file.read_text(encoding="utf-8"))

    papers = [p["pmcid"] for p in manifest]
    per_paper: dict[str, dict[str, Any]] = {}
    ok_count = 0
    for p in manifest:
        pmc = p["pmcid"]
        rec = worker_out["results"][pmc]
        truth = gold[pmc]
        gh = [t["html"] for t in truth["tables"]]
        gr = [_parse_html_table(h)[0] for h in gh]
        gg = []
        for t in truth["tables"]:
            h = t.get("html") or ""
            g = grits_mod.html_to_grid(h) if (h and "<tr" in h.lower()) else grits_mod.rows_to_grid(t.get("rows") or [])
            if g[0]:
                gg.append(g)

        if rec["status"] == "ok":
            ok_count += 1
            tf1 = scoring.table_structural_f1(rec["row_tables"], gr)["f1"]
            teds = scoring.tables_macro_html_teds(rec["html_tables"], gh)
            pf1 = phs.macro_pos_table_f1(rec["row_tables"], gr)
            pg = [g for h in rec["html_tables"] if (g := grits_mod.html_to_grid(h))[0]]
            gtop, gcon = grits_mod.score_paper_grits(pg, gg)
        else:
            tf1 = teds = pf1 = gtop = gcon = 0.0

        per_paper[pmc] = {
            "status": rec["status"],
            "family": p["family"],
            "elapsed_s": rec["elapsed_s"],
            "n_tables": len(rec["row_tables"]),
            "table_f1": round(tf1, 4),
            "html_teds": round(teds, 4),
            "pos_f1": round(pf1, 4),
            "grits_top": round(gtop, 4),
            "grits_con": round(gcon, 4),
        }

    # Paired comparisons against frozen Apex M6.4
    apex_tf1 = [bc_v12["per_extractor"]["superextract_apex_m6_4"][pmc]["table_f1"] for pmc in papers]
    apex_teds = [bc_v12["per_extractor"]["superextract_apex_m6_4"][pmc]["html_teds"] for pmc in papers]
    apex_gtop = [grits_v12["grits_per_paper"]["superextract_apex_m6_4"][pmc]["grits_top"] for pmc in papers]
    apex_gcon = [grits_v12["grits_per_paper"]["superextract_apex_m6_4"][pmc]["grits_con"] for pmc in papers]
    apex_pos = []
    for pmc in papers:
        g_apex = json.loads((PUB_DIR / "raw" / pmc / "m6_4_on.json").read_text(encoding="utf-8"))["graph"]
        gr = [_parse_html_table(t["html"])[0] for t in gold[pmc]["tables"]]
        apex_pos.append(phs.macro_pos_table_f1(scoring.apex_records(g_apex)["rows"], gr))

    t_tf1 = [per_paper[pmc]["table_f1"] for pmc in papers]
    t_teds = [per_paper[pmc]["html_teds"] for pmc in papers]
    t_pos = [per_paper[pmc]["pos_f1"] for pmc in papers]
    t_gtop = [per_paper[pmc]["grits_top"] for pmc in papers]
    t_gcon = [per_paper[pmc]["grits_con"] for pmc in papers]

    paired_apex_minus_tatr = {}
    for mname, xa, xb in (
        ("table_f1", apex_tf1, t_tf1),
        ("html_teds", apex_teds, t_teds),
        ("pos_f1", apex_pos, t_pos),
        ("grits_top", apex_gtop, t_gtop),
        ("grits_con", apex_gcon, t_gcon),
    ):
        paired_apex_minus_tatr[mname] = {
            **grits_mod.paired_bootstrap_ci(xa, xb, n_boot=10000, seed=42),
            **grits_mod.wilcoxon_signed_rank(xa, xb),
        }

    times = [per_paper[pmc]["elapsed_s"] for pmc in papers]
    summary = {
        "system": "tatr_v1_1_all_native_words",
        "models": [
            "microsoft/table-transformer-detection",
            "microsoft/table-transformer-structure-recognition-v1.1-all",
        ],
        "hardware": "Apple M1 (8 GB RAM), PyTorch CPU (persistent warm daemon)",
        "n_papers": len(papers),
        "n_ok": ok_count,
        "crash_timeout_rate": round(1.0 - ok_count / len(papers), 4),
        "init_s": worker_out["init_s"],
        "total_warm_s": round(sum(times), 2),
        "median_s": round(statistics.median(times), 2),
        "p95_s": round(sorted(times)[int(round(0.95 * (len(times) - 1)))], 2),
        "peak_rss_mib": worker_out["peak_rss_mib"],
        "table_f1": round(statistics.mean(t_tf1), 4),
        "html_teds": round(statistics.mean(t_teds), 4),
        "pos_f1": round(statistics.mean(t_pos), 4),
        "grits_top": round(statistics.mean(t_gtop), 4),
        "grits_con": round(statistics.mean(t_gcon), 4),
        "paired_apex_minus_tatr": paired_apex_minus_tatr,
        "per_paper": per_paper,
    }
    out_json = OUT_DIR / "tatr_v1_1_results.json"
    out_json.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"\nSaved {out_json}", flush=True)
    print(
        f"TATR v1.1 Summary ({ok_count}/27 ok): Table F1={summary['table_f1']:.4f}, "
        f"HTML TEDS={summary['html_teds']:.4f}, Pos-F1={summary['pos_f1']:.4f}, "
        f"GriTS_Top={summary['grits_top']:.4f}, GriTS_Con={summary['grits_con']:.4f}, "
        f"Warm Total={summary['total_warm_s']:.1f}s (+{summary['init_s']:.1f}s init), Peak RSS={summary['peak_rss_mib']:.1f} MiB",
        flush=True,
    )


if __name__ == "__main__":
    main()
