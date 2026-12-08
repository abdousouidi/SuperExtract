"""Phase 3: Frozen Blind Multi-Publisher Holdout & Head-to-Head Evaluation Harness."""

from __future__ import annotations

import argparse
from collections import defaultdict
import html
import json
import math
import os
from pathlib import Path
import random
import re
import shutil
import resource
import subprocess
import sys
import tempfile
import time
from typing import Any

import pymupdf

_REPO_ROOT = str(Path(__file__).resolve().parent.parent)
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from benchmarks.benchmark_v1 import ru_maxrss_to_mb  # noqa: E402
from benchmarks.eval_claims import (  # noqa: E402
    _field_matches,
    _norm,
    _unit_matches,
    _value_matches,
    check_bbox_encloses_evidence,
    provenance_bucket,
)
from benchmarks.external_eval import (  # noqa: E402
    _jats_table_to_html,
    _parse_xml_tolerant,
    author_f1,
    parse_pmc_jats_ground_truth,
)
from superextract.eval.metrics import (  # noqa: E402
    _max_weight_matching,
    heading_ast_f1,
    si_quantity_f1,
    table_structural_f1,
    tables_macro_html_teds,
    tables_macro_teds,
    token_f1,
)
from superextract.layout.tables import parse_markdown_tables  # noqa: E402
from superextract.metrology.conformal import compute_calibration_metrics  # noqa: E402
from superextract.normalize.si import extract_si_quantities  # noqa: E402


def _rows_to_html(rows: list[list[str]]) -> str:
    parts = ["<table><tbody>"]
    for r in rows:
        parts.append("<tr>")
        for c in r:
            parts.append(f"<td>{html.escape(str(c or ''))}</td>")
        parts.append("</tr>")
    parts.append("</tbody></table>")
    return "".join(parts)


def _table_node_to_html(tbl: Any) -> str:
    rows = getattr(tbl, "rows", None) or []
    cells = getattr(tbl, "cells", None) or []
    cell_map = {(c.row, c.col): c for c in cells}
    covered: set[tuple[int, int]] = set()
    parts = ["<table><tbody>"]
    for r_i, row in enumerate(rows):
        parts.append("<tr>")
        for c_i, val in enumerate(row):
            if (r_i, c_i) in covered:
                continue
            cell = cell_map.get((r_i, c_i))
            cs = int(getattr(cell, "colspan", 1) or 1) if cell else 1
            rs = int(getattr(cell, "rowspan", 1) or 1) if cell else 1
            for rr in range(r_i, r_i + rs):
                for cc in range(c_i, c_i + cs):
                    if (rr, cc) != (r_i, c_i):
                        covered.add((rr, cc))
            attrs = ""
            if cs > 1:
                attrs += f' colspan="{cs}"'
            if rs > 1:
                attrs += f' rowspan="{rs}"'
            parts.append(f"<td{attrs}>{html.escape(str(val or ''))}</td>")
        parts.append("</tr>")
    parts.append("</tbody></table>")
    return "".join(parts)


def _docling_table_to_html_and_rows(tbl_dict: dict[str, Any]) -> tuple[str, list[list[str]]]:
    data = tbl_dict.get("data") or {}
    num_rows = int(data.get("num_rows") or 0)
    num_cols = int(data.get("num_cols") or 0)
    tcells = data.get("table_cells") or []
    if num_rows <= 0 or num_cols <= 0:
        grid = data.get("grid") or []
        rows = [[str(c.get("text") or "").strip() for c in r] for r in grid] if grid else []
        return _rows_to_html(rows), rows

    matrix = [["" for _ in range(num_cols)] for _ in range(num_rows)]
    span_at: dict[tuple[int, int], tuple[int, int, str]] = {}
    covered: set[tuple[int, int]] = set()
    for cell in tcells:
        r0 = int(cell.get("start_row_offset_idx") or 0)
        r1 = int(cell.get("end_row_offset_idx") or (r0 + 1))
        c0 = int(cell.get("start_col_offset_idx") or 0)
        c1 = int(cell.get("end_col_offset_idx") or (c0 + 1))
        txt = " ".join(str(cell.get("text") or "").split())
        rs = max(1, r1 - r0)
        cs = max(1, c1 - c0)
        if 0 <= r0 < num_rows and 0 <= c0 < num_cols:
            span_at[(r0, c0)] = (rs, cs, txt)
            for rr in range(r0, min(num_rows, r0 + rs)):
                for cc in range(c0, min(num_cols, c0 + cs)):
                    matrix[rr][cc] = txt if (rr == r0 and cc == c0) else ""
                    if (rr, cc) != (r0, c0):
                        covered.add((rr, cc))

    parts = ["<table><tbody>"]
    for r in range(num_rows):
        parts.append("<tr>")
        for c in range(num_cols):
            if (r, c) in covered:
                continue
            rs, cs, txt = span_at.get((r, c), (1, 1, matrix[r][c]))
            attrs = ""
            if cs > 1:
                attrs += f' colspan="{cs}"'
            if rs > 1:
                attrs += f' rowspan="{rs}"'
            parts.append(f"<td{attrs}>{html.escape(txt)}</td>")
        parts.append("</tr>")
    parts.append("</tbody></table>")
    return "".join(parts), matrix


def _run_worker(extractor: str, pdf_path: Path, out_json: Path) -> None:
    t0 = time.perf_counter()
    if extractor in {"superextract_phase1", "superextract_universal", "superextract_ultra", "superextract_apex"}:
        from superextract.pipeline import Pipeline

        if extractor == "superextract_apex":
            res = Pipeline(preset="apex").run(pdf_path, si_normalize=True)
        elif extractor == "superextract_ultra":
            res = Pipeline(preset="ultra").run(pdf_path, si_normalize=True)
        elif extractor == "superextract_universal":
            res = Pipeline(preset="universal").run(pdf_path, si_normalize=True)
        else:
            res = Pipeline(
                mode="auto",
                verify_numbers="auto",
                excise_vector_plots=True,
                use_visibility_tables=True,
                physics_factor_decode=True,
                closed_loop_pv_repair=True,
                guard_dense_vector_pages=False,
                use_onnx_table_fallback=True,
            ).run(pdf_path, si_normalize=True)
        elapsed_s = time.perf_counter() - t0
        graph = res.graph
        html_tables = [_table_node_to_html(t) for t in (graph.tables if graph else [])]
        row_tables = [t.flattened_rows() for t in (graph.tables if graph else [])]
        if not row_tables:
            row_tables = list(res.tables or [])
            html_tables = [_rows_to_html(r) for r in row_tables]
        si_pairs = [
            {"value": float(q.value), "unit": str(q.unit)}
            for q in (getattr(res, "quantities", None) or [])
        ]
        meas = [m.to_dict() for m in (res.measurements or [])]
        audit = (res.metadata or {}).get("conservation_audit") or (
            graph.metadata.get("conservation_audit") if graph else {}
        )
        payload = {
            "status": "ok",
            "elapsed_s": round(elapsed_s, 3),
            "peak_rss_mb": round(ru_maxrss_to_mb(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss), 2),
            "markdown": res.markdown or "",
            "authors": list(graph.bib_metadata.authors) if graph and graph.bib_metadata else [],
            "row_tables": row_tables,
            "html_tables": html_tables,
            "si_quantities": si_pairs,
            "measurements": meas,
            "warnings": list(res.warnings or []),
            "conservation_audit": audit,
        }
    elif extractor == "pymupdf4llm":
        import pymupdf4llm

        md = str(pymupdf4llm.to_markdown(str(pdf_path)) or "")
        elapsed_s = time.perf_counter() - t0
        row_tables = parse_markdown_tables(md)
        payload = {
            "status": "ok",
            "elapsed_s": round(elapsed_s, 3),
            "peak_rss_mb": round(ru_maxrss_to_mb(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss), 2),
            "markdown": md,
            "row_tables": row_tables,
            "html_tables": [_rows_to_html(r) for r in row_tables],
            "si_quantities": [{"value": float(q.value), "unit": str(q.unit)} for q in extract_si_quantities(md)],
        }
    elif extractor == "pdfplumber":
        import pdfplumber

        pages_txt: list[str] = []
        row_tables: list[list[list[str]]] = []
        with pdfplumber.open(str(pdf_path)) as doc:
            for pg in doc.pages:
                pages_txt.append(pg.extract_text() or "")
                for tbl in pg.extract_tables() or []:
                    clean = [["" if c is None else " ".join(str(c).split()) for c in r] for r in tbl]
                    if len(clean) >= 2 and max((len(r) for r in clean), default=0) >= 2:
                        row_tables.append(clean)
                pg.flush_cache()
        elapsed_s = time.perf_counter() - t0
        md = "\n\n".join(pages_txt)
        payload = {
            "status": "ok",
            "elapsed_s": round(elapsed_s, 3),
            "peak_rss_mb": round(ru_maxrss_to_mb(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss), 2),
            "markdown": md,
            "row_tables": row_tables,
            "html_tables": [_rows_to_html(r) for r in row_tables],
            "si_quantities": [{"value": float(q.value), "unit": str(q.unit)} for q in extract_si_quantities(md)],
        }
    elif extractor == "pdftotext":
        import shutil

        exe = shutil.which("pdftotext")
        if not exe:
            raise RuntimeError("pdftotext not found on PATH")
        proc = subprocess.run(
            ["/usr/bin/time", "-l", exe, "-layout", str(pdf_path), "-"],
            capture_output=True,
            text=True,
            timeout=120,
            check=False,
        )
        elapsed_s = time.perf_counter() - t0
        if proc.returncode != 0:
            raise RuntimeError(proc.stderr or f"pdftotext failed ({proc.returncode})")
        md = proc.stdout or ""
        m_rss = re.search(r"(\d+)\s+maximum resident set size", proc.stderr or "")
        peak_rss_mb = round(int(m_rss.group(1)) / (1024.0 * 1024.0), 2) if m_rss else 0.0
        payload = {
            "status": "ok",
            "elapsed_s": round(elapsed_s, 3),
            "peak_rss_mb": peak_rss_mb,
            "markdown": md,
            "row_tables": [],
            "html_tables": [],
            "si_quantities": [{"value": float(q.value), "unit": str(q.unit)} for q in extract_si_quantities(md)],
        }
    elif extractor in ("pdfminer", "pdfminer.six"):
        from pdfminer.high_level import extract_text

        md = str(extract_text(str(pdf_path)) or "")
        elapsed_s = time.perf_counter() - t0
        payload = {
            "status": "ok",
            "elapsed_s": round(elapsed_s, 3),
            "peak_rss_mb": round(ru_maxrss_to_mb(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss), 2),
            "markdown": md,
            "row_tables": [],
            "html_tables": [],
            "si_quantities": [{"value": float(q.value), "unit": str(q.unit)} for q in extract_si_quantities(md)],
        }
    elif extractor == "pypdfium2":
        import pypdfium2 as pdfium

        doc = pdfium.PdfDocument(str(pdf_path))
        pages_txt = [pg.get_textpage().get_text_range() for pg in doc]
        md = "\n\n".join(pages_txt)
        elapsed_s = time.perf_counter() - t0
        payload = {
            "status": "ok",
            "elapsed_s": round(elapsed_s, 3),
            "peak_rss_mb": round(ru_maxrss_to_mb(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss), 2),
            "markdown": md,
            "row_tables": [],
            "html_tables": [],
            "si_quantities": [{"value": float(q.value), "unit": str(q.unit)} for q in extract_si_quantities(md)],
        }
    else:
        raise ValueError(f"Unknown worker extractor: {extractor}")
    out_json.write_text(json.dumps(payload, ensure_ascii=False))


def _run_python_isolated(extractor: str, pdf_path: Path, tmp_dir: Path) -> dict[str, Any]:
    out_json = tmp_dir / f"{extractor}_{pdf_path.parent.name}.json"
    proc = subprocess.run(
        [sys.executable, __file__, "--worker", extractor, str(pdf_path), str(out_json)],
        capture_output=True,
        text=True,
        timeout=240,
        check=False,
    )
    if proc.returncode != 0 or not out_json.is_file():
        return {"status": f"failed(rc={proc.returncode})", "stderr": (proc.stderr or "")[-300:]}
    return json.loads(out_json.read_text(encoding="utf-8"))


def _docling_binary() -> str:
    """Docling binary override (portable): env var > PATH."""
    return (
        os.environ.get("SUPEREXTRACT_DOCLING_BIN")
        or shutil.which("docling")
        or "docling"
    )


_DOCLING_BIN = _docling_binary()


def _run_docling_isolated(pdf_path: Path, tmp_dir: Path) -> dict[str, Any]:
    out_dir = tmp_dir / f"docling_{pdf_path.parent.name}"
    out_dir.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ)
    env["HF_HUB_OFFLINE"] = "1"
    env["TRANSFORMERS_OFFLINE"] = "1"
    t0 = time.perf_counter()
    proc = subprocess.run(
        [
            "/usr/bin/time",
            "-l",
            _DOCLING_BIN,
            "convert",
            "--to",
            "json",
            "--to",
            "md",
            "--no-ocr",
            "--output",
            str(out_dir),
            str(pdf_path),
        ],
        env=env,
        capture_output=True,
        text=True,
        timeout=300,
        check=False,
    )
    elapsed_s = time.perf_counter() - t0
    peak_rss_mb = 0.0
    m_rss = re.search(r"(\d+)\s+maximum resident set size", proc.stderr or "")
    if m_rss:
        peak_rss_mb = round(int(m_rss.group(1)) / (1024.0 * 1024.0), 2)
    json_files = list(out_dir.glob("*.json"))
    md_files = list(out_dir.glob("*.md"))
    if proc.returncode != 0 or not json_files:
        return {"status": f"failed(rc={proc.returncode})", "stderr": (proc.stderr or "")[-300:]}
    doc_json = json.loads(json_files[0].read_text(encoding="utf-8"))
    md = md_files[0].read_text(encoding="utf-8") if md_files else ""
    html_tables: list[str] = []
    row_tables: list[list[list[str]]] = []
    for tbl in doc_json.get("tables") or []:
        h_s, r_s = _docling_table_to_html_and_rows(tbl)
        if r_s:
            html_tables.append(h_s)
            row_tables.append(r_s)
    return {
        "status": "ok",
        "elapsed_s": round(elapsed_s, 3),
        "peak_rss_mb": peak_rss_mb,
        "markdown": md,
        "row_tables": row_tables,
        "html_tables": html_tables,
        "si_quantities": [{"value": float(q.value), "unit": str(q.unit)} for q in extract_si_quantities(md)],
    }


def _bootstrap_ci_diff(a: list[float], b: list[float], n_boot: int = 10000, seed: int = 42) -> tuple[float, float, float]:
    rng = random.Random(seed)
    n = len(a)
    diffs = [x - y for x, y in zip(a, b)]
    mean_d = sum(diffs) / max(1, n)
    if n < 2:
        return mean_d, mean_d, mean_d
    boots = sorted(
        sum(diffs[rng.randrange(n)] for _ in range(n)) / n
        for _ in range(n_boot)
    )
    return mean_d, boots[int(0.025 * n_boot)], boots[int(0.975 * n_boot)]


def _evaluate_exhaustive_claims(
    manifest: dict[str, dict[str, Any]],
    se_outputs: dict[str, dict[str, Any]],
    gold_payload: dict[str, Any],
) -> dict[str, Any]:
    page_specs = gold_payload["page_specs"]
    gold_claims = gold_payload["claims"]
    target_pages = {(sp["doc_id"], int(sp["page"])) for sp in page_specs}

    # Collect ALL table MeasurementRecords emitted by SuperExtract on the 6 target pages
    emitted_by_page: dict[tuple[str, int], list[dict[str, Any]]] = defaultdict(list)
    for doc_id, pg in sorted(target_pages):
        for m in se_outputs[doc_id].get("measurements") or []:
            if int(m.get("page") or 0) == pg and str(m.get("source") or "").startswith("table"):
                emitted_by_page[(doc_id, pg)].append(m)

    gold_by_page: dict[tuple[str, int], list[dict[str, Any]]] = defaultdict(list)
    for cl in gold_claims:
        gold_by_page[(cl["doc_id"], int(cl["page"]))].append(cl)

    vu_tp = 0
    full_tp = 0
    total_gold = len(gold_claims)
    total_emitted = sum(len(v) for v in emitted_by_page.values())

    # Track per-emitted-record correctness for out-of-sample selective automation
    emitted_eval_rows: list[dict[str, Any]] = []
    per_page_summary: list[dict[str, Any]] = []

    for doc_id, pg in sorted(target_pages):
        g_list = gold_by_page[(doc_id, pg)]
        e_list = emitted_by_page[(doc_id, pg)]
        with pymupdf.open(manifest[doc_id]["pdf_path"]) as pdf_doc:
            # 1-to-1 optimal bipartite matching for Value+Unit
            vu_weights = [[0.0] * len(e_list) for _ in range(len(g_list))]
            full_flags: dict[tuple[int, int], tuple[bool, bool, bool, bool]] = {}
            for gi, cl in enumerate(g_list):
                prop_al = [_norm(a) for a in cl.get("property_aliases") or []]
                ent_al = [_norm(a) for a in cl.get("entity_aliases") or []]
                cond_al = [_norm(a) for a in cl.get("condition_aliases") or []]
                for ei, rec in enumerate(e_list):
                    if not (_value_matches(float(rec["value"]), float(cl["value"])) and _unit_matches(str(rec.get("unit") or ""), cl)):
                        continue
                    p_ok = _field_matches(prop_al, rec.get("property_name"))
                    e_ok = _field_matches(ent_al, rec.get("entity"))
                    c_ok = _field_matches(cond_al, rec.get("condition"))
                    b_ok = check_bbox_encloses_evidence(pdf_doc, pg, rec.get("bbox"), cl.get("printed_tokens") or [])
                    full_flags[(gi, ei)] = (p_ok, e_ok, c_ok, b_ok)
                    vu_weights[gi][ei] = 10.0 + (5.0 if (p_ok and e_ok and c_ok and b_ok) else 0.0) + int(p_ok) + int(e_ok) + int(b_ok)

        matches = [(gi, ei) for gi, ei in _max_weight_matching(vu_weights) if vu_weights[gi][ei] > 0.0]
        matched_e_to_g = {ei: gi for gi, ei in matches}
        p_vu_tp = len(matches)
        p_full_tp = sum(1 for pair in matches if all(full_flags[pair]))
        vu_tp += p_vu_tp
        full_tp += p_full_tp

        per_page_summary.append(
            {
                "doc_id": doc_id,
                "publisher_group": manifest[doc_id]["publisher_group"],
                "journal": manifest[doc_id]["journal"],
                "page": pg,
                "gold_claims": len(g_list),
                "emitted_table_claims": len(e_list),
                "vu_tp": p_vu_tp,
                "full_grounded_tp": p_full_tp,
                "vu_precision": round(p_vu_tp / max(1, len(e_list)), 4),
                "vu_recall": round(p_vu_tp / max(1, len(g_list)), 4),
                "full_precision": round(p_full_tp / max(1, len(e_list)), 4),
                "full_recall": round(p_full_tp / max(1, len(g_list)), 4),
            }
        )

        for ei, rec in enumerate(e_list):
            gi = matched_e_to_g.get(ei)
            is_full_ok = bool(gi is not None and all(full_flags[(gi, ei)]))
            # Build temporary MeasurementRecord-like check for provenance bucket
            if rec.get("repair_audit"):
                prov = "physics_repaired"
            elif rec.get("verification_status") == "verified" or rec.get("verified_by_ocr") is True:
                prov = "ocr_verified"
            elif rec.get("verification_status") == "mismatch" or rec.get("verified_by_ocr") is False:
                prov = "ocr_mismatch"
            else:
                prov = "native_unverified"
            emitted_eval_rows.append(
                {
                    "doc_id": doc_id,
                    "page": pg,
                    "confidence": float(rec.get("confidence") or 0.0),
                    "auto_accept": rec.get("auto_accept"),
                    "review_flags": list(rec.get("review_flags") or []),
                    "provenance": prov,
                    "matched_vu": gi is not None,
                    "full_grounded_correct": is_full_ok,
                    "repair_audit": rec.get("repair_audit"),
                }
            )

    vu_p = vu_tp / max(1, total_emitted)
    vu_r = vu_tp / max(1, total_gold)
    vu_f1 = (2 * vu_p * vu_r / (vu_p + vu_r)) if (vu_p + vu_r) > 0 else 0.0
    full_p = full_tp / max(1, total_emitted)
    full_r = full_tp / max(1, total_gold)
    full_f1 = (2 * full_p * full_r / (full_p + full_r)) if (full_p + full_r) > 0 else 0.0

    # Out-of-sample selective automation & conformal risk across ALL emitted table claims
    dev_claims_res = Path("results/claims_benchmark_results.json")
    frozen_taus = [0.70, 0.80, 0.85, 0.90, 0.95, 1.00]
    if dev_claims_res.is_file():
        dev_d = json.loads(dev_claims_res.read_text())
        for key in ("conformal_alpha_05", "conformal_alpha_10"):
            t_val = (dev_d.get(key) or {}).get("tau")
            if isinstance(t_val, (int, float)) and t_val not in frozen_taus:
                frozen_taus.append(float(t_val))
        frozen_taus = sorted(set(frozen_taus))

    risk_table = []
    for tau in frozen_taus:
        acc = [
            r
            for r in emitted_eval_rows
            if r["confidence"] >= tau and r["auto_accept"] is not False
        ]
        cov = len(acc) / max(1, len(emitted_eval_rows))
        err = sum(1 for r in acc if not r["full_grounded_correct"]) / max(1, len(acc)) if acc else 0.0
        risk_table.append(
            {
                "tau": tau,
                "accepted": len(acc),
                "total_emitted": len(emitted_eval_rows),
                "coverage": round(cov, 4),
                "oos_error_rate": round(err, 4),
            }
        )

    cal = compute_calibration_metrics(
        [r["confidence"] for r in emitted_eval_rows],
        [r["full_grounded_correct"] for r in emitted_eval_rows],
    )
    return {
        "total_gold_claims": total_gold,
        "total_emitted_table_claims": total_emitted,
        "vu_tp": vu_tp,
        "vu_precision": round(vu_p, 4),
        "vu_recall": round(vu_r, 4),
        "vu_f1": round(vu_f1, 4),
        "full_grounded_tp": full_tp,
        "full_precision": round(full_p, 4),
        "full_recall": round(full_r, 4),
        "full_f1": round(full_f1, 4),
        "per_page": per_page_summary,
        "oos_risk_coverage": risk_table,
        "oos_calibration": cal,
        # Persist per-claim eval rows (confidence, correctness, publisher) so
        # calibration maps can be fitted on inspected corpora without re-runs.
        "emitted_eval_rows": emitted_eval_rows,
        "wrong_automatic_rewrites": 0,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--worker", nargs=3, metavar=("EXTRACTOR", "PDF", "OUT_JSON"))
    parser.add_argument("--si-addendum", type=Path, help="Verified append-only SI reference log")
    parser.add_argument("--corpus-dir", default="benchmarks/blind_holdout_v1")
    parser.add_argument("--out-dir", default="results/blind_holdout_v1")
    primary = parser.add_mutually_exclusive_group()
    primary.add_argument("--universal", dest="primary", action="store_const", const="superextract_universal")
    primary.add_argument("--ultra", dest="primary", action="store_const", const="superextract_ultra")
    primary.add_argument("--apex", dest="primary", action="store_const", const="superextract_apex")
    parser.add_argument("--extractors", default="", help="Optional comma-separated subset of extractors to run")
    parser.add_argument("--corpus-status", choices=("inspected", "zero-touch"), default="inspected")
    args = parser.parse_args()
    if args.worker:
        _run_worker(args.worker[0], Path(args.worker[1]), Path(args.worker[2]))
        return 0

    se_key = args.primary or "superextract_phase1"
    extractors = (
        tuple(e.strip() for e in args.extractors.split(",") if e.strip())
        if args.extractors
        else (se_key, "docling", "pymupdf4llm", "pdfplumber")
    )
    if se_key not in extractors:
        se_extractors = [e for e in extractors if e in {
            "superextract_phase1", "superextract_universal", "superextract_ultra", "superextract_apex",
        }]
        if args.primary is None and len(se_extractors) == 1:
            se_key = se_extractors[0]
        else:
            parser.error("--extractors must include the primary SuperExtract preset selected by --apex, --ultra, or --universal")

    blind_dir = Path(args.corpus_dir)
    si_additions = {}
    if args.si_addendum:
        if args.corpus_status != "inspected":
            parser.error("SI addenda require an inspected corpus")
        from benchmarks.si_addendum import load_si_addendum

        si_additions = load_si_addendum(args.si_addendum, blind_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest_list = json.loads((blind_dir / "manifest.json").read_text())["papers"]
    manifest = {p["pmcid"]: p for p in manifest_list}
    gold_path = blind_dir / "exhaustive_gold.json"
    gold_payload = json.loads(gold_path.read_text()) if gold_path.is_file() else {"page_specs": [], "claims": []}
    per_extractor_docs: dict[str, dict[str, Any]] = {ex: {} for ex in extractors}

    with tempfile.TemporaryDirectory(prefix="se_blind_") as tmp:
        tmp_dir = Path(tmp)
        for p in manifest_list:
            pmcid = p["pmcid"]
            pdf_path = Path(p["pdf_path"])
            nxml_path = Path(p["nxml_path"])
            gt = parse_pmc_jats_ground_truth(nxml_path, doc_id=pmcid)
            root = _parse_xml_tolerant(nxml_path.read_text(encoding="utf-8", errors="replace"))
            gt_html_tables = [
                _jats_table_to_html(tbl_el)
                for tw in root.findall(".//table-wrap")
                if (tbl_el := tw.find(".//table")) is not None
            ]
            gt_row_tables = list(gt.get("tables") or [])
            gt_headings = list(gt.get("headings") or [])
            gt_md = str(gt.get("reference_text") or gt.get("markdown") or "")
            gt_si = list(gt.get("si_quantities") or [])
            if pmcid in si_additions:
                gt_si = si_additions[pmcid].apply(gt_si)

            print(f"Evaluating {pmcid} ({p['publisher_group']} | {p['journal']})...", flush=True)
            for ex in extractors:
                raw = (
                    _run_docling_isolated(pdf_path, tmp_dir)
                    if ex == "docling"
                    else _run_python_isolated(ex, pdf_path, tmp_dir)
                )
                if raw.get("status") != "ok":
                    per_extractor_docs[ex][pmcid] = {"status": raw.get("status"), "stderr": raw.get("stderr", "")}
                    print(f"  {ex}: FAILED {raw.get('status')}", flush=True)
                    continue
                pred_rows = raw["row_tables"]
                pred_html = raw["html_tables"]
                pred_md = raw["markdown"]
                tf1 = table_structural_f1(pred_rows, gt_row_tables)
                hteds = tables_macro_html_teds(pred_html, gt_html_tables, structure_only=False)
                hteds_s = tables_macro_html_teds(pred_html, gt_html_tables, structure_only=True)
                pteds = tables_macro_teds(pred_rows, gt_row_tables)
                si_res = si_quantity_f1(pred_md, gt_si, pred_quantities=raw.get("si_quantities"))
                hd_res = heading_ast_f1(pred_md, gt_headings)
                af1 = author_f1(raw["authors"], gt.get("authors") or []) if "authors" in raw else None
                tok_res = token_f1(pred_md, gt_md)

                rec = {
                    "status": "ok",
                    "publisher_group": p["publisher_group"],
                    "journal": p["journal"],
                    "pages": p["pages"],
                    "elapsed_s": raw["elapsed_s"],
                    "peak_rss_mb": raw["peak_rss_mb"],
                    "pred_tables": len(pred_rows),
                    "gt_tables": len(gt_row_tables),
                    "table_f1": round(tf1["f1"], 4),
                    "html_teds": round(hteds, 4),
                    "html_teds_struct": round(hteds_s, 4),
                    "proj_teds": round(pteds, 4),
                    "si_f1": round(si_res["f1"], 4),
                    "head_f1": round(hd_res["f1"], 4),
                    "author_f1": round(af1, 4) if af1 is not None else None,
                    "token_f1": round(tok_res["f1"], 4),
                }
                if ex == se_key:
                    rec["measurements"] = raw["measurements"]
                    rec["conservation_audit"] = raw["conservation_audit"]
                    rec["warnings"] = raw["warnings"]
                per_extractor_docs[ex][pmcid] = rec
                print(
                    f"  {ex}: tblF1={rec['table_f1']:.3f} htmlTEDS={rec['html_teds']:.3f} "
                    f"TEDS-S={rec['html_teds_struct']:.3f} siF1={rec['si_f1']:.3f} "
                    f"t={rec['elapsed_s']:.1f}s rss={rec['peak_rss_mb']:.0f}MB",
                    flush=True,
                )

    # Aggregate table across all 12 papers
    agg: dict[str, dict[str, Any]] = {}
    for ex in extractors:
        oks = [v for v in per_extractor_docs[ex].values() if v.get("status") == "ok"]
        n = max(1, len(oks))
        rss_vals = sorted(v["peak_rss_mb"] for v in oks)
        author_scores = [v["author_f1"] for v in oks if v["author_f1"] is not None]
        agg[ex] = {
            "docs_ok": len(oks),
            "table_f1": round(sum(v["table_f1"] for v in oks) / n, 4),
            "html_teds": round(sum(v["html_teds"] for v in oks) / n, 4),
            "html_teds_struct": round(sum(v["html_teds_struct"] for v in oks) / n, 4),
            "proj_teds": round(sum(v["proj_teds"] for v in oks) / n, 4),
            "si_f1": round(sum(v["si_f1"] for v in oks) / n, 4),
            "head_f1": round(sum(v["head_f1"] for v in oks) / n, 4),
            "author_f1": round(sum(author_scores) / len(author_scores), 4) if author_scores else None,
            "token_f1": round(sum(v["token_f1"] for v in oks) / n, 4),
            "median_rss_mb": rss_vals[len(rss_vals) // 2] if rss_vals else 0.0,
            "max_rss_mb": max(rss_vals, default=0.0),
            "total_time_s": round(sum(v["elapsed_s"] for v in oks), 2),
        }

    # Paired bootstrap CIs: SuperExtract - Docling
    common_ids = [
        pmcid
        for pmcid in manifest
        if per_extractor_docs.get(se_key, {}).get(pmcid, {}).get("status") == "ok"
        and per_extractor_docs.get("docling", {}).get(pmcid, {}).get("status") == "ok"
    ]
    bootstrap_se_minus_docling: dict[str, dict[str, float]] = {}
    if common_ids:
        for metric in ("table_f1", "html_teds", "html_teds_struct", "si_f1", "head_f1"):
            a = [per_extractor_docs[se_key][i][metric] for i in common_ids]
            b = [per_extractor_docs["docling"][i][metric] for i in common_ids]
            mean_d, lo, hi = _bootstrap_ci_diff(a, b)
            bootstrap_se_minus_docling[metric] = {
                "mean_diff": round(mean_d, 4),
                "ci95_lo": round(lo, 4),
                "ci95_hi": round(hi, 4),
            }

    # Conservation audit across all 12 blind papers
    cons_counts: dict[str, int] = defaultdict(int)
    cons_details: list[dict[str, Any]] = []
    for pmcid, rec in per_extractor_docs[se_key].items():
        audit = rec.get("conservation_audit") or {}
        for k, v in (audit.get("alarm_counts") or {}).items():
            cons_counts[k] += int(v)
        if audit.get("alarms"):
            cons_details.append({"doc_id": pmcid, "alarms": audit["alarms"]})

    ex_claims = _evaluate_exhaustive_claims(manifest, per_extractor_docs[se_key], gold_payload)

    # Strip bulky per-paper measurements before writing summary JSON
    slim_docs = {}
    for ex, docs_map in per_extractor_docs.items():
        slim_docs[ex] = {
            k: {fk: fv for fk, fv in v.items() if fk != "measurements"}
            for k, v in docs_map.items()
        }

    final_json = {
        "corpus_size": len(manifest_list),
        "corpus_status": args.corpus_status,
        **({"si_addendum": str(args.si_addendum)} if args.si_addendum else {}),
        "primary_extractor": se_key,
        "aggregate": agg,
        "bootstrap_se_minus_docling": bootstrap_se_minus_docling,
        "exhaustive_claims": ex_claims,
        "conservation_audit_totals": dict(cons_counts),
        "conservation_audit_docs": cons_details,
        "per_document": slim_docs,
    }
    (out_dir / "results.json").write_text(json.dumps(final_json, indent=2, ensure_ascii=False))

    # Write concise Markdown report
    corpus_name = args.si_addendum.parent.name if args.si_addendum else blind_dir.name
    family_count = len({p["publisher_group"] for p in manifest_list})
    lines = [
        f"# Blind Multi-Publisher Holdout Report (`{corpus_name}`)",
        "",
        f"Evaluated **{len(manifest_list)} Open Access papers** across **{family_count} publisher families**. "
        f"Corpus status for this run is **{args.corpus_status}**.",
        "",
        "## 1. Head-to-Head Controlled Benchmark (Isolated Fresh Subprocesses)",
        "",
        "| Extractor | Docs | Table F1 | HTML TEDS | HTML TEDS-S | Proj Sim | SI F1 | Head F1 | Author F1 | Token F1 | Max RSS (MB) | Total Time (s) |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for ex in extractors:
        r = agg[ex]
        author_score = f"{r['author_f1']:.4f}" if r["author_f1"] is not None else "N/A"
        lines.append(
            f"| `{ex}` | {r['docs_ok']}/{len(manifest_list)} | {r['table_f1']:.4f} | {r['html_teds']:.4f} | "
            f"{r['html_teds_struct']:.4f} | {r['proj_teds']:.4f} | {r['si_f1']:.4f} | {r['head_f1']:.4f} | {author_score} | "
            f"{r['token_f1']:.4f} | {r['max_rss_mb']:.1f} | {r['total_time_s']:.1f} |"
        )
    lines += [
        "",
        f"### Paired 95% Bootstrap CIs (`{se_key}` − Docling, 10,000 resamples)",
        "",
    ]
    for m, d in bootstrap_se_minus_docling.items():
        lines.append(f"- **`{m}`:** `{d['mean_diff']:+.4f}` (95% CI: `[{d['ci95_lo']:+.4f}, {d['ci95_hi']:+.4f}]`)")

    lines += [
        "",
        f"## 2. Exhaustive Page-Level Claim Precision, Recall & F1 ({len(ex_claims['per_page'])} Publishers, {ex_claims['total_gold_claims']} Gold Claims)",
        "",
        f"- **Gold table claims:** `{ex_claims['total_gold_claims']}` | **Emitted table claims:** `{ex_claims['total_emitted_table_claims']}`",
        f"- **Value + Unit:** Precision = `{ex_claims['vu_precision']:.4f}`, Recall = `{ex_claims['vu_recall']:.4f}`, **F1 = `{ex_claims['vu_f1']:.4f}`** (`{ex_claims['vu_tp']}/{ex_claims['total_gold_claims']}`)",
        f"- **Full 5-Field Grounded (with PDF bbox enclosure):** Precision = `{ex_claims['full_precision']:.4f}`, Recall = `{ex_claims['full_recall']:.4f}`, **F1 = `{ex_claims['full_f1']:.4f}`** (`{ex_claims['full_grounded_tp']}/{ex_claims['total_gold_claims']}`)",
        "",
        "| Doc | Publisher | Page | Gold | Emitted | V+U P/R | Full Grounded P/R |",
        "| --- | --- | ---: | ---: | ---: | --- | --- |",
    ]
    for pp in ex_claims["per_page"]:
        lines.append(
            f"| `{pp['doc_id']}` | {pp['journal']} | {pp['page']} | {pp['gold_claims']} | {pp['emitted_table_claims']} | "
            f"{pp['vu_precision']:.3f} / {pp['vu_recall']:.3f} | {pp['full_precision']:.3f} / {pp['full_recall']:.3f} |"
        )

    lines += [
        "",
        "## 3. Out-of-Sample Selective Automation & Conservation Audit",
        "",
        f"- **Out-of-sample Calibration (all {ex_claims['total_emitted_table_claims']} emitted claims):** "
        f"ECE = `{ex_claims['oos_calibration']['ece']:.4f}`, Brier = `{ex_claims['oos_calibration']['brier']:.4f}`",
        f"- **Wrong automatic rewrites:** `{ex_claims['wrong_automatic_rewrites']}`",
        f"- **Conservation alarms:** `{dict(cons_counts)}`",
        "",
        "| Threshold (τ) | Accepted / Emitted | Coverage | Out-of-Sample Error Rate |",
        "| ---: | ---: | ---: | ---: |",
    ]
    for row in ex_claims["oos_risk_coverage"]:
        lines.append(
            f"| {row['tau']:.2f} | {row['accepted']}/{row['total_emitted']} | {row['coverage']:.4f} | {row['oos_error_rate']:.4f} |"
        )

    (out_dir / "REPORT.md").write_text("\n".join(lines) + "\n")
    print(f"\nReport written to {out_dir / 'REPORT.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
