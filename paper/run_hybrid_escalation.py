#!/usr/bin/env python3
"""Phase A1: End-to-End Conservation-Gated Hybrid Escalation on Frozen Pub-Eval (v12_pub).

Architecture:
  1. Uses frozen pure-PDF SuperExtract Apex (M6.4) outputs on all 27 Pub-Eval PDFs (524 pages).
     Zero solver tuning; frozen v12_pub predictions remain untouched.
  2. Identifies pages carrying SILENT_MEASUREMENT_DROP alarms (9/524 pages = 1.72% across 6 papers).
  3. Extracts ONLY those 9 single pages into temporary 1-page PDFs and runs Docling 2.152.0
     (--no-ocr, offline mode) in BOTH:
       - Cold per-page isolated subprocess arm (OS ru_maxrss + wall time)
       - Persistent single-process warm-daemon arm (init_s + per-page warm time + peak RSS)
  4. Converts Docling's 1-page JSON via SuperExtract's `from_docling_json`, remaps page index,
     and runs `Pipeline(preset="apex").run_on_graph(...)` (unit parser + schema binder + conservation audit).
  5. Replaces ONLY the alarmed Apex tables on those 9 pages (preserving unalarmed tables and keeping
     Apex's table if Docling yields 0 tables) to form the end-to-end Hybrid output.
  6. Negative control: routes 9 uniformly random pages (seed=42) out of 524 through the same
     warm Docling + SuperExtract pipeline to prove conservation-gated routing beats random escalation.
  7. Scores Table F1, HTML TEDS, Pos-F1, GriTS_Top, and GriTS_Con across all 27 papers with paired
     10,000-draw bootstrap 95% CIs (seed=42) and exact paired Wilcoxon signed-rank p-values.
"""

from __future__ import annotations

import json
import os
import pathlib
import random
import resource
import shutil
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
OUT_DIR = ROOT / "experiments" / "phase_a" / "a1_hybrid_escalation"

sys.path[:0] = [str(ROOT), str(V9_DIR), str(ROOT / "benchmarks"), str(ROOT / "paper"), str(PUB_DIR)]


def _rss_mib() -> float:
    raw = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if sys.platform == "darwin":
        return raw / (1024.0 * 1024.0)
    return raw / 1024.0


def _resolve_docling_python() -> str:
    env_py = os.environ.get("DOCLING_PYTHON")
    if env_py and pathlib.Path(env_py).exists():
        return env_py
    cli = shutil.which("docling") or os.environ.get("SUPEREXTRACT_DOCLING_BIN", "")
    if cli and pathlib.Path(cli).exists():
        first = pathlib.Path(cli).read_text(encoding="utf-8", errors="ignore").splitlines()[0]
        if first.startswith("#!"):
            cand = first[2:].strip().split()[0]
            if pathlib.Path(cand).exists():
                return cand
    return sys.executable


def _resolve_pdf(paper: dict) -> pathlib.Path:
    rel = V12_DIR / "sources" / paper["pmcid"] / "article.pdf"
    if rel.exists():
        return rel
    return pathlib.Path(paper["pdf_path"])


# ---------------------------------------------------------------------------
# Docling Worker Subprocesses (run under Docling's Python interpreter)
# ---------------------------------------------------------------------------

def _docling_worker_cold_single(pdf_path: str, out_json: str) -> None:
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    from docling.datamodel.base_models import InputFormat
    from docling.datamodel.pipeline_options import PdfPipelineOptions
    from docling.document_converter import DocumentConverter, PdfFormatOption

    t0 = time.perf_counter()
    opts = PdfPipelineOptions(do_ocr=False)
    conv = DocumentConverter(format_options={InputFormat.PDF: PdfFormatOption(pipeline_options=opts)})
    res = conv.convert(pdf_path)
    doc_dict = res.document.export_to_dict()
    elapsed_s = time.perf_counter() - t0
    peak_rss_mib = _rss_mib()
    pathlib.Path(out_json).write_text(
        json.dumps(
            {
                "elapsed_s": round(elapsed_s, 4),
                "peak_rss_mib": round(peak_rss_mib, 2),
                "doc_dict": doc_dict,
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )


def _docling_worker_warm_batch(jobs_json: str, out_json: str) -> None:
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    from docling.datamodel.base_models import InputFormat
    from docling.datamodel.pipeline_options import PdfPipelineOptions
    from docling.document_converter import DocumentConverter, PdfFormatOption

    jobs = json.loads(pathlib.Path(jobs_json).read_text(encoding="utf-8"))
    t0 = time.perf_counter()
    opts = PdfPipelineOptions(do_ocr=False)
    conv = DocumentConverter(format_options={InputFormat.PDF: PdfFormatOption(pipeline_options=opts)})
    conv.initialize_pipeline(InputFormat.PDF)
    init_s = time.perf_counter() - t0

    results = []
    for job in jobs:
        ts = time.perf_counter()
        res = conv.convert(job["single_pdf"])
        doc_dict = res.document.export_to_dict()
        dt = time.perf_counter() - ts
        results.append(
            {
                "key": job["key"],
                "pmcid": job["pmcid"],
                "page": job["page"],
                "elapsed_s": round(dt, 4),
                "doc_dict": doc_dict,
            }
        )
        print(f"[warm-docling-page] {job['key']}: {dt:.2f}s tables={len(doc_dict.get('tables') or [])}", file=sys.stderr, flush=True)

    payload = {
        "init_s": round(init_s, 4),
        "total_warm_s": round(sum(r["elapsed_s"] for r in results), 4),
        "peak_rss_mib": round(_rss_mib(), 2),
        "accelerator_setting": str(getattr(opts.accelerator_options, "device", "default")),
        "results": results,
    }
    pathlib.Path(out_json).write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")


# ---------------------------------------------------------------------------
# Helper: Extract 1-page PDF & Convert Docling tables + run SuperExtract binder
# ---------------------------------------------------------------------------

def _extract_single_page_pdf(src_pdf: pathlib.Path, page_1based: int, dst_pdf: pathlib.Path) -> None:
    import pymupdf

    with pymupdf.open(str(src_pdf)) as doc:
        out_doc = pymupdf.open()
        out_doc.insert_pdf(doc, from_page=page_1based - 1, to_page=page_1based - 1)
        out_doc.save(str(dst_pdf))
        out_doc.close()


def _remap_graph_pages(graph: Any, target_page: int) -> None:
    for n in getattr(graph, "nodes", []) or []:
        if getattr(n, "page", None) is not None:
            n.page = target_page
    for t in getattr(graph, "tables", []) or []:
        if getattr(t, "page", None) is not None:
            t.page = target_page


def _docling_dict_to_tables_and_measurements(
    doc_dict: dict[str, Any],
    pmcid: str,
    orig_page: int,
    pipe: Any,
) -> dict[str, Any]:
    """Convert Docling 1-page JSON to HTML/row tables and run SuperExtract metrology binder."""
    import eval_blind_holdout as ebh
    from superextract.graph.adapters import from_docling_json

    html_tables: list[str] = []
    row_tables: list[list[list[str]]] = []
    for tbl in doc_dict.get("tables") or []:
        h_s, r_s = ebh._docling_table_to_html_and_rows(tbl)
        if r_s:
            html_tables.append(h_s)
            row_tables.append(r_s)

    doc_graph = from_docling_json(doc_dict, source_path=f"{pmcid}_p{orig_page}")
    _remap_graph_pages(doc_graph, orig_page)
    res = pipe.run_on_graph(doc_graph, si_normalize=True, fuse=True)
    g_dict = res.graph.to_dict() if res.graph else {}

    all_meas = g_dict.get("measurements") or []
    table_meas = [m for m in all_meas if str(m.get("source") or "").startswith("table")]
    audit = (g_dict.get("metadata") or {}).get("conservation_audit") or {}
    rem_drops = [a for a in (audit.get("alarms") or []) if a.get("code") == "SILENT_MEASUREMENT_DROP"]

    return {
        "n_docling_tables": len(row_tables),
        "html_tables": html_tables,
        "row_tables": row_tables,
        "n_table_measurements": len(table_meas),
        "n_all_measurements": len(all_meas),
        "remaining_drop_alarms": len(rem_drops),
        "cleared": len(table_meas) > 0,
        "sample_measurements": [
            {
                "entity": m.get("entity"),
                "property": m.get("property_name"),
                "value": m.get("value"),
                "unit": m.get("unit"),
                "condition": m.get("condition"),
            }
            for m in table_meas[:5]
        ],
    }


def _apex_table_to_html_rows_grid(tbl: dict[str, Any]):
    import compute_ijdar_stats_and_grits as grits_mod
    from superextract.graph.adapters import _parse_html_table

    html = tbl.get("html") or ""
    rows = tbl.get("rows") or []
    cells = tbl.get("cells") or []
    if html and "<tr" in html.lower():
        parsed_rows = _parse_html_table(html)[0]
        grid = grits_mod.html_to_grid(html)
        return html, (parsed_rows or rows), grid
    # Build HTML from rows
    esc = lambda s: str(s or "").replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
    tr_list = []
    for r_idx, r in enumerate(rows):
        tag = "th" if r_idx == 0 else "td"
        tr_list.append("<tr>" + "".join(f"<{tag}>{esc(c)}</{tag}>" for c in r) + "</tr>")
    html_built = "<table>" + "".join(tr_list) + "</table>" if tr_list else ""
    grid = grits_mod.cells_to_grid(cells) if cells else grits_mod.rows_to_grid(rows)
    return html_built, rows, grid


def _build_hybrid_paper_tables(
    apex_graph: dict[str, Any],
    escalated_by_page: dict[int, dict[str, Any]],
    commit_only_on_clearance: bool = False,
) -> tuple[list[str], list[list[list[str]]], list[Any]]:
    """Build combined (html_tables, row_tables, grits_grids) for one paper.

    Page-level replacement: when page `pg` is escalated and accepted (Docling yields
    >= 1 table, and if `commit_only_on_clearance=True` also clears the drop alarm by
    emitting >0 table measurements), Docling's tables for page `pg` replace Apex's
    tables for page `pg` (preventing duplicate tables on multi-table pages).
    """
    import compute_ijdar_stats_and_grits as grits_mod

    accepted_pages: dict[int, dict[str, Any]] = {}
    for pg, esc in escalated_by_page.items():
        if esc["n_docling_tables"] > 0 and (not commit_only_on_clearance or esc["cleared"]):
            accepted_pages[pg] = esc

    html_out: list[str] = []
    rows_out: list[list[list[str]]] = []
    grids_out: list[Any] = []
    inserted_pages: set[int] = set()

    for tbl in apex_graph.get("tables") or []:
        pg = int(tbl.get("page") or 0)
        if pg in accepted_pages:
            if pg not in inserted_pages:
                esc = accepted_pages[pg]
                for h_s, r_s in zip(esc["html_tables"], esc["row_tables"]):
                    g = grits_mod.html_to_grid(h_s)
                    if g[0]:
                        html_out.append(h_s)
                        rows_out.append(r_s)
                        grids_out.append(g)
                inserted_pages.add(pg)
            continue

        h_s, r_s, g = _apex_table_to_html_rows_grid(tbl)
        if r_s and g[0]:
            html_out.append(h_s)
            rows_out.append(r_s)
            grids_out.append(g)

    for pg, esc in sorted(accepted_pages.items()):
        if pg not in inserted_pages:
            for h_s, r_s in zip(esc["html_tables"], esc["row_tables"]):
                g = grits_mod.html_to_grid(h_s)
                if g[0]:
                    html_out.append(h_s)
                    rows_out.append(r_s)
                    grids_out.append(g)
            inserted_pages.add(pg)

    return html_out, rows_out, grids_out


def main() -> None:
    if len(sys.argv) == 4 and sys.argv[1] == "--worker-docling-cold":
        _docling_worker_cold_single(sys.argv[2], sys.argv[3])
        return
    if len(sys.argv) == 4 and sys.argv[1] == "--worker-docling-warm":
        _docling_worker_warm_batch(sys.argv[2], sys.argv[3])
        return

    import pymupdf
    import score as scoring
    import posthoc_sensitivity as phs
    import compute_ijdar_stats_and_grits as grits_mod
    from superextract.graph.adapters import _parse_html_table
    from superextract.pipeline import Pipeline

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    docling_py = _resolve_docling_python()
    this_script = str(pathlib.Path(__file__).resolve())

    manifest = json.loads((V12_DIR / "manifest.json").read_text(encoding="utf-8"))["papers"]
    gold = json.loads((V12_DIR / "gold.json").read_text(encoding="utf-8"))
    metrics_v12 = json.loads((PUB_DIR / "metrics.json").read_text(encoding="utf-8"))
    bc_v12 = json.loads((PUB_DIR / "baselines_comparison.json").read_text(encoding="utf-8"))
    grits_v12 = json.loads((PUB_DIR / "ijdar_stats_and_grits.json").read_text(encoding="utf-8"))
    warm_v12 = json.loads((PUB_DIR / "warm_benchmark.json").read_text(encoding="utf-8"))

    # 1. Enumerate all 524 pages and detect the frozen SILENT_MEASUREMENT_DROP alarmed pages
    all_pages: list[tuple[str, int]] = []
    alarm_records: list[dict[str, Any]] = []
    alarmed_pages_map: dict[tuple[str, int], list[dict[str, Any]]] = {}
    apex_graphs: dict[str, dict[str, Any]] = {}

    for p in manifest:
        pmc = p["pmcid"]
        pdf_path = _resolve_pdf(p)
        with pymupdf.open(str(pdf_path)) as doc:
            n_pg = len(doc)
        for pg in range(1, n_pg + 1):
            all_pages.append((pmc, pg))

        g = json.loads((PUB_DIR / "raw" / pmc / "m6_4_on.json").read_text(encoding="utf-8"))["graph"]
        apex_graphs[pmc] = g
        for a in (g.get("metadata") or {}).get("conservation_audit", {}).get("alarms") or []:
            if a.get("code") == "SILENT_MEASUREMENT_DROP":
                rec = {
                    "pmcid": pmc,
                    "family": p["family"],
                    "page": int(a["page"]),
                    "table_id": str(a.get("table_id") or ""),
                    "numeric_body_cells": int(a.get("numeric_body_cells") or 0),
                }
                alarm_records.append(rec)
                alarmed_pages_map.setdefault((pmc, int(a["page"])), []).append(rec)

    alarmed_pages = sorted(alarmed_pages_map.keys())
    total_pages = len(all_pages)
    total_flagged_cells = sum(r["numeric_body_cells"] for r in alarm_records)
    print(f"Frozen v12_pub: {len(manifest)} papers, {total_pages} pages, {len(alarm_records)} alarms across {len(alarmed_pages)} pages ({100.0*len(alarmed_pages)/total_pages:.2f}%), {total_flagged_cells} flagged cells.", flush=True)

    # Deterministic random control: 9 random pages out of 524 (seed=42)
    rng = random.Random(42)
    random_pages = sorted(rng.sample(all_pages, k=len(alarmed_pages)))
    print(f"Random control (seed=42): {random_pages}", flush=True)

    paper_by_pmc = {p["pmcid"]: p for p in manifest}
    env = os.environ.copy()
    env["HF_HUB_OFFLINE"] = "1"
    env["TRANSFORMERS_OFFLINE"] = "1"

    cache_dir = OUT_DIR / "cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    cold_cache_file = cache_dir / "docling_cold_9p.json"
    warm_alarmed_cache = cache_dir / "docling_warm_alarmed_9p.json"
    warm_random_cache = cache_dir / "docling_warm_random_9p.json"

    with tempfile.TemporaryDirectory(prefix="phase_a1_hybrid_") as tmp_s:
        tmp_dir = pathlib.Path(tmp_s)

        # Extract 1-page PDFs for alarmed pages
        alarmed_jobs = []
        for pmc, pg in alarmed_pages:
            dst = tmp_dir / f"alarmed_{pmc}_p{pg}.pdf"
            _extract_single_page_pdf(_resolve_pdf(paper_by_pmc[pmc]), pg, dst)
            alarmed_jobs.append({"key": f"{pmc}_p{pg}", "pmcid": pmc, "page": pg, "single_pdf": str(dst)})

        # Extract 1-page PDFs for random control pages
        random_jobs = []
        for pmc, pg in random_pages:
            dst = tmp_dir / f"random_{pmc}_p{pg}.pdf"
            _extract_single_page_pdf(_resolve_pdf(paper_by_pmc[pmc]), pg, dst)
            random_jobs.append({"key": f"{pmc}_p{pg}", "pmcid": pmc, "page": pg, "single_pdf": str(dst)})

        # 2. Run Cold per-page isolated Docling on the 9 alarmed pages
        if cold_cache_file.exists():
            print("\n=== Loading cached Cold per-page Docling (9 alarmed pages) ===", flush=True)
            cold_per_page = json.loads(cold_cache_file.read_text(encoding="utf-8"))
        else:
            print("\n=== Running Cold per-page Docling on 9 alarmed pages ===", flush=True)
            cold_per_page = {}
            for job in alarmed_jobs:
                out_j = tmp_dir / f"cold_{job['key']}.json"
                subprocess.run(
                    [docling_py, this_script, "--worker-docling-cold", job["single_pdf"], str(out_j)],
                    check=True,
                    env=env,
                )
                c_res = json.loads(out_j.read_text(encoding="utf-8"))
                cold_per_page[job["key"]] = {
                    "pmcid": job["pmcid"],
                    "page": job["page"],
                    "elapsed_s": c_res["elapsed_s"],
                    "peak_rss_mib": c_res["peak_rss_mib"],
                    "n_tables": len(c_res["doc_dict"].get("tables") or []),
                }
                print(f"  [cold] {job['key']}: {c_res['elapsed_s']:.2f}s, rss={c_res['peak_rss_mib']:.1f} MiB, tables={len(c_res['doc_dict'].get('tables') or [])}", flush=True)
            cold_cache_file.write_text(json.dumps(cold_per_page, indent=2), encoding="utf-8")

        # 3. Run Warm persistent Docling daemon on the 9 alarmed pages
        if warm_alarmed_cache.exists():
            print("\n=== Loading cached Warm persistent Docling (9 alarmed pages) ===", flush=True)
            alarmed_warm_payload = json.loads(warm_alarmed_cache.read_text(encoding="utf-8"))
        else:
            print("\n=== Running Warm persistent Docling daemon on 9 alarmed pages ===", flush=True)
            alarmed_jobs_file = tmp_dir / "alarmed_jobs.json"
            alarmed_jobs_file.write_text(json.dumps(alarmed_jobs), encoding="utf-8")
            subprocess.run(
                [docling_py, this_script, "--worker-docling-warm", str(alarmed_jobs_file), str(warm_alarmed_cache)],
                check=True,
                env=env,
            )
            alarmed_warm_payload = json.loads(warm_alarmed_cache.read_text(encoding="utf-8"))

        # 4. Run Warm persistent Docling daemon on the 9 random control pages
        if warm_random_cache.exists():
            print("\n=== Loading cached Warm persistent Docling (9 random pages) ===", flush=True)
            random_warm_payload = json.loads(warm_random_cache.read_text(encoding="utf-8"))
        else:
            print("\n=== Running Warm persistent Docling daemon on 9 random control pages ===", flush=True)
            random_jobs_file = tmp_dir / "random_jobs.json"
            random_jobs_file.write_text(json.dumps(random_jobs), encoding="utf-8")
            subprocess.run(
                [docling_py, this_script, "--worker-docling-warm", str(random_jobs_file), str(warm_random_cache)],
                check=True,
                env=env,
            )
            random_warm_payload = json.loads(warm_random_cache.read_text(encoding="utf-8"))

    # 5. Re-run SuperExtract unit parser & schema binder on the escalated Docling pages
    print("\n=== Running SuperExtract unit parser & schema binder on escalated pages ===", flush=True)
    pipe = Pipeline(preset="apex")

    alarmed_escalated_by_paper: dict[str, dict[int, dict[str, Any]]] = {}
    alarm_clearance_rows: list[dict[str, Any]] = []
    t_bind_start = time.perf_counter()
    for item in alarmed_warm_payload["results"]:
        pmc = item["pmcid"]
        pg = int(item["page"])
        parsed = _docling_dict_to_tables_and_measurements(item["doc_dict"], pmc, pg, pipe)
        alarmed_escalated_by_paper.setdefault(pmc, {})[pg] = parsed
        recs = alarmed_pages_map[(pmc, pg)]
        n_cells = sum(r["numeric_body_cells"] for r in recs)
        alarm_clearance_rows.append(
            {
                "pmcid": pmc,
                "family": paper_by_pmc[pmc]["family"],
                "page": pg,
                "alarmed_table_ids": [r["table_id"] for r in recs],
                "flagged_numeric_cells": n_cells,
                "docling_tables_found": parsed["n_docling_tables"],
                "emitted_table_measurements": parsed["n_table_measurements"],
                "remaining_drop_alarms": parsed["remaining_drop_alarms"],
                "cleared": parsed["cleared"],
                "warm_docling_s": item["elapsed_s"],
                "cold_docling_s": cold_per_page[item["key"]]["elapsed_s"],
                "cold_docling_rss_mib": cold_per_page[item["key"]]["peak_rss_mib"],
                "sample_measurements": parsed["sample_measurements"],
            }
        )
        print(
            f"  [alarmed] {pmc} p{pg}: flagged_cells={n_cells} -> docling_tables={parsed['n_docling_tables']}, "
            f"emitted_table_meas={parsed['n_table_measurements']}, cleared={parsed['cleared']}",
            flush=True,
        )
    binder_overhead_s = time.perf_counter() - t_bind_start

    random_escalated_by_paper: dict[str, dict[int, dict[str, Any]]] = {}
    random_cleared_alarms = 0
    for item in random_warm_payload["results"]:
        pmc = item["pmcid"]
        pg = int(item["page"])
        parsed = _docling_dict_to_tables_and_measurements(item["doc_dict"], pmc, pg, pipe)
        random_escalated_by_paper.setdefault(pmc, {})[pg] = parsed
        if (pmc, pg) in alarmed_pages_map and parsed["cleared"]:
            random_cleared_alarms += len(alarmed_pages_map[(pmc, pg)])

    cleared_alarms = sum(len(alarmed_pages_map[(r["pmcid"], r["page"])]) for r in alarm_clearance_rows if r["cleared"])
    cleared_cells = sum(r["flagged_numeric_cells"] for r in alarm_clearance_rows if r["cleared"])
    total_new_table_meas = sum(r["emitted_table_measurements"] for r in alarm_clearance_rows)

    # 6. Score all 27 frozen Pub-Eval papers for Pure Apex, Hybrid (Conservation-Gated), Random Control, Full Docling
    print("\n=== Scoring all 27 frozen Pub-Eval papers (Table F1, HTML TEDS, Pos-F1, GriTS_Top, GriTS_Con) ===", flush=True)
    papers = [p["pmcid"] for p in manifest]

    # Precompute gold structures
    gold_html_by_p: dict[str, list[str]] = {}
    gold_rows_by_p: dict[str, list[list[list[str]]]] = {}
    gold_grids_by_p: dict[str, list[Any]] = {}
    for pmc in papers:
        gt_tbls = gold[pmc].get("tables") or []
        gh = [t["html"] for t in gt_tbls]
        gr = [_parse_html_table(h)[0] for h in gh]
        gg = []
        for t in gt_tbls:
            h = t.get("html") or ""
            g = grits_mod.html_to_grid(h) if (h and "<tr" in h.lower()) else grits_mod.rows_to_grid(t.get("rows") or [])
            if g[0]:
                gg.append(g)
        gold_html_by_p[pmc] = gh
        gold_rows_by_p[pmc] = gr
        gold_grids_by_p[pmc] = gg

    systems_scores: dict[str, dict[str, dict[str, float]]] = {
        "superextract_apex_m6_4": {},
        "hybrid_commit_on_clearance": {},
        "hybrid_unconditional_replace": {},
        "hybrid_random_control": {},
        "docling_full_corpus": {},
    }

    ps_v12 = json.loads((PUB_DIR / "posthoc_sensitivity.json").read_text(encoding="utf-8"))

    for pmc in papers:
        gh = gold_html_by_p[pmc]
        gr = gold_rows_by_p[pmc]
        gg = gold_grids_by_p[pmc]

        # Pure Apex (frozen exact numbers + direct Pos-F1)
        ap_bc = bc_v12["per_extractor"]["superextract_apex_m6_4"][pmc]
        ap_gr = grits_v12["grits_per_paper"]["superextract_apex_m6_4"][pmc]
        ap_rows = scoring.apex_records(apex_graphs[pmc])["rows"]
        ap_pos = phs.macro_pos_table_f1(ap_rows, gr)
        systems_scores["superextract_apex_m6_4"][pmc] = {
            "table_f1": round(ap_bc["table_f1"], 4),
            "html_teds": round(ap_bc["html_teds"], 4),
            "pos_f1": round(ap_pos, 4),
            "grits_top": round(ap_gr["grits_top"], 4),
            "grits_con": round(ap_gr["grits_con"], 4),
        }

        # Full-corpus Docling (frozen exact numbers + direct Pos-F1)
        dc_bc = bc_v12["per_extractor"]["docling"][pmc]
        dc_gr = grits_v12["grits_per_paper"]["docling"][pmc]
        dc_raw = json.loads((PUB_DIR / "baselines_raw" / "docling" / f"{pmc}.json").read_text(encoding="utf-8"))
        dc_pos = phs.macro_pos_table_f1(dc_raw.get("row_tables") or [], gr)
        systems_scores["docling_full_corpus"][pmc] = {
            "table_f1": round(dc_bc["table_f1"], 4),
            "html_teds": round(dc_bc["html_teds"], 4),
            "pos_f1": round(dc_pos, 4),
            "grits_top": round(dc_gr["grits_top"], 4),
            "grits_con": round(dc_gr["grits_con"], 4),
        }

        # Hybrid Commit-on-Clearance (commit Docling replacement only when alarm clears)
        if pmc in alarmed_escalated_by_paper:
            for key_name, only_clear in (
                ("hybrid_commit_on_clearance", True),
                ("hybrid_unconditional_replace", False),
            ):
                h_html, h_rows, h_grids = _build_hybrid_paper_tables(
                    apex_graphs[pmc], alarmed_escalated_by_paper[pmc], commit_only_on_clearance=only_clear
                )
                tf1 = scoring.table_structural_f1(h_rows, gr)["f1"]
                teds = scoring.tables_macro_html_teds(h_html, gh)
                pf1 = phs.macro_pos_table_f1(h_rows, gr)
                gtop, gcon = grits_mod.score_paper_grits(h_grids, gg)
                systems_scores[key_name][pmc] = {
                    "table_f1": round(tf1, 4),
                    "html_teds": round(teds, 4),
                    "pos_f1": round(pf1, 4),
                    "grits_top": round(gtop, 4),
                    "grits_con": round(gcon, 4),
                }
        else:
            systems_scores["hybrid_commit_on_clearance"][pmc] = dict(systems_scores["superextract_apex_m6_4"][pmc])
            systems_scores["hybrid_unconditional_replace"][pmc] = dict(systems_scores["superextract_apex_m6_4"][pmc])

        # Hybrid Random Control
        if pmc in random_escalated_by_paper:
            r_html, r_rows, r_grids = _build_hybrid_paper_tables(
                apex_graphs[pmc], random_escalated_by_paper[pmc], commit_only_on_clearance=False
            )
            tf1 = scoring.table_structural_f1(r_rows, gr)["f1"]
            teds = scoring.tables_macro_html_teds(r_html, gh)
            pf1 = phs.macro_pos_table_f1(r_rows, gr)
            gtop, gcon = grits_mod.score_paper_grits(r_grids, gg)
            systems_scores["hybrid_random_control"][pmc] = {
                "table_f1": round(tf1, 4),
                "html_teds": round(teds, 4),
                "pos_f1": round(pf1, 4),
                "grits_top": round(gtop, 4),
                "grits_con": round(gcon, 4),
            }
        else:
            systems_scores["hybrid_random_control"][pmc] = dict(systems_scores["superextract_apex_m6_4"][pmc])

    # Summary means
    metric_names = ("table_f1", "html_teds", "pos_f1", "grits_top", "grits_con")
    summary_means: dict[str, dict[str, float]] = {}
    for sys_name, per_p in systems_scores.items():
        summary_means[sys_name] = {
            m: round(statistics.mean(per_p[pmc][m] for pmc in papers), 4)
            for m in metric_names
        }

    # Paired bootstrap CIs + Wilcoxon
    def _paired(sys_a: str, sys_b: str) -> dict[str, Any]:
        out = {}
        for m in metric_names:
            xa = [systems_scores[sys_a][pmc][m] for pmc in papers]
            xb = [systems_scores[sys_b][pmc][m] for pmc in papers]
            out[m] = {
                **grits_mod.paired_bootstrap_ci(xa, xb, n_boot=10000, seed=42),
                **grits_mod.wilcoxon_signed_rank(xa, xb),
            }
        return out

    paired_comparisons = {
        "hybrid_commit_vs_apex": _paired("hybrid_commit_on_clearance", "superextract_apex_m6_4"),
        "hybrid_commit_vs_docling_full": _paired("hybrid_commit_on_clearance", "docling_full_corpus"),
        "hybrid_unconditional_vs_apex": _paired("hybrid_unconditional_replace", "superextract_apex_m6_4"),
        "hybrid_commit_vs_random_control": _paired("hybrid_commit_on_clearance", "hybrid_random_control"),
    }

    # 7. Cost metrics (cold & warm runtime, per-paper peak RSS)
    apex_cold_total_s = sum(metrics_v12["per_paper"][pmc]["m6_4_on"]["seconds"] for pmc in papers)
    apex_warm_total_s = float(warm_v12["apex_warm"]["total_warm_s"])
    docling_cold_total_s = sum(bc_v12["per_extractor"]["docling"][pmc]["elapsed_s"] for pmc in papers)
    docling_warm_total_s = float(warm_v12["docling_warm"]["total_warm_s"])
    docling_warm_init_s = float(warm_v12["docling_warm"]["init_s"])

    cold_esc_total_s = sum(r["elapsed_s"] for r in cold_per_page.values())
    warm_esc_init_s = float(alarmed_warm_payload["init_s"])
    warm_esc_pages_s = float(alarmed_warm_payload["total_warm_s"])

    # Per-paper peak RSS in Hybrid (21/27 papers never spawn Docling!)
    per_paper_rss_cold = []
    per_paper_rss_warm = []
    for pmc in papers:
        ap_rss = float(metrics_v12["per_paper"][pmc]["m6_4_on"]["parent_peak_mib"])
        if pmc in alarmed_escalated_by_paper:
            max_page_cold_rss = max(
                cold_per_page[f"{pmc}_p{pg}"]["peak_rss_mib"]
                for pg in alarmed_escalated_by_paper[pmc]
            )
            per_paper_rss_cold.append(max(ap_rss, max_page_cold_rss))
            per_paper_rss_warm.append(max(ap_rss, float(alarmed_warm_payload["peak_rss_mib"])))
        else:
            per_paper_rss_cold.append(ap_rss)
            per_paper_rss_warm.append(ap_rss)

    cost_summary = {
        "apex_cold_total_s": round(apex_cold_total_s, 2),
        "apex_warm_total_s": round(apex_warm_total_s, 2),
        "docling_full_cold_total_s": round(docling_cold_total_s, 2),
        "docling_full_warm_total_s": round(docling_warm_total_s, 2),
        "docling_full_warm_init_s": round(docling_warm_init_s, 2),
        "hybrid_escalation_9p_cold_s": round(cold_esc_total_s, 2),
        "hybrid_escalation_9p_warm_init_s": round(warm_esc_init_s, 2),
        "hybrid_escalation_9p_warm_pages_s": round(warm_esc_pages_s, 2),
        "hybrid_binder_overhead_s": round(binder_overhead_s, 2),
        "hybrid_total_cold_s": round(apex_cold_total_s + cold_esc_total_s + binder_overhead_s, 2),
        "hybrid_total_warm_excl_init_s": round(apex_warm_total_s + warm_esc_pages_s + binder_overhead_s, 2),
        "hybrid_total_warm_incl_init_s": round(apex_warm_total_s + warm_esc_init_s + warm_esc_pages_s + binder_overhead_s, 2),
        "apex_median_rss_mib": round(statistics.median(metrics_v12["per_paper"][pmc]["m6_4_on"]["parent_peak_mib"] for pmc in papers), 2),
        "hybrid_median_per_paper_rss_mib": round(statistics.median(per_paper_rss_cold), 2),
        "hybrid_max_escalated_cold_rss_mib": round(max(per_paper_rss_cold), 2),
        "hybrid_warm_daemon_rss_mib": round(float(alarmed_warm_payload["peak_rss_mib"]), 2),
        "docling_full_median_cold_rss_mib": round(statistics.median(bc_v12["per_extractor"]["docling"][pmc]["peak_rss_mb"] for pmc in papers), 2),
        "docling_full_warm_rss_mib": round(float(warm_v12["docling_warm"]["peak_rss_mib"]), 2),
        "papers_never_spawning_docling": f"{len(papers) - len(alarmed_escalated_by_paper)}/{len(papers)}",
        "escalated_pages_fraction": f"{len(alarmed_pages)}/{total_pages} ({100.0*len(alarmed_pages)/total_pages:.2f}%)",
    }

    output = {
        "protocol": "Phase A1: Conservation-Gated Hybrid Escalation (Apex M6.4 + 9/524 SILENT_MEASUREMENT_DROP pages via Docling 2.152.0 --no-ocr, offline) vs. 9-Random-Page Control (seed=42) on frozen v12_pub.",
        "alarm_clearance": {
            "total_alarms": len(alarm_records),
            "cleared_alarms": cleared_alarms,
            "clearance_rate": round(cleared_alarms / max(1, len(alarm_records)), 4),
            "total_flagged_cells": total_flagged_cells,
            "cleared_flagged_cells": cleared_cells,
            "cell_clearance_rate": round(cleared_cells / max(1, total_flagged_cells), 4),
            "newly_emitted_table_measurements": total_new_table_meas,
            "random_control_cleared_alarms": random_cleared_alarms,
            "per_alarmed_page": alarm_clearance_rows,
        },
        "summary_means": summary_means,
        "paired_comparisons": paired_comparisons,
        "cost_summary": cost_summary,
        "random_control_pages": [{"pmcid": pmc, "page": pg} for pmc, pg in random_pages],
        "per_paper_scores": systems_scores,
    }

    out_json = OUT_DIR / "results.json"
    out_json.write_text(json.dumps(output, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    # Write concise Markdown report
    lines = [
        "# Phase A1: Conservation-Gated Hybrid Escalation on Frozen Pub-Eval (`v12_pub`)",
        "",
        f"- **Corpus:** 27 frozen Pub-Eval papers, {total_pages} total PDF pages, 102 JATS gold tables (zero solver tuning).",
        f"- **Escalated pages:** {len(alarmed_pages)}/{total_pages} (`{100.0*len(alarmed_pages)/total_pages:.2f}%`) across {len(alarmed_escalated_by_paper)}/27 papers ({len(papers) - len(alarmed_escalated_by_paper)}/27 papers never spawn Docling).",
        f"- **Alarm clearance:** **{cleared_alarms}/{len(alarm_records)}** zero-output `SILENT_MEASUREMENT_DROP` alarms cleared (`{100.0*cleared_alarms/len(alarm_records):.1f}%`), recovering **{cleared_cells}/{total_flagged_cells}** flagged numeric body cells (`{100.0*cleared_cells/total_flagged_cells:.1f}%`) and emitting **{total_new_table_meas}** valid table measurements.",
        f"- **Random-9 negative control (seed=42):** clears **{random_cleared_alarms}/{len(alarm_records)}** alarms.",
        "",
        "## Structural Quality (27 Frozen Pub-Eval Papers)",
        "",
        "| System | Escalated Pages | Table F1 | HTML TEDS | Pos-F1 | GriTS_Top | GriTS_Con | Total Time (Warm / Cold) | Median Per-Paper RSS |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        f"| Pure Apex (M6.4) | 0/524 (0.0%) | {summary_means['superextract_apex_m6_4']['table_f1']:.4f} | {summary_means['superextract_apex_m6_4']['html_teds']:.4f} | {summary_means['superextract_apex_m6_4']['pos_f1']:.4f} | {summary_means['superextract_apex_m6_4']['grits_top']:.4f} | {summary_means['superextract_apex_m6_4']['grits_con']:.4f} | {cost_summary['apex_warm_total_s']:.1f}s / {cost_summary['apex_cold_total_s']:.1f}s | {cost_summary['apex_median_rss_mib']:.1f} MiB |",
        f"| **Hybrid Commit-on-Clearance (Apex + 1.7% Docling)** | **9/524 (1.7%)** | **{summary_means['hybrid_commit_on_clearance']['table_f1']:.4f}** | **{summary_means['hybrid_commit_on_clearance']['html_teds']:.4f}** | **{summary_means['hybrid_commit_on_clearance']['pos_f1']:.4f}** | **{summary_means['hybrid_commit_on_clearance']['grits_top']:.4f}** | **{summary_means['hybrid_commit_on_clearance']['grits_con']:.4f}** | **{cost_summary['hybrid_total_warm_incl_init_s']:.1f}s / {cost_summary['hybrid_total_cold_s']:.1f}s** | **{cost_summary['hybrid_median_per_paper_rss_mib']:.1f} MiB** |",
        f"| Hybrid Unconditional Replace (Apex + 1.7% Docling) | 9/524 (1.7%) | {summary_means['hybrid_unconditional_replace']['table_f1']:.4f} | {summary_means['hybrid_unconditional_replace']['html_teds']:.4f} | {summary_means['hybrid_unconditional_replace']['pos_f1']:.4f} | {summary_means['hybrid_unconditional_replace']['grits_top']:.4f} | {summary_means['hybrid_unconditional_replace']['grits_con']:.4f} | {cost_summary['hybrid_total_warm_incl_init_s']:.1f}s / {cost_summary['hybrid_total_cold_s']:.1f}s | {cost_summary['hybrid_median_per_paper_rss_mib']:.1f} MiB |",
        f"| Random-9 Control (seed=42) | 9/524 (1.7%) | {summary_means['hybrid_random_control']['table_f1']:.4f} | {summary_means['hybrid_random_control']['html_teds']:.4f} | {summary_means['hybrid_random_control']['pos_f1']:.4f} | {summary_means['hybrid_random_control']['grits_top']:.4f} | {summary_means['hybrid_random_control']['grits_con']:.4f} | — | — |",
        f"| Full-Corpus Docling 2.152.0 | 524/524 (100%) | {summary_means['docling_full_corpus']['table_f1']:.4f} | {summary_means['docling_full_corpus']['html_teds']:.4f} | {summary_means['docling_full_corpus']['pos_f1']:.4f} | {summary_means['docling_full_corpus']['grits_top']:.4f} | {summary_means['docling_full_corpus']['grits_con']:.4f} | {cost_summary['docling_full_warm_total_s']:.1f}s / {cost_summary['docling_full_cold_total_s']:.1f}s | {cost_summary['docling_full_median_cold_rss_mib']:.1f} MiB (cold) / {cost_summary['docling_full_warm_rss_mib']:.1f} MiB (warm) |",
        "",
        "## Paired Statistical Tests (10,000-draw Bootstrap 95% CI, Exact Wilcoxon)",
        "",
    ]
    for cname, mdict in paired_comparisons.items():
        lines.append(f"### `{cname}`")
        for m in metric_names:
            st = mdict[m]
            lines.append(f"- **{m}:** diff={st['mean_diff']:+.4f}, 95% CI=[{st['ci95_low']:+.4f}, {st['ci95_high']:+.4f}], Wilcoxon p={st['p_two_sided']:.4f}, W/T/L={st['wins']}/{st['ties']}/{st['losses']}")
        lines.append("")

    lines.append("## Per-Page Alarm Clearance Breakdown")
    lines.append("")
    lines.append("| Paper | Family | Page | Flagged Cells | Docling Tables | Emitted Table Meas. | Cleared? | Warm / Cold Docling (s) | Cold RSS (MiB) |")
    lines.append("| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
    for r in alarm_clearance_rows:
        lines.append(
            f"| {r['pmcid']} | {r['family']} | p{r['page']} | {r['flagged_numeric_cells']} | {r['docling_tables_found']} | {r['emitted_table_measurements']} | {'YES' if r['cleared'] else 'NO'} | {r['warm_docling_s']:.2f}s / {r['cold_docling_s']:.2f}s | {r['cold_docling_rss_mib']:.1f} |"
        )

    out_md = OUT_DIR / "REPORT.md"
    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"\nSaved {out_json} and {out_md}", flush=True)
    print("\n" + "\n".join(lines[:25]))


if __name__ == "__main__":
    main()
