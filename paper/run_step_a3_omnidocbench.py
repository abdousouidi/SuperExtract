#!/usr/bin/env python3
"""Phase A3: Public Benchmark Anchor — OmniDocBench v1.0 Born-Digital Academic Subset.

Zero tuning! Evaluates:
  1. Frozen SuperExtract Apex (M6.4)
  2. Docling 2.152.0 (--no-ocr, offline)
  3. Conservation-Gated Hybrid (Apex + SILENT_MEASUREMENT_DROP alarmed pages escalated to Docling)

Filters OmniDocBench v1.0 (981 pages -> 129 academic_literature -> 58 with HTML tables)
strictly to born-digital pages carrying a native PDF text layer (>= 20 PyMuPDF words),
stating the exact filter count transparently.
Scores HTML TEDS, Table F1, Pos-F1, GriTS_Top, and GriTS_Con with paired 10,000-draw
bootstrap 95% CIs (seed=42) and exact paired Wilcoxon signed-rank p-values, plus warm
wall time and OS peak RSS (ru_maxrss in MiB).
"""

from __future__ import annotations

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
V9_DIR = ROOT / "benchmarks" / "v9_unseen"
PUB_DIR = ROOT / "results" / "milestone_6_4_v12_pub"
A3_DIR = ROOT / "experiments" / "phase_a" / "a3_omnidocbench"
MANIFEST_PATH = A3_DIR / "manifest_v10.json"
DOCLING_PY = os.environ.get("DOCLING_PYTHON") or sys.executable

sys.path[:0] = [str(ROOT), str(V9_DIR), str(ROOT / "benchmarks"), str(ROOT / "paper"), str(PUB_DIR)]


def _rss_mib() -> float:
    raw = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if sys.platform == "darwin":
        return raw / (1024.0 * 1024.0)
    return raw / 1024.0


def _apex_worker(jobs_path: str, out_path: str) -> None:
    from superextract.pipeline import Pipeline

    jobs = json.loads(pathlib.Path(jobs_path).read_text(encoding="utf-8"))
    t0 = time.perf_counter()
    pipe = Pipeline(preset="apex")
    init_s = time.perf_counter() - t0

    results = {}
    for job in jobs:
        stem = job["stem"]
        ts = time.perf_counter()
        res = pipe.run(job["local_pdf"])
        g_dict = res.graph.to_dict() if res.graph else {}
        dt = time.perf_counter() - ts
        alarms = [
            a for a in (g_dict.get("metadata") or {}).get("conservation_audit", {}).get("alarms") or []
            if a.get("code") == "SILENT_MEASUREMENT_DROP"
        ]
        results[stem] = {
            "elapsed_s": round(dt, 4),
            "tables": g_dict.get("tables") or [],
            "drop_alarms": alarms,
            "n_tables": len(g_dict.get("tables") or []),
        }
        print(f"[a3-apex] {stem}: {dt:.2f}s tables={len(g_dict.get('tables') or [])} alarms={len(alarms)}", file=sys.stderr, flush=True)

    payload = {
        "init_s": round(init_s, 4),
        "total_warm_s": round(sum(r["elapsed_s"] for r in results.values()), 4),
        "peak_rss_mib": round(_rss_mib(), 2),
        "results": results,
    }
    pathlib.Path(out_path).write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")


def _docling_worker(jobs_path: str, out_path: str) -> None:
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    from docling.datamodel.base_models import InputFormat
    from docling.datamodel.pipeline_options import PdfPipelineOptions
    from docling.document_converter import DocumentConverter, PdfFormatOption

    jobs = json.loads(pathlib.Path(jobs_path).read_text(encoding="utf-8"))
    t0 = time.perf_counter()
    opts = PdfPipelineOptions(do_ocr=False)
    conv = DocumentConverter(format_options={InputFormat.PDF: PdfFormatOption(pipeline_options=opts)})
    conv.initialize_pipeline(InputFormat.PDF)
    init_s = time.perf_counter() - t0

    results = {}
    for job in jobs:
        stem = job["stem"]
        ts = time.perf_counter()
        res = conv.convert(job["local_pdf"])
        doc_dict = res.document.export_to_dict()
        dt = time.perf_counter() - ts
        results[stem] = {
            "elapsed_s": round(dt, 4),
            "doc_dict": doc_dict,
            "n_tables": len(doc_dict.get("tables") or []),
        }
        print(f"[a3-docling] {stem}: {dt:.2f}s tables={len(doc_dict.get('tables') or [])}", file=sys.stderr, flush=True)

    payload = {
        "init_s": round(init_s, 4),
        "total_warm_s": round(sum(r["elapsed_s"] for r in results.values()), 4),
        "peak_rss_mib": round(_rss_mib(), 2),
        "results": results,
    }
    pathlib.Path(out_path).write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")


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
    esc = lambda s: str(s or "").replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
    tr_list = []
    for r_idx, r in enumerate(rows):
        tag = "th" if r_idx == 0 else "td"
        tr_list.append("<tr>" + "".join(f"<{tag}>{esc(c)}</{tag}>" for c in r) + "</tr>")
    html_built = "<table>" + "".join(tr_list) + "</table>" if tr_list else ""
    grid = grits_mod.cells_to_grid(cells) if cells else grits_mod.rows_to_grid(rows)
    return html_built, rows, grid


def main() -> None:
    if len(sys.argv) == 4 and sys.argv[1] == "--worker-apex":
        _apex_worker(sys.argv[2], sys.argv[3])
        return
    if len(sys.argv) == 4 and sys.argv[1] == "--worker-docling":
        _docling_worker(sys.argv[2], sys.argv[3])
        return

    import pymupdf
    import eval_blind_holdout as ebh
    import score as scoring
    import posthoc_sensitivity as phs
    import compute_ijdar_stats_and_grits as grits_mod
    from superextract.graph.adapters import _parse_html_table, from_docling_json
    from superextract.pipeline import Pipeline

    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    raw_pages = manifest["pages"]

    # 1. Strict born-digital filter (>= 20 native PDF words on page 0)
    born_digital = []
    skipped_scanned = []
    for item in raw_pages:
        pdf_p = pathlib.Path(item["local_pdf"])
        with pymupdf.open(str(pdf_p)) as doc:
            n_words = len(doc[0].get_text("words")) if len(doc) > 0 else 0
        if n_words >= 20:
            item["native_word_count"] = n_words
            born_digital.append(item)
        else:
            skipped_scanned.append({"stem": item["stem"], "native_word_count": n_words})

    print(
        f"OmniDocBench v1.0 academic table pages: {len(raw_pages)} -> "
        f"born-digital={len(born_digital)}, skipped_scanned={len(skipped_scanned)}",
        flush=True,
    )

    cache_dir = A3_DIR / "cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    apex_cache = cache_dir / "apex_warm.json"
    docling_cache = cache_dir / "docling_warm.json"

    env = os.environ.copy()
    env["HF_HUB_OFFLINE"] = "1"
    env["TRANSFORMERS_OFFLINE"] = "1"
    this_script = str(pathlib.Path(__file__).resolve())

    with tempfile.TemporaryDirectory(prefix="phase_a3_omni_") as tmp_s:
        jobs_file = pathlib.Path(tmp_s) / "jobs.json"
        jobs_file.write_text(json.dumps(born_digital), encoding="utf-8")

        if apex_cache.exists():
            print("Loading cached Apex warm results...", flush=True)
            apex_out = json.loads(apex_cache.read_text(encoding="utf-8"))
        else:
            print(f"Running Frozen Apex on {len(born_digital)} born-digital OmniDocBench academic pages...", flush=True)
            subprocess.run([sys.executable, this_script, "--worker-apex", str(jobs_file), str(apex_cache)], check=True, env=env)
            apex_out = json.loads(apex_cache.read_text(encoding="utf-8"))

        if docling_cache.exists():
            print("Loading cached Docling warm results...", flush=True)
            docling_out = json.loads(docling_cache.read_text(encoding="utf-8"))
        else:
            print(f"Running Docling 2.152.0 on {len(born_digital)} born-digital OmniDocBench academic pages...", flush=True)
            subprocess.run([DOCLING_PY, this_script, "--worker-docling", str(jobs_file), str(docling_cache)], check=True, env=env)
            docling_out = json.loads(docling_cache.read_text(encoding="utf-8"))

    # 2. Evaluate Apex, Docling, and Conservation-Gated Hybrid
    pipe = Pipeline(preset="apex")
    stems = [x["stem"] for x in born_digital]
    systems_scores: dict[str, dict[str, dict[str, float]]] = {
        "superextract_apex": {},
        "hybrid_commit_on_clearance": {},
        "hybrid_unconditional_replace": {},
        "docling_2_152_0": {},
    }

    alarmed_stems = []
    cleared_stems = []
    escalated_docling_s = 0.0
    total_gold_tables = 0

    for item in born_digital:
        stem = item["stem"]
        gh = item["tables_html"]
        total_gold_tables += len(gh)
        gr = [_parse_html_table(h)[0] for h in gh]
        gg = [g for h in gh if (g := grits_mod.html_to_grid(h))[0]]

        # Apex tables
        ap_rec = apex_out["results"][stem]
        ap_html, ap_rows, ap_grids = [], [], []
        for t in ap_rec["tables"]:
            h_s, r_s, g = _apex_table_to_html_rows_grid(t)
            if r_s and g[0]:
                ap_html.append(h_s)
                ap_rows.append(r_s)
                ap_grids.append(g)

        # Docling tables
        dc_rec = docling_out["results"][stem]
        dc_html, dc_rows, dc_grids = [], [], []
        for tbl in dc_rec["doc_dict"].get("tables") or []:
            h_s, r_s = ebh._docling_table_to_html_and_rows(tbl)
            if r_s:
                g = grits_mod.html_to_grid(h_s)
                if g[0]:
                    dc_html.append(h_s)
                    dc_rows.append(r_s)
                    dc_grids.append(g)

        def _score(h_list, r_list, g_list):
            tf1 = scoring.table_structural_f1(r_list, gr)["f1"]
            teds = scoring.tables_macro_html_teds(h_list, gh)
            pf1 = phs.macro_pos_table_f1(r_list, gr)
            gtop, gcon = grits_mod.score_paper_grits(g_list, gg)
            return {
                "table_f1": round(tf1, 4),
                "html_teds": round(teds, 4),
                "pos_f1": round(pf1, 4),
                "grits_top": round(gtop, 4),
                "grits_con": round(gcon, 4),
            }

        systems_scores["superextract_apex"][stem] = _score(ap_html, ap_rows, ap_grids)
        systems_scores["docling_2_152_0"][stem] = _score(dc_html, dc_rows, dc_grids)

        has_alarm = len(ap_rec["drop_alarms"]) > 0
        if has_alarm:
            alarmed_stems.append(stem)
            escalated_docling_s += dc_rec["elapsed_s"]
            # Run SuperExtract binder on Docling output to test alarm clearance
            dg = from_docling_json(dc_rec["doc_dict"], source_path=stem)
            dres = pipe.run_on_graph(dg, si_normalize=True, fuse=True)
            d_meas = [m for m in (dres.graph.to_dict().get("measurements") or []) if str(m.get("source") or "").startswith("table")]
            cleared = len(d_meas) > 0 and len(dc_rows) > 0
            if cleared:
                cleared_stems.append(stem)

            # Unconditional replace when Docling yields >=1 table
            if dc_rows:
                systems_scores["hybrid_unconditional_replace"][stem] = dict(systems_scores["docling_2_152_0"][stem])
            else:
                systems_scores["hybrid_unconditional_replace"][stem] = dict(systems_scores["superextract_apex"][stem])

            # Commit-on-clearance
            if cleared:
                systems_scores["hybrid_commit_on_clearance"][stem] = dict(systems_scores["docling_2_152_0"][stem])
            else:
                systems_scores["hybrid_commit_on_clearance"][stem] = dict(systems_scores["superextract_apex"][stem])
        else:
            systems_scores["hybrid_unconditional_replace"][stem] = dict(systems_scores["superextract_apex"][stem])
            systems_scores["hybrid_commit_on_clearance"][stem] = dict(systems_scores["superextract_apex"][stem])

    metric_names = ("table_f1", "html_teds", "pos_f1", "grits_top", "grits_con")
    summary_means = {
        sys_name: {m: round(statistics.mean(per_p[s][m] for s in stems), 4) for m in metric_names}
        for sys_name, per_p in systems_scores.items()
    }

    def _paired(sys_a: str, sys_b: str) -> dict[str, Any]:
        out = {}
        for m in metric_names:
            xa = [systems_scores[sys_a][s][m] for s in stems]
            xb = [systems_scores[sys_b][s][m] for s in stems]
            out[m] = {
                **grits_mod.paired_bootstrap_ci(xa, xb, n_boot=10000, seed=42),
                **grits_mod.wilcoxon_signed_rank(xa, xb),
            }
        return out

    paired = {
        "apex_minus_docling": _paired("superextract_apex", "docling_2_152_0"),
        "hybrid_uncond_minus_apex": _paired("hybrid_unconditional_replace", "superextract_apex"),
        "hybrid_commit_minus_apex": _paired("hybrid_commit_on_clearance", "superextract_apex"),
        "hybrid_uncond_minus_docling": _paired("hybrid_unconditional_replace", "docling_2_152_0"),
    }

    cost = {
        "apex_init_s": apex_out["init_s"],
        "apex_total_warm_s": apex_out["total_warm_s"],
        "apex_peak_rss_mib": apex_out["peak_rss_mib"],
        "docling_init_s": docling_out["init_s"],
        "docling_total_warm_s": docling_out["total_warm_s"],
        "docling_peak_rss_mib": docling_out["peak_rss_mib"],
        "hybrid_alarmed_pages": len(alarmed_stems),
        "hybrid_alarmed_pct": round(100.0 * len(alarmed_stems) / max(1, len(born_digital)), 2),
        "hybrid_cleared_pages": len(cleared_stems),
        "hybrid_escalated_docling_warm_s": round(escalated_docling_s, 2),
        "hybrid_total_warm_excl_init_s": round(apex_out["total_warm_s"] + escalated_docling_s, 2),
        "hybrid_total_warm_incl_init_s": round(apex_out["total_warm_s"] + (docling_out["init_s"] if alarmed_stems else 0.0) + escalated_docling_s, 2),
    }

    result = {
        "dataset": "OmniDocBench v1.0 (CVPR 2025) — Born-Digital Academic Literature Table Subset",
        "filter_audit": {
            "total_omnidocbench_pages": manifest["total_omnidocbench_pages"],
            "academic_literature_pages": manifest["academic_literature_pages"],
            "academic_with_html_tables": manifest["academic_literature_with_html_tables"],
            "born_digital_kept": len(born_digital),
            "skipped_scanned_lt20_words": len(skipped_scanned),
            "total_gold_tables": total_gold_tables,
        },
        "summary_means": summary_means,
        "paired_comparisons": paired,
        "cost": cost,
        "alarmed_stems": alarmed_stems,
        "cleared_stems": cleared_stems,
        "per_page_scores": systems_scores,
    }

    out_json = A3_DIR / "results.json"
    out_json.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    lines = [
        "# Phase A3: External Public Benchmark Verification — OmniDocBench v1.0 Born-Digital Academic Subset",
        "",
        f"- **Filter funnel:** 981 total OmniDocBench v1.0 pages -> 129 `academic_literature` -> 58 with HTML table GT -> **{len(born_digital)} born-digital pages** (`{total_gold_tables}` gold tables; {len(skipped_scanned)} scanned/image-only pages with <20 native words skipped).",
        f"- **Conservation-gated escalation:** {len(alarmed_stems)}/{len(born_digital)} pages (`{cost['hybrid_alarmed_pct']:.1f}%`) triggered `SILENT_MEASUREMENT_DROP`; {len(cleared_stems)}/{len(alarmed_stems)} cleared by Docling visual escalation.",
        "",
        "## Table 8b: OmniDocBench Born-Digital Academic Subset Results",
        "",
        "| System | Escalated Pages | Table F1 | HTML TEDS | Pos-F1 | GriTS_Top | GriTS_Con | Warm Time (s) | Peak RSS (MiB) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        f"| SuperExtract Apex (M6.4) | 0/{len(born_digital)} (0.0%) | {summary_means['superextract_apex']['table_f1']:.4f} | {summary_means['superextract_apex']['html_teds']:.4f} | {summary_means['superextract_apex']['pos_f1']:.4f} | {summary_means['superextract_apex']['grits_top']:.4f} | {summary_means['superextract_apex']['grits_con']:.4f} | {cost['apex_total_warm_s']:.1f}s | {cost['apex_peak_rss_mib']:.1f} |",
        f"| Hybrid Commit-on-Clearance | {len(alarmed_stems)}/{len(born_digital)} ({cost['hybrid_alarmed_pct']:.1f}%) | {summary_means['hybrid_commit_on_clearance']['table_f1']:.4f} | {summary_means['hybrid_commit_on_clearance']['html_teds']:.4f} | {summary_means['hybrid_commit_on_clearance']['pos_f1']:.4f} | {summary_means['hybrid_commit_on_clearance']['grits_top']:.4f} | {summary_means['hybrid_commit_on_clearance']['grits_con']:.4f} | {cost['hybrid_total_warm_incl_init_s']:.1f}s | {cost['apex_peak_rss_mib']:.1f} (unalarmed) / {cost['docling_peak_rss_mib']:.1f} (esc.) |",
        f"| Hybrid Unconditional Replace | {len(alarmed_stems)}/{len(born_digital)} ({cost['hybrid_alarmed_pct']:.1f}%) | {summary_means['hybrid_unconditional_replace']['table_f1']:.4f} | {summary_means['hybrid_unconditional_replace']['html_teds']:.4f} | {summary_means['hybrid_unconditional_replace']['pos_f1']:.4f} | {summary_means['hybrid_unconditional_replace']['grits_top']:.4f} | {summary_means['hybrid_unconditional_replace']['grits_con']:.4f} | {cost['hybrid_total_warm_incl_init_s']:.1f}s | {cost['apex_peak_rss_mib']:.1f} (unalarmed) / {cost['docling_peak_rss_mib']:.1f} (esc.) |",
        f"| Docling 2.152.0 (Full) | {len(born_digital)}/{len(born_digital)} (100%) | {summary_means['docling_2_152_0']['table_f1']:.4f} | {summary_means['docling_2_152_0']['html_teds']:.4f} | {summary_means['docling_2_152_0']['pos_f1']:.4f} | {summary_means['docling_2_152_0']['grits_top']:.4f} | {summary_means['docling_2_152_0']['grits_con']:.4f} | {cost['docling_total_warm_s']:.1f}s (+{cost['docling_init_s']:.1f}s init) | {cost['docling_peak_rss_mib']:.1f} |",
        "",
    ]
    out_md = A3_DIR / "REPORT.md"
    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"\nSaved {out_json} and {out_md}", flush=True)
    print("\n".join(lines))


if __name__ == "__main__":
    main()
