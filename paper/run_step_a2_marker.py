#!/usr/bin/env python3
"""Phase A2 (Comparator 1): Marker 2.2.0 (--mode fast, Indra ONNX) on Frozen Pub-Eval (v12_pub).

Runs Marker 2.2.0 in isolated per-paper subprocesses across all 27 frozen Pub-Eval PDFs
(benchmarks/v12_pub/manifest.json), records exact OS peak RSS (/usr/bin/time -l) and wall time,
extracts span-preserved HTML tables from Marker's JSON output, and scores with the exact frozen
Table F1, HTML TEDS, Pos-F1, GriTS_Top, and GriTS_Con evaluators + paired bootstrap CIs & Wilcoxon.
"""

from __future__ import annotations

import json
import os
import pathlib
import re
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
OUT_DIR = ROOT / "experiments" / "phase_a" / "a2_comparators"
CACHE_DIR = OUT_DIR / "cache" / "marker_2_2_0"

sys.path[:0] = [str(ROOT), str(V9_DIR), str(ROOT / "benchmarks"), str(ROOT / "paper"), str(PUB_DIR)]

MARKER_BIN = os.environ.get("MARKER_BIN") or shutil.which("marker_single") or "marker_single"


def _resolve_pdf(paper: dict) -> pathlib.Path:
    rel = V12_DIR / "sources" / paper["pmcid"] / "article.pdf"
    if rel.exists():
        return rel
    return pathlib.Path(paper["pdf_path"])


def _extract_marker_tables(marker_json: dict[str, Any]) -> tuple[list[str], list[list[list[str]]]]:
    """Extract span-preserved HTML tables and row grids from Marker 2.2.0 JSON."""
    from superextract.graph.adapters import _parse_html_table

    html_tables: list[str] = []
    row_tables: list[list[list[str]]] = []

    def _walk(node: Any) -> None:
        if isinstance(node, dict):
            btype = str(node.get("block_type") or "")
            if btype == "Table":
                h = str(node.get("html") or "")
                if h and "<tr" in h.lower():
                    rows = _parse_html_table(h)[0]
                    if rows and any(any(str(c).strip() for c in r) for r in rows):
                        html_tables.append(h)
                        row_tables.append(rows)
                return  # Don't recurse inside a Table block
            for ch in node.get("children") or []:
                _walk(ch)
        elif isinstance(node, list):
            for item in node:
                _walk(item)

    _walk(marker_json)
    return html_tables, row_tables


def run_marker_one(paper: dict) -> dict[str, Any]:
    pmc = paper["pmcid"]
    cache_path = CACHE_DIR / f"{pmc}.json"
    if cache_path.is_file():
        return json.loads(cache_path.read_text(encoding="utf-8"))

    pdf_path = _resolve_pdf(paper)
    env = dict(os.environ)
    env["HF_HUB_OFFLINE"] = "1"
    env["TRANSFORMERS_OFFLINE"] = "1"

    with tempfile.TemporaryDirectory(prefix=f"marker_{pmc}_") as tmp_s:
        out_dir = pathlib.Path(tmp_s)
        t0 = time.perf_counter()
        proc = subprocess.run(
            [
                "/usr/bin/time",
                "-l",
                MARKER_BIN,
                str(pdf_path),
                "--mode",
                "fast",
                "--output_format",
                "json",
                "--output_dir",
                str(out_dir),
            ],
            env=env,
            capture_output=True,
            text=True,
            timeout=300,
            check=False,
        )
        elapsed_s = time.perf_counter() - t0
        peak_rss_mib = 0.0
        m_rss = re.search(r"(\d+)\s+maximum resident set size", proc.stderr or "")
        if m_rss:
            peak_rss_mib = round(int(m_rss.group(1)) / (1024.0 * 1024.0), 2)

        json_files = [p for p in out_dir.rglob("*.json") if not p.name.endswith("_meta.json")]
        if proc.returncode != 0 or not json_files:
            rec = {
                "status": f"failed(rc={proc.returncode})",
                "elapsed_s": round(elapsed_s, 3),
                "peak_rss_mib": peak_rss_mib,
                "html_tables": [],
                "row_tables": [],
                "stderr_tail": (proc.stderr or "")[-400:],
            }
        else:
            doc_json = json.loads(json_files[0].read_text(encoding="utf-8"))
            html_tables, row_tables = _extract_marker_tables(doc_json)
            rec = {
                "status": "ok",
                "elapsed_s": round(elapsed_s, 3),
                "peak_rss_mib": peak_rss_mib,
                "html_tables": html_tables,
                "row_tables": row_tables,
            }

    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cache_path.write_text(json.dumps(rec, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(
        f"[marker-2.2.0] [{paper['family']}] {pmc}: status={rec['status']} "
        f"{rec['elapsed_s']:.2f}s rss={rec['peak_rss_mib']:.1f}MiB tables={len(rec['row_tables'])}",
        flush=True,
    )
    return rec


def main() -> None:
    import score as scoring
    import posthoc_sensitivity as phs
    import compute_ijdar_stats_and_grits as grits_mod
    from superextract.graph.adapters import _parse_html_table

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    manifest = json.loads((V12_DIR / "manifest.json").read_text(encoding="utf-8"))["papers"]
    gold = json.loads((V12_DIR / "gold.json").read_text(encoding="utf-8"))
    bc_v12 = json.loads((PUB_DIR / "baselines_comparison.json").read_text(encoding="utf-8"))
    grits_v12 = json.loads((PUB_DIR / "ijdar_stats_and_grits.json").read_text(encoding="utf-8"))

    papers = [p["pmcid"] for p in manifest]
    per_paper: dict[str, dict[str, Any]] = {}
    ok_count = 0

    for p in manifest:
        pmc = p["pmcid"]
        rec = run_marker_one(p)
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
            "peak_rss_mib": rec["peak_rss_mib"],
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

    # Direct Pos-F1 for Apex
    apex_pos = []
    for pmc in papers:
        g_apex = json.loads((PUB_DIR / "raw" / pmc / "m6_4_on.json").read_text(encoding="utf-8"))["graph"]
        gr = [_parse_html_table(t["html"])[0] for t in gold[pmc]["tables"]]
        apex_pos.append(phs.macro_pos_table_f1(scoring.apex_records(g_apex)["rows"], gr))

    m_tf1 = [per_paper[pmc]["table_f1"] for pmc in papers]
    m_teds = [per_paper[pmc]["html_teds"] for pmc in papers]
    m_pos = [per_paper[pmc]["pos_f1"] for pmc in papers]
    m_gtop = [per_paper[pmc]["grits_top"] for pmc in papers]
    m_gcon = [per_paper[pmc]["grits_con"] for pmc in papers]

    paired_apex_minus_marker = {}
    for mname, xa, xb in (
        ("table_f1", apex_tf1, m_tf1),
        ("html_teds", apex_teds, m_teds),
        ("pos_f1", apex_pos, m_pos),
        ("grits_top", apex_gtop, m_gtop),
        ("grits_con", apex_gcon, m_gcon),
    ):
        paired_apex_minus_marker[mname] = {
            **grits_mod.paired_bootstrap_ci(xa, xb, n_boot=10000, seed=42),
            **grits_mod.wilcoxon_signed_rank(xa, xb),
        }

    times = [per_paper[pmc]["elapsed_s"] for pmc in papers]
    rss_vals = [per_paper[pmc]["peak_rss_mib"] for pmc in papers]
    summary = {
        "system": "marker_2.2.0_fast_indra_onnx",
        "hardware": "Apple M1 (8 GB RAM), CPU ONNX",
        "n_papers": len(papers),
        "n_ok": ok_count,
        "crash_timeout_rate": round(1.0 - ok_count / len(papers), 4),
        "table_f1": round(statistics.mean(m_tf1), 4),
        "html_teds": round(statistics.mean(m_teds), 4),
        "pos_f1": round(statistics.mean(m_pos), 4),
        "grits_top": round(statistics.mean(m_gtop), 4),
        "grits_con": round(statistics.mean(m_gcon), 4),
        "total_cold_s": round(sum(times), 2),
        "median_s": round(statistics.median(times), 2),
        "p95_s": round(sorted(times)[int(round(0.95 * (len(times) - 1)))], 2),
        "median_peak_rss_mib": round(statistics.median(rss_vals), 2),
        "max_peak_rss_mib": round(max(rss_vals), 2),
        "paired_apex_minus_marker": paired_apex_minus_marker,
        "per_paper": per_paper,
    }
    out_json = OUT_DIR / "marker_2_2_0_results.json"
    out_json.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"\nSaved {out_json}", flush=True)
    print(
        f"Marker 2.2.0 Summary ({ok_count}/27 ok): Table F1={summary['table_f1']:.4f}, "
        f"HTML TEDS={summary['html_teds']:.4f}, Pos-F1={summary['pos_f1']:.4f}, "
        f"GriTS_Top={summary['grits_top']:.4f}, GriTS_Con={summary['grits_con']:.4f}, "
        f"Total={summary['total_cold_s']:.1f}s, Med RSS={summary['median_peak_rss_mib']:.1f} MiB",
        flush=True,
    )


if __name__ == "__main__":
    main()
