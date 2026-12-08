#!/usr/bin/env python3
"""Warm-daemon matched-boundary benchmark: Docling 2.152.0 vs. SuperExtract Apex
across all 27 frozen Pub-Eval (v12_pub) PDFs in persistent single processes.

Measures:
  - Initialization / model-load time (s)
  - Warm per-document wall time (total, median, mean, p95) under matched JSON export
  - Persistent parent-process OS peak RSS (ru_maxrss in MiB)

Zero fabrication: runs live against the 27 SHA-256-verified PDFs in
benchmarks/v12_pub/manifest.json.
"""

from __future__ import annotations

import json
import os
import pathlib
import resource
import statistics
import subprocess
import sys
import time

import shutil

ROOT = pathlib.Path(__file__).resolve().parent.parent
MANIFEST = ROOT / "benchmarks" / "v12_pub" / "manifest.json"
OUT_JSON = ROOT / "results" / "milestone_6_4_v12_pub" / "warm_benchmark.json"


def _resolve_docling_python() -> str:
    env_py = os.environ.get("DOCLING_PYTHON")
    if env_py and pathlib.Path(env_py).exists():
        return env_py
    cli = shutil.which("docling")
    if cli:
        first = pathlib.Path(cli).read_text(encoding="utf-8", errors="ignore").splitlines()[0]
        if first.startswith("#!"):
            cand = first[2:].strip().split()[0]
            if pathlib.Path(cand).exists():
                return cand
    return sys.executable


def _resolve_pdf(paper: dict) -> str:
    rel = ROOT / "benchmarks" / "v12_pub" / "sources" / paper["pmcid"] / "article.pdf"
    if rel.exists():
        return str(rel)
    return paper["pdf_path"]


def _rss_mib() -> float:
    raw = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    # macOS returns bytes; Linux returns KiB
    if sys.platform == "darwin":
        return raw / (1024.0 * 1024.0)
    return raw / 1024.0


def _p95(vals: list[float]) -> float:
    s = sorted(vals)
    idx = min(len(s) - 1, int(round(0.95 * (len(s) - 1))))
    return s[idx]


def run_docling_worker() -> None:
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    from docling.datamodel.base_models import InputFormat
    from docling.datamodel.pipeline_options import PdfPipelineOptions
    from docling.document_converter import DocumentConverter, PdfFormatOption

    papers = json.loads(MANIFEST.read_text())["papers"]
    t0 = time.perf_counter()
    opts = PdfPipelineOptions(do_ocr=False)
    conv = DocumentConverter(format_options={InputFormat.PDF: PdfFormatOption(pipeline_options=opts)})
    conv.initialize_pipeline(InputFormat.PDF)
    init_s = time.perf_counter() - t0

    per_paper = {}
    times = []
    for p in papers:
        pmcid = p["pmcid"]
        pdf_path = _resolve_pdf(p)
        ts = time.perf_counter()
        res = conv.convert(pdf_path)
        payload = json.dumps(res.document.export_to_dict())
        dt = time.perf_counter() - ts
        times.append(dt)
        per_paper[pmcid] = {"elapsed_s": round(dt, 4), "json_bytes": len(payload)}
        print(f"[warm-docling] {pmcid}: {dt:.2f}s ({len(payload)} bytes)", file=sys.stderr, flush=True)

    out = {
        "system": "docling_2.152.0_warm",
        "init_s": round(init_s, 4),
        "total_warm_s": round(sum(times), 4),
        "median_s": round(statistics.median(times), 4),
        "mean_s": round(statistics.mean(times), 4),
        "p95_s": round(_p95(times), 4),
        "peak_rss_mib": round(_rss_mib(), 2),
        "n_papers": len(times),
        "accelerator_setting": str(getattr(opts.accelerator_options, "device", "default")),
        "per_paper": per_paper,
    }
    print(json.dumps(out))


def run_apex_worker() -> None:
    from superextract.pipeline import Pipeline

    papers = json.loads(MANIFEST.read_text())["papers"]
    t0 = time.perf_counter()
    pipe = Pipeline(preset="apex")
    init_s = time.perf_counter() - t0

    per_paper = {}
    times = []
    for p in papers:
        pmcid = p["pmcid"]
        pdf_path = _resolve_pdf(p)
        ts = time.perf_counter()
        res = pipe.run(pdf_path)
        payload = json.dumps(res.graph.to_dict())
        dt = time.perf_counter() - ts
        times.append(dt)
        per_paper[pmcid] = {"elapsed_s": round(dt, 4), "json_bytes": len(payload)}
        print(f"[warm-apex]    {pmcid}: {dt:.2f}s ({len(payload)} bytes)", file=sys.stderr, flush=True)

    out = {
        "system": "superextract_apex_warm",
        "init_s": round(init_s, 4),
        "total_warm_s": round(sum(times), 4),
        "median_s": round(statistics.median(times), 4),
        "mean_s": round(statistics.mean(times), 4),
        "p95_s": round(_p95(times), 4),
        "peak_rss_mib": round(_rss_mib(), 2),
        "n_papers": len(times),
        "per_paper": per_paper,
    }
    print(json.dumps(out))


def main() -> None:
    if len(sys.argv) == 2 and sys.argv[1] == "--worker-docling":
        run_docling_worker()
        return
    if len(sys.argv) == 2 and sys.argv[1] == "--worker-apex":
        run_apex_worker()
        return

    env = os.environ.copy()
    env["HF_HUB_OFFLINE"] = "1"
    env["TRANSFORMERS_OFFLINE"] = "1"

    apex_py = sys.executable
    docling_py = _resolve_docling_python()
    print("Running Warm Apex (27 frozen Pub-Eval PDFs, matched JSON export)...", flush=True)
    p_apex = subprocess.run(
        [apex_py, str(pathlib.Path(__file__).resolve()), "--worker-apex"],
        capture_output=True, text=True, check=True, env=env,
    )
    apex_res = json.loads(p_apex.stdout.strip().splitlines()[-1])

    print("Running Warm Docling 2.152.0 (27 frozen Pub-Eval PDFs, matched JSON export)...", flush=True)
    p_doc = subprocess.run(
        [docling_py, str(pathlib.Path(__file__).resolve()), "--worker-docling"],
        capture_output=True, text=True, check=True, env=env,
    )
    doc_res = json.loads(p_doc.stdout.strip().splitlines()[-1])

    summary = {
        "protocol": "Persistent single-process warm daemon across 27 frozen Pub-Eval PDFs; matched JSON-only serialization; offline mode; single run per arm.",
        "apex_warm": apex_res,
        "docling_warm": doc_res,
        "ratios": {
            "rss_docling_over_apex": round(doc_res["peak_rss_mib"] / apex_res["peak_rss_mib"], 2),
            "warm_time_docling_over_apex": round(doc_res["total_warm_s"] / apex_res["total_warm_s"], 2),
            "warm_p95_docling_over_apex": round(doc_res["p95_s"] / apex_res["p95_s"], 2),
        },
    }
    OUT_JSON.write_text(json.dumps(summary, indent=2))
    print(f"\nSaved {OUT_JSON}")
    print(f"Warm Apex   : init={apex_res['init_s']:.2f}s, total={apex_res['total_warm_s']:.1f}s, med={apex_res['median_s']:.2f}s, p95={apex_res['p95_s']:.2f}s, peak_rss={apex_res['peak_rss_mib']:.1f} MiB")
    print(f"Warm Docling: init={doc_res['init_s']:.2f}s, total={doc_res['total_warm_s']:.1f}s, med={doc_res['median_s']:.2f}s, p95={doc_res['p95_s']:.2f}s, peak_rss={doc_res['peak_rss_mib']:.1f} MiB (accel={doc_res['accelerator_setting']})")
    print(f"Ratios      : RSS={summary['ratios']['rss_docling_over_apex']}x, Warm Time={summary['ratios']['warm_time_docling_over_apex']}x, Warm p95={summary['ratios']['warm_p95_docling_over_apex']}x")


if __name__ == "__main__":
    main()
