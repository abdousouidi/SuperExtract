"""Bottleneck monitor and automated scaling-complexity self-check for SuperExtract."""

from __future__ import annotations

import argparse
import json
from math import isfinite
from pathlib import Path
import random
import sys
import tempfile
import time
from typing import Any

_REPO_ROOT = str(Path(__file__).resolve().parent.parent)
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from superextract.eval.metrics import (  # noqa: E402
    _max_weight_matching,
    exact_levenshtein_cer,
    normalized_edit_similarity,
    table_teds,
)


class BottleneckMonitor:
    """Track per-job extraction and evaluation latency, emit live progress, and flag bottlenecks."""

    def __init__(
        self,
        *,
        total_jobs: int = 0,
        extract_warn_s: float = 30.0,
        eval_warn_s: float = 3.0,
        live_progress: bool = True,
    ) -> None:
        self.total_jobs = int(total_jobs)
        self.extract_warn_s = float(extract_warn_s)
        self.eval_warn_s = float(eval_warn_s)
        self.live_progress = bool(live_progress)
        self.records: list[dict[str, Any]] = []
        self.warnings: list[dict[str, Any]] = []

    def record(
        self,
        suite: str,
        doc_id: str,
        extractor: str,
        extract_s: float,
        eval_s: float,
        *,
        status: str = "ok",
        peak_rss_mb: float = 0.0,
    ) -> dict[str, Any]:
        entry = {
            "suite": suite,
            "doc_id": doc_id,
            "extractor": extractor,
            "extract_s": round(float(extract_s), 4),
            "eval_s": round(float(eval_s), 4),
            "total_s": round(float(extract_s) + float(eval_s), 4),
            "peak_rss_mb": round(float(peak_rss_mb), 2),
            "status": status,
        }
        self.records.append(entry)
        idx = len(self.records)
        prefix = f"[{idx}/{self.total_jobs}]" if self.total_jobs > 0 else f"[{idx}]"
        if self.live_progress:
            print(
                f"{prefix} {suite} | {doc_id} | {extractor}: "
                f"extract={extract_s:.2f}s eval={eval_s:.2f}s rss={peak_rss_mb:.1f}MB ({status})",
                file=sys.stderr,
                flush=True,
            )

        if extract_s > self.extract_warn_s:
            w = {
                "stage": "extract",
                "suite": suite,
                "doc_id": doc_id,
                "extractor": extractor,
                "elapsed_s": round(float(extract_s), 4),
                "budget_s": self.extract_warn_s,
                "message": f"{extractor} on {doc_id} extract took {extract_s:.2f}s (> {self.extract_warn_s:.1f}s)",
            }
            self.warnings.append(w)
            if self.live_progress:
                print(f"[BOTTLENECK] {w['message']}", file=sys.stderr, flush=True)

        if eval_s > self.eval_warn_s:
            w = {
                "stage": "eval",
                "suite": suite,
                "doc_id": doc_id,
                "extractor": extractor,
                "elapsed_s": round(float(eval_s), 4),
                "budget_s": self.eval_warn_s,
                "message": f"{extractor} on {doc_id} eval took {eval_s:.2f}s (> {self.eval_warn_s:.1f}s)",
            }
            self.warnings.append(w)
            if self.live_progress:
                print(f"[BOTTLENECK] {w['message']}", file=sys.stderr, flush=True)

        if status != "ok":
            w = {
                "stage": "worker_status",
                "suite": suite,
                "doc_id": doc_id,
                "extractor": extractor,
                "elapsed_s": round(float(extract_s), 4),
                "budget_s": self.extract_warn_s,
                "message": f"{extractor} on {doc_id} exited with status={status}",
            }
            self.warnings.append(w)
            if self.live_progress:
                print(f"[BOTTLENECK] {w['message']}", file=sys.stderr, flush=True)

        return entry

    def summary(self) -> dict[str, Any]:
        total_extract = sum(r["extract_s"] for r in self.records)
        total_eval = sum(r["eval_s"] for r in self.records)
        slowest_extract = sorted(self.records, key=lambda r: r["extract_s"], reverse=True)[:5]
        slowest_eval = sorted(self.records, key=lambda r: r["eval_s"], reverse=True)[:5]
        return {
            "total_jobs": len(self.records),
            "total_extract_s": round(total_extract, 3),
            "total_eval_s": round(total_eval, 3),
            "extract_warn_s": self.extract_warn_s,
            "eval_warn_s": self.eval_warn_s,
            "warning_count": len(self.warnings),
            "warnings": list(self.warnings),
            "slowest_extract": slowest_extract,
            "slowest_eval": slowest_eval,
        }


def _build_synthetic_20page_pdf(pdf_path: Path) -> None:
    import pymupdf

    doc = pymupdf.open()
    try:
        for p in range(1, 21):
            page = doc.new_page(width=612, height=792)
            page.insert_text((72, 72), f"{p}. Experimental Metrology Run {p}", fontsize=13)
            y = 104.0
            for k in range(12):
                page.insert_text(
                    (72, y),
                    f"Sample SC-{p}-{k} achieved thermal conductivity of {12.5 + k * 0.4:.1f} W/mK at {300 + k} K.",
                    fontsize=10,
                )
                y += 18.0
        doc.save(str(pdf_path))
    finally:
        doc.close()


def _build_plot_table_pdf(pdf_path: Path, *, pages: int = 20, rows: int = 50) -> None:
    """Build a 20-page PDF with one 50-row borderless table and one vector plot."""
    import pymupdf

    doc = pymupdf.open()
    try:
        for p in range(1, pages + 1):
            page = doc.new_page(width=612, height=792)
            page.insert_text((72, 72), f"{p}. Borderless Table and Vector Figure", fontsize=13)
            if p == 10:
                page.insert_text((72, 104), "Sample", fontsize=9)
                page.insert_text((220, 104), "Temperature", fontsize=9)
                page.insert_text((330, 104), "Signal", fontsize=9)
                page.insert_text((430, 104), "Uncertainty", fontsize=9)
                y = 120.0
                for k in range(rows):
                    page.insert_text((72, y), f"SC-{p}-{k}", fontsize=8.5)
                    page.insert_text((220, y), f"{300 + k}", fontsize=8.5)
                    page.insert_text((330, y), f"{12.5 + 0.4 * k:.1f}", fontsize=8.5)
                    page.insert_text((430, y), f"0.{k % 9 + 1}", fontsize=8.5)
                    y += 12.0
            elif p == 11:
                page.draw_line((150, 420), (450, 420), width=1.0)
                page.draw_line((150, 120), (150, 420), width=1.0)
                for k in range(25):
                    x = 150.0 + 12.0 * k
                    page.draw_line((x, 420), (x, 426), width=0.8)
                    y = 420.0 - 11.0 * k
                    page.draw_line((144, y), (150, y), width=0.8)
                for k in range(24):
                    x0 = 150.0 + 12.0 * k
                    y0 = 380.0 - 7.0 * ((k * 7) % 19)
                    page.draw_line((x0, y0), (x0 + 12.0, y0 + 6.0 - 4.0 * (k % 5)), width=1.2)
                page.insert_text((150, 444), "Fig. 1 Synthetic response versus sweep index.", fontsize=9)
            else:
                y = 104.0
                for k in range(8):
                    page.insert_text(
                        (72, y),
                        f"Page {p} reports stable metrology sample {k} at {300 + k} K.",
                        fontsize=10,
                    )
                    y += 18.0
        doc.save(str(pdf_path))
    finally:
        doc.close()


def run_bottleneck_self_check() -> dict[str, Any]:
    """Run deterministic scale-stress benchmarks verifying linear/fast behavior within budgets."""
    checks: list[dict[str, Any]] = []
    t_start = time.perf_counter()

    # Prepare ~220k-char modified scientific prose pair (similar to a 62-page paper).
    rng = random.Random(42)
    vocab = [
        "graphene", "synthesis", "catalyst", "nickel", "copper", "substrate",
        "methane", "temperature", "conductivity", "layer", "ramps", "defect",
        "spectrum", "mobility", "annealing", "pressure", "chamber", "domain",
    ]
    words_ref = [rng.choice(vocab) for _ in range(25_000)]
    words_pred = list(words_ref)
    for idx in range(0, len(words_pred), 20):
        words_pred[idx] = "modified" if idx % 40 == 0 else words_pred[idx] + "s"
    ref_220k = " ".join(words_ref)
    pred_220k = " ".join(words_pred)

    # 1. normalized_edit_similarity (220k chars)
    t0 = time.perf_counter()
    sim = normalized_edit_similarity(pred_220k, ref_220k)
    dt_sim = time.perf_counter() - t0
    checks.append(
        {
            "name": "normalized_edit_similarity_220k",
            "elapsed_s": round(dt_sim, 4),
            "budget_s": 1.5,
            "passed": dt_sim <= 1.5 and 0.70 <= sim <= 0.99,
            "detail": f"chars={len(ref_220k)}, sim={sim:.4f}",
        }
    )

    # 2. exact_levenshtein_cer (220k chars)
    t0 = time.perf_counter()
    cer = exact_levenshtein_cer(pred_220k, ref_220k)
    dt_cer = time.perf_counter() - t0
    checks.append(
        {
            "name": "exact_levenshtein_cer_220k",
            "elapsed_s": round(dt_cer, 4),
            "budget_s": 1.5,
            "passed": dt_cer <= 1.5 and 0.01 <= cer <= 0.30,
            "detail": f"chars={len(ref_220k)}, cer={cer:.4f}",
        }
    )

    # 3. _max_weight_matching on 800x800 sparse unit-bucket matrix (40 units x 20 items)
    mat_800 = [[0.0] * 800 for _ in range(800)]
    for bucket in range(40):
        base = bucket * 20
        for r in range(base, base + 20):
            for c in range(base, base + 20):
                mat_800[r][c] = 1.0 - 0.001 * abs(r - c)
    t0 = time.perf_counter()
    matches = _max_weight_matching(mat_800)
    dt_hung = time.perf_counter() - t0
    checks.append(
        {
            "name": "max_weight_matching_800x800_sparse",
            "elapsed_s": round(dt_hung, 4),
            "budget_s": 0.5,
            "passed": dt_hung <= 0.5 and len(matches) == 800,
            "detail": f"matches={len(matches)}",
        }
    )

    # 4. table_teds on 40x8 prose-heavy review tables
    tbl_a = [["Method", "Catalyst", "Temp (°C)", "Pressure (MPa)", "Yield (%)", "Conductivity (W/mK)", "Stability", "Ref"]]
    tbl_b = [list(tbl_a[0])]
    for r in range(1, 40):
        long_note = f"Deposited bilayer graphene film annealed under Ar/H2 flow step {r} with grain size {10 + r} µm"
        tbl_a.append([f"M-{r}", f"CuNi-{r}", f"{900 + r}", f"{0.1 * r:.1f}", f"{80 + (r % 15)}.4", f"{120 + r}.0", long_note, f"[{r}]"])
        tbl_b.append([f"M-{r}", f"CuNi-{r}", f"{900 + r}", f"{0.1 * r:.1f}", f"{80 + (r % 15)}.5", f"{120 + r}.0", long_note + " ok", f"[{r}]"])
    t0 = time.perf_counter()
    teds = table_teds(tbl_a, tbl_b)
    dt_teds = time.perf_counter() - t0
    checks.append(
        {
            "name": "table_teds_40x8_prose",
            "elapsed_s": round(dt_teds, 4),
            "budget_s": 1.0,
            "passed": dt_teds <= 1.0 and teds > 0.85,
            "detail": f"teds={teds:.4f}",
        }
    )

    # 5. End-to-end Pipeline(verify_numbers="off") on 20-page PDF
    from superextract.pipeline import Pipeline
    from superextract.normalize.si import extract_si_quantities

    with tempfile.TemporaryDirectory(prefix="se_perf_guard_") as tmpdir:
        pdf_20 = Path(tmpdir) / "perf_20p.pdf"
        _build_synthetic_20page_pdf(pdf_20)
        t0 = time.perf_counter()
        res = Pipeline(verify_numbers="off").run(pdf_20, si_normalize=True)
        dt_pipe = time.perf_counter() - t0
        checks.append(
            {
                "name": "pipeline_20page_verify_off",
                "elapsed_s": round(dt_pipe, 4),
                "budget_s": 5.0,
                "passed": dt_pipe <= 5.0 and len(res.measurements) >= 200,
                "detail": f"measurements={len(res.measurements)}",
            }
        )

    # 6. Dense CODATA pattern string (~60k chars, 7500 tokens) must scale O(N) in extract_si_quantities
    dense_codata = "26.4(4) " * 7500
    t0 = time.perf_counter()
    qs_dense = extract_si_quantities(dense_codata)
    dt_codata = time.perf_counter() - t0
    checks.append(
        {
            "name": "extract_si_codata_dense_60k",
            "elapsed_s": round(dt_codata, 4),
            "budget_s": 0.5,
            "passed": dt_codata <= 0.5 and len(qs_dense) == 0,
            "detail": f"chars={len(dense_codata)}, matches={len(qs_dense)}",
        }
    )

    # 7. visibility_grid_50row_table_plus_plots across a 20-page PDF
    import pymupdf

    from superextract.layout.plot_excisor import detect_figure_regions
    from superextract.layout.visibility_grid import recover_tables

    with tempfile.TemporaryDirectory(prefix="se_perf_guard_grid_") as tmpdir:
        pdf_grid = Path(tmpdir) / "perf_plot_table_20p.pdf"
        _build_plot_table_pdf(pdf_grid)
        t0 = time.perf_counter()
        grid_doc = pymupdf.open(str(pdf_grid))
        region_count = 0
        table_count = 0
        try:
            for page in grid_doc:
                region_count += len(detect_figure_regions(page, page.number + 1))
                table_count += len(recover_tables(page, page.number + 1))
        finally:
            grid_doc.close()
        dt_grid = time.perf_counter() - t0
        checks.append(
            {
                "name": "visibility_grid_50row_table_plus_plots",
                "elapsed_s": round(dt_grid, 4),
                "budget_s": 0.5,
                "passed": dt_grid <= 0.5 and region_count >= 1 and table_count >= 1,
                "detail": f"regions={region_count}, tables={table_count}",
            }
        )

    # 8. factor_decoder_and_pv_consistency_500_meas (500 PV measurements -> decode -> compile -> check)
    from superextract.domain.pv_consistency import check_scenario
    from superextract.domain.pv_state_compiler import compile_pv_scenarios
    from superextract.domain.pv_units import si_fields
    from superextract.graph.model import DocumentGraph, MeasurementRecord
    from superextract.metrology.factor_decoder import apply_factor_decode

    records: list[MeasurementRecord] = []
    for i in range(500):
        slot = i % 5
        grp = i // 5
        if slot == 0:
            val, unit, prop, ent = 1017.0 + (grp % 3), "cm^-3", "donor density", f"SnO2_{grp} ETL"
        elif slot == 1:
            val, unit, prop, ent = 155.0 if i % 10 == 1 else 1.55, "eV", "bandgap", f"Perovskite_{grp} absorber"
        elif slot == 2:
            val, unit, prop, ent = 500.0, "nm", "thickness", f"Perovskite_{grp} absorber"
        elif slot == 3:
            val, unit, prop, ent = 1.12, "V", "open-circuit voltage", f"device_{grp}"
        else:
            val, unit, prop, ent = 22.5, "%", "power conversion efficiency", f"device_{grp}"
        si_val, si_unit, dim = si_fields(val, unit)
        records.append(
            MeasurementRecord(
                raw=f"{val:g} {unit}",
                value=val,
                unit=unit,
                canonical=f"{val:g} {unit}",
                page=1 + (i // 100),
                bbox=None,
                property_name=prop,
                entity=ent,
                node_id=f"n_{i}",
                si_base_value=si_val,
                si_base_unit=si_unit,
                dimension=dim,
            )
        )
    fd_graph = DocumentGraph(source_path="perf_fd500.pdf", backend="test", measurements=records)
    t0 = time.perf_counter()
    fd_summary = apply_factor_decode(fd_graph)
    scenarios = compile_pv_scenarios(fd_graph)
    residuals = [res for sc in scenarios for res in check_scenario(sc)]
    dt_fd = time.perf_counter() - t0
    checks.append(
        {
            "name": "factor_decoder_and_pv_consistency_500_meas",
            "elapsed_s": round(dt_fd, 4),
            "budget_s": 0.5,
            "passed": dt_fd <= 0.5 and fd_summary["applied"] >= 10 and len(scenarios) >= 1,
            "detail": f"records=500, applied={fd_summary['applied']}, scenarios={len(scenarios)}, residuals={len(residuals)}",
        }
    )

    # 9. cmap_decrypt_50_gids (outline fingerprinting + repair plan on >= 50 distinct glyphs/GIDs)
    from superextract.ingest.cmap_decrypt import collect_glyphs, plan_cmap_repair
    from superextract.ingest.cmap_repair import repaired_bytes

    c5_path = Path(_REPO_ROOT) / "benchmarks" / "cmap_corpus" / "C5_cmap_digit_permutation.pdf"
    with tempfile.TemporaryDirectory(prefix="se_perf_guard_cmap_") as tmpdir:
        if not c5_path.is_file():
            synth_cmap = Path(tmpdir) / "synth_50_gids.pdf"
            doc_tmp = pymupdf.open()
            try:
                p1 = doc_tmp.new_page()
                p1.insert_text((72, 72), "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789.,+-=", fontsize=11)
                doc_tmp.save(str(synth_cmap))
            finally:
                doc_tmp.close()
            target_cmap_pdf = synth_cmap
        else:
            target_cmap_pdf = c5_path
        t0 = time.perf_counter()
        cmap_doc = pymupdf.open(str(target_cmap_pdf))
        try:
            glyph_samples = collect_glyphs(cmap_doc)[0]
            total_gids = len(glyph_samples)
            cmap_plan = plan_cmap_repair(cmap_doc)
            patched = repaired_bytes(cmap_doc, cmap_plan) if cmap_plan.has_repairs() else None
        finally:
            cmap_doc.close()
        dt_cmap = time.perf_counter() - t0
        cmap_ok = dt_cmap <= 1.0 and total_gids >= 50 and (not c5_path.is_file() or patched is not None)
        checks.append(
            {
                "name": "cmap_decrypt_50_gids",
                "elapsed_s": round(dt_cmap, 4),
                "budget_s": 1.0,
                "passed": cmap_ok,
                "detail": f"gids={total_gids}, repairs={len(cmap_plan.repairs)}, patched={len(patched) if patched else 0}",
            }
        )

    total_s = round(time.perf_counter() - t_start, 4)
    return {
        "all_passed": all(c["passed"] for c in checks),
        "total_s": total_s,
        "checks": checks,
    }


def probe_peak_rss_mb(pdf_path: Path, preset: str = "apex", *, budget_mb: float = 1000.0) -> dict[str, Any]:
    """Measure peak RSS of a full extraction in an isolated child subprocess.

    AGENTS.md §4 mandates OS ``ru_maxrss`` (never in-process ``tracemalloc``);
    the time-only guards above miss memory regressions, so this probe gates a
    ceiling on a real corpus document.
    """
    code = (
        "import json, resource, sys;"
        "sys.path.insert(0, %r);"
        "from superextract import Pipeline;"
        "result=Pipeline(preset=%r).run(%r, si_normalize=True);"
        "transaction=result.graph.metadata.get('page_transactions', {});"
        "print(json.dumps([resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,"
        "transaction.get('worker_peak_rss_bytes', 0)]))"
    ) % (str(Path(__file__).resolve().parent.parent), preset, str(pdf_path))
    import resource
    import subprocess

    t0 = time.perf_counter()
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    elapsed = time.perf_counter() - t0
    try:
        raw, worker_bytes = json.loads(proc.stdout.strip().splitlines()[-1])
        # macOS reports ru_maxrss in bytes; Linux reports kilobytes.
        rss_mb = raw / (1024.0 * 1024.0) if sys.platform == "darwin" else raw / 1024.0
        worker_mb = worker_bytes / (1024.0 * 1024.0)
    except (ValueError, IndexError, TypeError):
        rss_mb = -1.0
        worker_mb = 0.0
    worker_ok = preset != "apex" or 0.0 < worker_mb <= 384.0
    passed = proc.returncode == 0 and 0.0 < rss_mb <= budget_mb and worker_ok
    return {
        "name": f"peak_rss_apex_{pdf_path.stem}",
        "peak_rss_mb": round(rss_mb, 1),
        "geometry_worker_peak_rss_mb": round(worker_mb, 1),
        "budget_mb": budget_mb,
        "elapsed_s": round(elapsed, 3),
        "passed": passed,
        "detail": f"extraction ru_maxrss={rss_mb:.1f} MiB, geometry worker={worker_mb:.1f} MiB",
    }


def macos_rss_pair(baseline_mib: float, candidate_mib: float) -> dict[str, Any]:
    """Assess paired parent RSS through serialization on the local macOS host."""
    if not all(isfinite(value) and value > 0 for value in (baseline_mib, candidate_mib)):
        raise ValueError("Both peak RSS measurements must be finite and positive")
    delta = candidate_mib - baseline_mib
    return {
        "baseline_mib": baseline_mib,
        "candidate_mib": candidate_mib,
        "delta_mib": delta,
        "delta_limit_mib": 15.0,
        "ceiling_mib": 256.0,
        "passed": delta <= 15.0 and candidate_mib <= 256.0,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--macos-rss-pair", nargs=2, type=Path, metavar=("M2_JSON", "CANDIDATE_JSON"),
        help="Evaluate a paired macOS sentinel replay through graph serialization",
    )
    args = parser.parse_args()
    if args.macos_rss_pair:
        if sys.platform != "darwin":
            parser.error("The local RSS pair gate requires macOS")
        peaks = [json.loads(path.read_text())["graph_serialization_peak_rss_mb"]
                 for path in args.macos_rss_pair]
        pair = macos_rss_pair(*peaks)
        print(json.dumps(pair, indent=2))
        sys.exit(0 if pair["passed"] else 1)

    report = run_bottleneck_self_check()
    # Memory guardrail (AGENTS.md §4): isolated child ru_maxrss on a real doc.
    mem_probe: dict[str, Any] | None = None
    corpus_pdf = Path(__file__).resolve().parent.parent / "benchmarks" / "pdflatex_corpus" / "L1_physics_thermal_twocol.pdf"
    if corpus_pdf.is_file():
        try:
            mem_probe = probe_peak_rss_mb(corpus_pdf, preset="apex")
            report["checks"].append(mem_probe)
            report["all_passed"] = report["all_passed"] and bool(mem_probe["passed"])
        except Exception as exc:  # noqa: BLE001 - probe failure must not hide time checks
            report["checks"].append({"name": "peak_rss_apex", "passed": False, "detail": f"error: {exc}"})
            report["all_passed"] = False
    print(json.dumps(report, indent=2))
    sys.exit(0 if report["all_passed"] else 1)


if __name__ == "__main__":
    main()
