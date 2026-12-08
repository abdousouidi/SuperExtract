#!/usr/bin/env python3
"""Compile unified Phase A Summary (Steps A1, A2, A3) with paired 95% bootstrap CIs and Wilcoxon p-values."""
from __future__ import annotations

import json
import pathlib

ROOT = pathlib.Path(__file__).resolve().parent.parent
PHASE_A = ROOT / "experiments" / "phase_a"
PUB_DIR = ROOT / "results" / "milestone_6_4_v12_pub"


def _fmt_stat(st: dict) -> str:
    return (
        f"diff={st['mean_diff']:+.4f}, 95% CI=[{st['ci95_low']:+.4f}, {st['ci95_high']:+.4f}], "
        f"Wilcoxon p={st['p_two_sided']:.4f}, W/T/L={st['wins']}/{st['ties']}/{st['losses']}"
    )


def main() -> None:
    a1 = json.loads((PHASE_A / "a1_hybrid_escalation" / "results.json").read_text(encoding="utf-8"))
    mk = json.loads((PHASE_A / "a2_comparators" / "marker_2_2_0_results.json").read_text(encoding="utf-8"))
    tr = json.loads((PHASE_A / "a2_comparators" / "tatr_v1_1_results.json").read_text(encoding="utf-8"))
    a3 = json.loads((PHASE_A / "a3_omnidocbench" / "results.json").read_text(encoding="utf-8"))

    sm1 = a1["summary_means"]
    c1 = a1["cost_summary"]
    ac1 = a1["alarm_clearance"]
    sm3 = a3["summary_means"]
    c3 = a3["cost"]
    fa3 = a3["filter_audit"]

    lines = [
        "# Phase A — Zero-Touch Empirical Upgrades Summary",
        "",
        "> **Zero-Touch Integrity:** Frozen `v12_pub` predictions (`results/milestone_6_4_v12_pub/raw/`), gold (`benchmarks/v12_pub/gold.json`), and solver code (`superextract/`) were **never modified**. All metrics use the exact frozen scorers (`table_structural_f1`, `tables_macro_html_teds`, `macro_pos_table_f1`, span-preserved `GriTS_Top`/`GriTS_Con`) with 10,000-draw paired bootstrap 95% CIs (`seed=42`) and exact paired Wilcoxon signed-rank tests. Hardware: Apple M1 (8 GB unified RAM).",
        "",
        "---",
        "",
        "## Step A1: Conservation-Gated Hybrid Escalation (`9/524` = `1.72%` Pages on Frozen `v12_pub`)",
        "",
        f"- **Escalation trigger:** Pure-PDF Apex `SILENT_MEASUREMENT_DROP` alarms (`9/524` pages across `6/27` papers; `21/27` papers never spawn Docling).",
        f"- **Alarm clearance:** **{ac1['cleared_alarms']}/{ac1['total_alarms']}** zero-output alarms cleared (`PMC13734464 p7`, recovering **{ac1['cleared_flagged_cells']}/{ac1['total_flagged_cells']}** flagged numeric cells and emitting **{ac1['newly_emitted_table_measurements']}** valid table measurements) vs. **{ac1['random_control_cleared_alarms']}/{ac1['total_alarms']}** for the deterministic 9-random-page control (`seed=42`).",
        "- **Diagnostic separation of the remaining 8/9 alarms:** Visual re-parsing by Docling still emits `0` measurements on 8/9 pages — 5/8 are dimensionless statistical/controller tables lacking SI units, and 3/8 use compound/superscripted units (`min⁻¹`, `mA cm⁻²`, `min- 1`) outside the frozen unit parser's grammar (isolating unit-parser gaps from layout failures).",
        "",
        "| System (Frozen `v12_pub`, 27 papers, 102 gold tables) | Escalated Pages | Table F1 | HTML TEDS | Pos-F1 | GriTS_Top | GriTS_Con | Total Time (Warm / Cold) | Median / Peak RSS |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        f"| SuperExtract Apex (M6.4) | 0/524 (0.0%) | {sm1['superextract_apex_m6_4']['table_f1']:.4f} | {sm1['superextract_apex_m6_4']['html_teds']:.4f} | {sm1['superextract_apex_m6_4']['pos_f1']:.4f} | {sm1['superextract_apex_m6_4']['grits_top']:.4f} | {sm1['superextract_apex_m6_4']['grits_con']:.4f} | {c1['apex_warm_total_s']:.1f}s / {c1['apex_cold_total_s']:.1f}s | {c1['apex_median_rss_mib']:.1f} MiB (med) |",
        f"| **Hybrid Commit-on-Clearance (Apex + 1.7% Docling)** | **9/524 (1.7%)** | **{sm1['hybrid_commit_on_clearance']['table_f1']:.4f}** | **{sm1['hybrid_commit_on_clearance']['html_teds']:.4f}** | **{sm1['hybrid_commit_on_clearance']['pos_f1']:.4f}** | **{sm1['hybrid_commit_on_clearance']['grits_top']:.4f}** | **{sm1['hybrid_commit_on_clearance']['grits_con']:.4f}** | **{c1['hybrid_total_warm_incl_init_s']:.1f}s / {c1['hybrid_total_cold_s']:.1f}s** | **{c1['hybrid_median_per_paper_rss_mib']:.1f} MiB (med)** |",
        f"| Hybrid Unconditional Replace (Apex + 1.7% Docling) | 9/524 (1.7%) | {sm1['hybrid_unconditional_replace']['table_f1']:.4f} | {sm1['hybrid_unconditional_replace']['html_teds']:.4f} | {sm1['hybrid_unconditional_replace']['pos_f1']:.4f} | {sm1['hybrid_unconditional_replace']['grits_top']:.4f} | {sm1['hybrid_unconditional_replace']['grits_con']:.4f} | {c1['hybrid_total_warm_incl_init_s']:.1f}s / {c1['hybrid_total_cold_s']:.1f}s | {c1['hybrid_median_per_paper_rss_mib']:.1f} MiB (med) |",
        f"| Random-9 Control (`seed=42`) | 9/524 (1.7%) | {sm1['hybrid_random_control']['table_f1']:.4f} | {sm1['hybrid_random_control']['html_teds']:.4f} | {sm1['hybrid_random_control']['pos_f1']:.4f} | {sm1['hybrid_random_control']['grits_top']:.4f} | {sm1['hybrid_random_control']['grits_con']:.4f} | — | — |",
        f"| Docling 2.152.0 (Full Corpus) | 524/524 (100%) | {sm1['docling_full_corpus']['table_f1']:.4f} | {sm1['docling_full_corpus']['html_teds']:.4f} | {sm1['docling_full_corpus']['pos_f1']:.4f} | {sm1['docling_full_corpus']['grits_top']:.4f} | {sm1['docling_full_corpus']['grits_con']:.4f} | {c1['docling_full_warm_total_s']:.1f}s / {c1['docling_full_cold_total_s']:.1f}s | {c1['docling_full_median_cold_rss_mib']:.1f} MiB (cold) / {c1['docling_full_warm_rss_mib']:.1f} MiB (warm) |",
        "",
        "**Key Paired Tests (Step A1, `n=27`):**",
        f"- Hybrid Commit-on-Clearance minus Pure Apex — Table F1: {_fmt_stat(a1['paired_comparisons']['hybrid_commit_vs_apex']['table_f1'])}",
        f"- Hybrid Commit-on-Clearance minus Pure Apex — Pos-F1: {_fmt_stat(a1['paired_comparisons']['hybrid_commit_vs_apex']['pos_f1'])}",
        f"- Hybrid Commit-on-Clearance minus Pure Apex — GriTS_Con: {_fmt_stat(a1['paired_comparisons']['hybrid_commit_vs_apex']['grits_con'])}",
        "",
        "---",
        "",
        "## Step A2: Additional Modern External Neural Comparators on Frozen `v12_pub`",
        "",
        "| External Comparator (`v12_pub`, 27 papers, 0% crash) | Table F1 | HTML TEDS | Pos-F1 | GriTS_Top | GriTS_Con | Total Time | Peak / Med RSS |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        f"| SuperExtract Apex (M6.4, reference) | {sm1['superextract_apex_m6_4']['table_f1']:.4f} | {sm1['superextract_apex_m6_4']['html_teds']:.4f} | {sm1['superextract_apex_m6_4']['pos_f1']:.4f} | {sm1['superextract_apex_m6_4']['grits_top']:.4f} | {sm1['superextract_apex_m6_4']['grits_con']:.4f} | {c1['apex_warm_total_s']:.1f}s (warm) | {c1['apex_median_rss_mib']:.1f} MiB (med) |",
        f"| Docling 2.152.0 (reference) | {sm1['docling_full_corpus']['table_f1']:.4f} | {sm1['docling_full_corpus']['html_teds']:.4f} | {sm1['docling_full_corpus']['pos_f1']:.4f} | {sm1['docling_full_corpus']['grits_top']:.4f} | {sm1['docling_full_corpus']['grits_con']:.4f} | {c1['docling_full_warm_total_s']:.1f}s (warm) | {c1['docling_full_warm_rss_mib']:.1f} MiB (warm) |",
        f"| **Microsoft TATR v1.1-all (DET+TSR+Native Words)** | **{tr['table_f1']:.4f}** | **{tr['html_teds']:.4f}** | **{tr['pos_f1']:.4f}** | **{tr['grits_top']:.4f}** | **{tr['grits_con']:.4f}** | **{tr['total_warm_s']:.1f}s (warm, +{tr['init_s']:.1f}s init)** | **{tr['peak_rss_mib']:.1f} MiB (peak)** |",
        f"| **Marker 2.2.0 (`--mode fast`, Indra ONNX)** | **{mk['table_f1']:.4f}** | **{mk['html_teds']:.4f}** | **{mk['pos_f1']:.4f}** | **{mk['grits_top']:.4f}** | **{mk['grits_con']:.4f}** | **{mk['total_cold_s']:.1f}s (cold)** | **{mk['median_peak_rss_mib']:.1f} MiB (med)** |",
        "",
        "**Paired Tests: Apex M6.4 minus TATR v1.1-all (`n=27`):**",
    ]
    for m in ("table_f1", "html_teds", "pos_f1", "grits_top", "grits_con"):
        lines.append(f"- `{m}`: {_fmt_stat(tr['paired_apex_minus_tatr'][m])}")

    lines.append("")
    lines.append("**Paired Tests: Apex M6.4 minus Marker 2.2.0 (`n=27`):**")
    for m in ("table_f1", "html_teds", "pos_f1", "grits_top", "grits_con"):
        lines.append(f"- `{m}`: {_fmt_stat(mk['paired_apex_minus_marker'][m])}")

    lines.extend([
        "",
        "---",
        "",
        "## Step A3: Public Benchmark Anchor — OmniDocBench v1.0 Born-Digital Academic Subset (Table 8b)",
        "",
        f"- **Filter funnel (zero tuning):** {fa3['total_omnidocbench_pages']} total OmniDocBench v1.0 pages → {fa3['academic_literature_pages']} `academic_literature` → {fa3['academic_with_html_tables']} with HTML table GT → **{fa3['born_digital_kept']} born-digital pages** (`{fa3['total_gold_tables']}` gold tables; {fa3['skipped_scanned_lt20_words']} scanned pages with <20 native words skipped).",
        f"- **Escalation:** `{c3['hybrid_alarmed_pages']}/{fa3['born_digital_kept']}` (`{c3['hybrid_alarmed_pct']:.1f}%`) pages triggered `SILENT_MEASUREMENT_DROP`; `{c3['hybrid_cleared_pages']}/{c3['hybrid_alarmed_pages']}` cleared by Docling.",
        "",
        "| System (OmniDocBench v1.0 Academic, 58 pages, 79 tables) | Escalated | Table F1 | HTML TEDS | Pos-F1 | GriTS_Top | GriTS_Con | Warm Time | Peak RSS |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        f"| SuperExtract Apex (M6.4) | 0/58 (0.0%) | {sm3['superextract_apex']['table_f1']:.4f} | {sm3['superextract_apex']['html_teds']:.4f} | {sm3['superextract_apex']['pos_f1']:.4f} | {sm3['superextract_apex']['grits_top']:.4f} | {sm3['superextract_apex']['grits_con']:.4f} | {c3['apex_total_warm_s']:.1f}s | {c3['apex_peak_rss_mib']:.1f} MiB |",
        f"| Hybrid Commit-on-Clearance | 22/58 (37.9%) | {sm3['hybrid_commit_on_clearance']['table_f1']:.4f} | {sm3['hybrid_commit_on_clearance']['html_teds']:.4f} | {sm3['hybrid_commit_on_clearance']['pos_f1']:.4f} | {sm3['hybrid_commit_on_clearance']['grits_top']:.4f} | {sm3['hybrid_commit_on_clearance']['grits_con']:.4f} | {c3['hybrid_total_warm_incl_init_s']:.1f}s | {c3['apex_peak_rss_mib']:.1f} / {c3['docling_peak_rss_mib']:.1f} MiB |",
        f"| **Hybrid Unconditional Replace** | **22/58 (37.9%)** | **{sm3['hybrid_unconditional_replace']['table_f1']:.4f}** | **{sm3['hybrid_unconditional_replace']['html_teds']:.4f}** | **{sm3['hybrid_unconditional_replace']['pos_f1']:.4f}** | **{sm3['hybrid_unconditional_replace']['grits_top']:.4f}** | **{sm3['hybrid_unconditional_replace']['grits_con']:.4f}** | **{c3['hybrid_total_warm_incl_init_s']:.1f}s** | **{c3['apex_peak_rss_mib']:.1f} / {c3['docling_peak_rss_mib']:.1f} MiB** |",
        f"| Docling 2.152.0 (Full) | 58/58 (100%) | {sm3['docling_2_152_0']['table_f1']:.4f} | {sm3['docling_2_152_0']['html_teds']:.4f} | {sm3['docling_2_152_0']['pos_f1']:.4f} | {sm3['docling_2_152_0']['grits_top']:.4f} | {sm3['docling_2_152_0']['grits_con']:.4f} | {c3['docling_total_warm_s']:.1f}s (+{c3['docling_init_s']:.1f}s init) | {c3['docling_peak_rss_mib']:.1f} MiB |",
        "",
        "**Paired Tests on OmniDocBench v1.0 (`n=58`):**",
        f"- Hybrid Unconditional minus Apex — Table F1: {_fmt_stat(a3['paired_comparisons']['hybrid_uncond_minus_apex']['table_f1'])}",
        f"- Hybrid Unconditional minus Apex — HTML TEDS: {_fmt_stat(a3['paired_comparisons']['hybrid_uncond_minus_apex']['html_teds'])}",
        f"- Hybrid Unconditional minus Apex — Pos-F1: {_fmt_stat(a3['paired_comparisons']['hybrid_uncond_minus_apex']['pos_f1'])}",
        f"- Hybrid Unconditional minus Apex — GriTS_Top: {_fmt_stat(a3['paired_comparisons']['hybrid_uncond_minus_apex']['grits_top'])}",
        f"- Hybrid Unconditional minus Apex — GriTS_Con: {_fmt_stat(a3['paired_comparisons']['hybrid_uncond_minus_apex']['grits_con'])}",
        f"- Apex minus Docling — HTML TEDS: {_fmt_stat(a3['paired_comparisons']['apex_minus_docling']['html_teds'])}",
        f"- Apex minus Docling — GriTS_Top: {_fmt_stat(a3['paired_comparisons']['apex_minus_docling']['grits_top'])}",
        "",
    ])

    out_md = PHASE_A / "PHASE_A_SUMMARY.md"
    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Saved {out_md}\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
