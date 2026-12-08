# Phase A — Zero-Touch Empirical Upgrades Summary

> **Zero-Touch Integrity:** Frozen `v12_pub` predictions (`results/milestone_6_4_v12_pub/raw/`), gold (`benchmarks/v12_pub/gold.json`), and solver code (`superextract/`) were **never modified**. All metrics use the exact frozen scorers (`table_structural_f1`, `tables_macro_html_teds`, `macro_pos_table_f1`, span-preserved `GriTS_Top`/`GriTS_Con`) with 10,000-draw paired bootstrap 95% CIs (`seed=42`) and exact paired Wilcoxon signed-rank tests. Hardware: Apple M1 (8 GB unified RAM).

---

## Step A1: Conservation-Gated Hybrid Escalation (`9/524` = `1.72%` Pages on Frozen `v12_pub`)

- **Escalation trigger:** Pure-PDF Apex `SILENT_MEASUREMENT_DROP` alarms (`9/524` pages across `6/27` papers; `21/27` papers never spawn Docling).
- **Alarm clearance:** **1/9** zero-output alarms cleared (`PMC13734464 p7`, recovering **17/192** flagged numeric cells and emitting **9** valid table measurements) vs. **0/9** for the deterministic 9-random-page control (`seed=42`).
- **Diagnostic separation of the remaining 8/9 alarms:** Visual re-parsing by Docling still emits `0` measurements on 8/9 pages — 5/8 are dimensionless statistical/controller tables lacking SI units, and 3/8 use compound/superscripted units (`min⁻¹`, `mA cm⁻²`, `min- 1`) outside the frozen unit parser's grammar (isolating unit-parser gaps from layout failures).

| System (Frozen `v12_pub`, 27 papers, 102 gold tables) | Escalated Pages | Table F1 | HTML TEDS | Pos-F1 | GriTS_Top | GriTS_Con | Total Time (Warm / Cold) | Median / Peak RSS |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| SuperExtract Apex (M6.4) | 0/524 (0.0%) | 0.7409 | 0.8289 | 0.6170 | 0.8784 | 0.8449 | 157.7s / 190.1s | 133.8 MiB (med) |
| **Hybrid Commit-on-Clearance (Apex + 1.7% Docling)** | **9/524 (1.7%)** | **0.7454** | **0.8274** | **0.6366** | **0.8784** | **0.8460** | **215.2s / 278.3s** | **137.0 MiB (med)** |
| Hybrid Unconditional Replace (Apex + 1.7% Docling) | 9/524 (1.7%) | 0.7429 | 0.8273 | 0.6363 | 0.8788 | 0.8451 | 215.2s / 278.3s | 137.0 MiB (med) |
| Random-9 Control (`seed=42`) | 9/524 (1.7%) | 0.7435 | 0.8255 | 0.6145 | 0.8784 | 0.8449 | — | — |
| Docling 2.152.0 (Full Corpus) | 524/524 (100%) | 0.7167 | 0.8502 | 0.6740 | 0.8920 | 0.8556 | 435.7s / 777.1s | 1949.0 MiB (cold) / 800.2 MiB (warm) |

**Key Paired Tests (Step A1, `n=27`):**
- Hybrid Commit-on-Clearance minus Pure Apex — Table F1: diff=+0.0046, 95% CI=[+0.0000, +0.0110], Wilcoxon p=0.1814, W/T/L=3/24/0
- Hybrid Commit-on-Clearance minus Pure Apex — Pos-F1: diff=+0.0196, 95% CI=[+0.0000, +0.0473], Wilcoxon p=0.1814, W/T/L=3/24/0
- Hybrid Commit-on-Clearance minus Pure Apex — GriTS_Con: diff=+0.0011, 95% CI=[+0.0000, +0.0033], Wilcoxon p=1.0000, W/T/L=1/26/0

---

## Step A2: Additional Modern External Neural Comparators on Frozen `v12_pub`

| External Comparator (`v12_pub`, 27 papers, 0% crash) | Table F1 | HTML TEDS | Pos-F1 | GriTS_Top | GriTS_Con | Total Time | Peak / Med RSS |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| SuperExtract Apex (M6.4, reference) | 0.7409 | 0.8289 | 0.6170 | 0.8784 | 0.8449 | 157.7s (warm) | 133.8 MiB (med) |
| Docling 2.152.0 (reference) | 0.7167 | 0.8502 | 0.6740 | 0.8920 | 0.8556 | 435.7s (warm) | 800.2 MiB (warm) |
| **Microsoft TATR v1.1-all (DET+TSR+Native Words)** | **0.5717** | **0.5430** | **0.5400** | **0.5675** | **0.5472** | **550.0s (warm, +1.3s init)** | **1103.3 MiB (peak)** |
| **Marker 2.2.0 (`--mode fast`, Indra ONNX)** | **0.2689** | **0.2072** | **0.1871** | **0.2442** | **0.2238** | **473.9s (cold)** | **938.4 MiB (med)** |

**Paired Tests: Apex M6.4 minus TATR v1.1-all (`n=27`):**
- `table_f1`: diff=+0.1692, 95% CI=[+0.0899, +0.2504], Wilcoxon p=0.0017, W/T/L=19/0/8
- `html_teds`: diff=+0.2858, 95% CI=[+0.1711, +0.4017], Wilcoxon p=0.0004, W/T/L=21/0/6
- `pos_f1`: diff=+0.0770, 95% CI=[-0.0153, +0.1718], Wilcoxon p=0.1824, W/T/L=14/0/13
- `grits_top`: diff=+0.3109, 95% CI=[+0.2033, +0.4196], Wilcoxon p=0.0001, W/T/L=20/3/4
- `grits_con`: diff=+0.2976, 95% CI=[+0.1892, +0.4071], Wilcoxon p=0.0002, W/T/L=22/0/5

**Paired Tests: Apex M6.4 minus Marker 2.2.0 (`n=27`):**
- `table_f1`: diff=+0.4720, 95% CI=[+0.4112, +0.5354], Wilcoxon p=0.0000, W/T/L=27/0/0
- `html_teds`: diff=+0.6216, 95% CI=[+0.5534, +0.6869], Wilcoxon p=0.0000, W/T/L=27/0/0
- `pos_f1`: diff=+0.4300, 95% CI=[+0.3349, +0.5264], Wilcoxon p=0.0000, W/T/L=27/0/0
- `grits_top`: diff=+0.6341, 95% CI=[+0.5742, +0.6927], Wilcoxon p=0.0000, W/T/L=27/0/0
- `grits_con`: diff=+0.6211, 95% CI=[+0.5578, +0.6823], Wilcoxon p=0.0000, W/T/L=27/0/0

---

## Step A3: Public Benchmark Anchor — OmniDocBench v1.0 Born-Digital Academic Subset (Table 8b)

- **Filter funnel (zero tuning):** 981 total OmniDocBench v1.0 pages → 129 `academic_literature` → 58 with HTML table GT → **58 born-digital pages** (`79` gold tables; 0 scanned pages with <20 native words skipped).
- **Escalation:** `22/58` (`37.9%`) pages triggered `SILENT_MEASUREMENT_DROP`; `1/22` cleared by Docling.

| System (OmniDocBench v1.0 Academic, 58 pages, 79 tables) | Escalated | Table F1 | HTML TEDS | Pos-F1 | GriTS_Top | GriTS_Con | Warm Time | Peak RSS |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| SuperExtract Apex (M6.4) | 0/58 (0.0%) | 0.5443 | 0.5964 | 0.3788 | 0.6848 | 0.6324 | 114.5s | 141.1 MiB |
| Hybrid Commit-on-Clearance | 22/58 (37.9%) | 0.5471 | 0.6003 | 0.3943 | 0.6870 | 0.6347 | 342.1s | 141.1 / 1160.4 MiB |
| **Hybrid Unconditional Replace** | **22/58 (37.9%)** | **0.6044** | **0.6708** | **0.4891** | **0.7441** | **0.6987** | **342.1s** | **141.1 / 1160.4 MiB** |
| Docling 2.152.0 (Full) | 58/58 (100%) | 0.6927 | 0.7650 | 0.6113 | 0.8529 | 0.7784 | 473.2s (+9.1s init) | 1160.4 MiB |

**Paired Tests on OmniDocBench v1.0 (`n=58`):**
- Hybrid Unconditional minus Apex — Table F1: diff=+0.0601, 95% CI=[+0.0244, +0.1030], Wilcoxon p=0.0015, W/T/L=15/41/2
- Hybrid Unconditional minus Apex — HTML TEDS: diff=+0.0745, 95% CI=[+0.0328, +0.1230], Wilcoxon p=0.0008, W/T/L=17/39/2
- Hybrid Unconditional minus Apex — Pos-F1: diff=+0.1103, 95% CI=[+0.0474, +0.1802], Wilcoxon p=0.0018, W/T/L=15/41/2
- Hybrid Unconditional minus Apex — GriTS_Top: diff=+0.0593, 95% CI=[+0.0252, +0.0991], Wilcoxon p=0.0018, W/T/L=14/42/2
- Hybrid Unconditional minus Apex — GriTS_Con: diff=+0.0663, 95% CI=[+0.0289, +0.1105], Wilcoxon p=0.0008, W/T/L=17/39/2
- Apex minus Docling — HTML TEDS: diff=-0.1686, 95% CI=[-0.2643, -0.0699], Wilcoxon p=0.0003, W/T/L=9/7/42
- Apex minus Docling — GriTS_Top: diff=-0.1681, 95% CI=[-0.2660, -0.0723], Wilcoxon p=0.0003, W/T/L=8/12/38

