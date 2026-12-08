# Phase A1: Conservation-Gated Hybrid Escalation on Frozen Pub-Eval (`v12_pub`)

- **Corpus:** 27 frozen Pub-Eval papers, 524 total PDF pages, 102 JATS gold tables (zero solver tuning).
- **Escalated pages:** 9/524 (`1.72%`) across 6/27 papers (21/27 papers never spawn Docling).
- **Alarm clearance:** **1/9** zero-output `SILENT_MEASUREMENT_DROP` alarms cleared (`11.1%`), recovering **17/192** flagged numeric body cells (`8.9%`) and emitting **9** valid table measurements.
- **Random-9 negative control (seed=42):** clears **0/9** alarms.

## Structural Quality (27 Frozen Pub-Eval Papers)

| System | Escalated Pages | Table F1 | HTML TEDS | Pos-F1 | GriTS_Top | GriTS_Con | Total Time (Warm / Cold) | Median Per-Paper RSS |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Pure Apex (M6.4) | 0/524 (0.0%) | 0.7409 | 0.8289 | 0.6170 | 0.8784 | 0.8449 | 157.7s / 190.1s | 133.8 MiB |
| **Hybrid Commit-on-Clearance (Apex + 1.7% Docling)** | **9/524 (1.7%)** | **0.7454** | **0.8274** | **0.6366** | **0.8784** | **0.8460** | **215.2s / 278.3s** | **137.0 MiB** |
| Hybrid Unconditional Replace (Apex + 1.7% Docling) | 9/524 (1.7%) | 0.7429 | 0.8273 | 0.6363 | 0.8788 | 0.8451 | 215.2s / 278.3s | 137.0 MiB |
| Random-9 Control (seed=42) | 9/524 (1.7%) | 0.7435 | 0.8255 | 0.6145 | 0.8784 | 0.8449 | — | — |
| Full-Corpus Docling 2.152.0 | 524/524 (100%) | 0.7167 | 0.8502 | 0.6740 | 0.8920 | 0.8556 | 435.7s / 777.1s | 1949.0 MiB (cold) / 800.2 MiB (warm) |

## Paired Statistical Tests (10,000-draw Bootstrap 95% CI, Exact Wilcoxon)

### `hybrid_commit_vs_apex`
- **table_f1:** diff=+0.0046, 95% CI=[+0.0000, +0.0110], Wilcoxon p=0.1814, W/T/L=3/24/0
- **html_teds:** diff=-0.0014, 95% CI=[-0.0055, +0.0020], Wilcoxon p=0.4227, W/T/L=1/24/2
- **pos_f1:** diff=+0.0196, 95% CI=[+0.0000, +0.0473], Wilcoxon p=0.1814, W/T/L=3/24/0
- **grits_top:** diff=+0.0000, 95% CI=[+0.0000, +0.0000], Wilcoxon p=1.0000, W/T/L=0/27/0
- **grits_con:** diff=+0.0011, 95% CI=[+0.0000, +0.0033], Wilcoxon p=1.0000, W/T/L=1/26/0

### `hybrid_commit_vs_docling_full`
- **table_f1:** diff=+0.0287, 95% CI=[-0.0412, +0.1046], Wilcoxon p=0.7726, W/T/L=13/4/10
- **html_teds:** diff=-0.0228, 95% CI=[-0.1192, +0.0805], Wilcoxon p=0.8192, W/T/L=16/1/10
- **pos_f1:** diff=-0.0374, 95% CI=[-0.1217, +0.0521], Wilcoxon p=0.2940, W/T/L=11/4/12
- **grits_top:** diff=-0.0136, 95% CI=[-0.0969, +0.0747], Wilcoxon p=0.5067, W/T/L=8/8/11
- **grits_con:** diff=-0.0096, 95% CI=[-0.0956, +0.0821], Wilcoxon p=0.9191, W/T/L=15/1/11

### `hybrid_unconditional_vs_apex`
- **table_f1:** diff=+0.0020, 95% CI=[-0.0053, +0.0096], Wilcoxon p=0.8551, W/T/L=3/23/1
- **html_teds:** diff=-0.0016, 95% CI=[-0.0051, +0.0018], Wilcoxon p=0.4185, W/T/L=1/22/4
- **pos_f1:** diff=+0.0193, 95% CI=[-0.0034, +0.0511], Wilcoxon p=0.3613, W/T/L=3/23/1
- **grits_top:** diff=+0.0004, 95% CI=[+0.0000, +0.0012], Wilcoxon p=1.0000, W/T/L=1/26/0
- **grits_con:** diff=+0.0002, 95% CI=[-0.0021, +0.0031], Wilcoxon p=0.7874, W/T/L=2/22/3

### `hybrid_commit_vs_random_control`
- **table_f1:** diff=+0.0019, 95% CI=[-0.0087, +0.0114], Wilcoxon p=0.6750, W/T/L=4/21/2
- **html_teds:** diff=+0.0019, 95% CI=[-0.0038, +0.0086], Wilcoxon p=0.7874, W/T/L=3/22/2
- **pos_f1:** diff=+0.0221, 95% CI=[-0.0442, +0.1036], Wilcoxon p=0.8339, W/T/L=4/21/2
- **grits_top:** diff=+0.0000, 95% CI=[+0.0000, +0.0000], Wilcoxon p=1.0000, W/T/L=0/27/0
- **grits_con:** diff=+0.0011, 95% CI=[+0.0000, +0.0033], Wilcoxon p=1.0000, W/T/L=1/26/0

## Per-Page Alarm Clearance Breakdown

| Paper | Family | Page | Flagged Cells | Docling Tables | Emitted Table Meas. | Cleared? | Warm / Cold Docling (s) | Cold RSS (MiB) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| PMC12996481 | Nature_Portfolio | p16 | 43 | 1 | 0 | NO | 10.97s / 11.67s | 977.0 |
| PMC12996481 | Nature_Portfolio | p33 | 49 | 1 | 0 | NO | 8.16s / 11.86s | 734.1 |
| PMC13559541 | ACS_RSC_Wiley | p13 | 19 | 1 | 0 | NO | 5.68s / 7.82s | 1172.4 |
| PMC13660891 | PLOS | p7 | 12 | 1 | 0 | NO | 2.94s / 5.88s | 1299.4 |
| PMC13660891 | PLOS | p8 | 14 | 1 | 0 | NO | 3.39s / 8.00s | 1031.7 |
| PMC13660891 | PLOS | p11 | 24 | 1 | 0 | NO | 4.38s / 6.98s | 963.7 |
| PMC13696513 | Frontiers | p7 | 8 | 1 | 0 | NO | 2.63s / 6.96s | 895.2 |
| PMC13734464 | PLOS | p7 | 17 | 2 | 9 | YES | 4.41s / 14.85s | 651.0 |
| PMC13813550 | BMC_Elsevier_Beilstein | p19 | 6 | 1 | 0 | NO | 4.70s / 13.92s | 517.4 |
