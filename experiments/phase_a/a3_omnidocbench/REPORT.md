# Phase A3: External Public Benchmark Verification — OmniDocBench v1.0 Born-Digital Academic Subset

- **Filter funnel:** 981 total OmniDocBench v1.0 pages -> 129 `academic_literature` -> 58 with HTML table GT -> **58 born-digital pages** (`79` gold tables; 0 scanned/image-only pages with <20 native words skipped).
- **Conservation-gated escalation:** 22/58 pages (`37.9%`) triggered `SILENT_MEASUREMENT_DROP`; 1/22 cleared by Docling visual escalation.

## Table 8b: OmniDocBench Born-Digital Academic Subset Results

| System | Escalated Pages | Table F1 | HTML TEDS | Pos-F1 | GriTS_Top | GriTS_Con | Warm Time (s) | Peak RSS (MiB) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| SuperExtract Apex (M6.4) | 0/58 (0.0%) | 0.5443 | 0.5964 | 0.3788 | 0.6848 | 0.6324 | 114.5s | 141.1 |
| Hybrid Commit-on-Clearance | 22/58 (37.9%) | 0.5471 | 0.6003 | 0.3943 | 0.6870 | 0.6347 | 342.1s | 141.1 (unalarmed) / 1160.4 (esc.) |
| Hybrid Unconditional Replace | 22/58 (37.9%) | 0.6044 | 0.6708 | 0.4891 | 0.7441 | 0.6987 | 342.1s | 141.1 (unalarmed) / 1160.4 (esc.) |
| Docling 2.152.0 (Full) | 58/58 (100%) | 0.6927 | 0.7650 | 0.6113 | 0.8529 | 0.7784 | 473.2s (+9.1s init) | 1160.4 |

