# SuperExtract

**Native-PDF Scientific Table Extraction with Measurement Auditing and Explicit Abstention**

[![CI](https://github.com/abdousouidi/SuperExtract/actions/workflows/ci.yml/badge.svg)](https://github.com/abdousouidi/SuperExtract/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/Code%20License-MIT-blue.svg)](LICENSE)
[![PyMuPDF: AGPL-3.0](https://img.shields.io/badge/PyMuPDF%20Dep-AGPL--3.0-orange.svg)](THIRD_PARTY_LICENSES.md)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB.svg)](pyproject.toml)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24974137.svg)](https://doi.org/10.5281/zenodo.24974137)

> **Research manuscript:** *SuperExtract: Native-PDF Scientific Table Extraction with Measurement Auditing and Explicit Abstention*. The DOI badge above identifies the frozen **v1.1.0** software used in the paper. The separate **v1.1.1** software DOI is [10.5281/zenodo.25051552](https://doi.org/10.5281/zenodo.25051552). Neither DOI identifies the manuscript.

---

## Why SuperExtract?

Neural table parsers (e.g., Docling, Table Transformer, Marker) incur high memory and latency overhead without flagging silent measurement drops, while standard PDF text extractors miss vertical-rule-free `booktabs` layouts or silently emit wrong numbers when `/ToUnicode` font maps are corrupted. **SuperExtract** provides an auditable, deterministic, resource-bounded alternative:

1. **Process-Isolated Native PDF Geometry (`SE-Native` / `preset="apex"`):** Captures vector paths and text in a memory-bounded child subprocess (`320 MiB` child / `384 MiB` parent watchdogs), reconstructing ruled and rule-free `booktabs` tables without neural weights.
2. **Opt-In Copy-on-Write `/ToUnicode` CMap Repair (`--cmap-decrypt`):** Audits and repairs corrupted font mappings on a copy-on-write byte stream paired with risk-gated Tesseract OCR verification (`--verify-numbers auto`), recovering `1.000` SI F1 on adversarial sign/exponent/digit-swap fixtures while leaving clean PDFs untouched.
3. **Conservation-Gated Escalation (`SILENT_MEASUREMENT_DROP`):** Tracks numeric-cell yields against emitted SI measurements, automatically flagging zero-output tables and routing only alarmed pages (`1.7%` of STM-Eval, `37.9%` of OmniDocBench v1.0 academic pages) to visual fallback.
4. **Deterministic Structural Abstention & Uncertainty Calibration:** Binds scalar `(entity, property, value, unit, condition)` claims via six structural heuristics (`H1–H6`), emits explicit abstentions (`e = ∅`) when syntactic entity evidence is absent, and calibrates confidence via entity/condition uncertainty features.

---

## Architecture

```mermaid
flowchart LR
    A["Source PDF D0"] --> B["Optional Copy-on-Write /ToUnicode Repair (H-CMap)"]
    B --> C["Isolated Geometry Worker (320/384 MiB guards)"]
    C --> D["Vector + Booktabs Table Reconstruction"]
    D --> E["Compositional SI Unit Algebra & Metrology"]
    E --> F{"Zero-Output Conservation Gate"}
    F -->|"Clean / Resolved"| G["Schema Binder (H1-H6) & Abstention (e = empty)"]
    F -->|"Alarmed Page j"| H["Targeted Visual Escalation (e.g., Docling)"]
    H --> G
    G --> I["DocumentGraph (JSON / Markdown / JATS XML)"]
```

*Note: `superextract extract --apex` runs pure native extraction and emits conservation alarms; targeted Docling escalation is orchestrated separately via `paper/run_hybrid_escalation.py`.*

---

## Benchmark results

### 1. Zero-Touch STM-Eval (27 Open-Access 2026 Articles, 102 JATS Tables)

| System | Table F1 ↑ | Pos-F1 ↑ | HTML TEDS ↑ | GriTS_Top ↑ | GriTS_Con ↑ | Total Time (s) ↓ | Parent RSS (MiB, med/max) ↓ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **SE-Native** (`--apex`) | **0.7409** | 0.6170 | 0.8289 | 0.8784 | 0.8449 | 190.1 (**157.7** warm) | **133.8** / 350.6 (**358.3** warm) |
| Docling 2.152.0 | 0.7167 | **0.6740** | **0.8502** | **0.8920** | **0.8556** | 777.1 (435.7 warm*) | 1,949.0 / 2,348.2 (800.2 warm) |
| TATR v1.1-all (warm daemon) | 0.5717 | 0.5400 | 0.5430 | 0.5675 | 0.5472 | 550.0 (warm) | -- / 1,103.3 (warm) |
| Marker 2.2.0 (`--mode fast`) | 0.2689 | 0.1871 | 0.2072 | 0.2442 | 0.2238 | 473.9 (cold) | 938.4 / 1,223.7 |
| `pymupdf4llm` | 0.5602 | 0.4886 | 0.7786 | 0.8881 | 0.8166 | 422.5 | 409.5 / 635.6 |
| `pdfplumber` (raw) | 0.3251 | 0.2534 | 0.3330 | 0.3734 | 0.3299 | **82.6** | 162.8 / **280.4** |

*\*Warm Docling `435.7 s` excludes `4.65 s` model initialization (`440.4 s` including initialization). Paired 95% CIs between SE-Native and Docling span zero across all five structural metrics while the observed warm times are 157.7 s versus 435.7 s and peak **parent-process** RSS is 358.3 versus 800.2 MiB. Against TATR (`p <= 0.0017` on Table F1, TEDS, GriTS) and Marker (`27/0/0` W/T/L, `p < 0.0001`), unadjusted exploratory gains are statistically significant.*

### 2. Conservation-Gated Hybrid Escalation (`SE-Native + Docling 2.152.0`)

- **STM-Eval (524 pages):** Escalates only **`9/524` (`1.7%`)** alarmed pages, keeping `21/27` papers at pure-PDF cold median RSS (`137.0 MiB`) and **`2.05×` faster** warm runtime than full-corpus Docling including initialization (`215.2` vs. `440.4 s`). Commit-on-Clearance clears `1/9` layout alarms (vs. `0/9` for Random-9) and diagnoses `8/9` as dimensionless or unparsed compound-unit tables.
- **OmniDocBench (58 pages):** The retrospective alarm replay reached 0.6708 HTML TEDS (native-only 0.5964; full Docling 0.7650). At the same 22-page budget, uniform selection had expected score 0.6603 and fewest-native-tables-first reached 0.7202 (0.7015 averaged over ties). This is a structural replay, not measured end-to-end speed or validated measurement recovery. See the [portable routing diagnostic](revision_diagnostic/README.txt).

### 3. Font-Map Repair, Specificity & Abstention

- **Corrupted `/ToUnicode` Stress (`C1`–`C5`):** Raw readers score `0.134` SI F1; opt-in font-map repair + risk-gated OCR achieves **`1.000` SI F1** with zero mismatch flags on clean `pdflatex` controls (`L1`–`L6`).
- **Table-Free Specificity:** **`0/5`** false-positive tables across 80 pages of unseen table-free 2026 articles.
- **Historical checkpoints:** Within 25 admitted tables, the prior checkpoint matched 156/418 retained outputs and the revision matched 167/222, with 53.1% retention and 167/411 reference recall. Twelve newly matching records in the same-anchor comparison lost a source-row current-density link. Agreement with parser-derived references is not verified scientific correctness. The offline calibration operating point had 47.5% observed error against the 20% tuning target.

---

## Installation

### Standard Python Installation

Tested on **Python 3.10–3.12** (CI and `requirements-linux-lock.txt` target Python 3.12).

```bash
# In the extracted maintenance source directory, or after applying its patch:
python -m pip install .
```

> **Note on Package Version & Cryptographic Seal:** This maintenance release reports `1.1.1` through `importlib.metadata.version("superextract")`. The archived benchmark and its Zenodo DOI remain at `1.1.0`; `superextract/__init__.py` intentionally retains `__version__ = "1.0.0"` untouched to preserve exact byte-for-byte SHA-256 parity with the `M6.4` freeze seal (`results/milestone_6_4_v12_pub/freeze.json`).

Optional extras:

```bash
pip install -e ".[dev]"      # pytest, httpx, fastapi, uvicorn, onnxruntime, numpy
pip install -e ".[server]"   # HTTP API server (FastAPI + Uvicorn)
pip install -e ".[onnx]"     # ONNX Runtime for neural layout presets
```

For risk-gated OCR digit verification (`--verify-numbers auto`), install **Tesseract OCR**:
- **macOS:** `brew install tesseract`
- **Ubuntu/Debian:** `sudo apt-get update && sudo apt-get install -y tesseract-ocr`

### Pinned Linux Docker Environment

```bash
docker build -t superextract:1.1.1 .
docker run --rm --memory=4g --cpus=1 superextract:1.1.1 python -m pytest tests -q
```

---

## 60-Second Quickstart

### Command-Line Interface (`superextract`)

```bash
# 1. Extract tables, measurements, and DocumentGraph as JSON using SE-Native (--apex)
superextract extract benchmarks/pdflatex_corpus/L1_physics_thermal_twocol.pdf --apex --format json -o out_l1.json

# 2. Export scholarly JATS XML
superextract extract benchmarks/pdflatex_corpus/L1_physics_thermal_twocol.pdf --apex --format jats -o out_l1.xml

# 3. Repair corrupted /ToUnicode font maps with risk-gated OCR verification
superextract extract benchmarks/cmap_corpus/C1_cmap_sign_flip.pdf --cmap-decrypt --verify-numbers auto --format json -o out_c1.json

# 4. Adapt external parser JSON (Docling, MinerU, or Marker) into DocumentGraph & SI metrology
superextract adapt benchmarks/fixtures/docling_sample.json --source docling --format json

# 5. Start the HTTP API server (requires [server] extra)
superextract serve --host 127.0.0.1 --port 8000
```

### Python API

```python
from superextract import Pipeline, extract

# Quick one-liner with SE-Native (preset="apex")
result = extract(
    "benchmarks/pdflatex_corpus/L1_physics_thermal_twocol.pdf",
    preset="apex",
    verify_numbers="auto",
    si_normalize=True,
)
print(f"Tables: {len(result.tables)}, Measurements: {len(result.measurements)}")

# Full Pipeline control (opt-in CMap repair + conservation audit inspection)
pipe = Pipeline(preset="apex", verify_numbers="auto", cmap_decrypt=True)
res = pipe.run("benchmarks/cmap_corpus/C1_cmap_sign_flip.pdf", si_normalize=True)
for m in res.measurements:
    print(m.entity, m.property_name, m.canonical, m.si_base_value, m.si_base_unit, m.verification_status)
print("Conservation alarms:", res.graph.metadata.get("conservation_audit", {}).get("alarms", []))
```

Run the bundled examples:

```bash
python examples/basic.py
python examples/cmap_repair_demo.py
```

> **Linux Server Note:** On Linux, `ru_maxrss` is monotonically inherited across `fork()`. Long-lived server callers should execute extractions in fresh subprocesses or `multiprocessing.get_context("spawn")` workers so inherited parent high-water marks do not trip the `384 MiB` memory guard.

---

## Reproducibility & Paper Verification

Running `python reproduce_paper.py` alone prints the available commands; it runs no tests. The `verify` and `all` suites also need private v8 inputs that are not distributed. To check the public files without them, run the integrity check below. For the 27-paper benchmark, use the acquisition and replay commands in section 3.

### 1. Verify Cryptographic Integrity

```bash
shasum -a 256 -c SHA256SUMS
```

### 2. Run the Portable Test Suite

```bash
python -m pytest tests -q
```

*(Tests targeting unshipped third-party publisher PDFs automatically skip when those optional corpora are not downloaded.)*

### 3. Reacquire & Replay STM-Eval (27 Open-Access Articles)

Because four STM-Eval articles carry `CC-BY-NC` / `CC-BY-NC-ND` licenses, third-party PDFs and XMLs are not redistributed. The fetcher downloads them directly from PubMed Central / Europe PMC and verifies every file against the sealed SHA-256 digests:

```bash
python benchmarks/v12_pub/fetch_frozen_inputs.py
python rebuild_pub_eval_gold.py
python reproduce_paper.py --suite pub_eval --out-dir replay/apex
```

> **Note on Sealed Manifests:** `benchmarks/v12_pub/manifest.json` and `experiments/phase_b/v13_unseen/manifest.json` preserve original build paths so their byte-level SHA-256 seals (`results/milestone_6_4_v12_pub/freeze.json` and `experiments/phase_b/v13_unseen/sha256_seal.json`) remain verifiable; all fetcher, gold-rebuilder, and replay scripts resolve downloaded PDFs/XMLs relative to the repository root.

### 4. Controlled Core & CMap Stress Suites

```bash
python benchmarks/benchmark_v1.py
python benchmarks/benchmark_cmap.py
```

### 5. Companion Analyses (Warm-Daemon, Hybrid Escalation, OmniDocBench, Calibration)

- **Warm-daemon & GriTS/Wilcoxon statistics:** `paper/run_warm_benchmark.py`, `paper/compute_ijdar_stats_and_grits.py`
- **Conservation-gated hybrid escalation:** `paper/run_hybrid_escalation.py` -> `experiments/phase_a/a1_hybrid_escalation/results.json`
- **External neural comparators (requires Docling/TATR/Marker installed):** `paper/run_step_a2_tatr.py`, `paper/run_step_a2_marker.py`
- **OmniDocBench v1.0 academic subset:** The redistribution contains only identifiers, 79 annotation hashes for 58 pages, and derived scores. To rebuild the table annotations locally, obtain the official [v1_0 annotations](https://huggingface.co/datasets/opendatalab/OmniDocBench/blob/v1_0/OmniDocBench.json) and the matching `ori_pdfs/` under the [upstream research/noncommercial use terms](https://huggingface.co/datasets/opendatalab/OmniDocBench#copyright-statement). From the repository root run:

  ```sh
  python experiments/phase_a/a3_omnidocbench/rebuild_omnidocbench_manifest.py --annotations /path/to/OmniDocBench.json --pdf-root /path/to/dataset
  ```

  This checks each annotation against its stored hash and writes a new local `manifest_v10.json`; keep that file and the downloaded inputs out of redistributions. `paper/run_step_a3_omnidocbench.py` is the historical full evaluation script; the simpler [routing replay](revision_diagnostic/README.txt) needs no publisher inputs or raw annotations.
- **Post-hoc $L_2$-logistic uncertainty calibrator:** `experiments/phase_b/conformal_calibrator.py`

---

## Manuscript-to-Repository Artifact Index

| Manuscript Term | Repository Identifier / Path |
| :--- | :--- |
| **SE-Native** | `preset="apex"` (frozen `M6.4` seal) |
| **SE-Native (prior)** | Historical Pre-Binder checkpoint (`M3B`, numeric archives) |
| **SE-Neural** | `preset="ultra"` |
| **SE-Visual** | `preset="universal"` |
| **Controlled Core** | `benchmarks/benchmark_v1.py` (`corpus/`, `challenge_corpus/`, `pdflatex_corpus/`) |
| **CMap Stress (`C1`–`C5`, `L1`–`L6`)** | `benchmarks/benchmark_cmap.py`, `benchmarks/cmap_corpus/`, `benchmarks/pdflatex_corpus/` |
| **Audit Set** | `v8` (locked 25-hash summary archives) |
| **Development Set** | `v9_dev` |
| **Diagnostic Cohort** | `v10` |
| **Holdout Cohort** | `v11` |
| **Frozen STM-Eval** | `benchmarks/v12_pub/` & `results/milestone_6_4_v12_pub/` |
| **Table-Free Negative Controls & Clinical Check** | `experiments/phase_b/v13_unseen/` |

---

## Repository Structure

```text
.
├── superextract/               # Core library (CLI, pipeline, ingest/CMap, layout, metrology, graph)
├── examples/                   # Runnable quickstart & CMap repair demos
├── tests/                      # Portable unit & integration test suite
├── benchmarks/                 # Controlled Core, CMap Stress, synthetic fixtures, & sealed STM-Eval manifest
├── experiments/                # Phase A (hybrid, TATR, Marker, OmniDocBench) & Phase B (calibration, v13)
├── paper/                      # Reproduction analysis scripts
├── results/                    # Archived JSON evaluation summaries & cryptographic seals
├── CITATION.cff                # Machine-readable citation metadata
├── .zenodo.json                # Zenodo archival metadata
├── THIRD_PARTY_LICENSES.md     # Dependency & publisher data licensing notice
├── Dockerfile                  # Pinned Linux reproducibility container
└── requirements-linux-lock.txt # Pinned Linux package lockfile
```

---

## Licensing & Third-Party Data Notice

- **Code & Author-Generated Fixtures:** Released under the **MIT License** ([`LICENSE`](LICENSE)).
- **Mandatory Dependency (`PyMuPDF`):** Distributed separately under **GNU AGPL-3.0** (or a commercial license from Artifex). See [`THIRD_PARTY_LICENSES.md`](THIRD_PARTY_LICENSES.md) for the complete dependency license table.
- **Third-Party Articles:** No publisher PDFs, JATS XMLs, or extracted article text are redistributed.

---

## Citation

Cite the archived software separately from the research manuscript.

```bibtex
@misc{souidi2026superextractsoftware,
  author = {Souidi, Mohamed Abdou},
  title = {SuperExtract: Native-PDF Scientific Table Extraction with Measurement Auditing and Explicit Abstention},
  year = {2026},
  howpublished = {Zenodo, software version 1.1.0},
  doi = {10.5281/zenodo.24974137}
}
```
