# Third-Party Licenses and Data Notice

## 1. Software Dependencies

SuperExtract (`superextract/`) and its author-generated fixtures/scripts are released under the **MIT License** (see [`LICENSE`](LICENSE)). At runtime, installing SuperExtract pulls third-party packages distributed under their own licenses:

| Package | Role | License | Notes |
| :--- | :--- | :--- | :--- |
| **PyMuPDF** (`pymupdf`) | Mandatory native PDF engine | **GNU AGPL-3.0** (or commercial) | Strong copyleft; review AGPL-3.0 terms if deploying as a network service or distributing binaries. |
| `pdfplumber` / `pdfminer.six` | Fallback PDF table/layout parser | MIT | Permissive |
| `Pillow` | Crop rendering for OCR verification | HPND / MIT-CMU | Permissive |
| `Typer` / `Click` / `Rich` | Command-line interface | MIT | Permissive |
| `Tesseract OCR` (system) | Optional risk-gated digit OCR (`--verify-numbers auto`) | Apache-2.0 | System binary |
| `FastAPI` / `Uvicorn` (`[server]`) | Optional HTTP API server | MIT / BSD-3-Clause | Optional extra |
| `onnxruntime` / `numpy` (`[onnx]`) | Optional neural layout presets | MIT / BSD-3-Clause | Optional extra |

## 2. Third-Party Literature & Benchmark Corpora

- **Zero Redistribution of Publisher Articles:** Four of the 27 frozen STM-Eval articles carry `CC-BY-NC` or `CC-BY-NC-ND` licenses (documented in `source-index.csv`). Accordingly, this repository and its Zenodo archive **do not** redistribute any third-party publisher PDFs, JATS XML files, or extracted article text.
- **Reacquisition:** Use `python benchmarks/v12_pub/fetch_frozen_inputs.py` to download the 27 open-access inputs directly from PubMed Central / Europe PMC and verify their SHA-256 digests against the sealed manifest, honoring each article's upstream publisher license.
- **OmniDocBench v1.0:** The author-generated index and hashes identify but do not include the original table annotations. Obtain annotations and PDFs separately and observe the [upstream research/noncommercial use terms](https://huggingface.co/datasets/opendatalab/OmniDocBench#copyright-statement). Rebuilt private manifests contain upstream content and are not MIT-licensed.
