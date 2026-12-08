# Changelog

## v1.1.0 (2026-12-08) — IJDAR Submission Release

- **Native-PDF Extraction (`SE-Native` / `preset="apex"`):** Deterministic vector-first table reconstruction, compositional SI unit algebra, conservation-gated measurement auditing (`SILENT_MEASUREMENT_DROP`), and deterministic structural abstention (`e = ∅`).
- **Opt-In `/ToUnicode` CMap Repair:** Copy-on-write PDF font-map repair (`cmap_decrypt=True`) paired with risk-gated Tesseract OCR verification (`verify_numbers="auto"`), reaching `1.000` SI F1 on the 5-fixture CMap corruption suite.
- **Reproducibility & Verification Archive:** Sealed STM-Eval manifest (`benchmarks/v12_pub/manifest.json`), SHA-256 verification (`SHA256SUMS`), warm-daemon and conservation-gated hybrid escalation scripts, OmniDocBench v1.0 academic subset evaluation, post-hoc $L_2$-logistic uncertainty calibrator, and cross-platform Linux `aarch64` cgroup v2 verification.
- **Seal Parity:** `superextract/__init__.py` retains `__version__ = "1.0.0"` untouched to preserve byte-for-byte SHA-256 parity with `results/milestone_6_4_v12_pub/freeze.json`, while the distribution and Zenodo release are tagged `1.1.0`.
