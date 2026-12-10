# Changelog

## v1.1.1 (2026-12-10) — Packaging and reproducibility fixes

- Include the fitted confidence map in wheels; compare a built and installed wheel with a source checkout in CI. This changes wheel parity, not the sealed extraction modules.
- Compute retained precision and reference recall by matching retained observations independently. The scoped frozen result stays at 167/222 precision and 167/411 reference recall (222/418 retained); this is agreement with the scoped references, not independent validation.
- Make the no-argument reproduction driver display guidance; keep explicit integrity checks fail-closed. Keep the routing replay read-only and rebuild cache-derived files in a separate output directory.
- Replace redistributed third-party table annotations with a hash-only index and local reconstruction helper. The prior release, benchmark scores, and manuscript findings are unchanged.

## v1.1.0 (2026-12-08) — IJDAR Submission Release

- **Native-PDF Extraction (`SE-Native` / `preset="apex"`):** Deterministic vector-first table reconstruction, compositional SI unit algebra, conservation-gated measurement auditing (`SILENT_MEASUREMENT_DROP`), and deterministic structural abstention (`e = ∅`).
- **Opt-In `/ToUnicode` CMap Repair:** Copy-on-write PDF font-map repair (`cmap_decrypt=True`) paired with risk-gated Tesseract OCR verification (`verify_numbers="auto"`), reaching `1.000` SI F1 on the 5-fixture CMap corruption suite.
- **Reproducibility & Verification Archive:** Sealed STM-Eval manifest (`benchmarks/v12_pub/manifest.json`), SHA-256 verification (`SHA256SUMS`), warm-daemon and conservation-gated hybrid escalation scripts, OmniDocBench v1.0 academic subset evaluation, post-hoc $L_2$-logistic uncertainty calibrator, and cross-platform Linux `aarch64` cgroup v2 verification.
- **Seal Parity:** `superextract/__init__.py` retains `__version__ = "1.0.0"` untouched to preserve byte-for-byte SHA-256 parity with `results/milestone_6_4_v12_pub/freeze.json`, while the distribution and Zenodo release are tagged `1.1.0`.
