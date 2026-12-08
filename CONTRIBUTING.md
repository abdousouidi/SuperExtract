# Contributing to SuperExtract

Thank you for your interest in contributing to SuperExtract!

## Seal Integrity Notice

The `superextract/` package in this repository matches the frozen `M6.4` cryptographic seal (`results/milestone_6_4_v12_pub/freeze.json`) accompanying the 2026 IJDAR article. If you are opening a pull request with bug fixes or new features:

1. **Preserve Core Guardrails:**
   - Never clamp out-of-range measurements to theoretical limits; emit explicit `PhysicsResidual`s or conservation alarms.
   - Preserve provenance on every repair (`repair_audit.prior_readings`).
   - Keep opt-in copy-on-write `/ToUnicode` repair isolated and reversible.
   - Use fresh or `spawn`-isolated worker subprocesses on Linux so `fork()` `ru_maxrss` high-water inheritance does not trigger false memory rejections.
2. **Run the Portable Test Suite:**
   ```bash
   pip install -e ".[dev]"
   pytest tests -q
   ```
3. **Verify Examples & CLI:**
   ```bash
   python examples/basic.py
   python examples/cmap_repair_demo.py
   ```
4. **No Third-Party Copyrighted PDFs:** Never commit publisher PDFs or JATS XMLs to the repository. Use author-generated synthetic LaTeX fixtures (`benchmarks/pdflatex_corpus/`, `benchmarks/cmap_corpus/`) or JSON unit tests.
