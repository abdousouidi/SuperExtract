"""Demonstrate opt-in /ToUnicode CMap repair on the C1 sign-flip fixture.

Rendered glyphs in C1_cmap_sign_flip.pdf display negative adsorption
enthalpies (-42.8, -36.5, -49.1 kJ/mol), whereas the PDF /ToUnicode table
silently flips '-' to '+'. Running with cmap_decrypt=False reproduces the raw
sign corruption; enabling cmap_decrypt=True restores the displayed signs
via copy-on-write CMap repair and automatic OCR verification.
"""

from __future__ import annotations

from pathlib import Path
import sys

from superextract import Pipeline

REPO_ROOT = Path(__file__).resolve().parent.parent
C1_PDF = REPO_ROOT / "benchmarks" / "cmap_corpus" / "C1_cmap_sign_flip.pdf"


def _summarize(label: str, pdf_path: Path, *, cmap_decrypt: bool) -> list[str]:
    pipe = Pipeline(verify_numbers="auto", cmap_decrypt=cmap_decrypt)
    result = pipe.run(pdf_path, si_normalize=True)
    values = [
        f"{m.entity}: {m.canonical} ({m.verification_status})"
        for m in result.measurements
        if m.unit and "kJ" in m.unit
    ]
    print(f"=== {label} ===")
    for item in values:
        print(" ", item)
    return values


def main() -> int:
    pdf_path = Path(sys.argv[1]) if len(sys.argv) > 1 else C1_PDF
    if not pdf_path.is_file():
        print(f"Fixture not found: {pdf_path}", file=sys.stderr)
        return 1

    _summarize("Raw reader (cmap_decrypt=False)", pdf_path, cmap_decrypt=False)
    repaired = _summarize("With opt-in /ToUnicode repair (cmap_decrypt=True)", pdf_path, cmap_decrypt=True)
    assert any("-42.8" in v for v in repaired), f"Expected -42.8 kJ/mol in {repaired}"
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
