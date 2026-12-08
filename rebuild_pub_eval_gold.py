#!/usr/bin/env python3
'''Reconstruct the sealed Pub-Eval reference from verified local source inputs.'''
from hashlib import sha256
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "benchmarks/v12_pub"))
from fetch_frozen_inputs import BASE, FREEZE, read_manifest, restore_input
from fetch_and_prepare import build_gold


def main():
    papers = read_manifest()
    for paper in papers:
        source = BASE / "sources" / paper["pmcid"]
        pdf = source / "article.pdf"
        jats = source / "article.nxml"
        restore_input(pdf, paper["pdf_url"], paper["pdf_sha256"], check=True)
        restore_input(jats, paper["jats_url"], paper["jats_sha256"], check=True)
        paper.update(pdf_path=str(pdf), nxml_path=str(jats))

    reference = (json.dumps(build_gold(papers), indent=2, ensure_ascii=False) + chr(10)).encode("utf-8")
    expected = json.loads(FREEZE.read_text(encoding="utf-8"))["inputs"]["gold"]
    if sha256(reference).hexdigest() != expected:
        raise SystemExit("Regenerated reference differs from the seal. Check the PDF library version.")
    target = BASE / "gold.json"
    if target.exists():
        if target.read_bytes() != reference:
            raise SystemExit("Existing gold.json differs from the seal. Move it aside and retry.")
    else:
        with target.open("xb") as output:
            output.write(reference)
    print(f"Verified regenerated reference: {expected}")


if __name__ == "__main__":
    main()
