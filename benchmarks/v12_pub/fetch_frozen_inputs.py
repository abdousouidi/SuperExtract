"""Restore the Pub-Eval source files from the sealed manifest."""

from __future__ import annotations

import argparse
from hashlib import file_digest
import json
import os
from pathlib import Path
import re
import shutil
from tempfile import mkstemp
from urllib.request import Request, urlopen


BASE = Path(__file__).resolve().parent
ROOT = BASE.parents[1]
FREEZE = ROOT / "results/milestone_6_4_v12_pub/freeze.json"


def sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def read_manifest() -> list[dict]:
    manifest = BASE / "manifest.json"
    seal = json.loads(FREEZE.read_text(encoding="utf-8"))
    if sha256(manifest) != seal["inputs"]["manifest"]:
        raise ValueError("Pub-Eval manifest SHA-256 differs from the archived seal.")
    papers = json.loads(manifest.read_text(encoding="utf-8"))["papers"]
    if len(papers) != seal["papers"]:
        raise ValueError("Pub-Eval manifest paper count differs from the archived seal.")
    for field in ("pmcid", "doi", "pdf_sha256"):
        if len({paper[field].casefold() for paper in papers}) != len(papers):
            raise ValueError(f"Duplicate {field} in Pub-Eval manifest.")
    return papers


def restore_input(destination: Path, url: str, expected: str, *, check: bool) -> bool:
    """Return True when the file was downloaded and installed."""
    if destination.exists():
        if sha256(destination) != expected:
            raise ValueError(f"SHA-256 mismatch for {destination}. Move the file aside and retry.")
        return False
    if check:
        raise FileNotFoundError(f"Missing frozen input: {destination}")

    destination.parent.mkdir(parents=True, exist_ok=True)
    request = Request(url, headers={"User-Agent": "SuperExtract-PubEval/1.0"})
    descriptor, name = mkstemp(dir=destination.parent, prefix=f".{destination.name}.")
    candidate = Path(name)
    try:
        with os.fdopen(descriptor, "wb") as writer, urlopen(request, timeout=60) as response:
            shutil.copyfileobj(response, writer)
        if sha256(candidate) != expected:
            raise ValueError(f"SHA-256 mismatch downloading {url}.")
        try:
            os.link(candidate, destination)
        except FileExistsError:
            return restore_input(destination, url, expected, check=True)
    finally:
        candidate.unlink()
    return True


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="verify local files without network access")
    args = parser.parse_args()
    try:
        papers = read_manifest()
        fetched = 0
        for paper in papers:
            pmcid = paper["pmcid"]
            if not re.fullmatch(r"PMC[0-9]+", pmcid):
                raise ValueError(f"Invalid PMCID in Pub-Eval manifest: {pmcid!r}.")
            source = BASE / "sources" / pmcid
            fetched += restore_input(source / "article.pdf", paper["pdf_url"], paper["pdf_sha256"], check=args.check)
            fetched += restore_input(source / "article.nxml", paper["jats_url"], paper["jats_sha256"], check=args.check)
    except (OSError, ValueError, KeyError) as exc:
        parser.exit(1, f"{parser.prog}: {exc}\n")
    print(f"Verified {len(papers)} PDFs and {len(papers)} JATS files ({fetched} downloaded).")


if __name__ == "__main__":
    main()
