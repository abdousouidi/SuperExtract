"""Fetch a fresh zero-overlap 30-paper Pub-Eval (v12_pub) corpus across 6 publisher families and build sealed gold."""
from __future__ import annotations

import hashlib
import html
from importlib.util import module_from_spec, spec_from_file_location
import json
from pathlib import Path
import re
import sys
import urllib.parse
import urllib.request

BASE = Path(__file__).resolve().parent
ROOT = BASE.parents[1]
sys.path[:0] = [str(ROOT / "benchmarks/v9_unseen"), str(ROOT)]

import pymupdf
from annotations import _parse_xml_tolerant, row_evidence, source_tables

_v10_spec = spec_from_file_location("v10_prepare", ROOT / "benchmarks/v10_blind/prepare.py")
_v10_mod = module_from_spec(_v10_spec)
_v10_spec.loader.exec_module(_v10_mod)
ground_table = _v10_mod.ground_table
jats_grid = _v10_mod.jats_grid

FAMILIES = [
    ("PLOS", 'JOURNAL:"PLoS One"', 5),
    ("Frontiers", 'JOURNAL:"Front Chem" OR JOURNAL:"Front Mater" OR JOURNAL:"Front Energy Res"', 5),
    ("MDPI", 'JOURNAL:"Materials (Basel)" OR JOURNAL:"Nanomaterials (Basel)" OR JOURNAL:"Energies"', 5),
    ("Nature_Portfolio", 'JOURNAL:"Sci Rep" OR JOURNAL:"Nat Commun"', 5),
    ("BMC_Elsevier_Beilstein", 'JOURNAL:"BMC Chem" OR JOURNAL:"Heliyon" OR JOURNAL:"Beilstein J Nanotechnol"', 5),
    ("ACS_RSC_Wiley", 'JOURNAL:"RSC Adv" OR JOURNAL:"ACS Omega"', 5),
]


def sha(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def previous_sources() -> tuple[set[str], set[str]]:
    known: set[str] = set()
    pdf_hashes: set[str] = set()
    for root_name in ("benchmarks", "results", "tests", "examples"):
        root_dir = ROOT / root_name
        if not root_dir.exists():
            continue
        for path in root_dir.rglob("*"):
            if not path.is_file() or path.is_relative_to(BASE):
                continue
            known.update(re.findall(r"PMC\d+", path.name.upper()))
            suf = path.suffix.lower()
            if suf == ".pdf":
                pdf_hashes.add(sha(path))
            elif suf in {".json", ".nxml", ".xml", ".csv", ".md", ".tsv", ".py"}:
                data = path.read_bytes()
                known.update(s.decode() for s in re.findall(rb"PMC\d+", data.upper()))
                known.update(
                    s.decode().lower().rstrip(".)")
                    for s in re.findall(rb'10\.\d{4,9}/[^\s"<>,;\\]+', data, flags=re.I)
                )
    return known, pdf_hashes


def fetch_bytes(url: str, timeout: int = 60) -> bytes:
    import time
    for attempt in range(4):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "SuperExtract-PubEval/1.0"})
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return resp.read()
        except (urllib.error.HTTPError, urllib.error.URLError, TimeoutError, OSError) as exc:
            code = getattr(exc, "code", None)
            if (code is None or code in (429, 500, 502, 503, 504)) and attempt < 3:
                time.sleep(2.0 * (2 ** attempt))
                continue
            raise


def discover_family(family: str, j_query: str, prior_ids: set[str], want: int) -> list[dict]:
    q = f'(OPEN_ACCESS:y) AND (HAS_PDF:y) AND ({j_query}) AND (perovskite OR electrocatalyst OR supercapacitor OR battery OR solar) AND PUB_YEAR:2026'
    url = (
        "https://www.ebi.ac.uk/europepmc/webservices/rest/search?"
        + urllib.parse.urlencode({"query": q, "format": "json", "pageSize": 35, "resultType": "lite"})
    )
    data = json.loads(fetch_bytes(url).decode("utf-8"))
    out: list[dict] = []
    seen: set[str] = set()
    for r in data.get("resultList", {}).get("result", []):
        pmc = (r.get("pmcid") or "").upper()
        doi = (r.get("doi") or "").lower()
        if not pmc or not doi or pmc in seen or pmc in prior_ids or doi in prior_ids:
            continue
        seen.add(pmc)
        out.append({
            "pmcid": pmc,
            "doi": doi,
            "family": family,
            "title": r.get("title") or "",
            "journalTitle": r.get("journalTitle") or "",
        })
        if len(out) >= want * 3:
            break
    return out


def download_family(cands: list[dict], prior_pdfs: set[str], want: int) -> tuple[list[dict], dict[str, str]]:
    manifest: list[dict] = []
    exclusions: dict[str, str] = {}
    for cand in cands:
        if len(manifest) >= want:
            break
        pmc = cand["pmcid"]
        folder = BASE / "sources" / pmc
        folder.mkdir(parents=True, exist_ok=True)
        pdf_url = f"https://pmc-oa-opendata.s3.amazonaws.com/{pmc}.1/{pmc}.1.pdf"
        xml_url = f"https://pmc-oa-opendata.s3.amazonaws.com/{pmc}.1/{pmc}.1.xml"
        pdf_path = folder / "article.pdf"
        xml_path = folder / "article.nxml"
        try:
            if not pdf_path.exists():
                pdf_path.write_bytes(fetch_bytes(pdf_url, timeout=45))
            if not xml_path.exists():
                xml_path.write_bytes(fetch_bytes(xml_url, timeout=45))
        except Exception as exc:
            exclusions[pmc] = f"Download failed: {exc}"
            continue
        pdf_sha = sha(pdf_path)
        if pdf_sha in prior_pdfs:
            exclusions[pmc] = "Prior PDF SHA-256"
            continue
        with pdf_path.open("rb") as stream:
            stream.seek(max(0, pdf_path.stat().st_size - 1024))
            if b"%%EOF" not in stream.read():
                exclusions[pmc] = "Incomplete PDF"
                continue
        try:
            xml = _parse_xml_tolerant(xml_path.read_text())
            tables = list(source_tables(xml))
        except Exception as exc:
            exclusions[pmc] = f"XML parse error: {exc}"
            continue
        if not tables:
            exclusions[pmc] = "No publisher main-article JATS HTML table"
            continue
        with pymupdf.open(pdf_path) as pdf:
            if not len(pdf) or pdf.is_repaired:
                exclusions[pmc] = "PDF page tree did not validate"
                continue
            pages = len(pdf)
        (folder / "source.txt").write_text(f"https://pmc-oa-opendata.s3.amazonaws.com/{pmc}.1/{pmc}.1\n")
        manifest.append({
            "pmcid": pmc,
            "doi": cand["doi"],
            "family": cand["family"],
            "title": html.unescape(cand["title"]),
            "journal": cand["journalTitle"],
            "pages": pages,
            "pdf_path": str(pdf_path),
            "nxml_path": str(xml_path),
            "pdf_url": pdf_url,
            "jats_url": xml_url,
            "pdf_sha256": pdf_sha,
            "jats_sha256": sha(xml_path),
        })
        print(f"Fetched [{cand['family']}] {pmc} ({pages}p, {len(tables)} JATS tables)", flush=True)
    return manifest, exclusions


def build_gold(manifest: list[dict]) -> dict:
    gold: dict = {}
    for entry in manifest:
        pmc = entry["pmcid"]
        xml = _parse_xml_tolerant(Path(entry["nxml_path"]).read_text())
        tables = list(source_tables(xml))
        wraps = {t.get("id"): t for t in xml.findall(".//table-wrap")}
        record = {"claims": [], "regions": [], "tables": []}
        with pymupdf.open(entry["pdf_path"]) as pdf:
            bands = row_evidence(pdf)
            for t in tables:
                grid = jats_grid(wraps[t["id"]])
                claims, regions = ground_table(t, grid, pdf, bands)
                record["tables"].append({**t, "grounded_candidates": len(claims)})
                if len(claims) >= 3 and len(claims) == len(t["items"]):
                    record["claims"].extend(claims)
                    record["regions"].extend(regions)
        gold[pmc] = record
        print(f"Gold [{entry['family']}] {pmc}: {len(record['claims'])} claims from {len(record['tables'])} tables", flush=True)
    return gold


def main() -> None:
    mode = sys.argv[1] if len(sys.argv) > 1 else "all"
    prior_ids, prior_pdfs = previous_sources()
    if mode in ("all", "fetch"):
        all_manifest: list[dict] = []
        all_exclusions: dict[str, str] = {}
        all_cands: list[dict] = []
        for family, jq, want in FAMILIES:
            cands = discover_family(family, jq, prior_ids, want)
            all_cands.extend(cands)
            m, ex = download_family(cands, prior_pdfs, want)
            all_manifest.extend(m)
            all_exclusions.update(ex)
            prior_ids.update(x["pmcid"] for x in m)
            prior_pdfs.update(x["pdf_sha256"] for x in m)
        (BASE / "candidates.json").write_text(json.dumps(all_cands, indent=2) + "\n")
        (BASE / "manifest.json").write_text(json.dumps({
            "papers": all_manifest,
            "prior_ids_and_dois": len(prior_ids),
            "prior_pdf_hashes": len(prior_pdfs),
            "overlap": 0,
        }, indent=2, ensure_ascii=False) + "\n")
        (BASE / "exclusions.json").write_text(json.dumps(all_exclusions, indent=2) + "\n")
    if mode in ("all", "gold"):
        manifest = json.loads((BASE / "manifest.json").read_text())["papers"]
        gold = build_gold(manifest)
        (BASE / "gold.json").write_text(json.dumps(gold, indent=2, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
