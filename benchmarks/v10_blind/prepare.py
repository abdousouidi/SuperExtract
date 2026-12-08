"""Build the blind manifest and gold using publisher JATS and PDF text only."""
from collections import defaultdict
import hashlib
import html
import json
from pathlib import Path
import re
import subprocess
import sys

import pymupdf

BASE = Path(__file__).resolve().parent
ROOT = BASE.parents[1]
sys.path[:0] = [str(ROOT / "benchmarks/v9_unseen"), str(ROOT)]
from annotations import _parse_xml_tolerant, norm, row_evidence, source_tables, txt
from superextract.normalize.si import parse_table_cell_with_unit


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def save(name, value):
    (BASE / name).write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n")


def previous_sources():
    roots = ["benchmarks", "results", "tests", "examples"]
    files = subprocess.check_output(
        ["rg", "--files", "--hidden", "-g", "!v10_blind/**", *roots], cwd=ROOT, text=True
    ).splitlines()
    known = set()
    pdf_hashes = set()
    for name in files:
        path = ROOT / name
        if path.is_relative_to(BASE):
            continue
        known.update(re.findall(r"PMC\d+", name.upper()))
        if path.suffix.lower() == ".pdf":
            pdf_hashes.add(sha(path))
        elif path.suffix.lower() in {".json", ".nxml", ".xml", ".csv", ".md", ".tsv", ".py"}:
            data = path.read_bytes()
            known.update(s.decode() for s in re.findall(rb"PMC\d+", data.upper()))
            known.update(s.decode().lower().rstrip(".)") for s in re.findall(
                rb'10\.\d{4,9}/[^\s"<>,;\\]+', data, flags=re.I))
    return known, pdf_hashes


def jats_grid(wrap):
    slots = {}
    for row, tr in enumerate(wrap.findall(".//tr")):
        column = 0
        for el in tr:
            if el.tag not in ("td", "th"):
                continue
            while (row, column) in slots:
                column += 1
            for r in range(row, row + int(el.get("rowspan", 1))):
                for c in range(column, column + int(el.get("colspan", 1))):
                    slots[r, c] = txt(el)
            column += int(el.get("colspan", 1))
    return slots


def visual(s):
    return norm(s).replace("μ", "µ").replace("‐", "-").replace("‑", "-")


def hits(words, label):
    token = visual(label)
    if not token:
        return []
    found = []
    for start in range(len(words)):
        head = ""
        for end in range(start, min(start + 12, len(words))):
            if end != start and words[end][0] - words[end - 1][2] > 10:
                break
            head += visual(words[end][4])
            if head == token:
                found.append((start, end))
                break
            if not token.startswith(head):
                break
    return found


def column_hits(words, cells):
    mapped = {}
    previous = -1
    for col, text in cells:
        options = [hit for hit in hits(words, text) if hit[0] > previous]
        if options:
            mapped[col] = options[0]
            previous = options[0][1]
    return mapped


def ground_table(table, grid, pdf, bands):
    """Use the printed caption and ordered source row tokens to locate cells."""
    label = table["label"].strip().removesuffix(".")
    caption_prefix = "".join(visual(table["caption"]).split())[:22]
    if not label or not caption_prefix:
        return [], []
    anchors = []
    for page in pdf:
        for block in page.get_text("blocks"):
            lines = block[4].splitlines()
            for i, line in enumerate(lines):
                normalized = visual(line)
                if normalized.startswith(visual(label)) and caption_prefix in visual(" ".join(lines[i:i+4])):
                    anchors.append((page.number + 1, block[1], block[3], block[0], block[2]))
                    break
    if len(anchors) != 1:
        return [], []

    page, cy, end_y, x0, x1 = anchors[0]
    rows = defaultdict(list)
    for c in table["items"]:
        rows[c["row"]].append(c)
    mapped = []
    row_boxes = []
    last_y = 0.0
    for row, claims in sorted(rows.items()):
        cells = sorted((col, label) for (r, col), label in grid.items() if r == row and label)
        options = []
        for p, y, words, _ in bands:
            if p != page or abs(y - cy) > 365 or y <= last_y:
                continue
            if cy - 2 <= y <= end_y + 2:
                continue
            found = column_hits(words, cells)
            claim_slots = {c["column"] for c in claims} & found.keys()
            if not claim_slots or len(found) < min(len(cells), 3):
                continue
            options.append((len(found), len(claim_slots), y, words, found))
        if not options:
            continue
        best = max((o[0], o[1]) for o in options)
        candidates = [o for o in options if o[:2] == best]
        if len(candidates) > 1 and abs(candidates[1][2] - candidates[0][2]) > 30:
            continue
        _, _, last_y, words, locations = candidates[0]
        row_words = words[locations[min(locations)][0]:locations[max(locations)][1]+1]
        row_boxes.extend(row_words)
        for c in claims:
            if c["column"] not in locations:
                continue
            start, end = locations[c["column"]]
            matched = words[start:end+1]
            mapped.append(dict(c, page=page, bbox=[
                min(w[0] for w in matched), min(w[1] for w in matched),
                max(w[2] for w in matched), max(w[3] for w in matched),
            ], source_table=table["id"]))
    if not mapped:
        return [], []
    return mapped, [{"page": page, "bbox": [
        min(w[0] for w in row_boxes) - 4, min(w[1] for w in row_boxes) - 2,
        max(w[2] for w in row_boxes) + 4, max(w[3] for w in row_boxes) + 2,
    ], "source_table": table["id"]}]


def scalar_claim(grid, row, column, prop, unit):
    raw = grid[row, column]
    parsed = parse_table_cell_with_unit(raw, unit, page=None, decimal_comma="auto")
    if parsed is None:
        raise ValueError((row, column, raw, unit))
    return dict(row=row, column=column, raw=raw, reading=raw, value=parsed.value, unit=parsed.unit,
                entity=grid[row, 0], property=prop, condition=None, header=[prop],
                source="source_adjudicated_explicit_unit")


def qualify(pmc, table, grid):
    """Adjudicate explicit source roles and header axes before extraction."""
    if pmc == "PMC13811566" and table["id"] == "tab2":
        for c in table["items"]:
            strain = grid[0, c["column"]]
            prop = grid[c["row"], 1].removesuffix(" (eV)")
            c.update(scalar_claim(grid, c["row"], c["column"], prop, "eV"))
            c["condition"] = f"Biaxial strain = {strain}"
            c["condition_aliases"] = [c["condition"], strain]
    if pmc == "PMC13814059":
        rows = sorted({r for r, _ in grid if r > 0})
        additions = ((3, "Average pore diameter (BJH)", "nm"),) if table["id"] == "tab1" else (
            (1, "R s", "Ω"), (3, "R ct", "Ω")
        )
        for column, prop, unit in additions:
            table["items"].extend(scalar_claim(grid, r, column, prop, unit) for r in rows)
    for c in table["items"]:
        if pmc == "PMC13795364" and table["id"] == "tab1":
            kind, method = c["header"]
            c.update(property=kind, condition=f"Method = {method}",
                     condition_aliases=[f"Method = {method}", method])
        if pmc == "PMC13814059" and table["id"] == "tab1":
            c["entity_aliases"] = [c["entity"].split(" (", 1)[0]]
        if pmc == "PMC13764809":
            level = grid[c["row"], 0]
            c.update(entity="IPSCS", entity_aliases=["IPSCS device", "inverted perovskite solar cells"],
                     condition=f"PEABr concentration = {level} mg/mL",
                     condition_aliases=[f"PEABr concentration = {level} mg/mL",
                                        f"Concentration = {level} mg/mL", f"{level} mg/mL"])
        if pmc == "PMC13806131":
            c.update(entity="Modeled specimen material", entity_aliases=["specimen material", "specimen"])


def main():
    prior_ids, prior_pdfs = previous_sources()
    manifest, gold, exclusions = [], {}, {}
    candidates = json.loads((BASE / "candidates.json").read_text())
    for candidate in candidates:
        pmc, doi = candidate["pmcid"], candidate["doi"].lower()
        folder = BASE / "sources" / pmc
        pdf_path, xml_path = folder / "article.pdf", folder / "article.nxml"
        if pmc in prior_ids or doi in prior_ids:
            exclusions[pmc] = "Prior PMC or DOI identity"
            continue
        if not pdf_path.exists() or not xml_path.exists():
            exclusions[pmc] = "Complete source pair unavailable"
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
        xml = _parse_xml_tolerant(xml_path.read_text())
        tables = list(source_tables(xml))
        if not tables:
            exclusions[pmc] = "No publisher main-article JATS HTML table"
            continue
        record = {"claims": [], "regions": [], "tables": []}
        wraps = {t.get("id"): t for t in xml.findall(".//table-wrap")}
        with pymupdf.open(pdf_path) as pdf:
            if not len(pdf) or pdf.is_repaired:
                exclusions[pmc] = "PDF page tree did not validate"
                continue
            bands = row_evidence(pdf)
            for t in tables:
                grid = jats_grid(wraps[t["id"]])
                qualify(pmc, t, grid)
                claims, regions = ground_table(t, grid, pdf, bands)
                record["tables"].append({**t, "grounded_candidates": len(claims)})
                if len(claims) >= 3 and len(claims) == len(t["items"]):
                    record["claims"].extend(claims)
                    record["regions"].extend(regions)
            base_url = (folder / "source.txt").read_text().strip()
            manifest.append({
                "pmcid": pmc, "doi": doi, "title": html.unescape(candidate["title"]),
                "journal": candidate["journalTitle"], "pages": len(pdf),
                "pdf_path": str(pdf_path), "nxml_path": str(xml_path),
                "pdf_url": base_url + ".pdf", "jats_url": base_url + ".xml",
                "pdf_sha256": pdf_sha, "jats_sha256": sha(xml_path),
            })
        gold[pmc] = record
        print(pmc, len(record["claims"]), [(t["id"], t["grounded_candidates"], len(t["items"]))
                                            for t in record["tables"]], flush=True)
    save("manifest.json", {"papers": manifest, "prior_ids_and_dois": len(prior_ids),
                           "prior_pdf_hashes": len(prior_pdfs), "overlap": 0})
    save("gold.json", gold)
    save("exclusions.json", exclusions)


if __name__ == "__main__":
    main()
