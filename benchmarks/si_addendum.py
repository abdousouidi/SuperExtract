"""Verify and replay a versioned JATS SI reference delta."""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass, field
import hashlib
import json
from pathlib import Path
from typing import Any
from xml.etree.ElementTree import Element

from benchmarks.external_eval import (
    _harvest_source_si_quantities,
    _jats_table_to_html,
    _parse_xml_tolerant,
    _serialize_si_quantity,
    parse_pmc_jats_ground_truth,
)
from superextract.graph.adapters import _parse_html_table
from superextract.normalize.si import extract_header_unit, parse_recognized_unit, parse_table_cell_with_unit


def _key(quantity: dict[str, Any]) -> str:
    return json.dumps(quantity, sort_keys=True, ensure_ascii=False)


@dataclass
class SIReferenceDelta:
    additions: list[dict[str, Any]] = field(default_factory=list)
    removals: list[dict[str, Any]] = field(default_factory=list)

    def apply(self, frozen: list[dict[str, Any]]) -> list[dict[str, Any]]:
        pending = Counter(map(_key, self.removals))
        kept = []
        for item in frozen:
            key = _key(item)
            if pending[key]:
                pending[key] -= 1
            else:
                kept.append(item)
        if +pending:
            raise ValueError("Audited SI removals are missing from the frozen reference")
        return [*kept, *self.additions]


def _tag(element: Element) -> str:
    return element.tag.rsplit("}", 1)[-1]


def _text(element: Element) -> str:
    return " ".join("".join(element.itertext()).split())


def _match_scoped_unit(printed: str, unit: str) -> bool:
    return "".join(printed.split()).replace(".", "") == unit and parse_recognized_unit(unit) == unit


def _project_cell(
    entry: dict[str, Any], wrap: Element, before: str, raw: str,
) -> tuple[str, str]:
    unit = entry["add"]["unit"]
    rule = entry.get("rule", "slash_spacing")
    if rule == "slash_spacing":
        label, sep, tail = before.partition("/")
        if sep and extract_header_unit(before) is None and unit == tail.strip():
            return f"{label.strip()} / {unit}", raw
    elif rule == "caption_unit":
        caption = next(node for node in wrap if _tag(node) == "caption")
        tail = _text(caption).rsplit(",", 1)[-1].split("[", 1)[0].strip()
        if tail == entry["unit_evidence"] and _match_scoped_unit(tail, unit) and extract_header_unit(before) is None:
            return f"{before} ({unit})", raw
    elif rule == "spanning_header_unit":
        for row in (node for node in wrap.iter() if _tag(node) == "tr"):
            col = 1
            for cell in row:
                width = int(cell.get("colspan", "1"))
                label = _text(cell)
                if (
                    _tag(cell) == "th" and width > 1 and col <= entry["column"] < col + width
                    and label == entry["unit_evidence"] and label.endswith("]")
                    and _match_scoped_unit(label.rpartition("[")[2][:-1], unit)
                ):
                    return f"{before} ({unit})", raw
                col += width
    elif rule == "split_exponent":
        body = [node for node in wrap.iter() if _tag(node) == "tr" and any(_tag(c) == "td" for c in node)]
        cell = body[entry["body_row"] - 1][entry["column"] - 1]
        exponent = next((node for node in cell if _tag(node) == "sup"), None)
        if exponent is not None:
            suffix = _text(exponent)
            val = (cell.text or "").strip()
            base = extract_header_unit(before)
            translated = suffix.translate(str.maketrans("–−-0123456789", "⁻⁻⁻⁰¹²³⁴⁵⁶⁷⁸⁹"))
            if base and suffix == entry["unit_evidence"] and raw == val + suffix and unit == parse_recognized_unit(base + translated):
                return f"{before.rpartition('(')[0].strip()} ({unit})", val
    raise ValueError(f"Unverified {rule} in {entry['doc_id']} table {entry['jats_table']}")


def load_si_addendum(path: Path, base: Path) -> dict[str, SIReferenceDelta]:
    log = json.loads(path.read_text())
    if log["version"] not in {1, 2} or log["base_corpus"] != base.name:
        raise ValueError("SI addendum does not identify the selected corpus")
    hashes = {Path(name).resolve(): digest for name, digest in log["sha256"].items()}
    if hashes.keys() != {p.resolve() for p in base.rglob("*") if p.is_file()}:
        raise ValueError("SI addendum hash coverage differs from the corpus")
    for file, expected in hashes.items():
        with file.open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
                raise ValueError(f"Frozen corpus hash mismatch for {file}")

    papers = {p["pmcid"]: p for p in json.loads((base / "manifest.json").read_text())["papers"]}
    by_table: dict[tuple[str, int], list[dict[str, Any]]] = defaultdict(list)
    for entry in log["additions"]:
        by_table[entry["doc_id"], entry["jats_table"]].append(entry)
    sources = {}
    result: dict[str, SIReferenceDelta] = defaultdict(SIReferenceDelta)
    for (doc_id, index), entries in by_table.items():
        if doc_id not in sources:
            source = Path(papers[doc_id]["nxml_path"])
            root = _parse_xml_tolerant(source.read_text())
            sources[doc_id] = (
                parse_pmc_jats_ground_truth(source)["tables"],
                {node.get("id"): node for node in root.iter() if _tag(node) == "table-wrap"},
            )
        tables, wraps = sources[doc_id]
        if index < 1:
            raise ValueError("JATS table indices start at one")
        table = tables[index - 1]
        wrap_ids = {entry["jats_table_id"] for entry in entries}
        if len(wrap_ids) != 1:
            raise ValueError("A JATS table delta must identify one source wrapper")
        wrap = wraps[next(iter(wrap_ids))]
        html = _jats_table_to_html(next(node for node in wrap.iter() if _tag(node) == "table"))
        rows, header_rows, headers, _ = _parse_html_table(html)
        source_rows = [headers, *rows[header_rows:]] if header_rows > 1 and headers and len(headers) == len(rows[0]) else rows
        if source_rows != table:
            raise ValueError(f"JATS wrapper does not match table {index} in {doc_id}")
        projected = [r.copy() for r in table]
        seen = set()
        delta = SIReferenceDelta()
        for entry in entries:
            row, col = entry["body_row"], entry["column"] - 1
            if row < 1 or col < 0 or (row, col) in seen:
                raise ValueError("Invalid or repeated JATS cell key")
            seen.add((row, col))
            before, raw = table[0][col], table[row][col]
            after, value_text = _project_cell(entry, wrap, before, raw)
            unit = extract_header_unit(after)
            add = entry["add"]
            quantity = parse_table_cell_with_unit(value_text, unit, page=None, decimal_comma="auto") if unit else None
            if (before, raw, table[row][0], after, _serialize_si_quantity(quantity)) != (
                entry["header_before"], entry["raw"], entry["entity"], entry["header_after"], add
            ):
                raise ValueError(f"Invalid SI addendum entry for {doc_id} table {index}, row {row}, column {col + 1}")
            projected[0][col], projected[row][col] = after, value_text
            delta.additions.append(add)
            if "remove" in entry:
                delta.removals.append(entry["remove"])

        baseline, audited = (Counter(map(_key, _harvest_source_si_quantities([], [t]))) for t in (table, projected))
        if (audited - baseline != Counter(map(_key, delta.additions))
                or baseline - audited != Counter(map(_key, delta.removals))):
            raise ValueError(f"SI addendum does not match the parser delta for {doc_id} table {index}")
        result[doc_id].additions.extend(delta.additions)
        result[doc_id].removals.extend(delta.removals)
    return dict(result)
