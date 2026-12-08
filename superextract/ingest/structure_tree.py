"""Tagged-PDF structure-tree probe (zero-model, bounded-walk).

Many publisher PDFs (PMC OA measured at 66%) carry a ``StructTreeRoot``:
publisher-authored semantic structure (``H1``–``H6``, ``P``, ``Table`` /
``TR`` / ``TH`` / ``TD``, ``L``/``LI``, ``Figure``…). PyMuPDF 2.1 exposes no
API for it, so this module walks the tree via ``xref_object`` with hard
bounds (depth, element count) and classifies richness.

The probe is deliberately read-only metadata: it records whether an
authoritative structure prior exists so downstream stages (and benchmark
reports) can consume it. Full harvesting (heading/table extraction via
MCID→bbox ParentTree mapping) is a separate, later stage.
"""

from __future__ import annotations

import re
from typing import Any

# Elements that carry extraction-relevant semantics (headings, tables, lists).
_SEMANTIC_RE = re.compile(
    r"^(?:H[1-6]|H[A-Za-z_]+|P|Table|TR|TH|TD|L|LI|LBody|Sect|Section|Caption)$",
    re.IGNORECASE,
)
# Strong table evidence: authoritative cell structure.
_TABLE_EVIDENCE = ("TD", "TH", "TR")

_MAX_DEPTH = 8
_MAX_ELEMENTS = 5000


def probe_structure_tree(doc: Any) -> dict[str, Any] | None:
    """Probe ``StructTreeRoot`` richness on an open pymupdf Document.

    Returns ``None`` when the PDF is untagged. Rich classification requires
    either authoritative table evidence (``TR``/``TH``/``TD``) or a
    meaningful count of semantic elements.
    """
    try:
        cat = doc.pdf_catalog()
        kind, st = doc.xref_get_key(cat, "StructTreeRoot")
        m = re.match(r"(\d+) 0 R", str(st))
        if st == "null" or not m:
            return None
        counts: dict[str, int] = {}
        total = 0

        def _walk(xref: int, depth: int) -> None:
            nonlocal total
            if depth > _MAX_DEPTH or total >= _MAX_ELEMENTS:
                return
            try:
                obj = doc.xref_object(xref)
            except Exception:  # noqa: BLE001 - malformed tree entries are skipped
                return
            s = re.search(r"/S\s*/([A-Za-z0-9_]+)", obj)
            if s:
                counts[s.group(1)] = counts.get(s.group(1), 0) + 1
                total += 1
            km = re.search(r"/K\s*\[([^\]]*)\]", obj)
            if km:
                for ref in re.findall(r"(\d+) 0 R", km.group(1)):
                    _walk(int(ref), depth + 1)
            else:
                km2 = re.search(r"/K\s+(\d+) 0 R", obj)
                if km2:
                    _walk(int(km2.group(1)), depth + 1)

        _walk(int(m.group(1)), 0)
        semantic_count = sum(
            n for name, n in counts.items() if _SEMANTIC_RE.match(name)
        )
        table_evidence = any(counts.get(k, 0) > 0 for k in _TABLE_EVIDENCE)
        heading_count = sum(
            n for name, n in counts.items() if re.match(r"^H", name, re.IGNORECASE)
        )
        rich = bool(
            total >= 20 and (table_evidence or semantic_count >= 10 or heading_count >= 3)
        )
        return {
            "tagged": True,
            "rich": rich,
            "total_elements": total,
            "semantic_count": semantic_count,
            "heading_count": heading_count,
            "table_evidence": table_evidence,
            "element_counts": dict(
                sorted(counts.items(), key=lambda kv: -kv[1])[:16]
            ),
        }
    except Exception:  # noqa: BLE001 - probing must never break extraction
        return None


__all__ = ["probe_structure_tree"]
