"""Runnable SuperExtract v1.0.0 example showcasing DocumentGraph, SI metrology, verification, scholarly linking, JATS XML, and external JSON adapters."""

from __future__ import annotations

from collections import Counter
import json
import sys
from pathlib import Path

import superextract
from superextract import Pipeline

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_PDF = REPO_ROOT / "benchmarks" / "pdflatex_corpus" / "L1_physics_thermal_twocol.pdf"
DEFAULT_DOCLING_JSON = REPO_ROOT / "benchmarks" / "fixtures" / "docling_sample.json"


def main() -> int:
    pdf_path = Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_PDF
    if not pdf_path.is_file():
        print(
            f"PDF not found: {pdf_path}\n"
            "Pass a PDF path as an argument or generate the pdflatex corpus with:\n"
            "  python benchmarks/pdflatex_corpus.py --out-dir benchmarks/pdflatex_corpus",
            file=sys.stderr,
        )
        return 1

    # Showcases the Default preset (Controlled Core); use preset="apex" for SE-Native.
    pipe = Pipeline(backend="auto", mode="auto", verify_numbers="auto")
    result = pipe.run(pdf_path, si_normalize=True)
    graph = result.graph
    assert graph is not None

    print(f"SuperExtract v{superextract.__version__}")
    print("PDF source        :", pdf_path.relative_to(REPO_ROOT) if pdf_path.is_relative_to(REPO_ROOT) else pdf_path)
    print("Backend           :", result.backend)
    print("Pages             :", result.metadata.get("pages"))
    print("Columns per page  :", result.metadata.get("columns_per_page"))
    print("pdfplumber pages  :", result.metadata.get("pdfplumber_pages"))
    print("Stitched tables   :", result.metadata.get("stitched_tables"))
    print("Verification stats:", result.metadata.get("verification_stats"))

    node_counts = Counter(node.kind for node in graph.nodes)
    edge_counts = Counter(edge.relation for edge in graph.edges)
    print("\n--- DocumentGraph Summary ---")
    print("Nodes             :", len(graph.nodes), dict(sorted(node_counts.items())))
    print("Edges             :", len(graph.edges), dict(sorted(edge_counts.items())))
    for tbl in graph.tables:
        print(
            f"Table {tbl.node_id}: p{tbl.page} {len(tbl.rows)}x{len(tbl.rows[0]) if tbl.rows else 0} "
            f"header_rows={tbl.header_rows} src={tbl.source_backend} col_headers={tbl.col_headers}"
        )

    print(f"\n--- Relational Measurements ({len(result.measurements)}) ---")
    for m in result.measurements[:8]:
        bbox_str = f"({m.bbox[0]:.1f},{m.bbox[1]:.1f},{m.bbox[2]:.1f},{m.bbox[3]:.1f})" if m.bbox else "None"
        print(
            f"  [p{m.page} {m.verification_status:<10} conf={m.confidence:.2f}] "
            f"entity={m.entity!r} | prop={m.property_name!r} | val={m.canonical!r} "
            f"| si={m.si_base_value} {m.si_base_unit or ''} [{m.dimension or '-'}] "
            f"| cond={m.condition!r} | bbox={bbox_str}"
        )

    print("\n--- Scholarly Graph ---")
    bm = result.bib_metadata
    if bm is not None:
        print("Title             :", bm.title)
        print("Authors           :", bm.authors)
        print("DOI               :", bm.doi)
        print("References        :", len(bm.references))
    print(f"Citations ({len(result.citations)}):")
    for cit in result.citations[:6]:
        print(f"  [p{cit.page} {cit.style}] {cit.marker} -> refs={cit.target_ref_ids} bbox={cit.bbox}")

    jats_xml = graph.to_jats_xml()
    print(f"\n--- JATS XML Preview ({len(jats_xml.splitlines())} lines) ---")
    for line in jats_xml.splitlines()[:12]:
        print(" ", line)

    if DEFAULT_DOCLING_JSON.is_file():
        docling_payload = json.loads(DEFAULT_DOCLING_JSON.read_text(encoding="utf-8"))
        adapted = pipe.from_external_json(
            "docling",
            docling_payload,
            source_path=str(DEFAULT_DOCLING_JSON),
            si_normalize=True,
        )
        print("\n--- External IR Adapter (Docling JSON) ---")
        print("Fixture           :", DEFAULT_DOCLING_JSON.relative_to(REPO_ROOT))
        print("Backend           :", adapted.backend)
        print("Graph nodes       :", len(adapted.graph.nodes) if adapted.graph else 0)
        print("Tables            :", len(adapted.tables))
        print("Measurements      :", len(adapted.measurements))
        print("Citations         :", [c.marker for c in adapted.citations])
        for m in adapted.measurements[:4]:
            print(
                f"  entity={m.entity!r} | prop={m.property_name!r} | "
                f"val={m.canonical!r} -> {m.si_base_value} {m.si_base_unit} [{m.dimension}]"
            )
    else:
        print(f"\nDocling fixture not found at {DEFAULT_DOCLING_JSON}", file=sys.stderr)
        return 1

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
