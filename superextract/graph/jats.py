"""JATS-inspired XML rendering for :class:`superextract.graph.model.DocumentGraph`.

Kept outside ``model.py`` so the core IR module stays small; the graph exposes a
thin ``to_jats_xml`` method that delegates here.
"""

from __future__ import annotations

from html import escape as xml_escape
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .model import DocumentGraph


def document_graph_to_jats(graph: DocumentGraph) -> str:
    """Render a DocumentGraph as a JATS-inspired scientific XML document with provenance."""
    lines = [
        '<?xml version="1.0" encoding="UTF-8"?>',
        '<article xmlns:scigraph="https://superextract.org/ns">',
    ]
    if graph.bib_metadata is not None:
        bm = graph.bib_metadata
        lines.append("  <front>")
        lines.append("    <article-meta>")
        if bm.doi:
            lines.append(
                f'      <article-id pub-id-type="doi">{xml_escape(bm.doi)}</article-id>'
            )
        if bm.title:
            lines.append(
                "      <title-group><article-title>"
                f"{xml_escape(bm.title)}</article-title></title-group>"
            )
        if bm.authors:
            lines.append("      <contrib-group>")
            for author in bm.authors:
                lines.append(
                    '        <contrib contrib-type="author"><string-name>'
                    f"{xml_escape(author)}</string-name></contrib>"
                )
            lines.append("      </contrib-group>")
        if bm.abstract:
            lines.append(f"      <abstract><p>{xml_escape(bm.abstract)}</p></abstract>")
        lines.append("    </article-meta>")
        lines.append("  </front>")

    lines.append("  <body>")
    for node in graph.sorted_nodes():
        if node.kind in {"header", "footer"}:
            continue
        bbox_attr = (
            f' bbox="{node.bbox[0]:.1f},{node.bbox[1]:.1f},{node.bbox[2]:.1f},{node.bbox[3]:.1f}"'
            if node.bbox is not None
            else ""
        )
        attrs = (
            f'id="{xml_escape(node.node_id)}" page="{node.page}"'
            f'{bbox_attr} conf="{node.confidence:.2f}"'
        )
        if node.kind == "heading":
            lines.append(
                f'    <title level="{node.level or 2}" {attrs}>{xml_escape(node.text)}</title>'
            )
        elif node.kind == "table" and node.table is not None:
            lines.append(
                f'    <table-wrap header-rows="{node.table.header_rows}" {attrs}>'
            )
            if node.table.caption:
                lines.append(f"      <caption>{xml_escape(node.table.caption)}</caption>")
            lines.append("      <table>")
            hdr_rows = max(1, node.table.header_rows)
            for r_idx, row in enumerate(node.table.rows):
                tag = "th" if r_idx < hdr_rows else "td"
                cells_xml = "".join(f"<{tag}>{xml_escape(str(c))}</{tag}>" for c in row)
                lines.append(f"        <tr>{cells_xml}</tr>")
            lines.append("      </table>")
            lines.append("    </table-wrap>")
        elif node.kind == "equation":
            eq_txt = str(node.metadata.get("latex") or node.text)
            lines.append(
                f"    <disp-formula {attrs}>{xml_escape(eq_txt)}</disp-formula>"
            )
        else:
            lines.append(
                f'    <p kind="{xml_escape(node.kind)}" {attrs}>{xml_escape(node.text)}</p>'
            )
    lines.append("  </body>")

    if graph.bib_metadata is not None and graph.bib_metadata.references:
        lines.append("  <back>")
        lines.append("    <ref-list>")
        for ref in graph.bib_metadata.references:
            doi_attr = f' doi="{xml_escape(ref.doi)}"' if ref.doi else ""
            lines.append(
                f'      <ref id="{xml_escape(ref.ref_id)}" page="{ref.page}"{doi_attr}>'
                f"<mixed-citation>{xml_escape(ref.raw)}</mixed-citation></ref>"
            )
        lines.append("    </ref-list>")
        lines.append("  </back>")

    lines.append("  <scigraph:measurements>")
    for m in graph.measurements:
        bbox_attr = (
            f' bbox="{m.bbox[0]:.1f},{m.bbox[1]:.1f},{m.bbox[2]:.1f},{m.bbox[3]:.1f}"'
            if m.bbox is not None
            else ""
        )
        ent = f' entity="{xml_escape(m.entity)}"' if m.entity else ""
        prop = f' property="{xml_escape(m.property_name)}"' if m.property_name else ""
        cond = f' condition="{xml_escape(m.condition)}"' if m.condition else ""
        lines.append(
            f'    <scigraph:measure page="{m.page}"{bbox_attr}{ent}{prop}{cond} '
            f'value="{m.value}" unit="{xml_escape(m.unit)}" '
            f'si-base-value="{m.si_base_value}" si-base-unit="{xml_escape(m.si_base_unit or "")}" '
            f'dimension="{xml_escape(m.dimension or "")}" conf="{m.confidence:.2f}" '
            f'verification="{xml_escape(m.verification_status)}">'
            f"{xml_escape(m.canonical)}</scigraph:measure>"
        )
    lines.append("  </scigraph:measurements>")
    lines.append("</article>")
    return "\n".join(lines) + "\n"


__all__ = ["document_graph_to_jats"]
