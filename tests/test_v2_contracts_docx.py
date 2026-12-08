"""Phase 0 tests: v2 data contracts and native OOXML ``.docx`` ingestion."""

from __future__ import annotations

import json
from pathlib import Path
import zipfile

import pytest

from superextract.graph import (
    BibMetadata,
    BibReference,
    CitationLink,
    DeviceScenario,
    DocumentGraph,
    FigureRegion,
    GraphNode,
    InterfaceSpec,
    LayerSpec,
    MeasurementRecord,
    PhysicsResidual,
    SpanNode,
    TableNode,
    ValueHypothesis,
    from_docx_ooxml,
)
from superextract.pipeline import Pipeline

_W = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
_M = "http://schemas.openxmlformats.org/officeDocument/2006/math"
_DC = "http://purl.org/dc/elements/1.1/"

_CONTENT_TYPES = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">
  <Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>
  <Default Extension="xml" ContentType="application/xml"/>
  <Override PartName="/word/document.xml"
    ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.document.main+xml"/>
  <Override PartName="/word/styles.xml"
    ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.styles+xml"/>
  <Override PartName="/docProps/core.xml"
    ContentType="application/vnd.openxmlformats-package.core-properties+xml"/>
</Types>"""

_ROOT_RELS = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">
  <Relationship Id="rId1"
    Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument"
    Target="word/document.xml"/>
  <Relationship Id="rId2"
    Type="http://schemas.openxmlformats.org/package/2006/relationships/metadata/core-properties"
    Target="docProps/core.xml"/>
</Relationships>"""

_STYLES = f"""<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<w:styles xmlns:w="{_W}">
  <w:style w:type="paragraph" w:styleId="Heading1">
    <w:name w:val="heading 1"/><w:pPr><w:outlineLvl w:val="0"/></w:pPr>
  </w:style>
  <w:style w:type="paragraph" w:styleId="Heading2">
    <w:name w:val="heading 2"/><w:pPr><w:outlineLvl w:val="1"/></w:pPr>
  </w:style>
</w:styles>"""

_CORE = f"""<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<cp:coreProperties
  xmlns:cp="http://schemas.openxmlformats.org/package/2006/metadata/core-properties"
  xmlns:dc="{_DC}">
  <dc:title>Synthetic OOXML Device Study</dc:title>
  <dc:creator>Ada Lovelace</dc:creator>
</cp:coreProperties>"""

_DOCUMENT = f"""<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<w:document xmlns:w="{_W}" xmlns:m="{_M}">
  <w:body>
    <w:p>
      <w:pPr><w:pStyle w:val="Heading1"/></w:pPr>
      <w:r><w:t>Device Fabrication and Metrology</w:t></w:r>
    </w:p>
    <w:p>
      <w:r><w:t xml:space="preserve">The absorber doping is 10</w:t></w:r>
      <w:r><w:rPr><w:vertAlign w:val="superscript"/></w:rPr><w:t>16</w:t></w:r>
      <w:r><w:t xml:space="preserve"> cm</w:t></w:r>
      <w:r><w:rPr><w:vertAlign w:val="superscript"/></w:rPr><w:t>\u22123</w:t></w:r>
      <w:r><w:t xml:space="preserve"> and V</w:t></w:r>
      <w:r><w:rPr><w:vertAlign w:val="subscript"/></w:rPr><w:t>OC</w:t></w:r>
      <w:r><w:t xml:space="preserve"> is 1.1 V with a 1.2 \u03bcm film.</w:t></w:r>
    </w:p>
    <w:tbl>
      <w:tblGrid>
        <w:gridCol w:w="2200"/><w:gridCol w:w="2200"/>
        <w:gridCol w:w="1200"/><w:gridCol w:w="1200"/>
      </w:tblGrid>
      <w:tr>
        <w:trPr><w:tblHeader/></w:trPr>
        <w:tc><w:tcPr><w:gridSpan w:val="2"/></w:tcPr>
          <w:p><w:r><w:t>SCAPS parameter</w:t></w:r></w:p></w:tc>
        <w:tc><w:p><w:r><w:t>Value</w:t></w:r></w:p></w:tc>
        <w:tc><w:p><w:r><w:t>Unit</w:t></w:r></w:p></w:tc>
      </w:tr>
      <w:tr>
        <w:tc><w:tcPr><w:vMerge w:val="restart"/></w:tcPr>
          <w:p><w:r><w:t>Absorber</w:t></w:r></w:p></w:tc>
        <w:tc><w:p><w:r><w:t>Thickness</w:t></w:r></w:p></w:tc>
        <w:tc><w:p><w:r><w:t>500</w:t></w:r></w:p></w:tc>
        <w:tc><w:p><w:r><w:t>nm</w:t></w:r></w:p></w:tc>
      </w:tr>
      <w:tr>
        <w:tc><w:tcPr><w:vMerge/></w:tcPr><w:p/></w:tc>
        <w:tc><w:p><w:r><w:t>Band gap</w:t></w:r></w:p></w:tc>
        <w:tc><w:p><w:r><w:t>1.5</w:t></w:r></w:p></w:tc>
        <w:tc><w:p><w:r><w:t>eV</w:t></w:r></w:p></w:tc>
      </w:tr>
    </w:tbl>
    <w:p>
      <m:oMathPara>
        <m:oMath>
          <m:f>
            <m:num><m:r><m:t>J</m:t></m:r></m:num>
            <m:den>
              <m:sSub>
                <m:e><m:r><m:t>J</m:t></m:r></m:e>
                <m:sub><m:r><m:t>0</m:t></m:r></m:sub>
              </m:sSub>
            </m:den>
          </m:f>
          <m:r><m:t>=</m:t></m:r>
          <m:sSup>
            <m:e><m:r><m:t>e</m:t></m:r></m:e>
            <m:sup><m:r><m:t>qV/kT</m:t></m:r></m:sup>
          </m:sSup>
          <m:r><m:t>\u2212</m:t></m:r>
          <m:rad>
            <m:radPr><m:degHide m:val="1"/></m:radPr>
            <m:deg/><m:e><m:r><m:t>x</m:t></m:r></m:e>
          </m:rad>
          <m:r><m:t>\u00d7</m:t></m:r>
        </m:oMath>
      </m:oMathPara>
    </w:p>
    <w:p><w:r><w:br w:type="page"/></w:r></w:p>
    <w:p>
      <w:pPr><w:pStyle w:val="Heading2"/></w:pPr>
      <w:r><w:t>Results</w:t></w:r>
    </w:p>
    <w:p><w:r><w:t>The efficiency is 21.4% at 1 sun.</w:t></w:r></w:p>
  </w:body>
</w:document>"""


def _write_docx(path: Path) -> Path:
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("[Content_Types].xml", _CONTENT_TYPES)
        zf.writestr("_rels/.rels", _ROOT_RELS)
        zf.writestr("word/document.xml", _DOCUMENT)
        zf.writestr("word/styles.xml", _STYLES)
        zf.writestr("docProps/core.xml", _CORE)
    return path


def _measurement(**overrides: object) -> MeasurementRecord:
    payload: dict[str, object] = {
        "raw": "1.2 eV",
        "value": 1.2,
        "unit": "eV",
        "canonical": "1.2 eV",
        "page": 1,
        "bbox": (10.0, 20.0, 30.0, 40.0),
    }
    payload.update(overrides)
    return MeasurementRecord(**payload)  # type: ignore[arg-type]


def test_v2_contracts_roundtrip_and_validation() -> None:
    hypothesis = ValueHypothesis(
        value=1.2,
        unit="eV",
        si_dim=(2, 1, -2, 0, 0, 0, 0),
        origin="table_cell",
        log_p_geo=-0.12,
        log_p_phys=-0.05,
        raw_text="1.2 eV",
    )
    record = _measurement(
        regime="BASELINE",
        scenario_id="scn_0",
        hypotheses=[hypothesis],
        repair_audit={"rule": "band_gap_positive", "applied": True},
    )
    restored = MeasurementRecord.from_dict(json.loads(json.dumps(record.to_dict())))
    assert restored == record
    assert restored.hypotheses[0].si_dim == (2, 1, -2, 0, 0, 0, 0)
    assert isinstance(restored.hypotheses[0].si_dim, tuple)
    assert restored.repair_audit == {"rule": "band_gap_positive", "applied": True}

    layer = LayerSpec(
        name="Absorber",
        role="ABSORBER",
        order_idx=1,
        params={"Eg": record},
    )
    assert LayerSpec.from_dict(layer.to_dict()) == layer
    iface = InterfaceSpec(left_layer="Absorber", right_layer="ETL", params={"dEc": record})
    assert InterfaceSpec.from_dict(iface.to_dict()) == iface
    residual = PhysicsResidual(
        check_id="eg_positive",
        severity="error",
        message="Band gap must be positive",
        involved_records=["scn_0.Eg"],
        suggested_repairs=["flip_sign"],
    )
    assert PhysicsResidual.from_dict(residual.to_dict()) == residual
    scenario = DeviceScenario(
        scenario_id="scn_0",
        parent_id=None,
        regime="BASELINE",
        layer_stack=[layer],
        interfaces=[iface],
        reported_outputs={"PCE": record},
        physics_residuals=[residual],
        repairs_applied=["flip_sign"],
    )
    assert DeviceScenario.from_dict(scenario.to_dict()) == scenario

    region = FigureRegion(
        region_id="fig_0",
        page=1,
        bbox=(0.0, 0.0, 100.0, 100.0),
        kind="plot",
        caption_node_id="docx_n_3",
        quarantined_spans=[SpanNode(text="EQE", page=1, bbox=(1.0, 1.0, 2.0, 2.0))],
    )
    assert FigureRegion.from_dict(region.to_dict()) == region

    graph = DocumentGraph(
        source_path="paper.docx",
        nodes=[
            GraphNode(node_id="n0", kind="paragraph", page=1, text="hello"),
            GraphNode(node_id="t0", kind="table", page=1, text="| a | b |"),
        ],
        tables=[TableNode(node_id="t0", page=1, rows=[["a", "b"], ["c", "d"]])],
        measurements=[record],
        citations=[
            CitationLink(
                marker="[1]",
                page=1,
                node_id="n0",
                bbox=(1.0, 2.0, 3.0, 4.0),
            )
        ],
        bib_metadata=BibMetadata(
            title="Synthetic",
            references=[
                BibReference(ref_id="r1", raw="Reference", page=2, bbox=(5.0, 6.0, 7.0, 8.0))
            ],
        ),
        figure_regions=[region],
        device_scenarios=[scenario],
    )
    payload = json.loads(json.dumps(graph.to_dict()))
    assert payload["figure_regions"][0]["region_id"] == "fig_0"
    assert payload["device_scenarios"][0]["regime"] == "BASELINE"
    assert payload["measurements"][0]["hypotheses"][0]["value"] == pytest.approx(1.2)

    rebuilt = DocumentGraph.from_dict(payload)
    assert rebuilt.source_path == "paper.docx"
    assert len(rebuilt.nodes) == 2 and len(rebuilt.tables) == 1
    assert rebuilt.measurements[0].hypotheses[0].unit == "eV"
    assert isinstance(rebuilt.measurements[0].bbox, tuple)
    assert isinstance(rebuilt.measurements[0].hypotheses[0].si_dim, tuple)
    assert rebuilt.measurements[0].hypotheses[0].si_dim == (2, 1, -2, 0, 0, 0, 0)
    assert isinstance(rebuilt.citations[0].bbox, tuple)
    assert rebuilt.citations[0].bbox == (1.0, 2.0, 3.0, 4.0)
    assert rebuilt.bib_metadata is not None
    assert isinstance(rebuilt.bib_metadata.references[0].bbox, tuple)
    assert rebuilt.bib_metadata.references[0].bbox == (5.0, 6.0, 7.0, 8.0)
    assert isinstance(rebuilt.figure_regions[0].quarantined_spans[0].bbox, tuple)
    assert rebuilt.figure_regions[0].quarantined_spans[0].bbox == (1.0, 1.0, 2.0, 2.0)
    table_node = next(n for n in rebuilt.nodes if n.kind == "table")
    assert table_node.table is rebuilt.tables[0]
    assert rebuilt.figure_regions[0].caption_node_id == "docx_n_3"
    assert rebuilt.device_scenarios[0].layer_stack[0].role == "ABSORBER"

    with pytest.raises(ValueError):
        LayerSpec(name="Anode", role="ANODE", order_idx=0)
    with pytest.raises(ValueError):
        DeviceScenario(scenario_id="bad", parent_id=None, regime="UNKNOWN")


def test_docx_ooxml_adapter_exact_topology(tmp_path: Path) -> None:
    docx_path = _write_docx(tmp_path / "synthetic.docx")
    graph = from_docx_ooxml(docx_path)

    assert graph.backend == "docx-ooxml"
    assert graph.metadata["source_format"] == "docx"
    assert graph.bib_metadata is not None
    assert graph.bib_metadata.title == "Synthetic OOXML Device Study"
    assert graph.bib_metadata.authors == ["Ada Lovelace"]

    headings = [n for n in graph.nodes if n.kind == "heading"]
    assert [(n.text, n.level) for n in headings] == [
        ("Device Fabrication and Metrology", 1),
        ("Results", 2),
    ]
    assert headings[1].page == 2

    paragraph = next(n for n in graph.nodes if "absorber doping" in n.text)
    assert "10^{16} cm^{-3}" in paragraph.text
    assert "V_{OC}" in paragraph.text
    scripts = [(span.text, span.script) for span in paragraph.spans]
    assert ("16", "super") in scripts
    assert ("\u22123", "super") in scripts
    assert ("OC", "sub") in scripts

    assert len(graph.tables) == 1
    table = graph.tables[0]
    assert table.header_rows == 1
    assert table.rows == [
        ["SCAPS parameter", "", "Value", "Unit"],
        ["Absorber", "Thickness", "500", "nm"],
        ["", "Band gap", "1.5", "eV"],
    ]
    header = next(c for c in table.cells if c.text == "SCAPS parameter")
    assert (header.row, header.col, header.rowspan, header.colspan) == (0, 0, 1, 2)
    assert header.is_header is True
    absorber = next(c for c in table.cells if c.text == "Absorber")
    assert (absorber.row, absorber.col, absorber.rowspan, absorber.colspan) == (1, 0, 2, 1)
    assert all(cell.bbox is not None for cell in table.cells)

    equations = [n for n in graph.nodes if n.kind == "equation"]
    assert len(equations) == 1
    latex = str(equations[0].metadata["latex"])
    assert "\\frac{J}{" in latex
    assert "_{0}" in latex
    assert "^{qV/kT}" in latex
    assert "\\sqrt{x}" in latex
    assert "\\times" in latex


def test_docx_pipeline_roundtrip_and_measurements(tmp_path: Path) -> None:
    docx_path = _write_docx(tmp_path / "synthetic.docx")
    result = Pipeline().run(docx_path)

    assert result.backend == "docx-ooxml"
    assert result.metadata["v2_flags"] == {
        # Every v2 flag is opt-in until the Phase 2 audit is approved.
        "cmap_decrypt": False,
        "excise_vector_plots": False,
        "use_visibility_tables": False,
        "physics_factor_decode": False,
        "compile_pv_scenarios": False,
        "closed_loop_pv_repair": False,
    }
    assert len(result.pages) == 2
    assert "# Device Fabrication and Metrology" in result.markdown
    assert "## Results" in result.markdown
    assert "| SCAPS parameter |" in result.markdown
    assert "$$\\frac{J}{" in result.markdown

    eq_node = next(n for n in result.graph.nodes if n.kind == "equation")
    assert "\\sqrt{x}" in str(eq_node.metadata["latex"])

    pipe_table = result.graph.tables[0]
    pipe_anchor = next(c for c in pipe_table.cells if c.text == "Absorber")
    assert (pipe_anchor.rowspan, pipe_anchor.colspan) == (2, 1)

    by_raw = {m.raw: m for m in result.measurements}
    doping = by_raw["10^{16} cm^{-3}"]
    assert doping.value == pytest.approx(1e16)
    assert doping.unit == "cm\u207b\u00b3"
    assert doping.si_base_value == pytest.approx(1e22, rel=1e-6)
    assert doping.dimension == "L\u207b\u00b3"

    thickness = by_raw["500 nm"]
    assert thickness.si_base_value == pytest.approx(5e-7)
    assert by_raw["1.5 eV"].si_base_unit == "J"

    assert result.quantities
    assert all(q.page in {1, 2} for q in result.quantities)


def test_docx_flags_are_inert_and_ablatable(tmp_path: Path) -> None:
    docx_path = _write_docx(tmp_path / "synthetic.docx")
    baseline = Pipeline().run(docx_path)
    enabled = Pipeline(cmap_decrypt=True, compile_pv_scenarios=True).run(docx_path)

    assert enabled.metadata["v2_flags"]["cmap_decrypt"] is True
    assert enabled.metadata["v2_flags"]["compile_pv_scenarios"] is True
    assert enabled.markdown == baseline.markdown
    assert len(enabled.measurements) == len(baseline.measurements)


def test_docx_rejects_invalid_packages(tmp_path: Path) -> None:
    bad_zip = tmp_path / "not_a_docx.docx"
    bad_zip.write_bytes(b"this is not a zip archive")
    with pytest.raises(ValueError):
        Pipeline().run(bad_zip)

    missing_part = tmp_path / "missing_document.docx"
    with zipfile.ZipFile(missing_part, "w") as zf:
        zf.writestr("word/styles.xml", _STYLES)
    with pytest.raises(ValueError):
        Pipeline().run(missing_part)


def _write_package(path: Path, document: str) -> Path:
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("[Content_Types].xml", _CONTENT_TYPES)
        zf.writestr("_rels/.rels", _ROOT_RELS)
        zf.writestr("word/document.xml", document)
        zf.writestr("word/styles.xml", _STYLES)
        zf.writestr("docProps/core.xml", _CORE)
    return path


def test_docx_leading_page_break_places_paragraph_on_new_page(tmp_path: Path) -> None:
    document = f"""<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<w:document xmlns:w="{_W}" xmlns:m="{_M}">
  <w:body>
    <w:p><w:r><w:t>First page.</w:t></w:r></w:p>
    <w:p>
      <w:r><w:lastRenderedPageBreak/></w:r>
      <w:r><w:t>Second page.</w:t></w:r>
    </w:p>
  </w:body>
</w:document>"""
    graph = from_docx_ooxml(_write_package(tmp_path / "leading_break.docx", document))
    second = next(n for n in graph.nodes if n.text == "Second page.")
    assert second.page == 2


def test_docx_rejects_entity_declarations(tmp_path: Path) -> None:
    document = f"""<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE w:document [<!ENTITY payload "expanded">]>
<w:document xmlns:w="{_W}">
  <w:body><w:p><w:r><w:t>&payload;</w:t></w:r></w:p></w:body>
</w:document>"""
    path = _write_package(tmp_path / "entity.docx", document)
    with pytest.raises(ValueError, match="entity declarations"):
        from_docx_ooxml(path)
