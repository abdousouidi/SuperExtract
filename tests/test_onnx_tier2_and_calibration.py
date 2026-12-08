"""Tests for Tier-2 micro-ONNX table escalation and out-of-sample confidence calibration."""

from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pymupdf
import pytest

from superextract.graph.conservation import audit_graph_conservation
from superextract.graph.model import DocumentGraph, GraphNode, MeasurementRecord, TableNode
from superextract.layout.onnx_table import (
    _get_ort_session,
    decode_slanet_structure,
    default_slanet_model_path,
    escalate_alarmed_tables_with_onnx,
    run_slanet_onnx_inference,
    snap_native_words_to_cells,
)
from superextract.metrology.verifier import calibrate_and_verify_graph
from superextract.pipeline import Pipeline


def _build_tiny_identity_onnx(path: Path) -> Path:
    """Create a minimal valid ONNX Identity model (1, 3, 16, 16) without needing `onnx` pkg."""

    def _varint(v: int) -> bytes:
        out = bytearray()
        while v >= 0x80:
            out.append((v & 0x7F) | 0x80)
            v >>= 7
        out.append(v)
        return bytes(out)

    def _tag(fn: int, wt: int) -> bytes:
        return _varint((fn << 3) | wt)

    def _bytes_f(fn: int, b: bytes) -> bytes:
        return _tag(fn, 2) + _varint(len(b)) + b

    def _str_f(fn: int, s: str) -> bytes:
        return _bytes_f(fn, s.encode("utf-8"))

    def _int_f(fn: int, v: int) -> bytes:
        return _tag(fn, 0) + _varint(v)

    def _value_info(name: str, elem_type: int, dims: list[int]) -> bytes:
        shape = b"".join(_bytes_f(1, _int_f(1, d)) for d in dims)
        tt = _int_f(1, elem_type) + _bytes_f(2, shape)
        return _str_f(1, name) + _bytes_f(2, _bytes_f(1, tt))

    node = _str_f(1, "x") + _str_f(2, "y") + _str_f(4, "Identity")
    inp = _value_info("x", 1, [1, 3, 16, 16])
    out = _value_info("y", 1, [1, 3, 16, 16])
    graph = _bytes_f(1, node) + _str_f(2, "tiny") + _bytes_f(11, inp) + _bytes_f(12, out)
    model = _int_f(1, 8) + _bytes_f(7, graph) + _bytes_f(8, _int_f(2, 13))
    path.write_bytes(model)
    return path


def test_cold_import_superextract_and_onnx_table_is_lightweight(record_property) -> None:
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import json, sys, time; "
                "t0 = time.perf_counter(); "
                "cpu0 = time.process_time(); "
                "import superextract; "
                "import superextract.layout.onnx_table; "
                "cpu_ms = (time.process_time() - cpu0) * 1000.0; "
                "wall_ms = (time.perf_counter() - t0) * 1000.0; "
                "heavy = [m for m in ('numpy', 'PIL', 'pymupdf', 'fitz', 'pdfplumber', 'onnxruntime') if m in sys.modules]; "
                "print(json.dumps({'cpu_ms': cpu_ms, 'wall_ms': wall_ms, 'heavy': heavy}))"
            ),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    payload = json.loads(proc.stdout.strip())
    record_property("cold_import_cpu_ms", payload["cpu_ms"])
    record_property("cold_import_wall_ms", payload["wall_ms"])
    assert payload["heavy"] == []
    max_cpu_ms = 500.0 if os.environ.get("CI") else 250.0
    assert payload["cpu_ms"] < max_cpu_ms, payload


def test_real_onnxruntime_inference_smoke_and_session_cache(tmp_path: Path) -> None:
    model_path = _build_tiny_identity_onnx(tmp_path / "tiny_slanet.onnx")
    s1 = _get_ort_session(model_path)
    s2 = _get_ort_session(model_path)
    assert s1 is s2
    assert "CPUExecutionProvider" in s1.get_providers()

    img_rgb = np.full((32, 32, 3), 180, dtype=np.uint8)
    pred = run_slanet_onnx_inference(img_rgb, model_path)
    assert pred.confidence > 0.0


def test_offline_missing_weights_and_clean_page_noops(tmp_path: Path) -> None:
    assert default_slanet_model_path().as_posix().endswith(
        ".cache/superextract/models/slanet_plus.onnx"
    )

    pdf = tmp_path / "clean.pdf"
    doc = pymupdf.open()
    pg = doc.new_page()
    pg.insert_text((50, 60), "Clean paragraph.", fontsize=10)
    doc.save(str(pdf))
    doc.close()

    clean_tbl = TableNode(
        node_id="t1",
        page=1,
        rows=[["Device", "Voc (V)"], ["Control", "1.12"]],
        bbox=(40.0, 80.0, 260.0, 140.0),
        confidence=0.92,
    )
    g = DocumentGraph(source_path=str(pdf), backend="pymupdf", tables=[clean_tbl])
    res_clean = escalate_alarmed_tables_with_onnx(g, pdf, model_path=tmp_path / "missing.onnx")
    assert res_clean["ran"] is False
    assert res_clean["reason"] == "no_alarms"

    # With an alarm but missing offline .onnx weights, gracefully no-ops
    g.metadata["conservation_audit"] = {
        "alarms": [{"code": "SILENT_MEASUREMENT_DROP", "page": 1, "table_id": "t1"}]
    }
    res_offline = escalate_alarmed_tables_with_onnx(g, pdf, model_path=tmp_path / "missing.onnx")
    assert res_offline["ran"] is False
    assert res_offline["reason"] == "model_not_cached"


def test_decode_slanet_colspan_rowspan_and_native_word_snapping(tmp_path: Path) -> None:
    pdf = tmp_path / "table_snap.pdf"
    doc = pymupdf.open()
    pg = doc.new_page(width=400, height=300)
    # Draw crisp words in known coordinates inside crop (40, 40, 340, 150)
    pg.insert_text((50, 65), "Device", fontsize=10)
    pg.insert_text((170, 60), "PV Metrics", fontsize=10)
    pg.insert_text((145, 90), "Voc (V)", fontsize=10)
    pg.insert_text((255, 90), "Jsc (mA/cm2)", fontsize=10)
    pg.insert_text((50, 125), "Control", fontsize=10)
    pg.insert_text((150, 125), "1.14", fontsize=10)
    pg.insert_text((265, 125), "24.8", fontsize=10)
    words = pg.get_text("words")
    doc.save(str(pdf))
    doc.close()

    crop_bbox = (40.0, 40.0, 340.0, 150.0)
    html = (
        "<thead>"
        '<tr><th rowspan="2"></th><th colspan="2"></th></tr>'
        "<tr><th></th><th></th></tr>"
        "</thead>"
        "<tbody>"
        "<tr><td></td><td></td><td></td></tr>"
        "</tbody>"
    )
    # Normalized [0, 1] bboxes inside crop_bbox
    cell_bboxes = [
        [0.0, 0.0, 0.30, 0.55],   # Device (rowspan=2)
        [0.30, 0.0, 1.00, 0.28],  # PV Metrics (colspan=2)
        [0.30, 0.28, 0.65, 0.55], # Voc (V)
        [0.65, 0.28, 1.00, 0.55], # Jsc (mA/cm2)
        [0.0, 0.55, 0.30, 1.00],  # Control
        [0.30, 0.55, 0.65, 1.00], # 1.14
        [0.65, 0.55, 1.00, 1.00], # 24.8
    ]
    decoded = decode_slanet_structure(html, cell_bboxes, crop_bbox)
    assert len(decoded) == 7
    assert decoded[0].rowspan == 2 and decoded[1].colspan == 2

    rows, cells, hdr_rows, col_hdrs = snap_native_words_to_cells(
        words, decoded, crop_bbox, page=1
    )
    assert hdr_rows == 2
    assert rows[0][0] == "Device"
    assert rows[0][1] == "PV Metrics"
    assert rows[1][1] == "Voc (V)"
    assert rows[1][2] == "Jsc (mA/cm2)"
    assert rows[2] == ["Control", "1.14", "24.8"]
    assert col_hdrs == ["Device", "PV Metrics Voc (V)", "Jsc (mA/cm2)"]
    # Native bboxes from PyMuPDF words (strictly tighter than crop cells)
    assert cells[5].bbox is not None and cells[5].bbox[2] - cells[5].bbox[0] < 40.0

    # End-to-end escalation via injected provider on an alarmed TableNode
    bad_tbl = TableNode(
        node_id="t_alarm",
        page=1,
        rows=[["bad prose sentence here", "1.14", "24.8"]],
        bbox=crop_bbox,
        confidence=0.65,
        source_backend="pymupdf",
    )
    bad_node = GraphNode(
        node_id="t_alarm",
        kind="table",
        page=1,
        text=bad_tbl.to_markdown(),
        bbox=crop_bbox,
        table=bad_tbl,
        confidence=0.65,
    )
    graph = DocumentGraph(
        source_path=str(pdf),
        backend="pymupdf",
        nodes=[bad_node],
        tables=[bad_tbl],
        metadata={
            "conservation_audit": {
                "alarms": [{"code": "GUTTER_PROSE_BLEED", "page": 1, "table_id": "t_alarm"}]
            }
        },
    )

    class _MockProvider:
        def predict_table(self, image_rgb, *, page: int, bbox, caption: str = ""):
            assert image_rgb.ndim == 3 and image_rgb.shape[2] == 3
            return {"html": html, "cell_bboxes": cell_bboxes, "confidence": 0.91}

    esc = escalate_alarmed_tables_with_onnx(graph, pdf, provider=_MockProvider())
    assert esc["ran"] is True
    assert esc["improved_tables"] == 1
    assert bad_tbl.rows[2] == ["Control", "1.14", "24.8"]
    assert "slanet_plus_onnx" in bad_tbl.source_backend
    assert bad_tbl.confidence >= 0.82


def test_pipeline_use_onnx_table_fallback_opt_in(tmp_path: Path) -> None:
    pdf = tmp_path / "pipe_onnx.pdf"
    doc = pymupdf.open()
    pg = doc.new_page(width=400, height=300)
    pg.insert_text((50, 65), "Device", fontsize=10)
    pg.insert_text((170, 65), "Voc (V)", fontsize=10)
    pg.insert_text((50, 100), "Control", fontsize=10)
    pg.insert_text((170, 100), "1.15", fontsize=10)
    doc.save(str(pdf))
    doc.close()

    # Default Pipeline has use_onnx_table_fallback=False
    p_default = Pipeline(calibrated_confidence=False, verify_numbers="off")
    assert p_default.use_onnx_table_fallback is False
    assert "use_onnx_table_fallback" not in p_default.v2_flags

    # Opt-in Pipeline._enrich_graph_stage re-runs extraction & conservation audit
    crop_bbox = (40.0, 50.0, 260.0, 120.0)
    tbl = TableNode(
        node_id="t1",
        page=1,
        rows=[
            ["Long prose sentence in col zero bleeding into table", "1.15"],
            ["Another long prose sentence in col zero bleeding here", "1.15"],
            ["Third long prose sentence in col zero bleeding here", "1.15"],
            ["Fourth long prose sentence in col zero bleeding here", "1.15"],
        ],
        bbox=crop_bbox,
        confidence=0.68,
    )
    node = GraphNode(
        node_id="t1",
        kind="table",
        page=1,
        text=tbl.to_markdown(),
        bbox=crop_bbox,
        table=tbl,
        confidence=0.68,
    )
    graph = DocumentGraph(source_path=str(pdf), backend="pymupdf", nodes=[node], tables=[tbl])

    class _CleanProvider:
        def predict_table(self, image_rgb, *, page: int, bbox, caption: str = ""):
            return {
                "html": "<table><tr><th></th><th></th></tr><tr><td></td><td></td></tr></table>",
                "cell_bboxes": [
                    [0.0, 0.0, 0.45, 0.5],
                    [0.45, 0.0, 1.0, 0.5],
                    [0.0, 0.5, 0.45, 1.0],
                    [0.45, 0.5, 1.0, 1.0],
                ],
                "confidence": 0.90,
            }

    pipe = Pipeline(calibrated_confidence=False, 
        verify_numbers="off",
        use_onnx_table_fallback=True,
        onnx_table_provider=_CleanProvider(),
    )
    assert pipe.v2_flags.get("use_onnx_table_fallback") is True
    pipe._enrich_graph_stage(graph, pdf_path=pdf, fuse=False)

    assert graph.metadata["onnx_table_escalation"]["improved_tables"] == 1
    assert tbl.rows == [["Device", "Voc (V)"], ["Control", "1.15"]]
    assert any(abs(m.value - 1.15) < 1e-6 and m.unit == "V" for m in graph.measurements)


def test_verifier_calibration_empty_unit_header_and_conservation_alarm(tmp_path: Path) -> None:
    pdf = tmp_path / "cal.pdf"
    doc = pymupdf.open()
    pg = doc.new_page()
    pg.insert_text((72, 100), "12.5 3.4", fontsize=11)
    doc.save(str(pdf))
    doc.close()

    tbl_empty = TableNode(
        node_id="t_empty",
        page=1,
        rows=[["Sample", "ESR ( )"], ["A", "12.5"]],
        col_headers=["Sample", "ESR ( )"],
        bbox=(60.0, 80.0, 200.0, 120.0),
    )
    tbl_alarm = TableNode(
        node_id="t_alarm",
        page=1,
        rows=[["Sample", "Voc (V)"], ["B", "3.4"]],
        col_headers=["Sample", "Voc (V)"],
        bbox=(60.0, 80.0, 200.0, 120.0),
    )
    m_empty = MeasurementRecord(
        raw="12.5",
        value=12.5,
        unit="",
        canonical="12.5",
        page=1,
        bbox=(72.0, 90.0, 110.0, 105.0),
        node_id="t_empty",
        entity="Sample A",
        property_name="ESR ( )",
        source="table_header_inherited",
    )
    m_alarm = MeasurementRecord(
        raw="3.4 V",
        value=3.4,
        unit="V",
        canonical="3.4 V",
        page=1,
        bbox=(105.0, 90.0, 140.0, 105.0),
        node_id="t_alarm",
        entity="Sample B",
        property_name="Voc",
        si_base_value=3.4,
        si_base_unit="V",
        dimension="V",
        source="table_header_inherited",
    )
    g = DocumentGraph(
        source_path=str(pdf),
        backend="pymupdf",
        nodes=[
            GraphNode(node_id="t_empty", kind="table", page=1, text="", table=tbl_empty),
            GraphNode(node_id="t_alarm", kind="table", page=1, text="", table=tbl_alarm),
        ],
        tables=[tbl_empty, tbl_alarm],
        measurements=[m_empty, m_alarm],
        metadata={
            "conservation_audit": {
                "alarms": [
                    {"code": "GUTTER_PROSE_BLEED", "page": 1, "table_id": "t_alarm"}
                ]
            }
        },
    )
    calibrate_and_verify_graph(g, apply_calibration_map=False, pdf_path=pdf, verify_numbers="off")

    assert "empty_unit_header" in m_empty.review_flags
    assert m_empty.auto_accept is False
    assert m_empty.confidence < 0.75

    assert "table_conservation_alarm" in m_alarm.review_flags
    assert m_alarm.auto_accept is False
    assert m_alarm.confidence < 0.85
