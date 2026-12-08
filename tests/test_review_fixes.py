"""Regression tests for the senior review bug fixes and lightweight refactors."""

from __future__ import annotations

import io
import json
from pathlib import Path
import subprocess
import sys
import zipfile

from fastapi.testclient import TestClient
from PIL import Image, ImageDraw
import pymupdf
import pytest

from superextract.backends.ocr_backend import _segment_scanned_columns_with_offsets
from superextract.domain.pv_consistency import check_scenario
from superextract.domain.pv_units import si_fields
from superextract.graph.contracts_v2 import DeviceScenario, LayerSpec, ValueHypothesis
from superextract.graph.docx_ooxml import read_xml_part
from superextract.graph.model import DocumentGraph, GraphNode, MeasurementRecord
from superextract.graph.scholarly import extract_scholarly_metadata
from superextract.ingest.cmap_audit import _parse_tounicode
from superextract.ingest.cmap_repair import _utf16_hex
from superextract.metrology.factor_decoder import apply_factor_decode, factor_decode_record
from superextract.metrology.units import parse_compound_unit
from superextract.metrology.verifier import calibrate_and_verify_graph
from superextract.normalize.si import extract_si_quantities, extract_table_si_quantities
from superextract.pipeline import Pipeline
from superextract.server import create_app


def _mr(val: float, unit: str, prop: str, *, entity: str | None = None, raw: str | None = None) -> MeasurementRecord:
    sv, su, dim = si_fields(val, unit)
    return MeasurementRecord(
        raw=raw or f"{val} {unit}",
        value=val,
        unit=unit,
        canonical=f"{val} {unit}",
        page=1,
        bbox=None,
        node_id="n1",
        entity=entity,
        property_name=prop,
        si_base_value=sv,
        si_base_unit=su,
        dimension=dim,
    )


def test_import_superextract_is_lightweight_without_numpy_or_pil() -> None:
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            "import json, sys, superextract; "
            "print(json.dumps([m for m in ('numpy', 'PIL', 'pymupdf', 'fitz', 'pdfplumber') if m in sys.modules]))",
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    eager = json.loads(proc.stdout.strip())
    assert eager == []


def test_pure_pillow_column_segmentation_detects_header_and_two_columns() -> None:
    img = Image.new("L", (400, 300), color=255)
    draw = ImageDraw.Draw(img)
    # Full-width top header band spanning across the center 45%..55%
    draw.rectangle((40, 15, 360, 45), fill=0)
    # Two columns below y=65 separated by a clean center gutter [180..220]
    draw.rectangle((30, 70, 175, 270), fill=0)
    draw.rectangle((225, 70, 370, 270), fill=0)

    crops, cols = _segment_scanned_columns_with_offsets(img)
    assert cols == 2
    assert len(crops) == 3
    assert crops[0][3] is True
    assert crops[1][1] == 0 and crops[2][1] > 175


def test_factor_decoder_respects_dimension_and_non_pv_context() -> None:
    # 1. Interface sigma = 1e-14 cm^2 in a compound property string must NOT flip to 1e+14 cm^2.
    rec_sig = _mr(
        1e-14,
        "cm²",
        "interface defect density N_it = 1e11 cm⁻² and sigma",
        entity="ZnO/P3HT/PCBM interface",
        raw="1e-14 cm^2",
    )
    g_pv = DocumentGraph(
        source_path="pv.pdf",
        backend="pymupdf",
        nodes=[GraphNode(node_id="n1", kind="paragraph", page=1, text="Perovskite solar cell Voc = 1.1 V.")],
        measurements=[rec_sig],
    )
    summary_pv = apply_factor_decode(g_pv)
    assert summary_pv["applied"] == 0
    assert rec_sig.value == pytest.approx(1e-14)

    # 2. Non-PV battery document must NOT have lifetime=500h or thickness=25mm scaled down.
    r_life = _mr(500.0, "h", "lifetime", entity="Li-ion pouch cell", raw="500 h")
    r_thick = _mr(25.0, "mm", "thickness", entity="casing", raw="25 mm")
    r_eff = _mr(99.5, "%", "efficiency", entity="Li-ion pouch cell", raw="99.5%")
    g_bat = DocumentGraph(
        source_path="battery.pdf",
        backend="pymupdf",
        nodes=[GraphNode(node_id="n1", kind="paragraph", page=1, text="Li-ion pouch cell cycle life.")],
        measurements=[r_life, r_thick, r_eff],
    )
    summary_bat = apply_factor_decode(g_bat)
    assert summary_bat["applied"] == 0
    assert r_life.value == 500.0
    assert r_thick.value == 25.0
    assert r_eff.value == 99.5


def test_pv_consistency_degenerate_doping_and_sigma_p() -> None:
    # n-type with Na=0 and Nd > Nc must trigger degenerate_doping.
    s_n = DeviceScenario(
        scenario_id="S_0",
        parent_id=None,
        regime="BASELINE",
        layer_stack=[
            LayerSpec(
                name="SnO2",
                role="ETL",
                order_idx=0,
                params={
                    "doping_acceptor": _mr(0.0, "cm⁻³", "Na"),
                    "doping_donor": _mr(1e20, "cm⁻³", "Nd"),
                    "N_c": _mr(1e18, "cm⁻³", "Nc"),
                },
            )
        ],
    )
    assert any(r.check_id == "degenerate_doping" for r in check_scenario(s_n))

    # p-type with Na > Nv and sigma_p + Nt + lifetime inconsistency must trigger both.
    s_p = DeviceScenario(
        scenario_id="S_0",
        parent_id=None,
        regime="BASELINE",
        layer_stack=[
            LayerSpec(
                name="Spiro",
                role="HTL",
                order_idx=0,
                params={
                    "doping_acceptor": _mr(1e20, "cm⁻³", "Na"),
                    "N_v": _mr(1e18, "cm⁻³", "Nv"),
                    "sigma_p": _mr(1e-15, "cm²", "sigma_p"),
                    "N_t": _mr(1e15, "cm⁻³", "N_t"),
                    "lifetime": _mr(1e-3, "s", "lifetime"),
                },
            )
        ],
    )
    ids = {r.check_id for r in check_scenario(s_p)}
    assert "degenerate_doping" in ids
    assert "srh_lifetime_inconsistent" in ids


def test_docx_ooxml_blocks_utf16_doctype_and_stream_limit() -> None:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr("utf16.xml", '<?xml version="1.0"?><!DOCTYPE foo><root/>'.encode("utf-16-le"))
        zf.writestr("big.xml", b"<root>" + (b"x" * 200) + b"</root>")
    buf.seek(0)
    with zipfile.ZipFile(buf, "r") as zf:
        with pytest.raises(ValueError, match="forbidden entity"):
            read_xml_part(zf, "utf16.xml")
        with pytest.raises(ValueError, match="too large"):
            read_xml_part(zf, "big.xml", max_bytes=100)


def test_non_native_backend_runs_factor_decode(tmp_path: Path) -> None:
    pdf_path = tmp_path / "cdte.pdf"
    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_text((50, 60), "Perovskite solar cell Voc = 1.12 V, Jsc = 24.5 mA/cm2, FF = 79.4 %, PCE = 218 %.", fontsize=10)
    doc.save(str(pdf_path))
    doc.close()

    res = Pipeline(calibrated_confidence=False, backend="pdfplumber", verify_numbers="off", physics_factor_decode=True).run(pdf_path)
    assert "physics_factor_decode" in res.metadata
    assert any(abs(m.value - 21.8) < 1e-6 and m.unit == "%" for m in res.measurements)


def test_server_accepts_docx_bom_pdf_and_v2_flags(tmp_path: Path) -> None:
    client = TestClient(create_app())

    # 1. PDF with leading UTF-8 BOM before %PDF- and v2 compile_pv_scenarios=True
    pdf_path = tmp_path / "bom.pdf"
    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_text((50, 60), "MAPbI3 absorber bandgap is 1.55 eV. Baseline Voc = 1.12 V.", fontsize=10)
    pdf_bytes = b"\xef\xbb\xbf" + doc.tobytes()
    doc.close()

    resp = client.post(
        "/extract",
        files={"file": ("bom.pdf", pdf_bytes, "application/pdf")},
        data={"output_format": "json", "compile_pv_scenarios": "true"},
    )
    assert resp.status_code == 200
    payload = resp.json()
    assert "edges" in payload
    assert payload.get("device_scenarios")

    # 2. Native .docx upload
    docx_buf = io.BytesIO()
    with zipfile.ZipFile(docx_buf, "w") as zf:
        zf.writestr("[Content_Types].xml", '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types"/>')
        zf.writestr("_rels/.rels", '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships"/>')
        zf.writestr("word/document.xml", '<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"><w:body><w:p><w:r><w:t>Bandgap = 1.55 eV.</w:t></w:r></w:p></w:body></w:document>')
    resp_docx = client.post(
        "/extract",
        files={"file": ("sample.docx", docx_buf.getvalue(), "application/vnd.openxmlformats-officedocument.wordprocessingml.document")},
        data={"output_format": "json"},
    )
    assert resp_docx.status_code == 200
    assert resp_docx.json()["backend"] == "docx-ooxml"


def test_cmap_utf16_surrogate_and_mixed_bfrange() -> None:
    assert _utf16_hex("𝑥") == "D835DC65"
    cmap = (
        b"begincmap\n"
        b"2 beginbfrange\n"
        b"<0001> <0002> [<0041> <0042>]\n"
        b"<0030> <0032> <0030>\n"
        b"endbfrange\n"
        b"endcmap\n"
    )
    parsed = _parse_tounicode(cmap)
    assert 0x0001 not in parsed
    assert parsed[0x0030] == "0"
    assert parsed[0x0032] == "2"


def test_mobility_compound_units_cm2_per_vs() -> None:
    for u, exp_canon in (
        ("cm2/Vs", "cm²/V·s"),
        ("cm²/Vs", "cm²/V·s"),
        ("cm^2/Vs", "cm²/V·s"),
        ("m2/Vs", "m²/V·s"),
        ("cm²/(Vs)", "cm²/(V·s)"),
    ):
        parsed = parse_compound_unit(u)
        assert parsed is not None, u
        assert parsed.dimension == "carrier_mobility"
        assert parsed.si_base_unit == "s²·A·kg⁻¹"
        assert parsed.canonical == exp_canon
    assert parse_compound_unit("Vs") is None

    qs = extract_si_quantities("Mobility is 20 cm2/Vs and 1.5 cm²/Vs")
    assert [(q.value, q.unit, q.dimension) for q in qs] == [
        (20.0, "cm²/V·s", "carrier_mobility"),
        (1.5, "cm²/V·s", "carrier_mobility"),
    ]
    tqs = extract_table_si_quantities([["Layer", "mu_n (cm2/Vs)"], ["ETL", "20"]])
    assert len(tqs) == 1
    assert (tqs[0].value, tqs[0].unit, tqs[0].si_base_value) == (20.0, "cm²/V·s", pytest.approx(0.002))


def test_temperature_delta_interval_vs_absolute() -> None:
    q_inc = extract_si_quantities("Temperature increased by 10 °C during annealing.")
    assert len(q_inc) == 1
    assert q_inc[0].si_base_value == pytest.approx(10.0)
    assert q_inc[0].si_base_unit == "K"

    q_dt = extract_si_quantities("The gradient ΔT = 5 °C and change of 18 °F.")
    assert [q.si_base_value for q in q_dt] == pytest.approx([5.0, 10.0])

    q_abs = extract_si_quantities("Measured at 25 °C, range 10–20 °C, and 25 ± 2 °C.")
    assert [q.si_base_value for q in q_abs] == pytest.approx([298.15, 288.15, 298.15])


def test_ocr_visual_hypothesis_recovers_nonstructural_corruption_and_guards_clean(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # 1. Non-structural OCR corruption: 3.2 V raw + ocr_visual=1.12 V recovers 1.12 V.
    bad_voc = _mr(3.2, "V", "voc", entity="cell", raw="3.2 V")
    bad_voc.verification_status = "mismatch"
    bad_voc.verified_by_ocr = False
    bad_voc.hypotheses = [
        ValueHypothesis(
            value=1.12,
            unit="V",
            si_dim=(2, 1, -3, -1, 0, 0, 0),
            origin="ocr_visual",
            log_p_geo=-0.25,
            log_p_phys=0.0,
            raw_text="1.12 V",
        )
    ]
    g_fix = DocumentGraph(
        source_path="fix.pdf",
        backend="pymupdf",
        nodes=[GraphNode(node_id="n1", kind="paragraph", page=1, text="Perovskite solar cell Voc = 3.2 V.")],
        measurements=[bad_voc, _mr(1.55, "eV", "bandgap", entity="cell", raw="1.55 eV")],
    )
    summary = apply_factor_decode(g_fix)
    assert summary["applied"] == 1
    assert summary["decisions"][0]["selected_origin"] == "ocr_visual"
    assert bad_voc.value == pytest.approx(1.12)

    # 2. Clean physically valid Voc=1.12 V must reject out-of-bounds ocr_visual=9.99 V.
    clean_voc = _mr(1.12, "V", "voc", entity="cell", raw="1.12 V")
    clean_voc.verification_status = "mismatch"
    clean_voc.hypotheses = [
        ValueHypothesis(
            value=9.99,
            unit="V",
            si_dim=(2, 1, -3, -1, 0, 0, 0),
            origin="ocr_visual",
            log_p_geo=-0.25,
            log_p_phys=0.0,
            raw_text="9.99 V",
        )
    ]
    g_clean = DocumentGraph(
        source_path="clean.pdf",
        backend="pymupdf",
        nodes=[GraphNode(node_id="n1", kind="paragraph", page=1, text="Perovskite solar cell Voc = 1.12 V.")],
        measurements=[clean_voc, _mr(1.55, "eV", "bandgap", entity="cell", raw="1.55 eV")],
    )
    assert apply_factor_decode(g_clean)["applied"] == 0
    assert clean_voc.value == pytest.approx(1.12)

    # 3. emit_ocr_hypotheses=False default vs True + ocr_cache hit skipping second batch OCR.
    pdf = tmp_path / "ocr_hyp.pdf"
    doc = pymupdf.open()
    pg = doc.new_page()
    pg.insert_text((50, 80), "Voc = 1.12 V", fontsize=11)
    doc.save(str(pdf))
    doc.close()

    import superextract.metrology.verifier as ver_mod

    calls = 0

    def _fake_batch(page_obj, targets, tmp_path, **kwargs):
        nonlocal calls
        calls += 1
        return {idx: "1.12 V" for idx, _m in targets}

    monkeypatch.setattr(ver_mod, "_verify_page_crops_batched", _fake_batch)
    monkeypatch.setattr(ver_mod.shutil, "which", lambda name: "/usr/bin/tesseract")

    m_def = _mr(3.2, "V", "voc", entity="cell", raw="3.2 V")
    m_def.bbox = (50.0, 68.0, 120.0, 85.0)
    g_def = DocumentGraph(source_path=str(pdf), backend="pymupdf", measurements=[m_def])
    calibrate_and_verify_graph(g_def, apply_calibration_map=False, pdf_path=pdf, verify_numbers="all")
    assert m_def.hypotheses == []
    assert calls == 1

    cache: dict = {}
    m1 = _mr(3.2, "V", "voc", entity="cell", raw="3.2 V")
    m1.bbox = (50.0, 68.0, 120.0, 85.0)
    g1 = DocumentGraph(source_path=str(pdf), backend="pymupdf", measurements=[m1])
    calibrate_and_verify_graph(g1, apply_calibration_map=False, pdf_path=pdf, verify_numbers="all", emit_ocr_hypotheses=True, ocr_cache=cache)
    assert calls == 2
    assert any(h.origin == "ocr_visual" and h.value == pytest.approx(1.12) for h in m1.hypotheses)

    m2 = _mr(3.2, "V", "voc", entity="cell", raw="3.2 V")
    m2.bbox = (50.0, 68.0, 120.0, 85.0)
    g2 = DocumentGraph(source_path=str(pdf), backend="pymupdf", measurements=[m2])
    calibrate_and_verify_graph(g2, apply_calibration_map=False, pdf_path=pdf, verify_numbers="all", emit_ocr_hypotheses=True, ocr_cache=cache)
    assert calls == 2  # Cache hit!
    assert any(h.origin == "ocr_visual" and h.value == pytest.approx(1.12) for h in m2.hypotheses)


def test_scholarly_author_revtex_jcap_and_multipage() -> None:
    # 1. RevTeX: a) markers + (Dated: ...) + unheaded abstract must not leak prose.
    g_rev = DocumentGraph(
        source_path="revtex.pdf",
        backend="pymupdf",
        nodes=[
            GraphNode(node_id="h1", kind="heading", page=1, level=1, text="A 3D printed laser shutter"),
            GraphNode(node_id="p1", kind="paragraph", page=1, text="Samantha L. Rubinstein,¹, a) Charles W. Woffinden,², a)"),
            GraphNode(node_id="p2", kind="paragraph", page=1, text="and Tyler W. Neely²"),
            GraphNode(node_id="p3", kind="paragraph", page=1, text="1)School of Physics, University of Queensland."),
            GraphNode(node_id="p4", kind="paragraph", page=1, text="(Dated: 21 October 2026)"),
            GraphNode(
                node_id="p5",
                kind="paragraph",
                page=1,
                text="Cold atom experiments require optical shutters with rapid actuation. Existing solutions often involve high cost and limited aperture diameter.",
            ),
        ],
    )
    extract_scholarly_metadata(g_rev)
    assert g_rev.bib_metadata is not None
    assert g_rev.bib_metadata.authors == [
        "Samantha L. Rubinstein",
        "Charles W. Woffinden",
        "Tyler W. Neely",
    ]

    # 2. JHEP/JCAP inline single-letter affiliations + wrapped surname across newline.
    g_jcap = DocumentGraph(
        source_path="jcap.pdf",
        backend="pymupdf",
        nodes=[
            GraphNode(node_id="h1", kind="heading", page=1, level=1, text="Directionality of electron recoils"),
            GraphNode(node_id="p1", kind="paragraph", page=1, text="F.D. Amaro a E. Baracchini b,c L. Benussi d\nI.A.\nCosta d"),
            GraphNode(node_id="p2", kind="paragraph", page=1, text="aLIBPhys; Department of Physics; University of Coimbra; Portugal"),
        ],
    )
    extract_scholarly_metadata(g_jcap)
    assert g_jcap.bib_metadata is not None
    assert g_jcap.bib_metadata.authors == [
        "F.D. Amaro",
        "E. Baracchini",
        "L. Benussi",
        "I.A. Costa",
    ]

    # 3. Multi-page collaboration author list spanning page 1 -> page 2.
    g_collab = DocumentGraph(
        source_path="collab.pdf",
        backend="pymupdf",
        nodes=[
            GraphNode(node_id="h1", kind="heading", page=1, level=1, text="Cosmic ray muon variations"),
            GraphNode(node_id="p1", kind="paragraph", page=1, text="S. Abbaslu,¹¹³ A. Abed Abud,³⁵ R. Acciarri,⁶⁵"),
            GraphNode(node_id="p2", kind="paragraph", page=2, text="D. Antic,¹⁹ M. Antoniassi,¹⁹²"),
            GraphNode(node_id="h2", kind="heading", page=2, level=2, text="Abstract"),
            GraphNode(node_id="p3", kind="paragraph", page=2, text="We measure seasonal variations."),
        ],
    )
    extract_scholarly_metadata(g_collab)
    assert g_collab.bib_metadata is not None
    assert g_collab.bib_metadata.authors == [
        "S. Abbaslu",
        "A. Abed Abud",
        "R. Acciarri",
        "D. Antic",
        "M. Antoniassi",
    ]


def test_descending_pow10_hyphen_and_runaway_property_guard() -> None:
    q_mbar = extract_si_quantities("Chamber pressure was 10-6 mbar and base pressure 10-5 Torr.")
    assert [(q.value, q.unit, q.range_min, q.range_max) for q in q_mbar] == [
        (pytest.approx(1e-6), "mbar", None, None),
        (pytest.approx(1e-5), "Torr", None, None),
    ]
    assert q_mbar[0].si_base_value == pytest.approx(1e-4)

    # Ascending ranges and en-dash ranges stay untouched
    q_asc = extract_si_quantities("Grain size 6-10 nm at 10-20 °C.")
    assert [(q.value, q.unit, q.range_min, q.range_max) for q in q_asc] == [
        (8.0, "nm", 6.0, 10.0),
        (15.0, "°C", 10.0, 20.0),
    ]

    # Table cell inherited 10-6 -> 1e-6
    tq = extract_table_si_quantities([["Param", "Value (mbar)"], ["Base", "10-6"]])
    assert len(tq) == 1
    assert (tq[0].value, tq[0].unit, tq[0].range_min) == (pytest.approx(1e-6), "mbar", None)

    # Runaway multi-clause sentence must not leak into property_name
    from superextract.metrology.measurements import _extract_prose_context

    long_prose = (
        "This result agrees with earlier work [187]. The G* band for three-layer Bernal graphene "
        "has been empirically shown to be comprised of six Lorentzian peaks with an FWHM of 24 cm^-1."
    )
    _, prop, _ = _extract_prose_context(long_prose, long_prose.index("24"), len(long_prose), dimension="L⁻¹")
    assert prop is None or len(prop) <= 72


def test_libtesseract_capi_matches_tsv_and_falls_back_cleanly(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from superextract.metrology._tesseract_capi import run_tsv_in_process
    import superextract.metrology.verifier as ver_mod

    img = Image.new("L", (240, 80), 255)
    ImageDraw.Draw(img).text((20, 25), "1.55 eV", fill=0)
    tsv = run_tsv_in_process(img, psm=6, dpi=350)
    if tsv is not None:
        assert "level\tpage_num" in tsv
        assert "1.55" in tsv or "155" in tsv

    # Monkeypatching subprocess.run must cleanly bypass C-API and invoke subprocess fallback
    pdf = tmp_path / "fallback.pdf"
    doc = pymupdf.open()
    doc.new_page().insert_text((50, 80), "Voc = 1.12 V", fontsize=11)
    doc.save(str(pdf))
    doc.close()

    sub_calls = 0

    class _FakeProc:
        returncode = 0
        stdout = "level\tpage_num\tblock_num\tpar_num\tline_num\tword_num\tleft\ttop\twidth\theight\tconf\ttext\n5\t1\t1\t1\t1\t1\t10\t10\t40\t12\t95\t1.12\n"

    def _fake_sub(*args, **kwargs):
        nonlocal sub_calls
        sub_calls += 1
        return _FakeProc()

    monkeypatch.setattr(ver_mod.subprocess, "run", _fake_sub)
    monkeypatch.setattr(ver_mod.shutil, "which", lambda name: "/usr/bin/tesseract")
    m = _mr(1.12, "V", "voc", entity="cell", raw="1.12 V")
    m.bbox = (50.0, 68.0, 120.0, 85.0)
    g = DocumentGraph(source_path=str(pdf), backend="pymupdf", measurements=[m])
    calibrate_and_verify_graph(g, apply_calibration_map=False, pdf_path=pdf, verify_numbers="all")
    assert sub_calls >= 1
    assert m.verification_status == "verified"


def test_vector_plot_digitizer_linear_log_jv_and_abstention(tmp_path: Path) -> None:
    from superextract.layout.plot_digitizer import digitize_figure_region
    from superextract.layout.plot_excisor import detect_figure_regions

    # 1. Build a clean vector J-V curve: V in [0.0, 1.2], J = 24.0 * (1 - (V / 1.10)^4) mA/cm2
    jv_pdf = tmp_path / "jv_plot.pdf"
    doc = pymupdf.open()
    pg = doc.new_page(width=600, height=800)
    fx0, fy0, fx1, fy1 = 120.0, 120.0, 420.0, 320.0
    pg.draw_rect(pymupdf.Rect(fx0, fy0, fx1, fy1), color=(0, 0, 0), width=1.0)
    # X ticks (major + minor, like matplotlib): 0.0, 0.4, 0.8, 1.2
    for k in range(25):
        xv = 1.2 * (k / 24.0)
        px = fx0 + (xv / 1.2) * (fx1 - fx0)
        pg.draw_line((px, fy1), (px, fy1 + (4 if k % 8 == 0 else 2.5)), color=(0, 0, 0), width=0.8)
    for xv in (0.0, 0.4, 0.8, 1.2):
        px = fx0 + (xv / 1.2) * (fx1 - fx0)
        pg.insert_text((px - 6, fy1 + 15), f"{xv:.1f}", fontsize=8)
    # Y ticks (major + minor): 0, 10, 20, 30
    for k in range(19):
        yv = 30.0 * (k / 18.0)
        py = fy1 - (yv / 30.0) * (fy1 - fy0)
        pg.draw_line((fx0 - (4 if k % 6 == 0 else 2.5), py), (fx0, py), color=(0, 0, 0), width=0.8)
    for yv in (0, 10, 20, 30):
        py = fy1 - (yv / 30.0) * (fy1 - fy0)
        pg.insert_text((fx0 - 20, py + 3), f"{yv}", fontsize=8)
    pg.insert_text((230, fy1 + 30), "Voltage (V)", fontsize=9)
    pg.insert_text((70, 220), "J (mA/cm2)", fontsize=9)

    pts = []
    for k in range(30):
        v = 1.18 * (k / 29.0)
        j = 24.0 * (1.0 - (v / 1.10) ** 4)
        px = fx0 + (v / 1.2) * (fx1 - fx0)
        py = fy1 - (j / 30.0) * (fy1 - fy0)
        pts.append((px, py))
    pg.draw_polyline(pts, color=(0.8, 0.1, 0.1), width=1.2)
    pg.insert_text((120, fy1 + 78), "Figure 1. Measured J-V curve.", fontsize=9)
    pg.insert_text((120, 440), "Perovskite solar cell Voc = 3.2 V, Jsc = 24.0 mA/cm2, bandgap = 1.55 eV.", fontsize=10)
    doc.save(str(jv_pdf))
    doc.close()

    res = Pipeline(calibrated_confidence=False, 
        verify_numbers="off",
        excise_vector_plots=True,
        digitize_vector_plots=True,
        physics_factor_decode=True,
    ).run(jv_pdf)
    dig_tables = [t for t in res.graph.tables if t.source_backend == "vector_plot_digitizer"]
    assert len(dig_tables) == 1
    jv_m = dig_tables[0].metadata["jv_metrics"]
    assert jv_m["voc"] == pytest.approx(1.10, abs=0.02)
    assert jv_m["jsc_ma_cm2"] == pytest.approx(24.0, abs=0.3)
    # Vector plot hypothesis repairs corrupted Voc=3.2 V -> ~1.10 V
    voc_rec = next(m for m in res.measurements if m.unit == "V")
    assert voc_rec.value == pytest.approx(1.10, abs=0.02)

    # 2. Dual-y-axis plot must abstain cleanly (return None)
    dual_pdf = tmp_path / "dual_y.pdf"
    doc2 = pymupdf.open()
    pg2 = doc2.new_page(width=600, height=800)
    pg2.draw_rect(pymupdf.Rect(fx0, fy0, fx1, fy1), color=(0, 0, 0), width=1.0)
    for k in range(25):
        px = fx0 + (k / 24.0) * (fx1 - fx0)
        pg2.draw_line((px, fy1), (px, fy1 + 3), color=(0, 0, 0), width=0.8)
    for xv in (0.0, 0.5, 1.0):
        px = fx0 + xv * (fx1 - fx0)
        pg2.insert_text((px - 6, fy1 + 15), f"{xv:.1f}", fontsize=8)
    for yv in (0, 10, 20):
        py = fy1 - (yv / 20.0) * (fy1 - fy0)
        pg2.insert_text((fx0 - 20, py + 3), f"{yv}", fontsize=8)
        pg2.insert_text((fx1 + 8, py + 3), f"{yv * 5}", fontsize=8)
    pg2.draw_polyline([(fx0 + 10, fy1 - 20), (fx0 + 90, fy1 - 60), (fx0 + 180, fy1 - 110), (fx0 + 260, fy1 - 160)], color=(0, 0, 0))
    pg2.insert_text((120, fy1 + 45), "Figure 2. Dual axis.", fontsize=9)
    doc2.save(str(dual_pdf))
    doc2.close()

    doc2_r = pymupdf.open(str(dual_pdf))
    regs2 = detect_figure_regions(doc2_r[0], 1)
    assert len(regs2) == 1
    assert digitize_figure_region(doc2_r[0], regs2[0], page_number=1) is None
    doc2_r.close()


def test_fault_injection_fuzzer_clean_preservation_and_recovery() -> None:
    fuzzer = pytest.importorskip("benchmarks.fault_injection_fuzzer")
    fuzz_clean_preservation = fuzzer.fuzz_clean_preservation
    fuzz_fault_recovery = fuzzer.fuzz_fault_recovery

    clean_g = DocumentGraph(
        source_path="clean.pdf",
        backend="pymupdf",
        nodes=[GraphNode(node_id="n1", kind="paragraph", page=1, text="Perovskite solar cell Voc = 1.12 V.")],
        measurements=[
            _mr(1.12, "V", "voc", entity="cell", raw="1.12 V"),
            _mr(1.55, "eV", "bandgap", entity="cell", raw="1.55 eV"),
        ],
    )
    pres = fuzz_clean_preservation(clean_g)
    assert pres["preserved_rate"] == 1.0
    rep = fuzz_fault_recovery(seed=42, trials=10)
    assert rep["overall_rate"] >= 0.95


def test_smart_capi_threshold_respects_rss_budget(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import superextract.metrology.verifier as ver_mod
    import superextract.metrology._tesseract_capi as capi_mod

    pdf = tmp_path / "capi_thresh.pdf"
    doc = pymupdf.open()
    pg = doc.new_page()
    pg.insert_text((50, 80), "Voc = 1.12 V", fontsize=11)
    doc.save(str(pdf))
    doc.close()

    seen_prefer: list[bool] = []

    def _spy_batch(page_obj, targets, tmp_path, **kwargs):
        seen_prefer.append(bool(kwargs.get("prefer_capi")))
        return {idx: "1.12 V" for idx, _m in targets}

    monkeypatch.setattr(ver_mod, "_verify_page_crops_batched", _spy_batch)
    monkeypatch.setattr(ver_mod.shutil, "which", lambda name: "/usr/bin/tesseract")
    monkeypatch.setattr(capi_mod, "is_capi_loaded", lambda: False)

    # 2 crops (< 6) with C-API unloaded -> prefer_capi must be False (keeps RSS ~85 MB)
    small_meas = []
    for i in range(2):
        m = _mr(1.12, "V", "voc", entity="cell", raw="1.12 V")
        m.bbox = (50.0, 68.0 + i, 120.0, 85.0 + i)
        small_meas.append(m)
    calibrate_and_verify_graph(
        DocumentGraph(source_path=str(pdf), backend="pymupdf", measurements=small_meas),
        apply_calibration_map=False,
        pdf_path=pdf,
        verify_numbers="all",
        use_capi="auto",
    )
    assert seen_prefer[-1] is False

    # 6 crops (>= 6) -> prefer_capi must be True
    big_meas = []
    for i in range(6):
        m = _mr(1.12, "V", "voc", entity="cell", raw="1.12 V")
        m.bbox = (50.0, 68.0 + i, 120.0, 85.0 + i)
        big_meas.append(m)
    calibrate_and_verify_graph(
        DocumentGraph(source_path=str(pdf), backend="pymupdf", measurements=big_meas),
        apply_calibration_map=False,
        pdf_path=pdf,
        verify_numbers="all",
        use_capi="auto",
    )
    assert seen_prefer[-1] is True

    # Explicit use_capi="on" forces True even for 1 crop
    calibrate_and_verify_graph(
        DocumentGraph(source_path=str(pdf), backend="pymupdf", measurements=small_meas[:1]),
        apply_calibration_map=False,
        pdf_path=pdf,
        verify_numbers="all",
        use_capi="on",
    )
    assert seen_prefer[-1] is True


def test_plot_digitizer_inner_frame_baseline_ticks_legend_and_real_arxiv(tmp_path: Path) -> None:
    from superextract.layout.plot_digitizer import digitize_figure_region, digitize_figure_region_panels
    from superextract.layout.plot_excisor import detect_figure_regions

    # 1. Outer white border + inner frame + stray annotation number + colored legend swatch
    pdf = tmp_path / "inner_legend.pdf"
    doc = pymupdf.open()
    pg = doc.new_page(width=600, height=800)
    # Outer canvas border (larger than inner frame)
    pg.draw_rect(pymupdf.Rect(60, 80, 480, 380), color=(0, 0, 0), width=0.5)
    fx0, fy0, fx1, fy1 = 130.0, 120.0, 430.0, 300.0
    pg.draw_rect(pymupdf.Rect(fx0, fy0, fx1, fy1), color=(0, 0, 0), width=1.0)
    for k in range(25):
        px = fx0 + (k / 24.0) * (fx1 - fx0)
        pg.draw_line((px, fy1), (px, fy1 + 3), color=(0, 0, 0), width=0.8)
    for xv in (0.0, 0.5, 1.0):
        px = fx0 + xv * (fx1 - fx0)
        pg.insert_text((px - 6, fy1 + 14), f"{xv:.1f}", fontsize=8)
    # Stray off-baseline annotation number near X-axis that would ruin naive fit
    pg.insert_text((260, fy1 + 26), "999", fontsize=7)
    for yv in (0, 10, 20):
        py = fy1 - (yv / 20.0) * (fy1 - fy0)
        pg.insert_text((fx0 - 18, py + 3), f"{yv}", fontsize=8)
    pg.insert_text((240, fy1 + 32), "Voltage (V)", fontsize=9)
    pg.insert_text((82, 220), "J (mA/cm2)", fontsize=9)
    # Legend swatch inside frame matching curve color (0.0, 0.4, 0.8)
    pg.draw_line((310, 145), (328, 145), color=(0.0, 0.4, 0.8), width=1.5)
    pg.insert_text((334, 148), "Device A", fontsize=8)
    pts = [(fx0 + (k / 19.0) * (fx1 - fx0), fy1 - (18.0 * (1.0 - (k / 19.0)) / 20.0) * (fy1 - fy0)) for k in range(20)]
    pg.draw_polyline(pts, color=(0.0, 0.4, 0.8), width=1.4)
    pg.insert_text((130, 395), "Figure 1. Inner frame with legend.", fontsize=9)
    doc.save(str(pdf))
    doc.close()

    d_r = pymupdf.open(str(pdf))
    regs = detect_figure_regions(d_r[0], 1)
    assert len(regs) == 1
    dig = digitize_figure_region(d_r[0], regs[0], page_number=1)
    assert dig is not None
    assert dig.x_r2 >= 0.999 and dig.y_r2 >= 0.999
    assert dig.series[0]["name"] == "Device A"
    d_r.close()

    # 2. Real arXiv vector plots if present locally
    real_pdfs = [
        Path("benchmarks/external_corpus/arxiv/2611_18997v1/paper.pdf"),
        Path("benchmarks/external_corpus/arxiv/2611_20754v1/paper.pdf"),
    ]
    if all(p.is_file() for p in real_pdfs):
        total_real = 0
        for rp in real_pdfs:
            rd = pymupdf.open(str(rp))
            for idx, rpg in enumerate(rd):
                for rr in [r for r in detect_figure_regions(rpg, idx + 1) if r.kind == "plot"]:
                    for dp in digitize_figure_region_panels(rpg, rr, page_number=idx + 1):
                        assert dp.x_r2 >= 0.999 and dp.y_r2 >= 0.999
                        total_real += 1
            rd.close()
        assert total_real >= 3


def test_external_eval_harvest_includes_inline_table_cells() -> None:
    from benchmarks.external_eval import _harvest_source_si_quantities

    qs = _harvest_source_si_quantities(
        ["Film thickness was 50 nm."],
        [[["Param", "Delay", "Pressure (mbar)"], ["A", "2.6 ms", "10"]]],
    )
    vals_units = [(round(q["value"], 6), q["unit"], q["source"]) for q in qs]
    assert (50.0, "nm", "prose") in vals_units
    assert (10.0, "mbar", "table_header_inherited") in vals_units
    assert (2.6, "ms", "table_cell") in vals_units
    # Must not double-count 2.6 ms
    assert sum(1 for v, u, _ in vals_units if u == "ms" and v == 2.6) == 1


def test_xycut_plus_premasks_midpage_spanning_float() -> None:
    from types import SimpleNamespace
    from superextract.layout.columns import LayoutItem, order_layout_items_xycut

    # 2-column page (width=600) with a mid-page spanning Table 1 (y=280..360)
    # Column 1: c1_top (cites Table 1), c1_bot
    # Column 2: c2_top, c2_bot
    c1_top = LayoutItem("text", (40, 80, 280, 250), 6, SimpleNamespace(kind="paragraph", text="Results in Table 1 show high Voc."))
    c1_bot = LayoutItem("text", (40, 390, 280, 560), 6, SimpleNamespace(kind="paragraph", text="Column 1 bottom continuation."))
    c2_top = LayoutItem("text", (320, 80, 560, 250), 6, SimpleNamespace(kind="paragraph", text="Column 2 top discussion."))
    c2_bot = LayoutItem("text", (320, 390, 560, 560), 6, SimpleNamespace(kind="paragraph", text="Column 2 bottom conclusion."))
    mid_tbl = LayoutItem(
        "table",
        (60, 280, 540, 360),
        4,
        SimpleNamespace(kind="table", text="| Mat | Voc |\n|---|---|\n| A | 1.1 |", caption="Table 1: Device metrics."),
        is_float=True,
    )

    ordered, cols = order_layout_items_xycut(
        [c1_top, c2_top, mid_tbl, c1_bot, c2_bot],
        page_width=600.0,
        page_height=792.0,
    )
    assert cols == 2
    texts = [it.payload.text for it in ordered]
    # Table 1 is inserted right after c1_top (the citing paragraph), and c1_bot precedes c2_top
    assert texts.index(c1_top.payload.text) < texts.index(mid_tbl.payload.text) < texts.index(c1_bot.payload.text)
    assert texts.index(c1_bot.payload.text) < texts.index(c2_top.payload.text) < texts.index(c2_bot.payload.text)


def test_consensus_confidence_calibration_and_ocr_weighting(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import superextract.metrology.verifier as ver_mod

    pdf = tmp_path / "conf.pdf"
    doc = pymupdf.open()
    pg = doc.new_page()
    pg.insert_text((72, 100), "Voc = 1.15 V and noisy 5 m.", fontsize=11)
    doc.save(str(pdf))
    doc.close()

    m_bound = MeasurementRecord(
        raw="1.15 V",
        value=1.15,
        unit="V",
        canonical="1.15 V",
        page=1,
        bbox=(72.0, 90.0, 140.0, 105.0),
        node_id="n1",
        entity="Perovskite",
        property_name="Voc",
        si_base_value=1.15,
        si_base_unit="V",
        dimension="V",
        source="prose",
    )
    m_unbound = MeasurementRecord(
        raw="5 m",
        value=5.0,
        unit="m",
        canonical="5.0 m",
        page=1,
        bbox=(180.0, 90.0, 220.0, 105.0),
        node_id="n1",
        entity=None,
        property_name=None,
        si_base_value=5.0,
        si_base_unit="m",
        dimension="L",
        source="prose",
    )
    g = DocumentGraph(
        source_path=str(pdf),
        backend="pymupdf",
        nodes=[GraphNode(node_id="n1", kind="paragraph", page=1, text="Voc = 1.15 V and noisy 5 m.")],
        measurements=[m_bound, m_unbound],
    )
    calibrate_and_verify_graph(g, apply_calibration_map=False, pdf_path=pdf, verify_numbers="off")
    assert m_bound.confidence >= 0.98
    assert m_unbound.confidence < 0.85

    # Verify _parse_tsv_by_bands_with_conf + high-conf mismatch hypothesis log_p_geo scaling
    tsv = "level\tpage_num\tblock_num\tpar_num\tline_num\tword_num\tleft\ttop\twidth\theight\tconf\ttext\n"
    tsv += "5\t1\t1\t1\t1\t1\t30\t20\t40\t12\t92\t1.25\n"
    band_res = ver_mod._parse_tsv_by_bands_with_conf(tsv, [(10, 45)])
    assert band_res[0][0] == "1.25"
    assert abs(band_res[0][1] - 0.92) < 1e-6

    monkeypatch.setattr(ver_mod, "_verify_page_crops_batched", lambda *a, **kw: {0: "1.25 V"})
    calibrate_and_verify_graph(g, apply_calibration_map=False, pdf_path=pdf, verify_numbers="all", emit_ocr_hypotheses=True)
    assert m_bound.verification_status == "mismatch"
    assert any(h.origin == "ocr_visual" and h.value == 1.25 for h in m_bound.hypotheses)


def test_raster_chart_provider_and_table_parsing(tmp_path: Path) -> None:
    from superextract.layout.raster_chart import RasterChartResult, parse_vlm_chart_table

    html_out = "<table><tr><th>V (V)</th><th>J (mA/cm2)</th></tr><tr><td>0.0</td><td>22.5</td></tr><tr><td>1.0</td><td>0.0</td></tr></table>"
    assert parse_vlm_chart_table(html_out) == [["V (V)", "J (mA/cm2)"], ["0.0", "22.5"], ["1.0", "0.0"]]

    md_out = "| V (V) | J (mA/cm2) |\n| --- | --- |\n| 0.0 | 22.5 |"
    assert parse_vlm_chart_table(md_out) == [["V (V)", "J (mA/cm2)"], ["0.0", "22.5"]]

    json_out = '```json\n{"headers": ["X", "Y"], "rows": [["1", "2"], ["3", "4"]]}\n```'
    assert parse_vlm_chart_table(json_out) == [["X", "Y"], ["1", "2"], ["3", "4"]]

    # Create a PDF with a raster image figure region (so vector plot_digitizer abstains)
    pdf = tmp_path / "raster_chart.pdf"
    img = Image.new("RGB", (200, 140), color=(240, 240, 240))
    draw = ImageDraw.Draw(img)
    draw.rectangle((10, 10, 190, 130), outline=(0, 0, 0), width=2)
    draw.line((20, 110, 180, 30), fill=(0, 80, 200), width=3)
    buf = io.BytesIO()
    img.save(buf, format="PNG")

    doc = pymupdf.open()
    pg = doc.new_page(width=612, height=792)
    pg.insert_image(pymupdf.Rect(80, 100, 380, 310), stream=buf.getvalue())
    pg.insert_text((80, 325), "Figure 1. Raster J-V curve.", fontsize=10)
    doc.save(str(pdf))
    doc.close()

    calls: list[dict[str, object]] = []

    class _MockProvider:
        def digitize_chart(self, image_png: bytes, *, caption: str = "", page: int = 1, bbox=None):
            calls.append({"len": len(image_png), "caption": caption, "page": page, "bbox": bbox})
            return RasterChartResult(
                rows=[["Voltage (V)", "Current density (mA/cm2)"], ["0.0", "24.1"], ["1.1", "0.0"]],
                confidence=0.88,
                provider="mock_vlm",
            )

    pipe = Pipeline(calibrated_confidence=False, 
        verify_numbers="off",
        excise_vector_plots=True,
        digitize_vector_plots=True,
        raster_chart_provider=_MockProvider(),
    )
    res = pipe.run(pdf)
    assert len(calls) == 1
    assert any(t.source_backend == "raster_chart_mock_vlm" for t in res.graph.tables)
    assert any(e.relation == "digitized_from" for e in res.graph.edges)
    assert res.graph.metadata.get("raster_digitized_charts")


def test_1d_drift_diffusion_solver_and_devsim_on_compiled_pv() -> None:
    pv_pdf = Path("benchmarks/pv_scaps_torture/PV1_borderless_plot_perovskite.pdf")
    if not pv_pdf.is_file():
        pytest.skip("Optional PV torture corpus not present in public release")
    from superextract.domain import devsim_available, run_devsim_1d_solar, solve_pv_drift_diffusion_1d

    res = Pipeline(calibrated_confidence=False, 
        verify_numbers="off",
        excise_vector_plots=True,
        use_visibility_tables=True,
        cmap_decrypt=True,
        physics_factor_decode=True,
        compile_pv_scenarios=True,
        closed_loop_pv_repair=True,
    ).run(pv_pdf)
    scen = res.graph.device_scenarios[0]
    sg = solve_pv_drift_diffusion_1d(scen)
    assert sg["engine"] == "scharfetter-gummel-1d"
    assert 0.5 <= sg["voc"] <= 1.5
    assert sg["jsc"] > 20.0
    assert 0.3 <= sg["fill_factor"] <= 0.95
    assert sg["max_residual"] < 1e-2
    if devsim_available():
        ds = run_devsim_1d_solar(scen)
        assert ds.get("devsim_mesh_verified") is True


def test_revtex_lettered_subsection_and_capi_release(tmp_path: Path) -> None:
    from superextract.layout.typography import TextBlock, LineData, _detect_heading_level
    from superextract.metrology._tesseract_capi import release_capi_handles

    blk = TextBlock(
        bbox=(50.0, 200.0, 260.0, 214.0),
        lines=[LineData(text="A. System Overview", bbox=(50.0, 200.0, 260.0, 214.0), char_weights=[(10.0, 16, True)])],
        text="A. System Overview",
        dom_size=10.0,
        is_bold=True,
    )
    lvl = _detect_heading_level(blk, "A. System Overview", 10.0, 1, 612.0, 792.0, {})
    assert lvl == 3
    release_capi_handles()


def test_bookmark_line0_split_dense_guard_and_shaded_table(tmp_path: Path) -> None:
    from superextract.layout.tables import extract_booktabs_tables_for_page

    # 1. PDF with body-sized inline heading merged onto line 0 + bookmark + shaded-band table
    pdf = tmp_path / "bm_shaded.pdf"
    doc = pymupdf.open()
    pg = doc.new_page(width=612, height=792)
    pg.insert_text((60, 90), "Main Paper Title", fontsize=18)
    pg.insert_text((60, 140), "MATERIALS AND METHODS", fontsize=10)
    pg.insert_text((60, 152), "A clinical study in 15 healthy participants was conducted.", fontsize=10)
    # Shaded header band + bottom rule table
    pg.draw_rect(pymupdf.Rect(60, 210, 420, 230), color=None, fill=(0.88, 0.92, 0.96))
    pg.insert_text((70, 224), "Material", fontsize=9)
    pg.insert_text((200, 224), "Bandgap (eV)", fontsize=9)
    pg.insert_text((70, 246), "MAPbI3", fontsize=9)
    pg.insert_text((200, 246), "1.55", fontsize=9)
    pg.insert_text((70, 262), "FAPbI3", fontsize=9)
    pg.insert_text((200, 262), "1.48", fontsize=9)
    pg.draw_line((60, 270), (420, 270), color=(0, 0, 0), width=0.8)
    doc.set_toc([[1, "Main Paper Title", 1], [2, "MATERIALS AND METHODS", 1]])
    doc.save(str(pdf))
    doc.close()

    res = Pipeline(calibrated_confidence=False, verify_numbers="off").run(pdf)
    headings = [(n.level, n.text) for n in res.graph.nodes if n.kind == "heading"]
    assert (2, "MATERIALS AND METHODS") in headings
    assert any("15 healthy participants" in n.text and n.kind == "paragraph" for n in res.graph.nodes)

    with pymupdf.open(str(pdf)) as d_r:
        bt = extract_booktabs_tables_for_page(d_r[0], 1, [])
        assert any(len(t.rows) >= 3 and "Material" in t.rows[0][0] for t in bt)

    # 2. Dense-page guard check on 2611_14447v1 if present locally
    dense_pdf = Path("benchmarks/external_corpus/arxiv/2611_14447v1/paper.pdf")
    if dense_pdf.is_file():
        res_d = Pipeline(calibrated_confidence=False, verify_numbers="off", guard_dense_vector_pages=True).run(dense_pdf)
        assert res_d.graph.metadata.get("dense_pages_guarded")
        assert any("Refractive Index" in str(t) for t in res_d.tables)



def test_open_circuit_battery_keeps_reported_measurements() -> None:
    from superextract.metrology.hypotheses import canonical_property

    for nodes in ([], [GraphNode(node_id="n1", kind="paragraph", page=1,
                                 text="Li-ion battery open-circuit voltage and cycle life.")]):
        records = [_mr(500, "h", "lifetime"), _mr(25, "mm", "thickness"),
                   _mr(4.2, "V", "open-circuit voltage")]
        graph = DocumentGraph(source_path="battery.pdf", backend="test",
                              nodes=nodes, measurements=records)
        assert apply_factor_decode(graph)["applied"] == 0
        assert [r.value for r in records] == [500, 25, 4.2]
    assert canonical_property("thickness", unit="%") == ""
    assert canonical_property("voc", unit="kg") == ""
    assert canonical_property("voc", unit="V") == "voc"


def test_cmap_round_trip_and_multiline_range_entries() -> None:
    from superextract.ingest.cmap_repair import emit_cmap

    assert _parse_tounicode(emit_cmap({1: "𝑥"})) == {1: "𝑥"}
    mixed = (b"2 beginbfrange <0001><0003>[\n<0030><0032><0031>\n]"
             b" <0041> % lower bound\n <0042><0041> endbfrange")
    assert _parse_tounicode(mixed) == {65: "A", 66: "B"}


def test_recovery_scorer_rejects_unrepaired_units(monkeypatch: pytest.MonkeyPatch) -> None:
    fuzzer = pytest.importorskip("benchmarks.fault_injection_fuzzer")

    monkeypatch.setattr(fuzzer, "apply_factor_decode", lambda graph: None)
    report = fuzzer.fuzz_fault_recovery(trials=1)
    assert report["by_class"]["unit_scale"] == {"passed": 0, "total": 1, "rate": 0.0}


def test_large_page_stream_preserves_uncaptioned_table_by_default(tmp_path: Path) -> None:
    pdf = tmp_path / "large_stream.pdf"
    doc = pymupdf.open()
    page = doc.new_page()
    for x in (50, 170, 290):
        page.draw_line((x, 100), (x, 180))
    for y in (100, 120, 140, 160, 180):
        page.draw_line((50, y), (290, y))
    for row_index, row in enumerate((("Material", "Value"), ("Alpha", "1.2"),
                                     ("Beta", "3.4"), ("Gamma", "5.6"))):
        for col_index, value in enumerate(row):
            page.insert_text((55 + col_index * 120, 115 + row_index * 20), value, fontsize=10)
    page.insert_text((50, 60), "Measurements for samples and results from the experiment.")
    stream = page.get_contents()[0]
    doc.update_stream(stream, doc.xref_stream(stream) + b"\n% " + b"x" * 510000 + b"\n")
    doc.save(str(pdf))
    doc.close()

    result = Pipeline(calibrated_confidence=False, verify_numbers="off").run(pdf)
    assert any("Alpha" in str(table) and "Gamma" in str(table) for table in result.tables)
    guarded = Pipeline(calibrated_confidence=False, verify_numbers="off", guard_dense_vector_pages=True).run(pdf)
    assert guarded.graph.metadata["dense_pages_guarded"] == [1]
    assert any("dense-page guard limited" in warning for warning in guarded.warnings)


def test_heading_number_normalization_preserves_alphanumeric_titles() -> None:
    from benchmarks.external_eval import _strip_leading_section_number

    assert _strip_leading_section_number("1D device simulation") == "1D device simulation"
    assert _strip_leading_section_number("2.1 | Methods") == "Methods"
    assert _strip_leading_section_number("2.1. Methods") == "Methods"


def test_bookmark_heading_depth_ignores_punctuation_in_title(tmp_path: Path) -> None:
    pdf = tmp_path / "heading_depth.pdf"
    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_text((60, 120), "2.1 Methods. Overview", fontsize=12)
    page.insert_text((60, 150), "We present the details of the method in the following paragraph.", fontsize=10)
    doc.set_toc([[1, "2 Results", 1], [2, "2.1 Methods. Overview", 1]])
    doc.save(str(pdf))
    doc.close()

    result = Pipeline(calibrated_confidence=False, verify_numbers="off").run(pdf)
    headings = [(node.level, node.text) for node in result.graph.nodes if node.kind == "heading"]
    assert (3, "2.1 Methods. Overview") in headings
