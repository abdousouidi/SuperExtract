"""Phase 2 tests: corrupted ``/ToUnicode`` CMap detection and repair."""

from __future__ import annotations

import json
import math
from pathlib import Path

import pymupdf
import pytest

from superextract.ingest import (
    audit_fonts,
    emit_cmap,
    patch_tounicode_streams,
    plan_cmap_repair,
    repaired_bytes,
    rosetta_votes,
)
from superextract.ingest.cmap_audit import _parse_tounicode
from superextract.ingest.cmap_decrypt import collect_glyphs, estimate_page_offset
from superextract.ingest.glyph_fingerprint import (
    canonical_prototypes,
    describe_glyph,
    signature_distance,
    solve_assignment,
    symbol_distance,
)
from superextract.eval.metrics import si_quantity_f1
from superextract.pipeline import Pipeline

_REPO = Path(__file__).resolve().parent.parent
_CMAP_DIR = _REPO / "benchmarks" / "cmap_corpus"
_CLEAN_DIR = _REPO / "benchmarks" / "pdflatex_corpus"

pytestmark = pytest.mark.skipif(
    not _CMAP_DIR.is_dir() or not _CLEAN_DIR.is_dir(),
    reason="benchmark corpora not generated",
)


def _load(pdf: Path) -> pymupdf.Document:
    return pymupdf.open(str(pdf))


def _plan(pdf: Path):
    doc = _load(pdf)
    try:
        return plan_cmap_repair(doc)
    finally:
        doc.close()


def _repaired_text(pdf: Path) -> str:
    doc = _load(pdf)
    try:
        plan = plan_cmap_repair(doc)
        patched = repaired_bytes(doc, plan)
        target = pymupdf.open(stream=patched) if patched else doc
        try:
            return "\n".join(page.get_text() for page in target)
        finally:
            if target is not doc:
                target.close()
    finally:
        doc.close()


def _corpus() -> list[Path]:
    return sorted(_CMAP_DIR.glob("*.pdf"))


def _clean_corpus() -> list[Path]:
    return sorted(_CLEAN_DIR.glob("L*.pdf"))


# --------------------------------------------------------------------------
# C1-C4: exact repair from encoding names or operator shape
# --------------------------------------------------------------------------


@pytest.mark.parametrize("pdf", _corpus(), ids=lambda p: p.stem)
def test_every_corrupted_document_repairs(pdf: Path) -> None:
    plan = _plan(pdf)
    assert plan.has_repairs(), f"{pdf.stem}: detector found nothing to repair"
    assert plan.rewritten_codes == 0  # planning never mutates the document
    gt = json.loads(pdf.with_suffix(".gt.json").read_text(encoding="utf-8"))
    result = Pipeline(verify_numbers="off", cmap_decrypt=True).run(pdf)
    measurements = [m.to_dict() for m in (result.graph.measurements or [])]
    score = si_quantity_f1(
        result.markdown or "",
        gt["true_quantities"],
        pred_quantities=measurements,
    )
    assert score["f1"] == pytest.approx(1.0), (
        f"{pdf.stem}: post-repair SI F1 {score['f1']:.3f} "
        f"(P={score['precision']:.3f} R={score['recall']:.3f})"
    )


def test_c1_math_minus_shape_repair() -> None:
    """CMSY10 has no /Differences, so the minus sign must come from glyph shape."""
    plan = _plan(_CMAP_DIR / "C1_cmap_sign_flip.pdf")
    minus = [r for r in plan.repairs if r.old == "+" and r.new == "-"]
    assert len(minus) == 1
    assert minus[0].font == "CMSY10"
    assert minus[0].evidence == "glyph-shape"
    assert minus[0].confidence >= 0.95


def test_c2_hyphen_name_repair() -> None:
    plan = _plan(_CMAP_DIR / "C2_cmap_exponent_flip.pdf")
    assert [(r.old, r.new, r.evidence) for r in plan.repairs] == [
        ("+", "-", "encoding-name")
    ]


def test_c3_digit_name_repair_uses_glyph_name_not_target() -> None:
    """Both ``five`` and ``eight`` decode to '8'; only the named code may flip."""
    doc = _load(_CMAP_DIR / "C3_cmap_digit_swap.pdf")
    try:
        plan = plan_cmap_repair(doc)
        assert [(r.old, r.new) for r in plan.repairs] == [("8", "5")]
        assert patch_tounicode_streams(doc, plan) == 1
        patched = pymupdf.open(stream=doc.tobytes())
        try:
            text = "\n".join(page.get_text() for page in patched)
        finally:
            patched.close()
    finally:
        doc.close()
    assert "12.5(3)" in " ".join(text.split())


def test_c4_decimal_point_repair() -> None:
    plan = _plan(_CMAP_DIR / "C4_cmap_decimal_drop.pdf")
    assert [(r.old, r.new, r.evidence) for r in plan.repairs] == [
        (" ", ".", "encoding-name")
    ]
    text = " ".join(_repaired_text(_CMAP_DIR / "C4_cmap_decimal_drop.pdf").split())
    assert "14.2 nM" in text


# --------------------------------------------------------------------------
# C5: permutation cipher recovered only from Rosetta page numbers
# --------------------------------------------------------------------------


def test_c5_font_has_no_encoding_names() -> None:
    doc = _load(_CMAP_DIR / "C5_cmap_digit_permutation.pdf")
    try:
        audits = audit_fonts(doc)
    finally:
        doc.close()
    cmr = [a for a in audits if a.base_font.startswith("CMR")]
    assert cmr, "expected CMR fonts in the permutation corpus"
    assert all(not a.mismatches for a in cmr)
    assert all(a.suspect is False for a in cmr)


def test_c5_rosetta_recovers_full_digit_permutation() -> None:
    plan = _plan(_CMAP_DIR / "C5_cmap_digit_permutation.pdf")
    mapping = {r.old: r.new for r in plan.repairs if r.font == "CMR10"}
    assert len(mapping) == 10, f"expected all ten digits, got {mapping}"
    expected = {str(d): str((d - 1) % 10) for d in range(10)}
    assert mapping == expected
    assert {r.evidence for r in plan.repairs} == {"rosetta"}


def test_c5_repair_restores_permuted_values() -> None:
    text = " ".join(_repaired_text(_CMAP_DIR / "C5_cmap_digit_permutation.pdf").split())
    for needle in ("42.8 kJ/mol", "300 K", "385 K", "12.5 W/mK", "14.2 nM", "4.35 V"):
        assert needle in text, f"missing {needle!r} after permutation repair"


def test_rosetta_votes_uses_footer_page_numbers() -> None:
    doc = _load(_CMAP_DIR / "C5_cmap_digit_permutation.pdf")
    try:
        from superextract.ingest.cmap_decrypt import collect_glyphs

        _, pages, heights = collect_glyphs(doc)
        votes = rosetta_votes(pages, heights)
    finally:
        doc.close()
    assert sum(sum(counter.values()) for counter in votes.values()) >= 10
    assert len(votes) >= 8


# --------------------------------------------------------------------------
# Clean documents: zero false rewrites
# --------------------------------------------------------------------------


@pytest.mark.parametrize("pdf", _clean_corpus(), ids=lambda p: p.stem)
def test_clean_pdflatex_has_no_repairs(pdf: Path) -> None:
    plan = _plan(pdf)
    assert plan.repairs == (), f"{pdf.stem}: false rewrite {plan.repairs}"


@pytest.mark.parametrize("pdf", _clean_corpus(), ids=lambda p: p.stem)
def test_clean_pdflatex_text_is_unchanged(pdf: Path) -> None:
    doc = _load(pdf)
    try:
        plan = plan_cmap_repair(doc)
        assert repaired_bytes(doc, plan) is None
        before = "\n".join(page.get_text() for page in doc)
    finally:
        doc.close()
    assert before == "\n".join(page.get_text() for page in _load(pdf))


# --------------------------------------------------------------------------
# Stream patching and CMap emission
# --------------------------------------------------------------------------


def test_emit_cmap_round_trips() -> None:
    mapping = {0: "-", 32: " ", 46: ".", 53: "5", 200: "\u2212"}
    raw = emit_cmap(mapping)
    assert raw.startswith(b"/CIDInit")
    assert _parse_tounicode(raw) == mapping


def test_emit_cmap_chunks_long_maps() -> None:
    mapping = {code: "0" for code in range(250)}
    raw = emit_cmap(mapping)
    assert raw.count(b"beginbfchar") == 3
    assert _parse_tounicode(raw) == mapping


def test_patch_is_idempotent() -> None:
    doc = _load(_CMAP_DIR / "C2_cmap_exponent_flip.pdf")
    try:
        plan = plan_cmap_repair(doc)
        assert patch_tounicode_streams(doc, plan) == 1
        patched = pymupdf.open(stream=doc.tobytes())
        try:
            again = plan_cmap_repair(patched)
            assert again.repairs == ()
            assert patch_tounicode_streams(patched, again) == 0
        finally:
            patched.close()
    finally:
        doc.close()


def _first_text_span_bboxes(page) -> list[tuple[float, float, float, float]]:
    for block in page.get_text("dict")["blocks"]:
        if block.get("type") != 0:
            continue
        for line in block.get("lines", []):
            return [tuple(span["bbox"]) for span in line.get("spans", [])]
    return []


def test_patch_leaves_geometry_untouched() -> None:
    pdf = _CMAP_DIR / "C4_cmap_decimal_drop.pdf"
    doc = _load(pdf)
    try:
        before = _first_text_span_bboxes(doc[0])
        plan = plan_cmap_repair(doc)
        patched = pymupdf.open(stream=repaired_bytes(doc, plan))
        try:
            after = _first_text_span_bboxes(patched[0])
        finally:
            patched.close()
    finally:
        doc.close()
    assert before and before == after


# --------------------------------------------------------------------------
# Assignment solver and fingerprint descriptor
# --------------------------------------------------------------------------


def test_solve_assignment_picks_unique_optimum() -> None:
    cost = [
        [1.0, 9.0, 9.0],
        [9.0, 1.0, 9.0],
        [9.0, 9.0, 1.0],
    ]
    assert solve_assignment(cost) == [0, 1, 2]


def test_solve_assignment_handles_rectangular_and_empty() -> None:
    assert solve_assignment([]) == []
    assert solve_assignment([[]]) == [-1]
    wide = [[0.0, 1.0, 2.0], [1.0, 0.0, 2.0]]
    assignment = solve_assignment(wide)
    assert sorted(assignment) == [0, 1]
    assert assignment == [0, 1]


def test_solve_assignment_prefers_global_optimum() -> None:
    # Greedy would give row0->col0 (cost 1) and then pay 9 for row1.
    cost = [[1.0, 2.0], [2.0, 100.0]]
    assert solve_assignment(cost) == [1, 0]


def test_prototypes_cover_the_numeric_alphabet() -> None:
    table = canonical_prototypes()
    for symbol in "0123456789.-+":
        assert table.get(symbol), f"missing prototype for {symbol!r}"
        assert len(table[symbol]) == 3


def test_prototype_self_distance_beats_other_symbols() -> None:
    table = canonical_prototypes()
    prototype = table["-"][0]
    assert signature_distance(prototype, prototype) == 0.0
    assert symbol_distance(prototype, "-") < symbol_distance(prototype, "+")


def test_describe_glyph_on_rendered_text() -> None:
    doc = pymupdf.open()
    try:
        page = doc.new_page(width=400, height=200)
        page.insert_text((40, 120), "0", fontname="helv", fontsize=72)
        char = page.get_texttrace()[0]["chars"][0]
        signature = describe_glyph(page, char[3])
    finally:
        doc.close()
    assert signature is not None
    assert signature.holes == 1
    assert math.isfinite(signature.ink) and 0.0 < signature.ink < 1.0


# --------------------------------------------------------------------------
# Pipeline wiring
# --------------------------------------------------------------------------


def test_pipeline_flag_is_opt_in() -> None:
    assert Pipeline(verify_numbers="off").cmap_decrypt is False


def test_pipeline_ablation_reproduces_corrupted_text() -> None:
    pdf = _CMAP_DIR / "C2_cmap_exponent_flip.pdf"
    off = Pipeline(verify_numbers="off", cmap_decrypt=False).run(pdf)
    on = Pipeline(verify_numbers="off", cmap_decrypt=True).run(pdf)
    assert "3.4e+5" in " ".join((off.markdown or "").split())
    assert "3.4e-5" in " ".join((on.markdown or "").split())


def test_pipeline_records_repair_audit() -> None:
    pdf = _CMAP_DIR / "C1_cmap_sign_flip.pdf"
    result = Pipeline(verify_numbers="off", cmap_decrypt=True).run(pdf)
    audit = result.graph.metadata.get("cmap_repair")
    assert audit is not None
    assert audit["enabled"] is True
    assert audit["repairs"], "audit must list at least one glyph repair"
    repair = audit["repairs"][0]
    assert set(repair) >= {"font", "gid", "old", "new", "confidence", "evidence", "occurrences"}
    assert audit["rewritten_codes"] >= 1


def test_pipeline_clean_document_has_no_audit() -> None:
    pdf = _CLEAN_DIR / "L1_physics_thermal_twocol.pdf"
    result = Pipeline(verify_numbers="off").run(pdf)
    assert "cmap_repair" not in (result.graph.metadata or {})


# --------------------------------------------------------------------------
# Phase 2 revisions: offset model, font identity, surgical stream patching
# --------------------------------------------------------------------------

_ARXIV = (
    _REPO
    / "benchmarks"
    / "external_corpus"
    / "arxiv"
    / "2611_20754v1"
    / "paper.pdf"
)


def _write_offset_fixture(path: Path, front_pages: int = 2, numbered_pages: int = 10) -> None:
    doc = pymupdf.open()
    try:
        for _ in range(front_pages):
            page = doc.new_page(width=595, height=842)
            page.insert_text((72, 120), "Front matter: 385.0 K at -42.8 kJ/mol", fontsize=11)
        for number in range(1, numbered_pages + 1):
            page = doc.new_page(width=595, height=842)
            page.insert_text((72, 120), "Body text: 385.0 K at 570 um", fontsize=11)
            page.insert_text((280, 800), str(number), fontsize=9)
        doc.save(str(path))
    finally:
        doc.close()


def test_front_matter_offset_is_modelled(tmp_path: Path) -> None:
    fixture = tmp_path / "offset.pdf"
    _write_offset_fixture(fixture)
    doc = _load(fixture)
    try:
        samples, pages, heights = collect_glyphs(doc)
        offset = estimate_page_offset(pages, heights)
        votes = rosetta_votes(pages, heights)
        plan = plan_cmap_repair(doc)
    finally:
        doc.close()
    assert offset == 2
    assert plan.page_offset == 2
    assert plan.repairs == ()
    assert votes, "footer page numbers must still be voted"
    # Every footer vote must be the glyph's own digit; a zero offset would
    # shift them all by the two front-matter pages.
    for key, counter in votes.items():
        assert samples[key].symbol in counter


def test_offset_numbered_arxiv_keeps_clean_digits() -> None:
    if not _ARXIV.is_file():
        pytest.skip("external arXiv corpus not present")
    doc = _load(_ARXIV)
    try:
        plan = plan_cmap_repair(doc)
        assert plan.page_offset == 2
        assert plan.repairs == ()
        assert repaired_bytes(doc, plan) is None
    finally:
        doc.close()
    result = Pipeline(verify_numbers="off", cmap_decrypt=True).run(_ARXIV)
    text = " ".join((result.markdown or "").split())
    assert "570 µm" in text
    assert "792 µm" not in text


def test_merged_clean_font_keeps_385_0(tmp_path: Path) -> None:
    merged = tmp_path / "merged.pdf"
    target = pymupdf.open()
    try:
        with pymupdf.open(_CMAP_DIR / "C5_cmap_digit_permutation.pdf") as corrupted:
            target.insert_pdf(corrupted)
        with pymupdf.open(_CLEAN_DIR / "L4_chemistry_catalysis_multipage.pdf") as clean:
            target.insert_pdf(clean)
        target.save(str(merged))
    finally:
        target.close()

    doc = _load(merged)
    try:
        corrupted_xref = next(
            int(entry[0])
            for entry in doc.get_page_fonts(0, full=True)
            if "CMR10" in str(entry[3])
        )
        clean_before = doc[10].get_text()
        plan = plan_cmap_repair(doc)
        assert plan.repairs, "the corrupted half must still be repaired"
        assert {repair.font_xref for repair in plan.repairs} == {corrupted_xref}
        patched = repaired_bytes(doc, plan)
    finally:
        doc.close()
    assert patched is not None
    repaired = pymupdf.open(stream=patched)
    try:
        assert "385.0" in repaired[10].get_text()
        assert repaired[10].get_text() == clean_before
        assert "42.8 kJ/mol" in " ".join(repaired[0].get_text().split())
    finally:
        repaired.close()


_SYNTHETIC_CMAP = b"""/CIDInit /ProcSet findresource begin
12 dict begin
begincmap
1 begincodespacerange
<00> <FF>
endcodespacerange
3 beginbfchar
<0B> <00660066>
<0C> <00660069>
<30> <0031>
endbfchar
2 beginbfrange
<61> <63> <0061>
<70> <72> <0070>
endbfrange
endcmap
"""


def test_surgical_patch_preserves_one_byte_codespace_and_ligatures() -> None:
    from superextract.ingest.cmap_repair import patch_cmap_stream

    new, applied = patch_cmap_stream(_SYNTHETIC_CMAP, {0x30: "0", 0x62: "X"})
    assert applied == {0x30, 0x62}
    text = new.decode("latin1")
    assert "<00> <FF>" in text
    assert "<0B> <00660066>" in text
    assert "<0C> <00660069>" in text
    mapping = _parse_tounicode(new)
    assert mapping[0x0B] == "ff"
    assert mapping[0x0C] == "fi"
    assert mapping[0x30] == "0"
    assert mapping[0x62] == "X"
    assert mapping[0x61] == "a" and mapping[0x63] == "c"
    assert mapping[0x70] == "p" and mapping[0x72] == "r"


def test_surgical_patch_preserves_two_byte_codespace() -> None:
    from superextract.ingest.cmap_repair import patch_cmap_stream

    raw = b"""1 begincodespacerange
<0000> <FFFF>
endcodespacerange
1 beginbfchar
<0030> <0031>
endbfchar
1 beginbfrange
<0031> <0033> <0031>
endbfrange
endcmap
"""
    new, applied = patch_cmap_stream(raw, {0x30: "0", 0x32: "2"})
    assert applied == {0x30, 0x32}
    text = new.decode("latin1")
    assert "<0000> <FFFF>" in text
    assert "<0030> <0030>" in text
    mapping = _parse_tounicode(new)
    assert mapping[0x30] == "0"
    assert mapping[0x31] == "1"
    assert mapping[0x32] == "2"
    assert mapping[0x33] == "3"


def test_pdfplumber_fallback_reads_repaired_cells() -> None:
    pdf = _CMAP_DIR / "C2_cmap_exponent_flip.pdf"
    result = Pipeline(verify_numbers="off", cmap_decrypt=True, mode="ensemble").run(pdf)
    tables = list(result.graph.tables)
    assert tables, "expected a pdfplumber table"
    cells = [cell for table in tables for row in table.rows for cell in row]
    assert any("3.4e-5" in cell for cell in cells)
    assert not any("3.4e+5" in cell for cell in cells)


# --------------------------------------------------------------------------
# Phase 2.2: shared streams, ligature ranges, mixed-width codes
# --------------------------------------------------------------------------


def _tounicode_xref(doc, font_xref: int) -> int:
    kind, value = doc.xref_get_key(font_xref, "ToUnicode")
    assert kind == "xref", value
    return int(value.split()[0])


def _attach_tounicode(doc, font_xref: int, raw: bytes) -> int:
    tu_xref = doc.get_new_xref()
    doc.update_object(tu_xref, "<<>>")
    doc.update_stream(tu_xref, raw)
    doc.xref_set_key(font_xref, "ToUnicode", f"{tu_xref} 0 R")
    return tu_xref


def _write_shared_tounicode_fixture(path: Path) -> None:
    doc = pymupdf.open()
    try:
        for _ in range(2):
            page = doc.new_page()
            page.insert_text((72, 100), "12.5(3)", fontname="helv", fontsize=12)

        first_font = int(doc.get_page_fonts(0, full=True)[0][0])
        font_obj = doc.xref_object(first_font)
        _, resources = doc.xref_get_key(doc[1].xref, "Resources")
        resources_xref = int(resources.split()[0])
        second_font = doc.get_new_xref()
        doc.update_object(second_font, font_obj)
        doc.xref_set_key(resources_xref, "Font/helv", f"{second_font} 0 R")

        pairs = ["<35> <0038>"]
        pairs.extend(
            f"<{code:02X}> <{code:04X}>" for code in range(0x20, 0x7F) if code != 0x35
        )
        cmap = (
            "/CIDInit /ProcSet findresource begin\n"
            "12 dict begin\n"
            "begincmap\n"
            "1 begincodespacerange\n"
            "<00> <FF>\n"
            "endcodespacerange\n"
            f"{len(pairs)} beginbfchar\n"
            + "\n".join(pairs)
            + "\nendbfchar\n"
            "endcmap\n"
            "CMapName currentdict /CMap defineresource pop\n"
            "end\n"
            "end\n"
        )
        tu_xref = _attach_tounicode(doc, first_font, cmap.encode("latin1"))
        doc.xref_set_key(second_font, "ToUnicode", f"{tu_xref} 0 R")
        doc.xref_set_key(
            first_font,
            "Encoding",
            "<</Type/Encoding/BaseEncoding/WinAnsiEncoding/Differences[53/five]>>",
        )
        doc.xref_set_key(
            second_font,
            "Encoding",
            "<</Type/Encoding/BaseEncoding/WinAnsiEncoding/Differences[53/eight]>>",
        )
        doc.save(str(path))
    finally:
        doc.close()


def test_shared_tounicode_is_isolated_per_font(tmp_path: Path) -> None:
    fixture = tmp_path / "shared_tounicode.pdf"
    _write_shared_tounicode_fixture(fixture)

    doc = _load(fixture)
    try:
        first_font = int(doc.get_page_fonts(0, full=True)[0][0])
        second_font = int(doc.get_page_fonts(1, full=True)[0][0])
        assert first_font != second_font
        tu_xref = _tounicode_xref(doc, first_font)
        assert _tounicode_xref(doc, second_font) == tu_xref
        original_stream = doc.xref_stream(tu_xref)
        assert doc[0].get_text() == "12.8(3)\n"
        assert doc[1].get_text() == "12.8(3)\n"

        plan = plan_cmap_repair(doc)
        assert len(plan.repairs) == 1
        assert plan.repairs[0].font_xref == first_font
        patched = repaired_bytes(doc, plan)
    finally:
        doc.close()

    assert patched is not None
    repaired = pymupdf.open(stream=patched)
    try:
        assert repaired[0].get_text() == "12.5(3)\n"
        assert repaired[1].get_text() == "12.8(3)\n"
        second_after = int(repaired.get_page_fonts(1, full=True)[0][0])
        assert _tounicode_xref(repaired, second_after) == tu_xref
        assert repaired.xref_stream(tu_xref) == original_stream
    finally:
        repaired.close()


def _write_ligature_range_fixture(path: Path) -> None:
    doc = pymupdf.open()
    try:
        page = doc.new_page()
        page.insert_text((72, 100), "fi", fontname="helv", fontsize=12)
        font_xref = int(doc.get_page_fonts(0, full=True)[0][0])
        _attach_tounicode(
            doc,
            font_xref,
            b"""1 begincodespacerange
<00> <FF>
endcodespacerange
1 beginbfrange
<01> <01> <00660069>
endbfrange
endcmap
""",
        )
        doc.save(str(path))
    finally:
        doc.close()


def test_singleton_bfrange_ligature_does_not_abort(tmp_path: Path) -> None:
    fixture = tmp_path / "ligature_range.pdf"
    _write_ligature_range_fixture(fixture)

    doc = _load(fixture)
    try:
        font_xref = int(doc.get_page_fonts(0, full=True)[0][0])
        mapping = _parse_tounicode(doc.xref_stream(_tounicode_xref(doc, font_xref)))
    finally:
        doc.close()
    assert mapping[0x01] == "fi"

    result = Pipeline(verify_numbers="off", cmap_decrypt=True).run(fixture)
    assert (result.markdown or "").strip() == "fi"


_MIXED_WIDTH_CMAP = b"""2 begincodespacerange
<01> <7F>
<0000> <00FF>
endcodespacerange
2 beginbfchar
<35> <0033>
<0035> <0041>
endbfchar
endcmap
"""


def test_mixed_width_cmap_does_not_collide_codes() -> None:
    from superextract.ingest.cmap_repair import patch_cmap_stream

    result = patch_cmap_stream(_MIXED_WIDTH_CMAP, {0x35: "5"})
    patched = _MIXED_WIDTH_CMAP if result is None else result[0]
    assert b"<0035> <0041>" in patched
    if result is not None:
        assert result[1] == {0x35}
        assert b"<35> <0035>" in patched


def _new_stream(doc, data: bytes) -> int:
    xref = doc.get_new_xref()
    doc.update_object(xref, "<<>>")
    doc.update_stream(xref, data)
    return xref


def _write_shared_usecmap_fixture(path: Path) -> None:
    doc = pymupdf.open()
    try:
        for _ in range(2):
            page = doc.new_page()
            page.insert_text((72, 100), "K5", fontname="helv", fontsize=12)

        first_font = int(doc.get_page_fonts(0, full=True)[0][0])
        font_obj = doc.xref_object(first_font)
        _, resources = doc.xref_get_key(doc[1].xref, "Resources")
        resources_xref = int(resources.split()[0])
        second_font = doc.get_new_xref()
        doc.update_object(second_font, font_obj)
        doc.xref_set_key(resources_xref, "Font/helv", f"{second_font} 0 R")

        base = (
            "/CIDInit /ProcSet findresource begin\n"
            "12 dict begin\n"
            "begincmap\n"
            "/CMapName /Base-Kelvin def\n"
            "/CMapType 2 def\n"
            "1 begincodespacerange\n"
            "<00> <FF>\n"
            "endcodespacerange\n"
            "1 beginbfchar\n"
            "<4B> <212A>\n"
            "endbfchar\n"
            "endcmap\n"
            "CMapName currentdict /CMap defineresource pop\n"
            "end\n"
            "end\n"
        )
        base_xref = _new_stream(doc, base.encode("latin1"))

        derived = (
            "/CIDInit /ProcSet findresource begin\n"
            "12 dict begin\n"
            "begincmap\n"
            "/CMapName /Derived def\n"
            "/CMapType 2 def\n"
            "1 begincodespacerange\n"
            "<00> <FF>\n"
            "endcodespacerange\n"
            "1 beginbfchar\n"
            "<35> <0038>\n"
            "endbfchar\n"
            "endcmap\n"
            "CMapName currentdict /CMap defineresource pop\n"
            "end\n"
            "end\n"
        )
        derived_xref = _new_stream(doc, derived.encode("latin1"))
        doc.xref_set_key(derived_xref, "UseCMap", f"{base_xref} 0 R")

        doc.xref_set_key(first_font, "ToUnicode", f"{derived_xref} 0 R")
        doc.xref_set_key(second_font, "ToUnicode", f"{derived_xref} 0 R")
        doc.xref_set_key(
            first_font,
            "Encoding",
            "<</Type/Encoding/BaseEncoding/WinAnsiEncoding/Differences[53/five]>>",
        )
        doc.xref_set_key(
            second_font,
            "Encoding",
            "<</Type/Encoding/BaseEncoding/WinAnsiEncoding/Differences[53/eight]>>",
        )
        doc.save(str(path))
    finally:
        doc.close()


def test_shared_usecmap_clone_preserves_inherited_glyphs(tmp_path: Path) -> None:
    fixture = tmp_path / "shared_usecmap.pdf"
    _write_shared_usecmap_fixture(fixture)

    doc = _load(fixture)
    try:
        first_font = int(doc.get_page_fonts(0, full=True)[0][0])
        second_font = int(doc.get_page_fonts(1, full=True)[0][0])
        assert first_font != second_font
        tu_xref = _tounicode_xref(doc, first_font)
        assert _tounicode_xref(doc, second_font) == tu_xref
        assert doc.xref_get_key(tu_xref, "UseCMap")[0] == "xref"
        assert "\u212a" in doc[0].get_text()
        assert "\u212a" in doc[1].get_text()

        plan = plan_cmap_repair(doc)
        assert len(plan.repairs) == 1
        assert plan.repairs[0].font_xref == first_font
        patched = repaired_bytes(doc, plan)
    finally:
        doc.close()

    assert patched is not None
    repaired = pymupdf.open(stream=patched)
    try:
        assert "\u212a" in repaired[0].get_text()
        assert "\u212a" in repaired[1].get_text()
        assert "5" in repaired[0].get_text()
        assert "8" in repaired[1].get_text()
        first_after = int(repaired.get_page_fonts(0, full=True)[0][0])
        second_after = int(repaired.get_page_fonts(1, full=True)[0][0])
        assert repaired.xref_get_key(_tounicode_xref(repaired, first_after), "UseCMap")[0] == "xref"
        assert repaired.xref_get_key(_tounicode_xref(repaired, second_after), "UseCMap")[0] == "xref"
    finally:
        repaired.close()


def _bfchar_cmap(pairs: list[tuple[int, int]], name: str) -> bytes:
    body = "\n".join(f"<{code:02X}> <{destination:04X}>" for code, destination in pairs)
    return (
        "/CIDInit /ProcSet findresource begin\n"
        "12 dict begin\n"
        "begincmap\n"
        f"/CMapName /{name} def\n"
        "/CMapType 2 def\n"
        "1 begincodespacerange\n"
        "<00> <FF>\n"
        "endcodespacerange\n"
        f"{len(pairs)} beginbfchar\n"
        f"{body}\n"
        "endbfchar\n"
        "endcmap\n"
        "CMapName currentdict /CMap defineresource pop\n"
        "end\n"
        "end\n"
    ).encode("latin1")


def _write_indirect_usecmap_fixture(path: Path) -> None:
    doc = pymupdf.open()
    try:
        for _ in range(2):
            page = doc.new_page()
            page.insert_text((72, 100), "12.5(3)", fontname="helv", fontsize=12)

        first_font = int(doc.get_page_fonts(0, full=True)[0][0])
        font_obj = doc.xref_object(first_font)
        _, resources = doc.xref_get_key(doc[1].xref, "Resources")
        resources_xref = int(resources.split()[0])
        second_font = doc.get_new_xref()
        doc.update_object(second_font, font_obj)
        doc.xref_set_key(resources_xref, "Font/helv", f"{second_font} 0 R")

        base_pairs = [
            (0x35, 0x38) if code == 0x35 else (code, code)
            for code in range(0x20, 0x7F)
        ]
        base_xref = _new_stream(doc, _bfchar_cmap(base_pairs, "Base"))
        derived_pairs = [
            (code, code) for code in range(0x20, 0x7F) if code != 0x35
        ]
        derived_xref = _new_stream(doc, _bfchar_cmap(derived_pairs, "Derived"))
        doc.xref_set_key(derived_xref, "UseCMap", f"{base_xref} 0 R")

        doc.xref_set_key(first_font, "ToUnicode", f"{base_xref} 0 R")
        doc.xref_set_key(second_font, "ToUnicode", f"{derived_xref} 0 R")
        doc.xref_set_key(
            first_font,
            "Encoding",
            "<</Type/Encoding/BaseEncoding/WinAnsiEncoding/Differences[53/five]>>",
        )
        doc.xref_set_key(
            second_font,
            "Encoding",
            "<</Type/Encoding/BaseEncoding/WinAnsiEncoding/Differences[53/eight]>>",
        )
        doc.save(str(path))
    finally:
        doc.close()


def test_indirect_usecmap_repair_keeps_peer_mapping(tmp_path: Path) -> None:
    fixture = tmp_path / "indirect_usecmap.pdf"
    _write_indirect_usecmap_fixture(fixture)

    doc = _load(fixture)
    try:
        first_font = int(doc.get_page_fonts(0, full=True)[0][0])
        second_font = int(doc.get_page_fonts(1, full=True)[0][0])
        assert first_font != second_font
        base_tu = _tounicode_xref(doc, first_font)
        derived_tu = _tounicode_xref(doc, second_font)
        assert base_tu != derived_tu
        assert doc.xref_get_key(derived_tu, "UseCMap")[0] == "xref"
        assert doc[0].get_text() == "12.8(3)\n"
        assert doc[1].get_text() == "12.8(3)\n"
        original_base = doc.xref_stream(base_tu)

        plan = plan_cmap_repair(doc)
        assert len(plan.repairs) == 1
        assert plan.repairs[0].font_xref == first_font
        patched = repaired_bytes(doc, plan)
    finally:
        doc.close()

    assert patched is not None
    repaired = pymupdf.open(stream=patched)
    try:
        assert repaired[0].get_text() == "12.5(3)\n"
        assert repaired[1].get_text() == "12.8(3)\n"
        first_after = int(repaired.get_page_fonts(0, full=True)[0][0])
        second_after = int(repaired.get_page_fonts(1, full=True)[0][0])
        assert _tounicode_xref(repaired, first_after) != base_tu
        assert _tounicode_xref(repaired, second_after) == derived_tu
        assert (
            repaired.xref_get_key(
                _tounicode_xref(repaired, second_after), "UseCMap"
            )[0]
            == "xref"
        )
        assert repaired.xref_stream(base_tu) == original_base
    finally:
        repaired.close()


_ARRAY_BFRANGE_CMAP = b"""1 begincodespacerange
<0000> <FFFF>
endcodespacerange
1 beginbfchar
<0035> <0038>
endbfchar
1 beginbfrange
<0061> <0063> [<0061> <0062> <0063>]
endbfrange
endcmap
"""


def test_array_bfrange_destinations_are_not_rewritten() -> None:
    from superextract.ingest.cmap_repair import patch_cmap_stream

    result = patch_cmap_stream(_ARRAY_BFRANGE_CMAP, {0x35: "5"})
    assert result is not None
    patched, applied = result
    assert applied == {0x35}
    assert b"<0035> <0035>" in patched
    assert b"<0061> <0063> [<0061> <0062> <0063>]" in patched

    overlapping = b"""1 begincodespacerange
<0000> <FFFF>
endcodespacerange
1 beginbfrange
<0035> <0037> [<0035> <0036> <0037>]
endbfrange
endcmap
"""
    assert patch_cmap_stream(overlapping, {0x35: "5"}) is None


def test_mixed_width_array_bfrange_declines_width_ambiguity() -> None:
    from superextract.ingest.cmap_repair import patch_cmap_stream

    raw = b"""2 begincodespacerange
<01> <7F>
<0000> <00FF>
endcodespacerange
1 beginbfchar
<35> <0038>
endbfchar
1 beginbfrange
<0035> <0035> [<0038>]
endbfrange
endcmap
"""
    assert patch_cmap_stream(raw, {0x35: "5"}) is None

    control = b"""1 begincodespacerange
<00> <FF>
endcodespacerange
1 beginbfchar
<35> <0038>
endbfchar
endcmap
"""
    result = patch_cmap_stream(control, {0x35: "5"})
    assert result is not None
    assert result[1] == {0x35}


def test_parse_tounicode_does_not_read_array_destinations() -> None:
    mapping = _parse_tounicode(_ARRAY_BFRANGE_CMAP)
    assert mapping == {0x35: "8"}
    assert 97 not in mapping and 98 not in mapping
