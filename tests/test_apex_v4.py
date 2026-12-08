"""Unit & zero-bloat integration tests for SuperExtract v4 (preset='apex')."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

from superextract.layout.apex_table_engine import (
    _consolidate_logical_rows,
    _extract_affine_rotated_tables,
    _fuse_collinear_h_rules,
    _solve_booktabs_from_word_region,
    _solve_columns_1d_dp,
    _solve_planar_grid_tables,
    _solve_rule_banded_booktabs_tables,
    _solve_shaded_tables_apex,
)
from superextract.layout.heading_grammar import learn_document_heading_styles
from superextract.layout.tables import is_plausible_table


def test_apex_zero_bloat_end_to_end_subprocess() -> None:
    """Running Pipeline(preset='apex') must never load onnxruntime, pdfplumber, pdfminer, or pymupdf.layout."""
    pdf = Path("benchmarks/pdflatex_corpus/L1_physics_thermal_twocol.pdf")
    if not pdf.is_file():
        return
    code = (
        "import sys; from superextract.pipeline import Pipeline; "
        f"r = Pipeline(preset='apex').run({str(pdf)!r}); "
        "assert 'onnxruntime' not in sys.modules, 'onnxruntime leaked!'; "
        "assert 'pdfplumber' not in sys.modules, 'pdfplumber leaked!'; "
        "assert 'pdfminer' not in sys.modules, 'pdfminer leaked!'; "
        "assert 'pymupdf.layout' not in sys.modules, 'pymupdf.layout leaked!'; "
        "assert len(r.tables) >= 1 and len(r.measurements) >= 1; "
        "print('OK', len(r.tables), len(r.measurements))"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert "OK" in proc.stdout


def test_stage0_segmented_midrule_fusion() -> None:
    # 9 contiguous sub-segments along y=571.4 (like PMC13776958 p7)
    segs = [
        (42.5, 571.4, 83.8),
        (78.8, 571.4, 194.3),
        (189.3, 571.4, 221.3),
        (216.3, 571.4, 259.8),
        (254.8, 571.4, 345.8),
        (340.8, 571.4, 372.8),
        (367.8, 571.4, 412.4),
        (407.5, 571.4, 530.8),
        (525.8, 571.4, 552.8),
    ]
    fused, splits = _fuse_collinear_h_rules(segs)
    assert len(fused) == 1
    assert 0 in splits and len(splits[0]) == 9


def test_stage1_planar_grid_and_body_shaded_tessellation() -> None:
    # Planar grid with wall-tested header colspan
    h_rules = [(40.0, 100.0, 340.0), (40.0, 120.0, 340.0), (40.0, 140.0, 340.0), (40.0, 160.0, 340.0)]
    v_rules = [
        (40.0, 100.0, 160.0),
        (140.0, 100.0, 160.0),
        (240.0, 120.0, 160.0),  # No vertical wall in header row 0!
        (340.0, 100.0, 160.0),
    ]
    words = [
        (50.0, 104.0, 90.0, 114.0, "Sample"),
        (200.0, 104.0, 280.0, 114.0, "Metrics"),
        (160.0, 124.0, 210.0, 134.0, "Yield (%)"),
        (260.0, 124.0, 310.0, 134.0, "Purity (%)"),
        (50.0, 144.0, 90.0, 154.0, "A1"),
        (170.0, 144.0, 200.0, 154.0, "92.1"),
        (270.0, 144.0, 300.0, 154.0, "99.4"),
    ]
    tbls = _solve_planar_grid_tables(1, words, h_rules, v_rules, 600.0, 800.0)
    assert len(tbls) == 1
    assert any(c.colspan == 2 for c in tbls[0].cells)

    # Shaded body cells with unshaded header & unshaded col-0 stub (PMC13785271 p5 pattern)
    shaded = [
        (160.0, 220.0, 240.0, 236.0),
        (240.0, 220.0, 320.0, 236.0),
        (160.0, 236.0, 240.0, 252.0),
        (240.0, 236.0, 320.0, 252.0),
    ]
    s_words = [
        (50.0, 202.0, 110.0, 212.0, "Solvent"),
        (175.0, 202.0, 225.0, 212.0, "QCD"),
        (255.0, 202.0, 305.0, 212.0, "EDC"),
        (50.0, 223.0, 130.0, 233.0, "Ethylene glycol"),
        (195.0, 223.0, 205.0, 233.0, "●"),
        (275.0, 223.0, 285.0, 233.0, "◐"),
        (50.0, 239.0, 110.0, 249.0, "Reline"),
        (195.0, 239.0, 205.0, 249.0, "●"),
        (275.0, 239.0, 285.0, 249.0, "●"),
    ]
    stbls = _solve_shaded_tables_apex(5, s_words, [], shaded, 600.0, 800.0)
    assert len(stbls) == 1
    assert stbls[0].rows[0] == ["Solvent", "QCD", "EDC"]
    assert stbls[0].rows[1][0] == "Ethylene glycol"


def test_stage2_1d_dp_numeric_columns_and_stage3_rule_band_collapse() -> None:
    # Tightly spaced numeric columns (like PMC13803951 p4: 2400 200 5100 7800)
    words = [
        (50.0, 100.0, 95.0, 110.0, "Material"),
        (160.0, 100.0, 195.0, 110.0, "L (mm)"),
        (215.0, 100.0, 255.0, 110.0, "E (GPa)"),
        (275.0, 100.0, 315.0, 110.0, "C (m/s)"),
        (50.0, 120.0, 110.0, 130.0, "Steel"),
        (165.0, 120.0, 190.0, 130.0, "2400"),
        (225.0, 120.0, 245.0, 130.0, "200"),
        (285.0, 120.0, 310.0, 130.0, "5100"),
    ]
    t = _solve_booktabs_from_word_region(
        4,
        words,
        45.0,
        95.0,
        330.0,
        135.0,
        y_midrule=115.0,
        internal_h_rules=(),
        cmidrules=(),
        seg_cols=None,
        p_height=800.0,
        source_backend="apex_booktabs",
        node_id="t_dp",
    )
    assert t is not None
    assert len(t.rows) == 2 and len(t.rows[0]) == 4
    assert t.rows[1] == ["Steel", "2400", "200", "5100"]

    # Stage 3A: 6 wrapped visual lines across 2 horizontal rule bands -> 2 logical rows
    body_ws = [
        [(50.0, 210.0, 100.0, 220.0, "Austenitic"), (160.0, 210.0, 240.0, 220.0, "High ductility")],
        [(50.0, 222.0, 110.0, 232.0, "stainless steel"), (160.0, 222.0, 230.0, 232.0, "at 20 K")],
        [(50.0, 250.0, 100.0, 260.0, "Aluminum"), (160.0, 250.0, 240.0, 260.0, "Low mass")],
        [(50.0, 262.0, 90.0, 272.0, "alloys"), (160.0, 262.0, 235.0, 272.0, "cryo-ready")],
    ]
    rows, _ = _consolidate_logical_rows(
        body_ws,
        [[45.0, 140.0], [150.0, 260.0]],
        [(45.0, 240.0, 260.0), (45.0, 280.0, 260.0)],
        10.0,
    )
    assert len(rows) == 2
    assert rows[0][0] == "Austenitic stainless steel"
    assert rows[1][1] == "Low mass cryo-ready"


def test_stage4_affine_rotated_and_chromatic_heading_grammar() -> None:
    # Rotated 90-deg CCW (up_lines dir=(0,-1)) booktabs table
    fake_dict = {
        "blocks": [
            {
                "type": 0,
                "lines": [{"dir": (0.0, -1.0)} for _ in range(14)],
            }
        ]
    }
    # In rotated (up_lines dy < 0 -> x' = p_height - y, y' = x) coords:
    # Vertical rules at x=100, 130, 200 become horizontal rules at y'=100 (top), y'=130 (mid), y'=200 (bot).
    # Note x' = 800 - y so y=620..680 -> x'=120..180 (col 0), y=500..580 -> x'=220..300 (col 1).
    v_rules = [(100.0, 450.0, 720.0), (130.0, 450.0, 720.0), (200.0, 450.0, 720.0)]
    words = [
        (108.0, 620.0, 120.0, 680.0, "Entry"),
        (108.0, 500.0, 120.0, 580.0, "Yield"),
        (148.0, 620.0, 160.0, 660.0, "R1"),
        (148.0, 500.0, 160.0, 540.0, "95%"),
        (173.0, 620.0, 185.0, 660.0, "R2"),
        (173.0, 500.0, 185.0, 540.0, "88%"),
    ]
    rt = _extract_affine_rotated_tables(4, fake_dict, words, [], v_rules, [], 600.0, 800.0)
    assert len(rt) == 1
    assert rt[0].source_backend.endswith("_rotated")
    assert rt[0].rows[0] == ["Entry", "Yield"]

    # Chromatic heading grammar: colored regular-weight heading learned, ACCESS badge ignored
    class _FakeBlk:
        def __init__(self, text: str, font: str, size: float, bold: bool, color: int, y0: float) -> None:
            self.text = text
            self.dom_font = font
            self.dom_size = size
            self.is_bold = bold
            self.is_italic = False
            self.lines = [object()]
            self.bbox = (40.0, y0, 300.0, y0 + 14.0)
            self.metadata = {"raw_spans": [{"text": text, "color": color}]}

    pass1 = [
        (
            0,
            612.0,
            792.0,
            [
                _FakeBlk("ACCESS", "Arial", 10.0, False, 0x0044AA, 80.0),
                _FakeBlk("Introduction", "Times", 10.0, False, 0x0044AA, 200.0),
                _FakeBlk("This is a long body paragraph with black ink across more than forty characters.", "Times", 10.0, False, 0x000000, 240.0),
            ],
            [],
            False,
        )
    ]
    learned = learn_document_heading_styles(pass1, 10.0, "Times")
    assert learned.get(("Times", 10.0, False)) == 2
    assert ("Arial", 10.0, False) not in learned


def test_polish_compact_closed_tall_outer_box_wide_shade_and_axis_ticks() -> None:
    # 1. Compact 3-rule closed-bottom booktabs (height = 35pt <= 50pt) NOT treated as open-bottom
    h_rules = [(40.0, 200.0, 400.0), (40.0, 218.0, 400.0), (40.0, 235.0, 400.0)]
    words = [
        (50.0, 204.0, 100.0, 214.0, "Sample"),
        (220.0, 204.0, 280.0, 214.0, "Ea (kJ/mol)"),
        (50.0, 221.0, 90.0, 231.0, "S-1"),
        (230.0, 221.0, 260.0, 231.0, "42.5"),
        (50.0, 255.0, 200.0, 265.0, "Following prose should not be swallowed."),
    ]
    bt = _solve_rule_banded_booktabs_tables(1, words, h_rules, {}, 600.0, 800.0, [])
    assert len(bt) == 1 and len(bt[0].rows) == 2

    # 2. Tall 3-rule booktabs with 350pt gap between midrule and bottomrule
    tall_h = [(40.0, 100.0, 400.0), (40.0, 120.0, 400.0), (40.0, 470.0, 400.0)]
    tall_ws = [
        (50.0, 104.0, 100.0, 114.0, "Entry"),
        (220.0, 104.0, 270.0, 114.0, "Value"),
        (50.0, 130.0, 70.0, 140.0, "E1"),
        (225.0, 130.0, 255.0, 140.0, "10.1"),
        (50.0, 450.0, 70.0, 460.0, "E2"),
        (225.0, 450.0, 255.0, 460.0, "20.2"),
    ]
    tall_bt = _solve_rule_banded_booktabs_tables(2, tall_ws, tall_h, {}, 600.0, 800.0, [])
    assert len(tall_bt) == 1 and len(tall_bt[0].rows) == 3

    # 3. Outer-box frame (2 H-rules + 2 V-rules) delegates to 1D-DP solver
    oh = [(40.0, 100.0, 400.0), (40.0, 200.0, 400.0)]
    ov = [(40.0, 100.0, 200.0), (400.0, 100.0, 200.0)]
    ows = [
        (60.0, 110.0, 110.0, 120.0, "Param"),
        (240.0, 110.0, 290.0, 120.0, "Score"),
        (60.0, 140.0, 90.0, 150.0, "P1"),
        (245.0, 140.0, 275.0, 150.0, "0.95"),
        (60.0, 170.0, 90.0, 180.0, "P2"),
        (245.0, 170.0, 275.0, 180.0, "0.91"),
    ]
    otbls = _solve_planar_grid_tables(3, ows, oh, ov, 600.0, 800.0)
    assert len(otbls) == 1 and otbls[0].source_backend == "apex_outer_box" and len(otbls[0].rows) == 3

    # 4. Wide shaded rect (>= 0.35 * p_width) subdivided into multiple columns
    wsh = [(40.0, 100.0, 360.0, 118.0), (360.0, 100.0, 500.0, 118.0)]
    wws = [
        (50.0, 104.0, 90.0, 114.0, "Entry"),
        (200.0, 104.0, 260.0, 114.0, "Polymer"),
        (380.0, 104.0, 440.0, 114.0, "Yield"),
        (50.0, 126.0, 70.0, 136.0, "1"),
        (200.0, 126.0, 250.0, 136.0, "Poly-A"),
        (390.0, 126.0, 420.0, 136.0, "94%"),
    ]
    wtbls = _solve_shaded_tables_apex(9, wws, [], wsh, 600.0, 800.0)
    assert len(wtbls) == 1 and len(wtbls[0].rows[0]) == 3

    # 5. Tiny 2x2 axis-tick rejection
    assert is_plausible_table([["1.4 1.2 1 0.8 0.6 0.4", "Fe0 Fe3+"], ["-0.2", ""]]) is False


def test_pure_geometry_gap_fixes_and_ranking() -> None:
    from superextract.graph.fusion import _table_rank_key
    from superextract.graph.model import TableNode
    from superextract.layout.apex_table_engine import (
        _rescue_borderless_caption_tables,
        _solve_planar_grid_tables,
        _solve_shaded_tables_apex,
    )
    from superextract.layout.tables import is_plausible_table

    # 1. apex_outer_box rejects FIGURE 1 / height < 42pt / 2-row caption box
    fh = [(60.0, 220.0, 520.0), (60.0, 265.0, 520.0)]
    fv = [(60.0, 220.0, 265.0), (520.0, 220.0, 265.0)]
    fws = [
        (65.0, 226.0, 110.0, 236.0, "FIGURE"),
        (114.0, 226.0, 122.0, 236.0, "1"),
        (65.0, 242.0, 130.0, 252.0, "Graphical"),
        (200.0, 242.0, 260.0, 252.0, "overview"),
    ]
    assert _solve_planar_grid_tables(2, fws, fh, fv, 600.0, 800.0) == []

    # 2. apex_tessellation does not absorb left-column prose when table rules start at tx0
    rsh = [(315.0, 130.0, 420.0, 150.0), (420.0, 130.0, 555.0, 150.0)]
    rhr = [(315.0, 130.0, 555.0), (315.0, 150.0, 555.0), (315.0, 220.0, 555.0)]
    rws = [
        # Left column running prose that must NOT be absorbed
        (50.0, 135.0, 120.0, 145.0, "unresolved"),
        (125.0, 135.0, 180.0, 145.0, "problem"),
        (185.0, 135.0, 250.0, 145.0, "remains"),
        # Right column shaded table
        (320.0, 135.0, 360.0, 145.0, "Entry"),
        (430.0, 135.0, 470.0, 145.0, "Yield"),
        (320.0, 165.0, 330.0, 175.0, "1"),
        (430.0, 165.0, 460.0, 175.0, "92%"),
        (320.0, 190.0, 330.0, 200.0, "2"),
        (430.0, 190.0, 460.0, 200.0, "88%"),
    ]
    rtbls = _solve_shaded_tables_apex(2, rws, rhr, rsh, 600.0, 800.0)
    assert len(rtbls) == 1
    assert len(rtbls[0].rows[0]) == 2
    assert rtbls[0].bbox is not None and rtbls[0].bbox[0] >= 310.0

    # 3. apex_borderless ignores inline "Table 1 summarizes..." and skips captions near existing tables
    pdict = {
        "blocks": [
            {
                "type": 0,
                "bbox": (49.0, 500.0, 290.0, 515.0),
                "lines": [{"spans": [{"text": "Table 1 summarizes the tested formulations."}]}],
            },
            {
                "type": 0,
                "bbox": (49.0, 200.0, 290.0, 215.0),
                "lines": [{"spans": [{"text": "Table 2. Real caption near existing table."}]}],
            },
        ]
    }
    bws = [
        (50.0, 530.0, 120.0, 540.0, "Among"),
        (200.0, 530.0, 260.0, 540.0, "tested"),
        (50.0, 550.0, 120.0, 560.0, "Gaussian"),
        (200.0, 550.0, 260.0, 560.0, "black"),
        (50.0, 570.0, 120.0, 580.0, "Another"),
        (200.0, 570.0, 260.0, 580.0, "sentence"),
        (50.0, 230.0, 100.0, 240.0, "ColA"),
        (200.0, 230.0, 250.0, 240.0, "ColB"),
        (50.0, 250.0, 80.0, 260.0, "A1"),
        (200.0, 250.0, 230.0, 260.0, "10.0"),
        (50.0, 270.0, 80.0, 280.0, "A2"),
        (200.0, 270.0, 230.0, 280.0, "20.0"),
    ]
    assert _rescue_borderless_caption_tables(7, pdict, bws, 600.0, 800.0, [(49.0, 120.0, 290.0, 190.0)]) == []

    # 4. is_plausible_table accepts apex_planar tables with single-letter column headers 'n' and 'p'
    grid_np = [
        ["Third", "n", "NaOCl + EDTA", "NaOCl", "HOCl + EDTA", "HOCl", "Saline", "p"],
        ["Coronal", "23", "26.5 (6.8-51.3)", "27.0 (19.0-78.0)", "72.0 (39.8-97.5)", "5.0 (5.0-5.0)", "7.0 (5.0-10.5)", "0.218"],
        ["Middle", "23", "33.5 (20.3-65.5)", "73.0 (11.0-114.0)", "25.0 (14.0-40.5)", "15.0 (14.5-15.5)", "13.5 (9.3-17.8)", "0.619"],
    ]
    assert is_plausible_table(grid_np, source_backend="apex_planar", page_num=10, bbox=(36.0, 107.0, 576.0, 158.0), page_height=792.0)

    # 5. _table_rank_key ranks apex_planar above wrapped-row exploded pdfplumber-booktabs
    t_planar = TableNode(
        node_id="t1",
        page=4,
        rows=[["Species", "Loc", "Size", "Year"], ["S. pombe", "Intracellular", "25", "2020"], ["A. niger", "Extracellular", "40", "2021"]],
        source_backend="apex_planar",
        header_rows=1,
    )
    t_exploded = TableNode(
        node_id="t2",
        page=4,
        rows=[
            ["", "Loc", "", ""],
            ["S. pombe", "intra-", "25", "2020"],
            ["", "cellular", "", ""],
            ["A. niger", "extra-", "40", "2021"],
            ["", "cellular", "", ""],
            ["", "matrix", "", ""],
            ["", "notes", "", ""],
            ["", "more", "", ""],
            ["", "wrapped", "", ""],
            ["", "lines", "", ""],
        ],
        source_backend="pdfplumber-booktabs",
        header_rows=1,
    )
    assert _table_rank_key(t_planar) > _table_rank_key(t_exploded)


def test_planar_face_colspan_merge_and_empty_row_header_reinference() -> None:
    from superextract.graph.fusion import _compact_empty_rows_and_cols
    from superextract.graph.model import TableCellNode, TableNode
    from superextract.layout.apex_table_engine import _solve_planar_grid_tables

    # 1. Planar grid with colspan=3 merged header cell in row 0 (no vertical walls inside cols 1..3 in row 0)
    ys = [100.0, 120.0, 140.0, 160.0, 180.0]
    hr = [(40.0, y, 520.0) for y in ys]
    # Col boundaries at 40, 140, 260, 380, 520. Walls at 260 & 380 exist ONLY in rows 1..3 (y=120..180)
    vr = [
        (40.0, 100.0, 180.0),
        (140.0, 100.0, 180.0),
        (260.0, 120.0, 180.0),
        (380.0, 120.0, 180.0),
        (520.0, 100.0, 180.0),
    ]
    ws = [
        (50.0, 104.0, 110.0, 114.0, "Sample"),
        (210.0, 104.0, 260.0, 114.0, "Contact"),
        (265.0, 104.0, 310.0, 114.0, "stress"),
        (315.0, 104.0, 360.0, 114.0, "(MPa)"),
        (180.0, 124.0, 210.0, 134.0, "0°"),
        (300.0, 124.0, 330.0, 134.0, "30°"),
        (430.0, 124.0, 460.0, 134.0, "60°"),
        (50.0, 144.0, 90.0, 154.0, "S1"),
        (180.0, 144.0, 220.0, 154.0, "1.55"),
        (300.0, 144.0, 340.0, 154.0, "2.83"),
        (430.0, 144.0, 470.0, 154.0, "3.10"),
        (50.0, 164.0, 90.0, 174.0, "S2"),
        (180.0, 164.0, 220.0, 174.0, "1.38"),
        (300.0, 164.0, 340.0, 174.0, "2.72"),
        (430.0, 164.0, 470.0, 174.0, "2.95"),
    ]
    tbls = _solve_planar_grid_tables(5, ws, hr, vr, 600.0, 800.0)
    assert len(tbls) == 1
    t = tbls[0]
    assert t.header_rows == 2
    assert "Contact stress (MPa)" in t.rows[0][1]
    assert any("Contact stress (MPa)" in h and "0°" in h for h in t.col_headers)

    # 2. Empty leading row 0 dropped -> col_headers recomputed cleanly
    tn = TableNode(
        node_id="t_empty_lead",
        page=6,
        rows=[
            ["", "", ""],
            ["Entry", "Time (min)", "Yield (%)"],
            ["1", "360", "90"],
            ["2", "180", "75"],
        ],
        cells=[
            TableCellNode(row=1, col=0, text="Entry", is_header=True),
            TableCellNode(row=1, col=1, text="Time (min)", is_header=True),
            TableCellNode(row=1, col=2, text="Yield (%)", is_header=True),
        ],
        header_rows=1,
        col_headers=["", "", ""],
    )
    _compact_empty_rows_and_cols(tn)
    assert len(tn.rows) == 3
    assert tn.col_headers == ["Entry", "Time (min)", "Yield (%)"]
    assert all(c.is_header for c in tn.cells)
