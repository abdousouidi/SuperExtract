"""Unit tests for SuperExtract v3 (preset='ultra') lightweight & neuro-geometric subsystems."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

from superextract.graph.model import TableCellNode, TableNode
from superextract.ingest.pua_decoder import (
    build_document_pua_map,
    decode_pua_and_math_text,
    decode_table_with_symbol_spans,
)
from superextract.layout.heading_grammar import learn_document_heading_styles
from superextract.layout.light_gate import classify_page_table_regions, mupdf_low_memory_scope
from superextract.layout.tables import is_plausible_table
from superextract.layout.vector_grid_solver import (
    audit_table_geometric_defects,
    extract_shaded_tessellation_tables,
)


def test_cold_import_ultra_lazy() -> None:
    code = (
        "import sys; import superextract; "
        "import superextract.layout.light_gate; "
        "import superextract.layout.vector_grid_solver; "
        "import superextract.layout.heading_grammar; "
        "assert 'onnxruntime' not in sys.modules; "
        "assert 'pymupdf.layout' not in sys.modules; "
        "print('OK')"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert "OK" in proc.stdout


def test_light_gate_prose_vs_shaded_table_and_memory_scope() -> None:
    with mupdf_low_memory_scope(16 * 1024 * 1024):
        class _FakeBlk:
            def __init__(self, bbox: tuple[float, float, float, float], text: str) -> None:
                self.bbox = bbox
                self.text = text

        # Pure prose page -> []
        prose_regs = classify_page_table_regions(
            None,
            [_FakeBlk((40.0, 100.0, 560.0, 140.0), "This paragraph discusses battery capacity.")],
            [],
            [],
            [],
            612.0,
            792.0,
        )
        assert prose_regs == []

        # Shaded header band -> tight table region
        shaded = [
            (50.0, 200.0, 150.0, 215.0),
            (150.0, 200.0, 300.0, 215.0),
            (300.0, 200.0, 450.0, 215.0),
        ]
        regs = classify_page_table_regions(None, [], [], [], shaded, 612.0, 792.0)
        assert len(regs) == 1
        assert regs[0][0] <= 50.0 and regs[0][2] >= 450.0


def test_shaded_tessellation_tables_and_defect_auditor() -> None:
    shaded = [
        (50.0, 100.0, 140.0, 115.0),
        (140.0, 100.0, 340.0, 115.0),
        (50.0, 115.0, 140.0, 130.0),
        (140.0, 115.0, 240.0, 130.0),
        (240.0, 115.0, 340.0, 130.0),
    ]
    words = [
        (55.0, 102.0, 95.0, 112.0, "Sample"),
        (190.0, 102.0, 280.0, 112.0, "Performance"),
        (155.0, 117.0, 220.0, 127.0, "IEC (mmol g-1)"),
        (255.0, 117.0, 320.0, 127.0, "Yield (%)"),
        (55.0, 135.0, 100.0, 145.0, "M-1"),
        (170.0, 135.0, 200.0, 145.0, "1.82"),
        (270.0, 135.0, 300.0, 145.0, "94.5"),
        (55.0, 150.0, 100.0, 160.0, "M-2"),
        (170.0, 150.0, 200.0, 160.0, "2.15"),
        (270.0, 150.0, 300.0, 160.0, "96.1"),
    ]
    tbls = extract_shaded_tessellation_tables(None, 4, words, [], shaded, 612.0, 792.0)
    assert len(tbls) == 1
    t = tbls[0]
    assert t.source_backend == "vector_tessellation"
    assert len(t.rows) == 4
    assert len(t.rows[0]) == 3
    assert any(c.colspan == 2 for c in t.cells)

    # Defect auditor: reject display equation & midword sliced prose, flag shattered parens
    eq_tbl = TableNode(
        node_id="eq",
        page=3,
        rows=[["= 1/( R sh d )", "(1)"], ["y = mx + b", "(2)"]],
        bbox=(50.0, 100.0, 500.0, 150.0),
    )
    assert audit_table_geometric_defects(eq_tbl, [])["reject"] is True

    sliced_tbl = TableNode(
        node_id="sl",
        page=12,
        rows=[["Accordi", "ng to the"], ["equ", "ations in Fig."]],
        bbox=(50.0, 100.0, 500.0, 150.0),
    )
    fake_words = [(55.0, 105.0, 95.0, 115.0, "According"), (55.0, 120.0, 95.0, 130.0, "equations")]
    aud = audit_table_geometric_defects(sliced_tbl, fake_words)
    assert aud["reject"] is True
    assert aud["reject_reason"] == "midword_sliced_prose"


def test_heading_grammar_and_layer4_symbol_mu_decoder() -> None:
    class _FakeBlk:
        def __init__(self, text: str, font: str, size: float, bold: bool, y0: float) -> None:
            self.text = text
            self.dom_font = font
            self.dom_size = size
            self.is_bold = bold
            self.is_italic = False
            self.lines = [object()]
            self.bbox = (40.0, y0, 300.0, y0 + 14.0)
            self.metadata = {}

    pass1 = [
        (
            0,
            612.0,
            792.0,
            [
                _FakeBlk("1. Introduction", "TimesNewRoman", 10.0, True, 200.0),
                _FakeBlk("2.1. Sample Preparation", "TimesNewRoman", 10.0, True, 400.0),
                _FakeBlk("Regular body text.", "TimesNewRoman", 10.0, False, 450.0),
            ],
            [],
            False,
        )
    ]
    learned = learn_document_heading_styles(pass1, 10.0, "TimesNewRoman")
    assert learned[("TimesNewRoman", 10.0, True)] in {2, 3}

    # Layer 4: minority symbol font 'm' before 'A)' -> 'µ', while body font 'mA' stays 'mA'
    fake_dicts = [
        {
            "blocks": [
                {
                    "type": 0,
                    "lines": [
                        {
                            "spans": [
                                {"font": "AAAAAA+AdvOT999", "text": "The device delivered 120 mA and 50 mg across 200 words of prose " * 5},
                                {"font": "BBBBBB+AdvPS3F4C13", "text": "m"},
                                {"font": "AAAAAA+AdvOT999", "text": "A)"},
                            ]
                        }
                    ],
                }
            ]
        }
    ]
    pmap = build_document_pua_map(None, page_dicts=fake_dicts)
    assert pmap.get(("AdvPS3F4C13", "m")) == "µ"
    assert decode_pua_and_math_text("m", "BBBBBB+AdvPS3F4C13", pmap) == "µ"
    assert decode_pua_and_math_text("mA", "AAAAAA+AdvOT999", pmap) == "mA"
    assert decode_pua_and_math_text("mA", "", pmap) == "mA"


def test_refinements_bottom_rule_symbol_table_bullets_and_hygiene() -> None:
    # 1. Shaded tessellation stops at bottom horizontal rule (no prose spillover)
    shaded = [
        (50.0, 100.0, 180.0, 115.0),
        (180.0, 100.0, 350.0, 115.0),
    ]
    h_rules = [(50.0, 165.0, 350.0)]
    words = [
        (55.0, 102.0, 110.0, 112.0, "Sample"),
        (200.0, 102.0, 260.0, 112.0, "Output"),
        (55.0, 130.0, 100.0, 140.0, "Ink-A"),
        (200.0, 130.0, 240.0, 140.0, "1.47"),
        (55.0, 150.0, 100.0, 160.0, "Ink-B"),
        (200.0, 150.0, 240.0, 160.0, "2.10"),
        (55.0, 175.0, 150.0, 185.0, "ASSOCIATED"),
        (155.0, 175.0, 240.0, 185.0, "CONTENT"),
    ]
    tbls = extract_shaded_tessellation_tables(None, 11, words, h_rules, shaded, 600.0, 800.0)
    assert len(tbls) == 1
    assert len(tbls[0].rows) == 3
    assert all("ASSOCIATED" not in " ".join(r) for r in tbls[0].rows)

    # 2. Table-level symbol span decoding: Ip (mA) -> Ip (µA) ONLY when backed by symbol font span
    tbl = TableNode(
        node_id="p21_t0",
        page=21,
        rows=[["Sample", "Ip (mA)", "I_body (mA)"], ["S1", "69.8", "12.0"]],
        col_headers=["Sample", "Ip (mA)", "I_body (mA)"],
        bbox=(40.0, 100.0, 400.0, 200.0),
        cells=[
            TableCellNode(row=0, col=0, text="Sample", bbox=(45.0, 102.0, 95.0, 115.0), is_header=True),
            TableCellNode(row=0, col=1, text="Ip (mA)", bbox=(150.0, 102.0, 210.0, 115.0), is_header=True),
            TableCellNode(row=0, col=2, text="I_body (mA)", bbox=(250.0, 102.0, 330.0, 115.0), is_header=True),
        ],
    )
    pdict_tbl = {
        "blocks": [
            {
                "type": 0,
                "lines": [
                    {
                        "spans": [
                            {"font": "AAAAAA+AdvOT999", "text": "Ip (", "bbox": (150.0, 102.0, 165.0, 115.0)},
                            {"font": "BBBBBB+AdvPS3F4C13", "text": "m", "bbox": (165.0, 102.0, 173.0, 115.0)},
                            {"font": "AAAAAA+AdvOT999", "text": "A) ", "bbox": (173.0, 102.0, 185.0, 115.0)},
                            {"font": "AAAAAA+AdvOT999", "text": "I_body (mA)", "bbox": (250.0, 102.0, 330.0, 115.0)},
                        ]
                    }
                ],
            }
        ]
    }
    decode_table_with_symbol_spans(tbl, pdict_tbl, {("AdvPS3F4C13", "m"): "µ"})
    assert tbl.rows[0][1] == "Ip (µA)"
    assert tbl.rows[0][2] == "I_body (mA)"
    assert tbl.col_headers[1] == "Ip (µA)"

    # 3. Decorative bullets & Roman numerals in heading grammar
    class _FakeBlk:
        def __init__(self, text: str, font: str, size: float, bold: bool, y0: float) -> None:
            self.text = text
            self.dom_font = font
            self.dom_size = size
            self.is_bold = bold
            self.is_italic = False
            self.lines = [object()]
            self.bbox = (40.0, y0, 300.0, y0 + 14.0)
            self.metadata = {}

    pass1 = [
        (
            0,
            612.0,
            792.0,
            [
                _FakeBlk("■ INTRODUCTION", "Arial", 11.0, True, 200.0),
                _FakeBlk("II. EXPERIMENTAL SECTION", "Arial", 11.0, True, 350.0),
            ],
            [],
            False,
        )
    ]
    learned = learn_document_heading_styles(pass1, 9.5, "TimesNewRoman")
    assert learned.get(("Arial", 11.0, True)) == 2

    # 4. Reject alternating 2-col plot ticks and DOI+page-counter footers, keep valid numeric matrices
    assert is_plausible_table([["0", ""], ["", "280-10"], ["-10", ""], ["", "280-12"], ["-20", ""], ["-25", ""]]) is False
    assert is_plausible_table([["CaCO3).", "", ""], ["https://doi.org/10.1371/journal.pone.0351943.g005", "", ""], ["PLOS One | https://doi.org/10.1371/journal.pone.0351943", "June 25, 2026", "9 / 16"]]) is False
    assert is_plausible_table([["1.0", "2.0", "3.0"], ["4.0", "5.0", "6.0"], ["7.0", "8.0", "9.0"]]) is True
