"""Real ``pdflatex`` Corrupted-CMap (``/ToUnicode``) PDF stress corpus generator (C1-C5).

Compiles genuine LaTeX manuscripts with ``pdflatex`` and surgically patches
selected font ``/ToUnicode`` CMap streams so the extracted PDF text layer emits
corrupted signs, exponents, digits, or dropped decimal points while the rendered
vector glyph outlines on the PDF page still display the true scientific numbers.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import shutil
import sys
import tempfile
from typing import Any, Callable

import pymupdf

_REPO_ROOT = str(Path(__file__).resolve().parent.parent)
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from benchmarks.pdflatex_corpus import compile_pdflatex  # noqa: E402

_BFRANGE_BLOCK_RE = re.compile(
    r"(\d+)\s+beginbfrange\s+(.*?)\s+endbfrange",
    re.DOTALL,
)
_BFCHAR_BLOCK_RE = re.compile(
    r"(\d+)\s+beginbfchar\s+(.*?)\s+endbfchar",
    re.DOTALL,
)
_BFRANGE_LINE_RE = re.compile(r"<([0-9A-Fa-f]+)>\s+<([0-9A-Fa-f]+)>\s+<([0-9A-Fa-f]+)>")
_BFCHAR_LINE_RE = re.compile(r"<([0-9A-Fa-f]+)>\s+<([0-9A-Fa-f]+)>")


def _format_hex(val: int, width: int) -> str:
    return f"{val:0{width}X}"


def _patch_cmap_stream_text(cmap_text: str, replacements: dict[str, str]) -> str:
    """Apply Unicode destination remappings across both ``beginbfrange`` and ``beginbfchar``."""
    norm_map = {k.upper().zfill(4): v.upper().zfill(4) for k, v in replacements.items()}
    extra_bfchars: list[tuple[str, str]] = []

    def _rewrite_bfrange(match: re.Match[str]) -> str:
        body = match.group(2)
        kept_ranges: list[tuple[str, str, str]] = []
        for rm in _BFRANGE_LINE_RE.finditer(body):
            s_hex, e_hex, d_hex = rm.group(1), rm.group(2), rm.group(3)
            s_w, d_w = len(s_hex), len(d_hex)
            if d_w != 4:
                kept_ranges.append((s_hex, e_hex, d_hex))
                continue
            s_val = int(s_hex, 16)
            e_val = int(e_hex, 16)
            d_val = int(d_hex, 16)
            span = e_val - s_val
            if span < 0:
                kept_ranges.append((s_hex, e_hex, d_hex))
                continue

            cur_start = s_val
            for offset in range(span + 1):
                dst_hex = _format_hex(d_val + offset, 4)
                if dst_hex in norm_map:
                    src_code = s_val + offset
                    if src_code > cur_start:
                        kept_ranges.append(
                            (
                                _format_hex(cur_start, s_w),
                                _format_hex(src_code - 1, s_w),
                                _format_hex(d_val + (cur_start - s_val), 4),
                            )
                        )
                    extra_bfchars.append((_format_hex(src_code, s_w), norm_map[dst_hex]))
                    cur_start = src_code + 1
            if cur_start <= e_val:
                kept_ranges.append(
                    (
                        _format_hex(cur_start, s_w),
                        _format_hex(e_val, s_w),
                        _format_hex(d_val + (cur_start - s_val), 4),
                    )
                )

        if not kept_ranges:
            return ""
        chunks: list[str] = []
        for i in range(0, len(kept_ranges), 95):
            sub = kept_ranges[i : i + 95]
            lines = "\n".join(f"<{a}> <{b}> <{c}>" for a, b, c in sub)
            chunks.append(f"{len(sub)} beginbfrange\n{lines}\nendbfrange")
        return "\n".join(chunks)

    patched = _BFRANGE_BLOCK_RE.sub(_rewrite_bfrange, cmap_text)

    existing_bfchars: list[tuple[str, str]] = []

    def _rewrite_bfchar(match: re.Match[str]) -> str:
        body = match.group(2)
        for cm in _BFCHAR_LINE_RE.finditer(body):
            c_hex, u_hex = cm.group(1), cm.group(2)
            u_up = u_hex.upper()
            if len(u_up) == 4 and u_up in norm_map:
                existing_bfchars.append((c_hex.upper(), norm_map[u_up]))
            else:
                existing_bfchars.append((c_hex.upper(), u_up))
        return "__BFCHAR_PLACEHOLDER__"

    placeholder_seen = False
    out_parts: list[str] = []
    last_end = 0
    for bm in _BFCHAR_BLOCK_RE.finditer(patched):
        out_parts.append(patched[last_end : bm.start()])
        _rewrite_bfchar(bm)
        if not placeholder_seen:
            out_parts.append("__BFCHAR_PLACEHOLDER__")
            placeholder_seen = True
        last_end = bm.end()
    out_parts.append(patched[last_end:])
    combined_text = "".join(out_parts)

    all_bfchars = existing_bfchars + extra_bfchars
    bf_blocks: list[str] = []
    for i in range(0, len(all_bfchars), 95):
        sub = all_bfchars[i : i + 95]
        lines = "\n".join(f"<{a}> <{b}>" for a, b in sub)
        bf_blocks.append(f"{len(sub)} beginbfchar\n{lines}\nendbfchar")
    rendered_bf = "\n".join(bf_blocks)

    if placeholder_seen:
        return combined_text.replace("__BFCHAR_PLACEHOLDER__", rendered_bf, 1)
    if rendered_bf:
        return combined_text.replace("endcmap", f"{rendered_bf}\nendcmap", 1)
    return combined_text


def patch_pdf_tounicode(
    pdf_path: str | Path,
    replacements: dict[str, str],
    *,
    font_filter: Callable[[str], bool] | None = None,
) -> int:
    """Patch matching font ``/ToUnicode`` CMaps inside ``pdf_path`` in-place and return patch count."""
    target = Path(pdf_path)
    doc = pymupdf.open(str(target))
    patched_streams = 0
    seen_tounicode: set[int] = set()
    try:
        for xref in range(1, doc.xref_length()):
            obj = doc.xref_object(xref)
            if "/ToUnicode" not in obj:
                continue
            m_tu = re.search(r"/ToUnicode\s+(\d+)\s+0\s+R", obj)
            if not m_tu:
                continue
            tu_xref = int(m_tu.group(1))
            if tu_xref in seen_tounicode:
                continue
            m_bf = re.search(r"/BaseFont\s+/([^\s/]+)", obj)
            base_font = m_bf.group(1) if m_bf else ""
            if font_filter is not None and not font_filter(base_font):
                continue

            raw_stream = doc.xref_stream(tu_xref)
            if not raw_stream:
                continue
            raw_text = raw_stream.decode("latin1", errors="replace")
            new_text = _patch_cmap_stream_text(raw_text, replacements)
            if new_text != raw_text:
                doc.update_stream(tu_xref, new_text.encode("latin1"))
                seen_tounicode.add(tu_xref)
                patched_streams += 1

        with tempfile.NamedTemporaryFile(
            prefix="cmap_patched_",
            suffix=".pdf",
            dir=str(target.parent),
            delete=False,
        ) as tmp:
            tmp_path = Path(tmp.name)
        doc.save(str(tmp_path))
    finally:
        doc.close()

    shutil.move(str(tmp_path), str(target))
    return patched_streams


def _build_specs() -> list[dict[str, Any]]:
    return [
        {
            "doc_id": "C1_cmap_sign_flip",
            "title": "Cryogenic Enthalpy and Freezing-Point Shift with Math Minus Sign Flip",
            "corruption_kind": "sign_flip",
            "replacements": {"2212": "002B"},
            "font_substrings": ("CMSY",),
            "expected_corrupted_substrings": ["+42.8", "+36.5", "+49.1", "+18.5"],
            "expected_clean_substrings": ["385", "96.4"],
            "true_quantities": [
                {"value": -42.8, "unit": "kJ/mol"},
                {"value": -18.5, "unit": "°C"},
                {"value": -42.8, "unit": "kJ/mol"},
                {"value": 385.0, "unit": "K"},
                {"value": 96.4, "unit": "%"},
                {"value": -36.5, "unit": "kJ/mol"},
                {"value": 410.0, "unit": "K"},
                {"value": 91.2, "unit": "%"},
                {"value": -49.1, "unit": "kJ/mol"},
                {"value": 360.0, "unit": "K"},
                {"value": 94.8, "unit": "%"},
            ],
            "corrupted_targets": [
                {"true_value": -42.8, "corrupted_value": 42.8, "unit": "kJ/mol", "high_risk_auto": True},
                {"true_value": -18.5, "corrupted_value": 18.5, "unit": "°C", "high_risk_auto": True},
                {"true_value": -42.8, "corrupted_value": 42.8, "unit": "kJ/mol", "high_risk_auto": True},
                {"true_value": -36.5, "corrupted_value": 36.5, "unit": "kJ/mol", "high_risk_auto": True},
                {"true_value": -49.1, "corrupted_value": 49.1, "unit": "kJ/mol", "high_risk_auto": True},
            ],
            "clean_controls": [
                {"value": 385.0, "unit": "K"},
                {"value": 96.4, "unit": "%"},
                {"value": 410.0, "unit": "K"},
                {"value": 91.2, "unit": "%"},
                {"value": 360.0, "unit": "K"},
                {"value": 94.8, "unit": "%"},
            ],
            "tex": r"""
\documentclass[11pt]{article}
\usepackage[margin=0.8in]{geometry}
\usepackage[T1]{fontenc}
\usepackage{booktabs}
\usepackage{amsmath}
\usepackage{textcomp}
\pagestyle{empty}
\begin{document}

\section*{Cryogenic Enthalpy and Freezing-Point Shift in Oxide Catalysts}
\textbf{Authors:} Elena Vance, Marcus Chen

\section{Abstract}
Operando calorimetry measured that Pt1-CeO2 CO adsorption enthalpy reached $-42.8$~kJ/mol while coolant brine stabilized at $-18.5$~\textdegree C across repeated thermal cycles [1].

\section{Catalyst Calorimetry Summary}
Control runs confirmed reactant stability across oxidative pretreatment windows without catalyst sintering [2]. Table 1 summarizes the benchmark catalyst energetics alongside uncorrupted reactor temperature and selectivity controls.

\begin{table}[h]
\centering
\caption{Adsorption enthalpy and steady-state selectivity across catalyst supports.}
\begin{tabular}{lccc}
\toprule
Catalyst & Enthalpy (kJ/mol) & Temperature (K) & Selectivity (\%) \\
\midrule
Pt1-CeO2 & $-42.8$ & 385 & 96.4 \\
Pd1-Al2O3 & $-36.5$ & 410 & 91.2 \\
Rh1-ZrO2 & $-49.1$ & 360 & 94.8 \\
\bottomrule
\end{tabular}
\end{table}

\section*{References}
\noindent[1] M. Flytzani-Stephanopoulos, \emph{Acc. Chem. Res.} 52, 2750 (2019).\\
\noindent[2] B. Qiao et al., \emph{Nat. Chem.} 3, 634 (2011).

\end{document}
""",
        },
        {
            "doc_id": "C2_cmap_exponent_flip",
            "title": "Scientific E-Notation Exponent Sign Flip Across Helvet Tables and Prose",
            "corruption_kind": "exponent_flip",
            "replacements": {"002D": "002B"},
            "font_substrings": ("NimbusSan", "SFSS", "PHVR", "PHVB", "UHVR"),
            "expected_corrupted_substrings": ["3.4e+5", "1.5e+3", "2.8e+6", "6.4e+4"],
            "expected_clean_substrings": ["300 K", "12.5 W/mK"],
            "true_quantities": [
                {"value": 3.4e-5, "unit": "K⁻¹"},
                {"value": 300.0, "unit": "K"},
                {"value": 12.5, "unit": "W/mK"},
                {"value": 1.5e-3, "unit": "m"},
                {"value": 3.4e-5, "unit": "K⁻¹"},
                {"value": 2.8e-6, "unit": "S/m"},
                {"value": 6.4e-4, "unit": "Ω"},
            ],
            "corrupted_targets": [
                {"true_value": 3.4e-5, "corrupted_value": 3.4e5, "unit": "K⁻¹", "high_risk_auto": True},
                {"true_value": 1.5e-3, "corrupted_value": 1.5e3, "unit": "m", "high_risk_auto": True},
                {"true_value": 3.4e-5, "corrupted_value": 3.4e5, "unit": "K⁻¹", "high_risk_auto": True},
                {"true_value": 2.8e-6, "corrupted_value": 2.8e6, "unit": "S/m", "high_risk_auto": True},
                {"true_value": 6.4e-4, "corrupted_value": 6.4e4, "unit": "Ω", "high_risk_auto": True},
            ],
            "clean_controls": [
                {"value": 300.0, "unit": "K"},
                {"value": 12.5, "unit": "W/mK"},
            ],
            "tex": r"""
\documentclass[11pt]{article}
\usepackage[margin=0.8in]{geometry}
\usepackage[T1]{fontenc}
\usepackage{helvet}
\usepackage{booktabs}
\pagestyle{empty}
\begin{document}

\section*{Dilatometry and Cryogenic Transport Coefficients Under Exponent Sign Inversion}
\textbf{Authors:} Claire Dubois, Hans-Peter Richter

\section{Abstract}
Interferometric dilatometry recorded a thermal expansion coefficient of \textsf{3.4e-5}~$\mathrm{K}^{-1}$ at calibration stage temperature of 300~K and reference conductivity of 12.5~W/mK [1].

\section{Transport Benchmarks}
\textsf{1.5e-3}~m optical standoff was verified against trace impedance standards across inert chambers [2].

\begin{table}[h]
\centering
\caption{Measured transport coefficients for alloy standards.}
\begin{tabular}{lc}
\toprule
Alloy & Coefficient \\
\midrule
Zerodur & \textsf{3.4e-5}~$\mathrm{K}^{-1}$ \\
Invar & \textsf{2.8e-6}~S/m \\
Manganin & \textsf{6.4e-4}~$\Omega$ \\
\bottomrule
\end{tabular}
\end{table}

\section*{References}
\noindent[1] BIPM, \emph{SI Brochure}, 9th ed. (2019).\\
\noindent[2] NIST SP 330 (2022).

\end{document}
""",
        },
        {
            "doc_id": "C3_cmap_digit_swap",
            "title": "Silent Digit Swap (5 to 8) via Patched ToUnicode Range",
            "corruption_kind": "digit_swap",
            "replacements": {"0035": "0038"},
            "font_substrings": ("NimbusSan", "SFSS", "PHVR", "PHVB", "UHVR"),
            "expected_corrupted_substrings": ["12.8(3)", "388.0", "30.8", "64.8"],
            "expected_clean_substrings": ["398.0", "148.0", "300 K"],
            "true_quantities": [
                {"value": 12.5, "unit": "W/mK"},
                {"value": 300.0, "unit": "K"},
                {"value": 398.0, "unit": "W/mK"},
                {"value": 385.0, "unit": "W/mK"},
                {"value": 148.0, "unit": "W/mK"},
                {"value": 30.5, "unit": "W/mK"},
                {"value": 64.5, "unit": "W/mK"},
            ],
            "corrupted_targets": [
                {"true_value": 12.5, "corrupted_value": 12.8, "unit": "W/mK", "high_risk_auto": True},
                {"true_value": 385.0, "corrupted_value": 388.0, "unit": "W/mK", "high_risk_auto": False},
                {"true_value": 30.5, "corrupted_value": 30.8, "unit": "W/mK", "high_risk_auto": False},
                {"true_value": 64.5, "corrupted_value": 64.8, "unit": "W/mK", "high_risk_auto": False},
            ],
            "clean_controls": [
                {"value": 300.0, "unit": "K"},
                {"value": 398.0, "unit": "W/mK"},
                {"value": 148.0, "unit": "W/mK"},
            ],
            "tex": r"""
\documentclass[11pt]{article}
\usepackage[margin=0.8in]{geometry}
\usepackage[T1]{fontenc}
\usepackage{helvet}
\usepackage{booktabs}
\pagestyle{empty}
\begin{document}

\section*{Dielectric Thermal Conductivity Benchmarks with Digit Substitution}
\textbf{Authors:} Devon Brooks, Mei-Ling Zhou

\section{Abstract}
Thermal bridge measurements fixed SiC-NW thermal conductivity at \textsf{12.5(3) W/mK} at a chamber temperature of 300 K [1].

\section{Tabular Reference Comparison}
Baseline copper and silicon standards retained reference integrity across high-temperature annealing cycles [2].

\begin{table}[h]
\centering
\caption{Measured thermal conductivity across solids.}
\begin{tabular}{lc}
\toprule
Solid & Conductivity (W/mK) \\
\midrule
Cu-OFHC (300 K) & 398.0 \\
Cu-OFHC (500 K) & \textsf{385.0} \\
Si-Mono & 148.0 \\
Al2O3-99 & \textsf{30.5} \\
AlN-Cer & \textsf{64.5} \\
\bottomrule
\end{tabular}
\end{table}

\section*{References}
\noindent[1] D. G. Cahill et al., \emph{Appl. Phys. Rev.} 1, 011305 (2014).\\
\noindent[2] C. Kittel, \emph{Introduction to Solid State Physics}, 8th ed. (2004).

\end{document}
""",
        },
        {
            "doc_id": "C4_cmap_decimal_drop",
            "title": "Decimal Point Mapping Corruption in Dose and Concentration Values",
            "corruption_kind": "decimal_drop",
            "replacements": {"002E": "0020"},
            "font_substrings": ("NimbusSan", "SFSS", "PHVR", "PHVB", "UHVR"),
            "expected_corrupted_substrings": ["14 2 nM", "6 8 h", "2 5 mg/kg", "4 35 V"],
            "expected_clean_substrings": ["300 K", "50 mL"],
            "true_quantities": [
                {"value": 14.2, "unit": "nM"},
                {"value": 6.8, "unit": "h"},
                {"value": 300.0, "unit": "K"},
                {"value": 2.5, "unit": "mg/kg"},
                {"value": 50.0, "unit": "mL"},
                {"value": 4.35, "unit": "V"},
                {"value": 14.2, "unit": "nM"},
                {"value": 6.8, "unit": "h"},
                {"value": 2.5, "unit": "mg/kg"},
                {"value": 4.35, "unit": "V"},
            ],
            "corrupted_targets": [
                {"true_value": 14.2, "corrupted_value": 2.0, "unit": "nM", "high_risk_auto": False},
                {"true_value": 6.8, "corrupted_value": 8.0, "unit": "h", "high_risk_auto": False},
                {"true_value": 2.5, "corrupted_value": 5.0, "unit": "mg/kg", "high_risk_auto": False},
                {"true_value": 4.35, "corrupted_value": 35.0, "unit": "V", "high_risk_auto": False},
                {"true_value": 14.2, "corrupted_value": 2.0, "unit": "nM", "high_risk_auto": False},
                {"true_value": 6.8, "corrupted_value": 8.0, "unit": "h", "high_risk_auto": False},
                {"true_value": 2.5, "corrupted_value": 5.0, "unit": "mg/kg", "high_risk_auto": False},
                {"true_value": 4.35, "corrupted_value": 35.0, "unit": "V", "high_risk_auto": False},
            ],
            "clean_controls": [
                {"value": 300.0, "unit": "K"},
                {"value": 50.0, "unit": "mL"},
            ],
            "tex": r"""
\documentclass[11pt]{article}
\usepackage[margin=0.8in]{geometry}
\usepackage[T1]{fontenc}
\usepackage{helvet}
\usepackage{booktabs}
\pagestyle{empty}
\begin{document}

\section*{Pharmacokinetic Assay Values with Decimal Point Drop}
\textbf{Authors:} Priya Nair, Henrik Lindqvist

\section{Abstract}
Enzymatic screening confirmed that SXR-412 achieved an IC50 of \textsf{14.2 nM} alongside elimination half-life of \textsf{6.8 h} at a temperature of 300 K [1].

\section{Dosing and Electrochemical Stability}
Clinical dosing delivered \textsf{2.5 mg/kg} in buffer aliquots of 50 mL across parallel titration cells operating at \textsf{4.35 V} cutoff potential [2].

\begin{table}[h]
\centering
\caption{Assay parameters with decimal drop corruption targets.}
\begin{tabular}{lc}
\toprule
Parameter & Measurement \\
\midrule
Potency & \textsf{14.2 nM} \\
Half-life & \textsf{6.8 h} \\
Dose & \textsf{2.5 mg/kg} \\
Voltage & \textsf{4.35 V} \\
\bottomrule
\end{tabular}
\end{table}

\section*{References}
\noindent[1] J. Smith et al., \emph{J. Med. Chem.} 66, 4120 (2023).\\
\noindent[2] J. B. Goodenough and K. S. Park, \emph{J. Am. Chem. Soc.} 135, 1167 (2013).

\end{document}
""",
        },
        {
            "doc_id": "C5_cmap_digit_permutation",
            "title": "Multi-Digit Permutation Cipher Without Encoding Names",
            "corruption_kind": "digit_permutation",
            # A one-step rotation of every digit: 0->1, 1->2, ... 9->0.  No
            # /Differences names exist for CMR10, so the only way back is the
            # document-wide Rosetta stone of footer page numbers 1..10.
            "replacements": {
                "0030": "0031",
                "0031": "0032",
                "0032": "0033",
                "0033": "0034",
                "0034": "0035",
                "0035": "0036",
                "0036": "0037",
                "0037": "0038",
                "0038": "0039",
                "0039": "0030",
            },
            "font_substrings": ("CMR",),
            "expected_corrupted_substrings": [
                "53.9 kJ/mol",
                "411 K",
                "496 K",
                "23.6 W/mK",
                "259 W/mK",
                "7.9 h",
                "3.6 mg/kg",
                "25.3 nM",
                "1.46 V",
                "75.6 W/mK",
                "5.46 V",
            ],
            "expected_clean_substrings": ["kJ/mol", "W/mK", "mg/kg", "nM"],
            "true_quantities": [
                {"value": 42.8, "unit": "kJ/mol"},
                {"value": 300.0, "unit": "K"},
                {"value": 385.0, "unit": "K"},
                {"value": 96.4, "unit": "%"},
                {"value": 12.5, "unit": "W/mK"},
                {"value": 148.0, "unit": "W/mK"},
                {"value": 6.8, "unit": "h"},
                {"value": 2.5, "unit": "mg/kg"},
                {"value": 14.2, "unit": "nM"},
                {"value": 0.35, "unit": "V"},
                {"value": 64.5, "unit": "W/mK"},
                {"value": 4.35, "unit": "V"},
            ],
            "corrupted_targets": [
                {"true_value": 42.8, "corrupted_value": 53.9, "unit": "kJ/mol", "high_risk_auto": True},
                {"true_value": 300.0, "corrupted_value": 411.0, "unit": "K", "high_risk_auto": True},
                {"true_value": 385.0, "corrupted_value": 496.0, "unit": "K", "high_risk_auto": False},
                {"true_value": 96.4, "corrupted_value": 7.5, "unit": "%", "high_risk_auto": False},
                {"true_value": 12.5, "corrupted_value": 23.6, "unit": "W/mK", "high_risk_auto": False},
                {"true_value": 148.0, "corrupted_value": 259.0, "unit": "W/mK", "high_risk_auto": False},
                {"true_value": 6.8, "corrupted_value": 7.9, "unit": "h", "high_risk_auto": False},
                {"true_value": 2.5, "corrupted_value": 3.6, "unit": "mg/kg", "high_risk_auto": False},
                {"true_value": 14.2, "corrupted_value": 25.3, "unit": "nM", "high_risk_auto": False},
                {"true_value": 0.35, "corrupted_value": 1.46, "unit": "V", "high_risk_auto": False},
                {"true_value": 64.5, "corrupted_value": 75.6, "unit": "W/mK", "high_risk_auto": False},
                {"true_value": 4.35, "corrupted_value": 5.46, "unit": "V", "high_risk_auto": False},
            ],
            "clean_controls": [],
            "tex": r"""
\documentclass[10pt]{article}
\usepackage[margin=1in]{geometry}
\pagestyle{plain}
\begin{document}

\section*{Permutation-Ciphered Digit Streams in Thermal Transport Data}
\textbf{Authors:} Nadia Okafor, Tomas Lindqvist

\section*{Abstract}
Steady-state calorimetry placed the adsorption enthalpy of the oxide series at 42.8~kJ/mol at a bath temperature of 300~K.

\newpage
\section*{Reference Conductivity}
A sintered copper reference reached 385~K at a measured selectivity of 96.4~\%.

\newpage
\section*{Bridge Geometry}
The suspended microbridge returned 12.5~W/mK across the annealed window.
\begin{equation}
q = -k \nabla T
\end{equation}

\newpage
\section*{Monocrystal Standard}
The silicon monocrystal standard held 148~W/mK after the bake.

\newpage
\section*{Elimination Kinetics}
The elimination half-life settled at 6.8~h in the perfused bath.
\begin{equation}
C(t) = C_0 e^{-t/\tau}
\end{equation}

\newpage
\section*{Dose Response}
The tolerated dose was 2.5~mg/kg across both titration arms.

\newpage
\section*{Potency}
The inhibitor reached 14.2~nM under the standard buffer.
\begin{equation}
K_i = \frac{[E][I]}{[EI]}
\end{equation}

\newpage
\section*{Barrier Height}
The junction barrier measured 0.35~V at room temperature.

\newpage
\section*{Ceramic Composite}
The AlN composite reached 64.5~W/mK after sintering.

\newpage
\section*{Cell Voltage}
The cell held 4.35~V across the full stack.

\section*{References}
\noindent[1] D. G. Cahill et al., \emph{Appl. Phys. Rev.} 1, 011305 (2014).\\
\noindent[2] C. Kittel, \emph{Introduction to Solid State Physics}, 8th ed. (2004).

\end{document}
""",
        },
    ]


def generate_cmap_stress_corpus(out_dir: str | Path = "benchmarks/cmap_corpus") -> list[Path]:
    """Compile C1-C5 with ``pdflatex``, patch ``/ToUnicode`` CMaps, and verify corruption."""
    root = Path(out_dir)
    root.mkdir(parents=True, exist_ok=True)
    generated: list[Path] = []

    for spec in _build_specs():
        doc_id = spec["doc_id"]
        pdf_path = root / f"{doc_id}.pdf"
        tex_path = root / f"{doc_id}.tex"
        gt_path = root / f"{doc_id}.gt.json"

        compile_pdflatex(spec["tex"].strip() + "\n", pdf_path, tex_out=tex_path, runs=2)

        substrings = tuple(spec["font_substrings"])
        n_patched = patch_pdf_tounicode(
            pdf_path,
            spec["replacements"],
            font_filter=lambda bf, subs=substrings: any(s in bf for s in subs),
        )
        if n_patched <= 0:
            raise RuntimeError(f"{doc_id}: expected >=1 patched /ToUnicode font matching {substrings}")

        # Verify actual text-layer corruption while clean controls stay intact
        doc = pymupdf.open(str(pdf_path))
        try:
            full_text = "\n".join(page.get_text() for page in doc)
            n_pages = len(doc)
        finally:
            doc.close()

        norm_text = " ".join(full_text.split())
        for sub in spec["expected_corrupted_substrings"]:
            if sub not in norm_text:
                raise RuntimeError(
                    f"{doc_id}: expected corrupted text {sub!r} in extracted text, got: {norm_text!r}"
                )
        for clean_sub in spec["expected_clean_substrings"]:
            if clean_sub not in norm_text:
                raise RuntimeError(
                    f"{doc_id}: expected clean control {clean_sub!r} in extracted text, got: {norm_text!r}"
                )

        gt_payload = {
            "doc_id": doc_id,
            "title": spec["title"],
            "corruption_kind": spec["corruption_kind"],
            "page_count": n_pages,
            "patched_cmap_streams": n_patched,
            "true_quantities": spec["true_quantities"],
            "corrupted_targets": spec["corrupted_targets"],
            "clean_controls": spec["clean_controls"],
        }
        gt_path.write_text(json.dumps(gt_payload, indent=2, ensure_ascii=False), encoding="utf-8")
        generated.append(pdf_path)

    return generated


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate SuperExtract C1-C4 Corrupted-CMap corpus.")
    parser.add_argument("--out-dir", default="benchmarks/cmap_corpus")
    args = parser.parse_args()
    pdfs = generate_cmap_stress_corpus(args.out_dir)
    print(f"Generated {len(pdfs)} corrupted-CMap pdflatex PDFs in {args.out_dir}")
    for p in pdfs:
        print(f"  - {p}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
