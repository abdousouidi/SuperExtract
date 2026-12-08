"""Real ``pdflatex`` multi-domain scientific PDF corpus generator and AST harvester (L1-L6).

Compiles authentic LaTeX manuscripts using ``pdflatex`` (two passes inside a
``TemporaryDirectory`` so ``\\cite``, ``\\label``/``\\ref``, ``\\eqref``, and floats
settle cleanly) and harvests deterministic ground truth directly from the ``.tex``
AST without circular PDF-to-PDF parsing.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
from typing import Any

import pymupdf

_TEXBIN_PDFLATEX = Path("/Library/TeX/texbin/pdflatex")


def find_pdflatex() -> str | None:
    """Locate the ``pdflatex`` executable if installed."""
    found = shutil.which("pdflatex")
    if found:
        return found
    if _TEXBIN_PDFLATEX.is_file():
        return str(_TEXBIN_PDFLATEX)
    return None


def compile_pdflatex(
    tex_source: str,
    out_pdf: str | Path,
    *,
    tex_out: str | Path | None = None,
    runs: int = 2,
) -> int:
    """Compile ``tex_source`` via real ``pdflatex`` (``runs`` passes) and return page count."""
    pdflatex = find_pdflatex()
    if not pdflatex:
        raise RuntimeError(
            "pdflatex executable not found on PATH or at /Library/TeX/texbin/pdflatex"
        )

    pdf_dest = Path(out_pdf)
    pdf_dest.parent.mkdir(parents=True, exist_ok=True)
    if tex_out is not None:
        tex_dest = Path(tex_out)
        tex_dest.parent.mkdir(parents=True, exist_ok=True)
        tex_dest.write_text(tex_source, encoding="utf-8")

    with tempfile.TemporaryDirectory(prefix="superextract_pdflatex_") as tmpdir:
        tmp_path = Path(tmpdir)
        tex_file = tmp_path / "document.tex"
        tex_file.write_text(tex_source, encoding="utf-8")

        cmd = [
            pdflatex,
            "-interaction=nonstopmode",
            "-halt-on-error",
            "document.tex",
        ]
        for pass_idx in range(max(1, runs)):
            proc = subprocess.run(
                cmd,
                cwd=tmp_path,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=90,
                check=False,
            )
            if proc.returncode != 0:
                tail = "\n".join((proc.stdout or proc.stderr or "").splitlines()[-45:])
                raise RuntimeError(
                    f"pdflatex failed on pass {pass_idx + 1} (exit {proc.returncode}):\n{tail}"
                )

        compiled_pdf = tmp_path / "document.pdf"
        if not compiled_pdf.is_file():
            raise RuntimeError("pdflatex succeeded but document.pdf was not produced")
        shutil.copy2(compiled_pdf, pdf_dest)

    doc = pymupdf.open(str(pdf_dest))
    try:
        return len(doc)
    finally:
        doc.close()


# ---------------------------------------------------------------------------
# Brace-balanced LaTeX AST helpers and siunitx unit/value resolvers
# ---------------------------------------------------------------------------

_SUPERSCRIPT_MAP = str.maketrans("-+0123456789", "⁻⁺⁰¹²³⁴⁵⁶⁷⁸⁹")
_SUBSCRIPT_MAP = str.maketrans("0123456789", "₀₁₂₃₄₅₆₇₈₉")

_SIUNITX_MACRO_REPLACEMENTS: list[tuple[str, str]] = [
    (r"\watt\per\metre\per\kelvin", "W/mK"),
    (r"\watt\per\metre\kelvin", "W/mK"),
    (r"\watt\per\meter\per\kelvin", "W/mK"),
    (r"\watt\per\meter\kelvin", "W/mK"),
    (r"\metre\per\second\squared", "m/s²"),
    (r"\meter\per\second\squared", "m/s²"),
    (r"\metre\per\second", "m/s"),
    (r"\meter\per\second", "m/s"),
    (r"\kilo\joule\per\mole", "kJ/mol"),
    (r"\joule\per\mole", "J/mol"),
    (r"\gram\per\centi\metre\cubed", "g/cm³"),
    (r"\kilo\gram\per\metre\cubed", "kg/m³"),
    (r"\milli\litre\per\minute", "mL/min"),
    (r"\milli\liter\per\minute", "mL/min"),
    (r"\milli\gram\per\kilo\gram", "mg/kg"),
    (r"\milli\gram\per\litre", "mg/L"),
    (r"\micro\ohm\cdot\centi\metre", "µΩ·cm"),
    (r"\micro\ohm\cdot\centi\meter", "µΩ·cm"),
    (r"\milli\ampere\hour\per\gram", "mAh/g"),
    (r"\milli\ampere\per\square\centi\metre", "mA/cm²"),
    (r"\farad\per\gram", "F/g"),
    (r"\milli\volt\per\second", "mV/s"),
    (r"\square\metre", "m²"),
    (r"\square\meter", "m²"),
    (r"\metre\squared", "m²"),
    (r"\cubic\metre", "m³"),
    (r"\metre\cubed", "m³"),
    (r"\centi\metre\squared", "cm²"),
    (r"\centi\metre\cubed", "cm³"),
    (r"\femto", "f"),
    (r"\pico", "p"),
    (r"\nano", "n"),
    (r"\micro", "µ"),
    (r"\milli", "m"),
    (r"\centi", "c"),
    (r"\deci", "d"),
    (r"\kilo", "k"),
    (r"\mega", "M"),
    (r"\giga", "G"),
    (r"\tera", "T"),
    (r"\metre", "m"),
    (r"\meter", "m"),
    (r"\second", "s"),
    (r"\gram", "g"),
    (r"\ampere", "A"),
    (r"\volt", "V"),
    (r"\watt", "W"),
    (r"\joule", "J"),
    (r"\newton", "N"),
    (r"\pascal", "Pa"),
    (r"\hertz", "Hz"),
    (r"\ohm", "Ω"),
    (r"\siemens", "S"),
    (r"\farad", "F"),
    (r"\tesla", "T"),
    (r"\henry", "H"),
    (r"\coulomb", "C"),
    (r"\celsius", "°C"),
    (r"\degreeCelsius", "°C"),
    (r"\kelvin", "K"),
    (r"\mole", "mol"),
    (r"\litre", "L"),
    (r"\liter", "L"),
    (r"\angstrom", "Å"),
    (r"\percent", "%"),
    (r"\decibel", "dB"),
    (r"\electronvolt", "eV"),
    (r"\hour", "h"),
    (r"\minute", "min"),
    (r"\bar", "bar"),
    (r"\cdot", "·"),
    (r"\per", "/"),
    (r"\squared", "²"),
    (r"\cubed", "³"),
]


def resolve_siunitx_unit(raw_unit: str) -> str:
    """Resolve an ``siunitx`` unit expression (macros or dot-exponents) to canonical Unicode."""
    u = raw_unit.strip()
    if not u:
        return ""
    for macro, repl in _SIUNITX_MACRO_REPLACEMENTS:
        u = u.replace(macro, repl)

    u = re.sub(r"\^\{(-?\d+)\}", lambda m: m.group(1).translate(_SUPERSCRIPT_MAP), u)
    u = re.sub(r"\^(-?\d+)", lambda m: m.group(1).translate(_SUPERSCRIPT_MAP), u)
    u = u.replace("{", "").replace("}", "")
    u = re.sub(r"\s+", "", u)
    u = u.replace(".", "·") if "µΩ" in u or "J·kg" in u else u

    # Canonical composite reductions matching superextract.eval.metrics._canonicalize_unit
    u = (
        u.replace("W.m⁻¹.K⁻¹", "W/mK")
        .replace("W·m⁻¹·K⁻¹", "W/mK")
        .replace("Wm⁻¹K⁻¹", "W/mK")
        .replace("W/(m.K)", "W/mK")
        .replace("W/(m·K)", "W/mK")
        .replace("W/(mK)", "W/mK")
        .replace("m.s⁻²", "m/s²")
        .replace("m·s⁻²", "m/s²")
        .replace("ms⁻²", "m/s²")
        .replace("m.s⁻¹", "m/s")
        .replace("m·s⁻¹", "m/s")
        .replace("kJ.mol⁻¹", "kJ/mol")
        .replace("kJ·mol⁻¹", "kJ/mol")
        .replace("kJmol⁻¹", "kJ/mol")
        .replace("J.kg⁻¹.K⁻¹", "J/(kg·K)")
        .replace("J·kg⁻¹·K⁻¹", "J/(kg·K)")
        .replace("Jkg⁻¹K⁻¹", "J/(kg·K)")
        .replace("mAh.g⁻¹", "mAh/g")
        .replace("mAh·g⁻¹", "mAh/g")
        .replace("mAhg⁻¹", "mAh/g")
        .replace("F.g⁻¹", "F/g")
        .replace("F·g⁻¹", "F/g")
        .replace("Fg⁻¹", "F/g")
        .replace("mA.cm⁻²", "mA/cm²")
        .replace("mA·cm⁻²", "mA/cm²")
        .replace("mAcm⁻²", "mA/cm²")
        .replace("mV.s⁻¹", "mV/s")
        .replace("mV·s⁻¹", "mV/s")
        .replace("mVs⁻¹", "mV/s")
        .replace("mg.kg⁻¹", "mg/kg")
        .replace("mg·kg⁻¹", "mg/kg")
        .replace("mL.min⁻¹", "mL/min")
        .replace("mL·min⁻¹", "mL/min")
        .replace("µΩ.cm", "µΩ·cm")
        .replace("MW.m⁻².K⁻¹", "MW/(m²·K)")
        .replace("MW·m⁻²·K⁻¹", "MW/(m²·K)")
    )
    u = u.replace("μ", "µ").replace("Ω", "Ω")
    if u.startswith("u") and len(u) >= 2 and u[1] in {"m", "g", "L", "V", "A", "W", "F", "T", "M", "Ω", "s"}:
        if u != "us":
            u = "µ" + u[1:]
    return u


def _skip_ws(text: str, pos: int) -> int:
    while pos < len(text) and text[pos] in " \t\r\n":
        pos += 1
    return pos


def _extract_balanced(text: str, pos: int, open_ch: str = "{", close_ch: str = "}") -> tuple[str, int] | None:
    if pos >= len(text) or text[pos] != open_ch:
        return None
    depth = 0
    i = pos
    n = len(text)
    while i < n:
        ch = text[i]
        if ch == "\\" and i + 1 < n:
            i += 2
            continue
        if ch == open_ch:
            depth += 1
        elif ch == close_ch:
            depth -= 1
            if depth == 0:
                return text[pos + 1 : i], i + 1
        i += 1
    return None


def _read_opt_and_req_args(
    text: str,
    pos: int,
    n_req: int,
    *,
    allow_opt: bool = True,
) -> tuple[str | None, list[str], int] | None:
    cur = _skip_ws(text, pos)
    opt: str | None = None
    if allow_opt and cur < len(text) and text[cur] == "[":
        res = _extract_balanced(text, cur, "[", "]")
        if res is None:
            return None
        opt, cur = res
        cur = _skip_ws(text, cur)

    args: list[str] = []
    for _ in range(n_req):
        cur = _skip_ws(text, cur)
        res = _extract_balanced(text, cur, "{", "}")
        if res is None:
            return None
        arg, cur = res
        args.append(arg)
    return opt, args, cur


def _parse_si_value_expr(raw_expr: str) -> dict[str, Any]:
    s = raw_expr.strip().replace("{", "").replace("}", "")
    unc_match = re.match(
        r"^(?P<val>[-+]?\d+(?:[.,]\d+)?(?:[eE][-+]?\d+)?)\s*(?:\\pm|\+/-|\+-|±)\s*(?P<unc>\d+(?:[.,]\d+)?(?:[eE][-+]?\d+)?)$",
        s,
    )
    if unc_match:
        val_s = unc_match.group("val").replace(",", ".")
        unc_s = unc_match.group("unc").replace(",", ".")
        return {
            "value": float(val_s),
            "uncertainty": float(unc_s),
            "display": f"({val_s} ± {unc_s})",
        }

    sci_match = re.match(r"^(?P<mant>[-+]?\d+(?:\.\d+)?)[eE](?P<exp>[-+]?\d+)$", s)
    if sci_match:
        mant = sci_match.group("mant")
        exp_i = int(sci_match.group("exp"))
        sup_exp = str(exp_i).translate(_SUPERSCRIPT_MAP)
        return {
            "value": float(f"{mant}e{exp_i}"),
            "uncertainty": None,
            "display": f"{mant} × 10{sup_exp}",
        }

    cleaned = s.replace(",", "") if re.fullmatch(r"[-+]?\d{1,3}(?:,\d{3})+(?:\.\d+)?", s) else s
    return {
        "value": float(cleaned.replace(",", ".")),
        "uncertainty": None,
        "display": s,
    }


def _strip_tex_comments(tex: str) -> str:
    lines: list[str] = []
    for line in tex.splitlines():
        lines.append(re.sub(r"(?<!\\)%.*$", "", line))
    return "\n".join(lines)


def _parse_bibliography(tex_body: str) -> tuple[dict[str, str], list[dict[str, Any]], str]:
    """Parse ``\\begin{thebibliography}...\\end{thebibliography}`` into marker map & references."""
    m = re.search(
        r"\\begin\{thebibliography\}\{[^{}]*\}(?P<bib>[\s\S]*?)\\end\{thebibliography\}",
        tex_body,
    )
    if not m:
        return {}, [], tex_body

    bib_block = m.group("bib")
    entries: list[dict[str, Any]] = []
    cite_map: dict[str, str] = {}

    item_re = re.compile(r"\\bibitem\b")
    matches = list(item_re.finditer(bib_block))
    for idx, bm in enumerate(matches, start=1):
        parsed = _read_opt_and_req_args(bib_block, bm.end(), 1, allow_opt=True)
        if not parsed:
            continue
        opt_label, req_args, content_start = parsed
        key = req_args[0].strip()
        content_end = matches[idx].start() if idx < len(matches) else len(bib_block)
        raw_entry = bib_block[content_start:content_end].strip()
        clean_entry = _clean_simple_tex(raw_entry, strip_edges=True)
        marker = f"[{opt_label.strip()}]" if opt_label else f"[{idx}]"
        cite_map[key] = marker

        year_m = re.search(r"\b((?:19|20)\d{2})\b", clean_entry)
        doi_m = re.search(r"10\.\d{4,9}/[^\s,;]+", clean_entry)
        entries.append(
            {
                "ref_id": key,
                "marker": marker,
                "raw": clean_entry,
                "year": int(year_m.group(1)) if year_m else None,
                "doi": doi_m.group(0).rstrip(".") if doi_m else None,
            }
        )

    body_without_bib = tex_body[: m.start()] + tex_body[m.end() :]
    return cite_map, entries, body_without_bib


def _clean_simple_tex(text: str, *, strip_edges: bool = False) -> str:
    """Clean simple inline LaTeX styling commands (emph, textbf, href, url, escapes)."""
    s = text.replace("~", " ")
    s = s.replace(r"\%", "%").replace(r"\&", "&").replace(r"\_", "_")
    s = s.replace("---", "—").replace("--", "–")
    # Iteratively unwrap formatting macros
    for _ in range(4):
        s_new = re.sub(r"\\href\{[^{}]*\}\{([^{}]*)\}", r"\1", s)
        s_new = re.sub(
            r"\\(?:textbf|textit|emph|text|mathrm|url|negctrl|texttt)\{([^{}]*)\}",
            r"\1",
            s_new,
        )
        if s_new == s:
            break
        s = s_new
    # Inline math $...$ sub/superscripts
    def _math_sub(mm: re.Match[str]) -> str:
        inner = mm.group(1).strip()
        inner = inner.replace(r"\max", "max").replace(r"\min", "min")
        inner = re.sub(r"\^\{([^{}]+)\}", lambda x: x.group(1).translate(_SUPERSCRIPT_MAP), inner)
        inner = re.sub(r"\^([A-Za-z0-9+-])", lambda x: x.group(1).translate(_SUPERSCRIPT_MAP), inner)
        inner = re.sub(r"_\{([^{}]+)\}", lambda x: x.group(1).translate(_SUBSCRIPT_MAP), inner)
        inner = re.sub(r"_([A-Za-z0-9])", lambda x: x.group(1).translate(_SUBSCRIPT_MAP), inner)
        return inner.replace(r"\nabla", "∇").replace(r"\Delta", "Δ").replace(r"\cdot", "·")

    s = re.sub(r"\$([^$]+)\$", _math_sub, s)
    s = re.sub(r"\\(?:centering|noindent|par|hfill|hline)\b", " ", s)
    s = s.replace("{", "").replace("}", "")
    s = re.sub(r"\s+", " ", s)
    return s.strip() if strip_edges else s


_PROSE_ATTR_PATTERNS: list[re.Pattern[str]] = [
    re.compile(
        r"(?P<ent>[A-Z0-9][A-Za-z0-9_.\-]+(?:\s+[A-Za-z0-9_.\-]+){0,2})\s+"
        r"(?P<prop>thermal\s+conductivity|boundary\s+conductance|thermal\s+conductance|"
        r"specific\s+capacitance|pseudocapacitance|discharge\s+capacity|"
        r"current\s+density|scan\s+rate|half-life|elimination\s+half-life|"
        r"thermal\s+expansion\s+coefficient|electrical\s+resistivity|resistivity|"
        r"reaction\s+enthalpy|activation\s+energy|inference\s+latency|"
        r"memory\s+footprint|board\s+power|clock\s+frequency|core\s+clock\s+frequency|"
        r"flow\s+rate|volumetric\s+flow\s+rate|assay\s+volume|cutoff\s+potential|"
        r"operating\s+pressure|calibration\s+drift|reference\s+voltage|"
        r"standard\s+resistance|beam\s+offset|span\s+thickness|"
        r"IC50|eGFR|dose|drift|latency|bandwidth|temperature|pressure|thickness|"
        r"wavelength|voltage|resistance|capacity|potency)\s+"
        r"(?:was\s+measured\s+at|was\s+recorded\s+at|was\s+maintained\s+at|"
        r"was\s+maintained\s+across|spanned|averaged|stabilized\s+at|"
        r"peaked\s+at|settled\s+at|reached|measured|to|of|was|is)\s*$",
        re.IGNORECASE,
    ),
    re.compile(
        r"(?P<ent>[A-Z0-9][A-Za-z0-9_.\-]+(?:\s+[A-Za-z0-9_.\-]+){0,2})\s+"
        r"(?:exhibited|achieved|delivered|maintained|showed|operated\s+at|required|retained)\s+"
        r"(?:an?\s+)?(?P<prop>[A-Za-z][A-Za-z0-9_\-\s]{1,32}?)\s+(?:of|at)\s*$",
        re.IGNORECASE,
    ),
]

_STOP_ENTS = frozenset(
    {
        "the", "this", "that", "these", "those", "in", "at", "for", "with", "during",
        "while", "after", "under", "mean", "a", "an", "and", "or", "by", "from", "to",
        "of", "as", "on", "into", "over", "against",
        "cm", "m", "k", "g", "w", "h", "v", "mpa", "nm", "gb", "ms", "hz", "khz", "mhz", "ghz",
        "demonstrated", "confirmed", "showed", "reported", "measured", "observed",
        "maintained", "achieved", "exhibited", "delivered", "regulated", "operated",
        "applied", "sustained", "determined", "constraining", "reduced", "kernels",
        "electrodes", "retained", "upper", "peak", "physiological", "annual", "oral",
        "optical", "ambient", "reference", "sample", "electrical", "continuous", "stream",
    }
)


def _infer_prose_entity_property(
    prefix_text: str,
    active_entity: str,
    unit: str,
) -> tuple[str | None, str | None]:
    tail = prefix_text[-180:].strip()
    for sep in (". ", "; ", "\n"):
        idx = tail.rfind(sep)
        if idx != -1:
            tail = tail[idx + len(sep) :].strip()

    # Track sentence-local alphanumeric scientific entity ID (e.g., "Ir1-MgO", "SXR-412", "NMC-811")
    sent_ent = active_entity
    subj_m = re.search(
        r"\b(?=[A-Za-z0-9-]*\d)[A-Z][A-Za-z0-9]*-[A-Za-z0-9-]+\b",
        tail,
    )
    if subj_m:
        sent_ent = subj_m.group(0)

    for pat in _PROSE_ATTR_PATTERNS:
        m = pat.search(tail)
        if m:
            ent_words = [
                w
                for w in m.group("ent").split()
                if w.lower() not in _STOP_ENTS and not re.fullmatch(r"[\d.,()±×]+", w)
            ]
            prop = re.sub(r"\s+", " ", m.group("prop")).strip()
            if prop.lower().startswith(("a ", "an ", "the ")):
                prop = prop.split(" ", 1)[1]
            ent = " ".join(ent_words) if ent_words else sent_ent
            if ent and prop:
                return ent, prop

    # Clause-level fallback: "<prop> of/at <val>" with sentence subject or active_entity
    m_of = re.search(
        r"\b(?P<prop>thermal\s+conductivity|boundary\s+conductance|thermal\s+conductance|"
        r"specific\s+capacitance|pseudocapacitance|discharge\s+capacity|"
        r"current\s+density|scan\s+rate|elimination\s+half-life|half-life|"
        r"thermal\s+expansion\s+coefficient|electrical\s+resistivity|resistivity|"
        r"reaction\s+enthalpy|inference\s+latency|memory\s+footprint|board\s+power|"
        r"core\s+clock\s+frequency|clock\s+frequency|volumetric\s+flow\s+rate|flow\s+rate|"
        r"assay\s+volume|cutoff\s+potential|operating\s+pressure|calibration\s+drift|"
        r"reference\s+voltage|standard\s+resistance|beam\s+offset|span\s+thickness|"
        r"ionic\s+conductivity|temperature|pressure|drift|voltage|resistance|"
        r"selectivity|IC50|eGFR|dose)\s+"
        r"(?:of|at|near|across|from|to)\s*$",
        tail,
        re.IGNORECASE,
    )
    if m_of and sent_ent:
        return sent_ent, re.sub(r"\s+", " ", m_of.group("prop")).strip()

    dim_props = {
        "°C": "temperature",
        "K": "temperature",
        "MPa": "pressure",
        "GHz": "clock frequency",
        "V": "voltage",
        "Ω": "resistance",
        "h": "duration",
        "%": "selectivity",
    }
    if unit in dim_props and sent_ent:
        return sent_ent, dim_props[unit]
    return None, None


def _expand_inline_latex(
    raw_tex: str,
    *,
    cite_map: dict[str, str],
    label_map: dict[str, str],
    si_quantities: list[dict[str, Any]],
    relational_measurements: list[dict[str, Any]],
    citations: list[dict[str, Any]],
    negative_controls: list[str],
    collect_metrics: bool = True,
    active_entity: str = "sample",
) -> str:
    """Expand inline LaTeX macros (siunitx, cite, ref, eqref, negctrl, math) into canonical text."""
    out: list[str] = []
    i = 0
    n = len(raw_tex)

    macro_re = re.compile(
        r"\\(?P<cmd>qtyrange|SIrange|qty|SI|unit|si|num|cite|eqref|ref|negctrl)\b"
    )

    while i < n:
        m = macro_re.search(raw_tex, i)
        if m is None:
            out.append(_clean_simple_tex(raw_tex[i:]))
            break

        if m.start() > i:
            out.append(_clean_simple_tex(raw_tex[i : m.start()]))

        cmd = m.group("cmd")
        if cmd in {"qty", "SI"}:
            parsed = _read_opt_and_req_args(raw_tex, m.end(), 2, allow_opt=True)
            if parsed is None:
                out.append(m.group(0))
                i = m.end()
                continue
            _, args, next_pos = parsed
            val_info = _parse_si_value_expr(args[0])
            unit = resolve_siunitx_unit(args[1])
            disp = f"{val_info['display']}{'%' if unit == '%' else ' ' + unit}"
            prefix_txt = "".join(out)
            out.append(disp)

            if collect_metrics:
                q: dict[str, Any] = {"value": val_info["value"], "unit": unit}
                if val_info["uncertainty"] is not None:
                    q["uncertainty"] = val_info["uncertainty"]
                si_quantities.append(q)

                ent, prop = _infer_prose_entity_property(prefix_txt, active_entity, unit)
                if ent and prop:
                    rel_item: dict[str, Any] = {
                        "entity": ent,
                        "property_name": prop,
                        "value": val_info["value"],
                        "unit": unit,
                        "source": "prose",
                    }
                    if val_info["uncertainty"] is not None:
                        rel_item["uncertainty"] = val_info["uncertainty"]
                    relational_measurements.append(rel_item)
            i = next_pos

        elif cmd in {"qtyrange", "SIrange"}:
            parsed = _read_opt_and_req_args(raw_tex, m.end(), 3, allow_opt=True)
            if parsed is None:
                out.append(m.group(0))
                i = m.end()
                continue
            _, args, next_pos = parsed
            rmin = float(args[0].strip().replace(",", "."))
            rmax = float(args[1].strip().replace(",", "."))
            mid = 0.5 * (rmin + rmax)
            unit = resolve_siunitx_unit(args[2])
            disp = f"{args[0].strip()}–{args[1].strip()} {unit}"
            prefix_txt = "".join(out)
            out.append(disp)
            if collect_metrics:
                si_quantities.append(
                    {"value": mid, "unit": unit, "range_min": rmin, "range_max": rmax}
                )
                ent, prop = _infer_prose_entity_property(prefix_txt, active_entity, unit)
                if ent and prop:
                    relational_measurements.append(
                        {
                            "entity": ent,
                            "property_name": prop,
                            "value": mid,
                            "unit": unit,
                            "range_min": rmin,
                            "range_max": rmax,
                            "source": "prose",
                        }
                    )
            i = next_pos

        elif cmd in {"unit", "si"}:
            parsed = _read_opt_and_req_args(raw_tex, m.end(), 1, allow_opt=True)
            if parsed is None:
                out.append(m.group(0))
                i = m.end()
                continue
            _, args, next_pos = parsed
            out.append(resolve_siunitx_unit(args[0]))
            i = next_pos

        elif cmd == "num":
            parsed = _read_opt_and_req_args(raw_tex, m.end(), 1, allow_opt=True)
            if parsed is None:
                out.append(m.group(0))
                i = m.end()
                continue
            _, args, next_pos = parsed
            out.append(_parse_si_value_expr(args[0])["display"])
            i = next_pos

        elif cmd == "cite":
            parsed = _read_opt_and_req_args(raw_tex, m.end(), 1, allow_opt=True)
            if parsed is None:
                out.append(m.group(0))
                i = m.end()
                continue
            _, args, next_pos = parsed
            keys = [k.strip() for k in args[0].split(",") if k.strip()]
            resolved = [cite_map.get(k, f"[{k}]") for k in keys]
            if all(r.startswith("[") and r.endswith("]") and r[1:-1].isdigit() for r in resolved):
                nums = ", ".join(r[1:-1] for r in resolved)
                marker_disp = f"[{nums}]"
            else:
                marker_disp = "[" + ", ".join(r.strip("[]") for r in resolved) + "]"
            out.append(marker_disp)
            if collect_metrics:
                for k, mk in zip(keys, resolved):
                    citations.append({"marker": mk, "target_ref_id": k})
            i = next_pos

        elif cmd in {"ref", "eqref"}:
            parsed = _read_opt_and_req_args(raw_tex, m.end(), 1, allow_opt=False)
            if parsed is None:
                out.append(m.group(0))
                i = m.end()
                continue
            _, args, next_pos = parsed
            lbl = args[0].strip()
            val = label_map.get(lbl, "1")
            out.append(f"({val})" if cmd == "eqref" else val)
            i = next_pos

        elif cmd == "negctrl":
            parsed = _read_opt_and_req_args(raw_tex, m.end(), 1, allow_opt=False)
            if parsed is None:
                out.append(m.group(0))
                i = m.end()
                continue
            _, args, next_pos = parsed
            ctrl = _clean_simple_tex(args[0])
            out.append(ctrl)
            if collect_metrics and ctrl and ctrl not in negative_controls:
                negative_controls.append(ctrl)
            i = next_pos

    return re.sub(r"[ \t]+", " ", "".join(out)).strip()


def _extract_header_prop_unit(text: str) -> tuple[str, str] | None:
    """Extract ``(property, unit)`` from a trailing parenthesized header like ``Specific Heat (J/(kg·K))``."""
    s = text.strip()
    if not s.endswith(")"):
        return None
    depth = 0
    open_idx = -1
    for i in range(len(s) - 1, -1, -1):
        if s[i] == ")":
            depth += 1
        elif s[i] == "(":
            depth -= 1
            if depth == 0:
                open_idx = i
                break
    if open_idx <= 0:
        return None
    prop = s[:open_idx].strip()
    unit_raw = s[open_idx + 1 : -1].strip()
    if not prop or not unit_raw:
        return None
    return prop, resolve_siunitx_unit(unit_raw)


def _split_latex_table_row(raw_row: str) -> list[str]:
    """Split a tabular row on unescaped ``&`` outside balanced braces."""
    cells: list[str] = []
    cur: list[str] = []
    depth = 0
    i = 0
    n = len(raw_row)
    while i < n:
        ch = raw_row[i]
        if ch == "\\" and i + 1 < n:
            cur.append(raw_row[i : i + 2])
            i += 2
            continue
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth = max(0, depth - 1)
        elif ch == "&" and depth == 0:
            cells.append("".join(cur).strip())
            cur = []
            i += 1
            continue
        cur.append(ch)
        i += 1
    cells.append("".join(cur).strip())
    return cells


def _parse_latex_table(
    table_tex: str,
    *,
    cite_map: dict[str, str],
    label_map: dict[str, str],
) -> dict[str, Any]:
    """Parse a LaTeX ``table``/``tabular`` block, flattening ``\\multirow``/``\\multicolumn`` headers."""
    caption = ""
    cap_m = re.search(r"\\caption\*?\s*", table_tex)
    if cap_m:
        parsed_cap = _read_opt_and_req_args(table_tex, cap_m.end(), 1, allow_opt=True)
        if parsed_cap:
            caption = _expand_inline_latex(
                parsed_cap[1][0],
                cite_map=cite_map,
                label_map=label_map,
                si_quantities=[],
                relational_measurements=[],
                citations=[],
                negative_controls=[],
                collect_metrics=False,
            )
    if not caption:
        bold_cap_m = re.search(r"\\textbf\{(Table\s+\d+[^}]*)\}", table_tex)
        if bold_cap_m:
            caption = _clean_simple_tex(bold_cap_m.group(1), strip_edges=True)

    tab_m = re.search(r"\\begin\{tabular\}\{[^{}]*\}(?P<body>[\s\S]*?)\\end\{tabular\}", table_tex)
    if not tab_m:
        return {"caption": caption, "rows": [], "col_meta": []}

    body = tab_m.group("body")
    body = re.sub(r"\\(?:toprule|bottomrule|hline)\b", "", body)
    body = re.sub(r"\\cmidrule(?:\([^)]*\))?\{[^{}]*\}", "", body)

    # Split into header lines (before first \midrule) and data lines (after \midrule)
    if r"\midrule" in body:
        header_part, data_part = body.split(r"\midrule", 1)
    else:
        lines_tmp = [ln.strip() for ln in body.split(r"\\") if ln.strip()]
        header_part = lines_tmp[0] if lines_tmp else ""
        data_part = r"\\".join(lines_tmp[1:])

    def _expand_row_specs(part: str) -> list[list[tuple[str, int, int]]]:
        expanded_rows: list[list[tuple[str, int, int]]] = []
        raw_lines = [ln.strip() for ln in part.split(r"\\") if ln.strip()]
        for raw_line in raw_lines:
            raw_line = re.sub(r"\\midrule\b", "", raw_line).strip()
            if not raw_line:
                continue
            raw_cells = _split_latex_table_row(raw_line)
            row_cells: list[tuple[str, int, int]] = []
            for cell in raw_cells:
                colspan = 1
                rowspan = 1
                inner = cell.strip()
                if inner.startswith(r"\multicolumn"):
                    mc = _read_opt_and_req_args(inner, len(r"\multicolumn"), 3, allow_opt=False)
                    if mc:
                        colspan = int(mc[1][0].strip())
                        inner = mc[1][2].strip()
                if inner.startswith(r"\multirow"):
                    mr = _read_opt_and_req_args(inner, len(r"\multirow"), 3, allow_opt=False)
                    if mr:
                        rowspan = int(mr[1][0].strip())
                        inner = mr[1][2].strip()
                clean_cell = _expand_inline_latex(
                    inner,
                    cite_map=cite_map,
                    label_map=label_map,
                    si_quantities=[],
                    relational_measurements=[],
                    citations=[],
                    negative_controls=[],
                    collect_metrics=False,
                )
                row_cells.append((clean_cell, colspan, rowspan))
            expanded_rows.append(row_cells)
        return expanded_rows

    hdr_specs = _expand_row_specs(header_part)
    data_specs = _expand_row_specs(data_part)

    # Build 2D header grid accounting for colspan and rowspan
    n_cols = max(
        [sum(cs for _, cs, _ in r) for r in hdr_specs]
        + [sum(cs for _, cs, _ in r) for r in data_specs],
        default=0,
    )
    n_hdr_rows = len(hdr_specs)
    hdr_grid: list[list[str]] = [[""] * n_cols for _ in range(n_hdr_rows)]
    hdr_group_info: list[list[tuple[str, str | None] | None]] = [[None] * n_cols for _ in range(n_hdr_rows)]

    for r_idx, spec_row in enumerate(hdr_specs):
        c_idx = 0
        for txt, colspan, _rowspan in spec_row:
            while c_idx < n_cols and hdr_grid[r_idx][c_idx] != "":
                c_idx += 1
            if c_idx >= n_cols:
                break
            hm = _extract_header_prop_unit(txt)
            prop_unit = hm if hm else None
            for k in range(colspan):
                if c_idx + k < n_cols:
                    hdr_grid[r_idx][c_idx + k] = txt
                    hdr_group_info[r_idx][c_idx + k] = prop_unit
            c_idx += colspan

    flattened_headers: list[str] = []
    col_meta: list[dict[str, Any]] = []
    for c_idx in range(n_cols):
        parts: list[str] = []
        prop_name: str | None = None
        unit_str: str | None = None
        condition_str: str | None = None
        for r_idx in range(n_hdr_rows):
            cell_txt = hdr_grid[r_idx][c_idx].strip()
            if cell_txt and (not parts or parts[-1] != cell_txt):
                parts.append(cell_txt)
            info = hdr_group_info[r_idx][c_idx]
            if info is not None:
                prop_name, unit_str = info
            elif cell_txt and prop_name is not None and r_idx > 0:
                condition_str = cell_txt

        flat_h = " ".join(parts).strip()
        if prop_name is None:
            hm = _extract_header_prop_unit(flat_h)
            if hm:
                prop_name, unit_str = hm
            else:
                prop_name = flat_h
        flattened_headers.append(flat_h)
        col_meta.append(
            {"property_name": prop_name, "unit": unit_str, "condition": condition_str}
        )

    data_rows: list[list[str]] = []
    for spec_row in data_specs:
        row_vals: list[str] = []
        for txt, colspan, _ in spec_row:
            row_vals.extend([txt] * colspan)
        while len(row_vals) < n_cols:
            row_vals.append("")
        if any(row_vals):
            data_rows.append(row_vals[:n_cols])

    rows = [flattened_headers, *data_rows] if flattened_headers and data_rows else data_rows
    return {"caption": caption, "rows": rows, "col_meta": col_meta}


def _collect_table_measurements(
    rows: list[list[str]],
    col_meta: list[dict[str, Any]],
    si_quantities: list[dict[str, Any]],
    relational_measurements: list[dict[str, Any]],
    *,
    skip_header: bool = True,
) -> None:
    start_row = 1 if skip_header else 0
    for data_row in rows[start_row:]:
        if not data_row:
            continue
        entity = data_row[0].strip()
        for c_idx in range(1, min(len(data_row), len(col_meta))):
            cell_str = data_row[c_idx].strip()
            meta = col_meta[c_idx]
            prop = str(meta.get("property_name") or "").strip()
            unit = meta.get("unit")
            cond = meta.get("condition")
            if not unit:
                continue
            try:
                val = float(cell_str.replace(",", ""))
            except ValueError:
                continue
            si_quantities.append({"value": val, "unit": unit})
            rel: dict[str, Any] = {
                "entity": entity,
                "property_name": prop,
                "value": val,
                "unit": unit,
                "source": "table_header_inherited",
            }
            if cond:
                rel["condition"] = cond
            relational_measurements.append(rel)


def _precompute_labels(body_tex: str) -> dict[str, str]:
    """Pre-pass AST scan to assign deterministic numbers to ``\\label{...}`` targets."""
    label_map: dict[str, str] = {}
    sec_num = 0
    sub_num = 0
    tab_num = 0
    eq_num = 0

    token_re = re.compile(
        r"\\(?P<cmd>section|subsection|subsubsection)\*?(?:\[[^\]]*\])?\{"
        r"|\\begin\{(?P<env>table\*?|equation)\}"
        r"|\\label\{(?P<lbl>[^{}]+)\}"
    )
    active_counter = "1"
    for m in token_re.finditer(body_tex):
        cmd = m.group("cmd")
        env = m.group("env")
        lbl = m.group("lbl")
        if cmd == "section":
            sec_num += 1
            sub_num = 0
            active_counter = str(sec_num)
        elif cmd == "subsection":
            sub_num += 1
            active_counter = f"{sec_num}.{sub_num}"
        elif env in {"table", "table*"}:
            tab_num += 1
            active_counter = str(tab_num)
        elif env == "equation":
            eq_num += 1
            active_counter = str(eq_num)
        elif lbl:
            label_map[lbl.strip()] = active_counter
    return label_map


def harvest_pdflatex_document(
    tex_source: str,
    doc_id: str,
    *,
    pages: int = 1,
    active_entity_default: str = "sample",
) -> dict[str, Any]:
    """Parse a full LaTeX manuscript source AST into comprehensive v1.0 ground truth."""
    cleaned_tex = _strip_tex_comments(tex_source)

    def _extract_preamble_cmd(cmd: str) -> str:
        m = re.search(rf"\\{cmd}\s*", cleaned_tex)
        if not m:
            return ""
        parsed = _read_opt_and_req_args(cleaned_tex, m.end(), 1, allow_opt=False)
        return parsed[1][0] if parsed else ""

    title = _clean_simple_tex(_extract_preamble_cmd("title"), strip_edges=True)
    raw_authors = _extract_preamble_cmd("author")
    authors = [
        _clean_simple_tex(a, strip_edges=True)
        for a in re.split(r"\\and|,", raw_authors)
        if _clean_simple_tex(a, strip_edges=True)
    ]
    doi_m = re.search(r"\\docdoi\{([^{}]+)\}", cleaned_tex)
    doi = doi_m.group(1).strip() if doi_m else None

    doc_m = re.search(r"\\begin\{document\}(?P<body>[\s\S]*?)\\end\{document\}", cleaned_tex)
    body_tex = doc_m.group("body") if doc_m else cleaned_tex
    body_tex = re.sub(r"\\maketitle\b|\\newpage\b|\\clearpage\b|\\docdoi\{[^{}]*\}", "", body_tex)

    cite_map, references, body_no_bib = _parse_bibliography(body_tex)
    label_map = _precompute_labels(body_no_bib)

    headings: list[list[Any]] = []
    tables: list[list[list[str]]] = []
    table_meta_list: list[list[dict[str, Any]]] = []
    captions: list[str] = []
    si_quantities: list[dict[str, Any]] = []
    relational_measurements: list[dict[str, Any]] = []
    citations: list[dict[str, Any]] = []
    negative_controls: list[str] = []
    ordered_anchors: list[str] = []
    ref_text_parts: list[str] = []
    ref_md_parts: list[str] = []

    if title:
        headings.append([1, title])
        ordered_anchors.append(title)
        ref_text_parts.append(title)
        ref_md_parts.append(f"# {title}")
    if authors:
        auth_line = ", ".join(authors)
        ref_text_parts.append(auth_line)
        ref_md_parts.append(auth_line)
    if doi:
        ref_text_parts.append(f"DOI: {doi}")
        ref_md_parts.append(f"DOI: {doi}")

    abstract_text = ""
    abs_m = re.search(r"\\begin\{abstract\}(?P<abs>[\s\S]*?)\\end\{abstract\}", body_no_bib)
    if abs_m:
        abstract_text = _expand_inline_latex(
            abs_m.group("abs").strip(),
            cite_map=cite_map,
            label_map=label_map,
            si_quantities=si_quantities,
            relational_measurements=relational_measurements,
            citations=citations,
            negative_controls=negative_controls,
            collect_metrics=True,
            active_entity=active_entity_default,
        )
        if abstract_text:
            ref_text_parts.extend(["Abstract", abstract_text])
            ref_md_parts.extend(["Abstract", abstract_text])
            abs_words = abstract_text.split()
            if len(abs_words) >= 4:
                ordered_anchors.append(" ".join(abs_words[:5]))
        body_no_bib = body_no_bib[: abs_m.start()] + body_no_bib[abs_m.end() :]

    element_re = re.compile(
        r"\\(?P<hcmd>section|subsection|subsubsection)\*?\s*\{"
        r"|(?P<table>\\begin\{table\*?\}[\s\S]*?\\end\{table\*?\})"
        r"|(?P<eq>\\begin\{equation\}(?P<eq_body>[\s\S]*?)\\end\{equation\})"
    )
    level_map = {"section": 2, "subsection": 3, "subsubsection": 4}
    sec_num = 0
    sub_num = 0
    eq_num = 0
    table_num = 0

    def _process_prose(segment: str) -> None:
        paras = [p.strip() for p in re.split(r"\n\s*\n", segment) if p.strip()]
        for para in paras:
            lines = [
                ln.strip()
                for ln in para.splitlines()
                if ln.strip() and not ln.strip().startswith((r"\vspace", r"\hspace", r"\noindent"))
            ]
            if not lines:
                continue
            joined = " ".join(lines)
            clean_p = _expand_inline_latex(
                joined,
                cite_map=cite_map,
                label_map=label_map,
                si_quantities=si_quantities,
                relational_measurements=relational_measurements,
                citations=citations,
                negative_controls=negative_controls,
                collect_metrics=True,
                active_entity=active_entity_default,
            )
            if clean_p:
                ref_text_parts.append(clean_p)
                ref_md_parts.append(clean_p)
                words = clean_p.split()
                if len(words) >= 4:
                    anch = " ".join(words[:5])
                    if anch not in ordered_anchors:
                        ordered_anchors.append(anch)

    pos = 0
    n_body = len(body_no_bib)
    while pos < n_body:
        m = element_re.search(body_no_bib, pos)
        if m is None:
            _process_prose(body_no_bib[pos:])
            break

        if m.start() > pos:
            _process_prose(body_no_bib[pos : m.start()])

        if m.group("hcmd") is not None:
            cmd = m.group("hcmd")
            parsed_h = _read_opt_and_req_args(body_no_bib, m.end() - 1, 1, allow_opt=False)
            if parsed_h:
                raw_htext, next_pos = parsed_h[1][0], parsed_h[2]
                h_clean = _clean_simple_tex(raw_htext, strip_edges=True)
                if cmd == "section":
                    sec_num += 1
                    sub_num = 0
                    numbered = f"{sec_num} {h_clean}"
                elif cmd == "subsection":
                    sub_num += 1
                    numbered = f"{sec_num}.{sub_num} {h_clean}"
                else:
                    numbered = h_clean
                lvl = level_map[cmd]
                headings.append([lvl, numbered])
                if numbered not in ordered_anchors:
                    ordered_anchors.append(numbered)
                ref_text_parts.append(numbered)
                ref_md_parts.append(f"{'#' * lvl} {numbered}")
                pos = next_pos
                continue

        elif m.group("eq") is not None:
            eq_num += 1
            eq_raw = re.sub(r"\\label\{[^{}]*\}", "", m.group("eq_body")).strip()
            eq_clean = _clean_simple_tex(f"${eq_raw}$", strip_edges=True)
            eq_line = f"{eq_clean} ({eq_num})"
            ref_text_parts.append(eq_line)
            ref_md_parts.append(f"$$\n{eq_raw}\n$$ ({eq_num})")
            pos = m.end()
            continue

        elif m.group("table") is not None:
            tbl = _parse_latex_table(
                m.group("table"),
                cite_map=cite_map,
                label_map=label_map,
            )
            caption = tbl["caption"]
            rows = tbl["rows"]
            col_meta = tbl["col_meta"]

            is_continued = "continued" in caption.lower() and bool(tables)
            if is_continued and rows and len(rows[0]) == len(tables[-1][0]):
                data_only = rows[1:] if rows[0] == tables[-1][0] else rows
                tables[-1].extend(data_only)
                _collect_table_measurements(
                    data_only,
                    table_meta_list[-1],
                    si_quantities,
                    relational_measurements,
                    skip_header=False,
                )
                if data_only and data_only[0]:
                    ordered_anchors.append(data_only[0][0])
                ref_text_parts.append(caption)
                ref_text_parts.append("\n".join(" ".join(r) for r in data_only))
            else:
                table_num += 1
                cap_full = f"Table {table_num}: {caption}" if caption and not caption.lower().startswith("table") else caption
                if cap_full:
                    captions.append(cap_full)
                    ref_text_parts.append(cap_full)
                    ref_md_parts.append(f"**{cap_full}**")
                if rows:
                    tables.append(rows)
                    table_meta_list.append(col_meta)
                    _collect_table_measurements(
                        rows,
                        col_meta,
                        si_quantities,
                        relational_measurements,
                        skip_header=True,
                    )
                    ref_text_parts.append("\n".join(" ".join(r) for r in rows))
                    hdr_md = "| " + " | ".join(rows[0]) + " |"
                    sep_md = "| " + " | ".join(["---"] * len(rows[0])) + " |"
                    body_md = "\n".join("| " + " | ".join(r) + " |" for r in rows[1:])
                    ref_md_parts.append("\n".join([hdr_md, sep_md, body_md]))
                    if len(rows) >= 2 and rows[1]:
                        ordered_anchors.append(rows[1][0])
            pos = m.end()
            continue

        pos = m.end()

    if references:
        headings.append([2, "References"])
        ordered_anchors.append("References")
        ref_text_parts.append("References")
        ref_md_parts.append("## References")
        for ref in references:
            line = f"{ref['marker']} {ref['raw']}"
            ref_text_parts.append(line)
            ref_md_parts.append(line)

    # Deduplicate negative controls preserving order
    seen_neg: set[str] = set()
    uniq_neg: list[str] = []
    for nc in negative_controls:
        if nc not in seen_neg:
            seen_neg.add(nc)
            uniq_neg.append(nc)

    return {
        "doc_id": doc_id,
        "pdf": f"{doc_id}.pdf",
        "tex": f"{doc_id}.tex",
        "pages": pages,
        "title": title,
        "authors": authors,
        "abstract": abstract_text,
        "doi": doi,
        "reference_text": "\n".join(p for p in ref_text_parts if p),
        "reference_markdown": "\n\n".join(p for p in ref_md_parts if p) + "\n",
        "ordered_anchors": ordered_anchors,
        "headings": headings,
        "tables": tables,
        "captions": captions,
        "si_quantities": si_quantities,
        "relational_measurements": relational_measurements,
        "citations": [c["marker"] for c in citations],
        "citation_links": citations,
        "references": references,
        "negative_controls": uniq_neg,
        "expected_headers_footers": [],
        "scanned_pages": [],
    }


# ---------------------------------------------------------------------------
# Six diverse multi-domain scientific LaTeX manuscripts (L1..L6)
# ---------------------------------------------------------------------------

L1_PHYSICS_THERMAL_TWOCOL = r"""\documentclass[twocolumn]{article}
\usepackage[T1]{fontenc}
\usepackage[margin=0.75in]{geometry}
\usepackage{amsmath,amssymb,booktabs,multirow,siunitx}
\usepackage[hidelinks]{hyperref}

\newcommand{\negctrl}[1]{#1}
\newcommand{\docdoi}[1]{\par\noindent\textbf{DOI:} \href{https://doi.org/#1}{#1}\par}

\title{Phonon Thermal Transport and Boundary Resistance in Nanostructured Dielectrics}
\author{Elena Vance \and Marcus Chen}
\date{March 2026}

\begin{document}
\maketitle
\docdoi{10.1103/PhysRevB.2026.144201}

\begin{abstract}
Steady-state thermal bridge measurements across epitaxial silicon carbide nanowires
demonstrated that SiC-NW thermal conductivity reached \qty{12.5 +- 0.3}{W.m^{-1}.K^{-1}}
at ambient chamber temperature of \qty{25.0}{\celsius}~\cite{kittel2005,cahill2014}.
\end{abstract}

\section{Experimental Apparatus and Steady-State Metrology}
Suspendable micro-heater platforms operated at reference stage temperature of
\qty{300 +- 2}{\kelvin} with sample span thickness of \qty{42.0}{\micro\metre} and
optical beam offset of \qty{1.5e-3}{\metre}~\cite{kittel2005}.
Calibration records in \negctrl{Section 2A} archived the \negctrl{1st} baseline run
using pure \negctrl{H2O} thermal baths~\cite{cahill2014,pop2010}.
Macroscopic heat flux obeys Eq.~\eqref{eq:fourier}:
\begin{equation}
q = -k \nabla T
\label{eq:fourier}
\end{equation}

\section{Cryogenic and Elevated-Temperature Conductivity}
Table~\ref{tab:thermal} summarizes measured lattice conductivity across four
dielectric and metallic reference solids.

\begin{table*}[htbp]
\centering
\caption{Measured thermal conductivity and specific heat across benchmark solids.}
\label{tab:thermal}
\begin{tabular}{lccc}
\toprule
\multirow{2}{*}{Material} & \multicolumn{2}{c}{Thermal Conductivity (\unit{W.m^{-1}.K^{-1}})} & \multirow{2}{*}{Specific Heat (\unit{J.kg^{-1}.K^{-1}})} \\
\cmidrule(lr){2-3}
 & \qty{300}{\kelvin} & \qty{500}{\kelvin} & \\
\midrule
Cu-OFHC & 398.0 & 385.0 & 385 \\
Si-Mono & 148.0 & 78.0 & 712 \\
Al2O3-99 & 30.5 & 18.2 & 775 \\
SiC-Film & 112.0 & 64.5 & 690 \\
\bottomrule
\end{tabular}
\end{table*}

\subsection{Boundary Conductance Analysis}
Interfacial SiC-Au thermal conductance reached \qty{85.4 +- 1.2}{MW.m^{-2}.K^{-1}},
confirming strong acoustic impedance matching~\cite{chen2021}.

\begin{thebibliography}{9}
\bibitem{kittel2005} C. Kittel, \emph{Introduction to Solid State Physics}, 8th ed., Wiley (2005).
\bibitem{cahill2014} D. G. Cahill et al., Nanoscale thermal transport II, \emph{Appl. Phys. Rev.} 1, 011305 (2014).
\bibitem{pop2010} E. Pop, Energy dissipation and transport in nanoscale devices, \emph{Nano Res.} 3, 147 (2010).
\bibitem{chen2021} G. Chen, Non-Fourier phonon heat conduction, \emph{Nat. Rev. Phys.} 3, 555 (2021).
\end{thebibliography}
\end{document}
"""

L2_BIOMED_PHARMACOLOGY = r"""\documentclass{article}
\usepackage[T1]{fontenc}
\usepackage[margin=0.8in]{geometry}
\usepackage{amsmath,amssymb,booktabs,multirow,siunitx}
\usepackage[hidelinks]{hyperref}

\newcommand{\negctrl}[1]{#1}
\newcommand{\docdoi}[1]{\par\noindent\textbf{DOI:} \href{https://doi.org/#1}{#1}\par}

\title{Pharmacokinetic Profiling and Renal Clearance of Selective Kinase Inhibitor SXR-412}
\author{Priya Nair \and Henrik Lindqvist \and Sofia Alvarez}
\date{March 2026}

\begin{document}
\maketitle
\docdoi{10.1056/NEJMoa20260891}

\begin{abstract}
Preclinical enzymatic assays showed that SXR-412 achieved EGFR-L858R IC50 of \qty{14.2}{nM}
with plasma elimination half-life of \qty{6.8}{h} in healthy volunteers at an oral dose
of \qty{2.5}{mg.kg^{-1}}~\cite{smith2023}. Renal cohort mean eGFR averaged \qty{78.5}{mL.min^{-1}}
across mildly impaired subjects~\cite{fda2022}.
\end{abstract}

\section{Biochemical Potency and In Vitro Binding}
In recombinant kinase inhibition panels, SXR-412 maintained an assay volume of
\qty{50.0}{\micro\litre} at physiological temperature of \qty{37.0}{\celsius}, while
off-target HER2 IC50 measured \qty{185.0}{nM}~\cite{zhang2024}.
Protocol milestones in \negctrl{Phase 2B} completed the \negctrl{1st} titration using
\negctrl{H2O} vehicle controls during the \negctrl{2024} cohort enrollment.
Dose-response occupancy follows the Hill model in Eq.~\eqref{eq:hill}:
\begin{equation}
E = \frac{E_{\max} C}{\mathrm{IC}_{50} + C}
\label{eq:hill}
\end{equation}

\section{Clinical Pharmacokinetics Across Renal Cohorts}
Table~\ref{tab:pk} summarizes steady-state exposure parameters across renal function strata~\cite{jones2021}.

\begin{table}[htbp]
\centering
\caption{Pharmacokinetic and renal clearance parameters across clinical cohorts.}
\label{tab:pk}
\begin{tabular}{lcccc}
\toprule
Cohort & Dose (\unit{mg.kg^{-1}}) & Half-Life (\unit{h}) & eGFR (\unit{mL.min^{-1}}) & $C_{\max}$ (\unit{nM}) \\
\midrule
Healthy-Control & 2.5 & 6.8 & 94.2 & 412.0 \\
Mild-Renal & 2.5 & 9.4 & 78.5 & 485.0 \\
Moderate-Renal & 1.5 & 13.1 & 46.0 & 390.0 \\
\bottomrule
\end{tabular}
\end{table}

\begin{thebibliography}{9}
\bibitem[Smith et al., 2023]{smith2023} J. Smith et al., Selective kinase blockade in solid tumors, \emph{J. Med. Chem.} 66, 4120 (2023).
\bibitem[FDA, 2022]{fda2022} FDA Guidance for Industry: Pharmacokinetics in Patients with Impaired Renal Function (2022).
\bibitem[Zhang et al., 2024]{zhang2024} L. Zhang et al., Allosteric EGFR selectivity profiling, \emph{Nat. Chem. Biol.} 20, 211 (2024).
\bibitem[Jones and Lee, 2021]{jones2021} R. Jones and K. Lee, Clinical renal dosing models, \emph{Clin. Pharmacol. Ther.} 110, 902 (2021).
\end{thebibliography}
\end{document}
"""

L3_ELECTROCHEM_BATTERIES = r"""\documentclass{article}
\usepackage[T1]{fontenc}
\usepackage[margin=0.8in]{geometry}
\usepackage{amsmath,amssymb,booktabs,multirow,siunitx}
\usepackage[hidelinks]{hyperref}

\newcommand{\negctrl}[1]{#1}
\newcommand{\docdoi}[1]{\par\noindent\textbf{DOI:} \href{https://doi.org/#1}{#1}\par}

\title{High-Rate Cathode Interphase Kinetics in Nickel-Rich Layered Oxides}
\author{Kenji Takahashi \and Laura Okafor}
\date{March 2026}

\begin{document}
\maketitle
\docdoi{10.1021/jacs.2026.04192}

\begin{abstract}
Single-crystal NMC-811 electrodes exhibited discharge capacity of \qty{214.5}{mAh.g^{-1}}
at applied current density of \qty{1.5}{mA.cm^{-2}} and pseudocapacitance of
\qty{340.0}{F.g^{-1}} under cyclic sweep scan rate of \qty{20.0}{mV.s^{-1}}~\cite{goodenough2013,manthiram2020}.
\end{abstract}

\section{Cyclic Voltammetry and Diffusion Kinetics}
Half-cells operated up to an upper cutoff potential of \qty{4.35}{V} while electrolyte
ionic conductivity stabilized at \qty{12.4}{mS}~\cite{tarascon2019}.
Diagnostic logs in \negctrl{Section 3B} verified the \negctrl{1st} formation cycle
without residual \negctrl{Li2O} surface film artifacts.
Peak diffusive current obeys the Randles-Sevcik relation in Eq.~\eqref{eq:randles}:
\begin{equation}
i_p = k n^{3/2} A C D^{1/2} \nu^{1/2}
\label{eq:randles}
\end{equation}

\section{Cathode Rate-Capability Benchmark}
Table~\ref{tab:cathodes} compares rate retention and interfacial capacitance across four cathode chemistries~\cite{armand2020}.

\begin{table}[htbp]
\centering
\caption{Merged-header electrochemical performance across layered and olivine cathodes.}
\label{tab:cathodes}
\begin{tabular}{lccc}
\toprule
\multirow{2}{*}{Cathode} & \multicolumn{2}{c}{Specific Capacity (\unit{mAh.g^{-1}})} & \multirow{2}{*}{Capacitance (\unit{F.g^{-1}})} \\
\cmidrule(lr){2-3}
 & \qty{0.5}{mA.cm^{-2}} & \qty{5.0}{mA.cm^{-2}} & \\
\midrule
NMC-811 & 214.5 & 172.0 & 340.0 \\
NCA-80 & 204.2 & 158.4 & 312.5 \\
LFP-C & 162.0 & 144.8 & 285.0 \\
LCO-Ref & 155.4 & 112.0 & 195.0 \\
\bottomrule
\end{tabular}
\end{table}

\begin{thebibliography}{9}
\bibitem{goodenough2013} J. B. Goodenough and K. S. Park, The Li-ion rechargeable battery, \emph{J. Am. Chem. Soc.} 135, 1167 (2013).
\bibitem{manthiram2020} A. Manthiram, A reflection on lithium-ion battery cathode chemistry, \emph{Nat. Commun.} 11, 1550 (2020).
\bibitem{tarascon2019} J. M. Tarascon, Key challenges in battery interfaces, \emph{Joule} 3, 2581 (2019).
\bibitem{armand2020} M. Armand et al., Lithium-ion batteries: current state and future, \emph{J. Power Sources} 479, 228708 (2020).
\end{thebibliography}
\end{document}
"""

L4_CHEMISTRY_CATALYSIS_MULTIPAGE = r"""\documentclass{article}
\usepackage[T1]{fontenc}
\usepackage[margin=0.8in]{geometry}
\usepackage{amsmath,amssymb,booktabs,multirow,siunitx}
\usepackage[hidelinks]{hyperref}

\newcommand{\negctrl}[1]{#1}
\newcommand{\docdoi}[1]{\par\noindent\textbf{DOI:} \href{https://doi.org/#1}{#1}\par}

\title{Enthalpic Stabilization and Turnover Kinetics in Single-Atom Heterogeneous Catalysis}
\author{Amara Patel \and Lukas Weber}
\date{March 2026}

\begin{document}
\maketitle
\docdoi{10.1002/anie.202601847}

\begin{abstract}
Operando microcalorimetry confirmed that Pt1-CeO2 adsorption reaction enthalpy
reached \qty{-42.8}{kJ.mol^{-1}} across a reactor temperature window spanning
\qtyrange[range-units=single,range-phrase=--]{320}{450}{\kelvin}~\cite{flytzani2019,qiao2011}.
\end{abstract}

\section{Reactor Conditioning and Enthalpy Profiling}
Fixed-bed syngas feeds were regulated at an operating pressure of \qty{2.4}{MPa}
and volumetric flow rate of \qty{45.0}{mL.min^{-1}}~\cite{flytzani2019}.
Control runs in \negctrl{Section 2A} archived the \negctrl{1st} breakthrough pulse
over \negctrl{H2O}-saturated support pellets.
Apparent Arrhenius turnover follows Eq.~\eqref{eq:arrhenius}:
\begin{equation}
k_{\mathrm{TOF}} = A \exp\left(-\frac{E_a}{RT}\right)
\label{eq:arrhenius}
\end{equation}

\section{Cross-Page Catalyst Screening Matrix}
Table~\ref{tab:catalysts} initiates on page one and continues at the top of page two with
identical column headers for deterministic multi-page table stitching~\cite{qiao2011,mitchell2021}.

\vspace{2.4in}

\begin{table}[h!]
\centering
\caption{Single-atom catalyst enthalpy, operating temperature, and selectivity.}
\label{tab:catalysts}
\begin{tabular}{lccc}
\toprule
Catalyst & Enthalpy (\unit{kJ.mol^{-1}}) & Temperature (\unit{K}) & Selectivity (\unit{\percent}) \\
\midrule
Pt1-CeO2 & -42.8 & 385.0 & 96.4 \\
Pd1-Al2O3 & -36.5 & 410.0 & 91.2 \\
Rh1-ZrO2 & -49.1 & 360.0 & 94.8 \\
\bottomrule
\end{tabular}
\end{table}

\newpage

\begin{table}[h!]
\centering
\textbf{Table 1 (continued)}\\[4pt]
\begin{tabular}{lccc}
\toprule
Catalyst & Enthalpy (\unit{kJ.mol^{-1}}) & Temperature (\unit{K}) & Selectivity (\unit{\percent}) \\
\midrule
Au1-TiO2 & -28.4 & 335.0 & 88.5 \\
Ir1-MgO & -51.2 & 440.0 & 93.1 \\
Ru1-SiO2 & -39.0 & 395.0 & 90.7 \\
\bottomrule
\end{tabular}
\end{table}

\section{Active-Site Stability and Desorption}
Post-reaction desorption confirmed that Ir1-MgO retained \qty{93.1}{\percent} selectivity
after \qty{120.0}{h} continuous stream operation~\cite{mitchell2021}.

\begin{thebibliography}{9}
\bibitem{flytzani2019} M. Flytzani-Stephanopoulos, Single-atom catalysis on oxide supports, \emph{Acc. Chem. Res.} 52, 2750 (2019).
\bibitem{qiao2011} B. Qiao et al., Single-atom catalysis of CO oxidation using Pt1/FeOx, \emph{Nat. Chem.} 3, 634 (2011).
\bibitem{mitchell2021} S. Mitchell and J. Perez-Ramirez, Single atom catalysis: a decade of progress, \emph{Nat. Commun.} 12, 1110 (2021).
\end{thebibliography}
\end{document}
"""

L5_ML_SYSTEMS_BENCHMARKS = r"""\documentclass[twocolumn]{article}
\usepackage[T1]{fontenc}
\usepackage[margin=0.75in]{geometry}
\usepackage{amsmath,amssymb,booktabs,multirow,siunitx}
\usepackage[hidelinks]{hyperref}

\newcommand{\negctrl}[1]{#1}
\newcommand{\docdoi}[1]{\par\noindent\textbf{DOI:} \href{https://doi.org/#1}{#1}\par}

\title{Sub-Millisecond Kernel Fusion and Memory Bandwidth Scaling on Tensor Accelerators}
\author{Devon Brooks \and Mei-Ling Zhou}
\date{March 2026}

\begin{document}
\maketitle
\docdoi{10.1145/3613424.3623791}

\begin{abstract}
Fused attention kernels reduced FlashAttn-3 inference latency to \qty{1.85}{ms}
while constraining peak memory footprint to \qty{48.2}{GB} at sustained board power
of \qty{320.0}{W}~\cite{dao2022,kwon2023}.
\end{abstract}

\section{Architecture and Workload Configuration}
All profiling runs executed on \negctrl{A100} nodes deployed in \negctrl{2024} alongside
\negctrl{4K} video frame encoders and \negctrl{ResNet-50} vision backbones~\cite{dao2022}.
Telemetry traces in \negctrl{Section 2A} recorded the \negctrl{1st} warmup iteration at
\negctrl{100TFLOPs} sustained compute and core clock frequency of \qty{1.41}{GHz}~\cite{jouppi2023}.
Roofline arithmetic intensity follows Eq.~\eqref{eq:roofline}:
\begin{equation}
P_{\mathrm{att}} = \min(P_{\mathrm{peak}}, \, I \cdot B_{\mathrm{mem}})
\label{eq:roofline}
\end{equation}

\section{Merged-Header Inference Latency Benchmark}
Table~\ref{tab:mlsys} reports batch-16 kernel latency, memory footprint, and power draw~\cite{kwon2023,shoeybi2019}.

\begin{table*}[htbp]
\centering
\caption{Batch-16 kernel inference latency, memory footprint, and board power.}
\label{tab:mlsys}
\begin{tabular}{lccc}
\toprule
\multirow{2}{*}{Kernel} & \multicolumn{2}{c}{Batch-16 Footprint} & \multirow{2}{*}{Power (\unit{W})} \\
\cmidrule(lr){2-3}
 & Latency (\unit{ms}) & Memory (\unit{GB}) & \\
\midrule
FlashAttn-3 & 1.85 & 48.2 & 320.0 \\
PagedGEMM & 2.40 & 52.6 & 305.0 \\
Triton-Fuse & 3.12 & 61.0 & 290.5 \\
Baseline-CUDA & 5.80 & 74.4 & 345.0 \\
\bottomrule
\end{tabular}
\end{table*}

\begin{thebibliography}{9}
\bibitem{dao2022} T. Dao et al., FlashAttention: Fast and memory-efficient exact attention, \emph{NeurIPS} 35 (2022).
\bibitem{kwon2023} W. Kwon et al., Efficient memory management for LLM serving with PagedAttention, \emph{SOSP} (2023).
\bibitem{jouppi2023} N. Jouppi et al., TPU v4: An optically reconfigurable supercomputer, \emph{ISCA} (2023).
\bibitem{shoeybi2019} M. Shoeybi et al., Megatron-LM: Training multi-billion parameter language models, \emph{arXiv:1909.08053} (2019).
\end{thebibliography}
\end{document}
"""

L6_METROLOGY_UNCERTAINTY = r"""\documentclass{article}
\usepackage[T1]{fontenc}
\usepackage[margin=0.8in]{geometry}
\usepackage{amsmath,amssymb,booktabs,multirow,siunitx}
\usepackage[hidelinks]{hyperref}

\newcommand{\negctrl}[1]{#1}
\newcommand{\docdoi}[1]{\par\noindent\textbf{DOI:} \href{https://doi.org/#1}{#1}\par}

\title{Quantum Hall Resistance Traceability and Cryogenic Thermal Expansion Standards}
\author{Claire Dubois \and Hans-Peter Richter}
\date{March 2026}

\begin{document}
\maketitle
\docdoi{10.1088/1681-7575/ad4b12}

\begin{abstract}
Interferometric dilatometry determined that Zerodur-M thermal expansion coefficient
measured \qty{-3.4e-5}{K^{-1}} with annual calibration drift of \qty{1.25}{ppm}~\cite{bipm2019,nist2022}.
Manganin-Cu electrical resistivity averaged \qty{18.4}{\micro\ohm\cdot\centi\metre}
against Josephson reference voltage of \qty{1.00024 +- 0.00005}{V}~\cite{taylor2008}.
\end{abstract}

\section{Josephson Array and Resistance Bridge Calibration}
Primary standard resistance was maintained at \qty{100.012 +- 0.004}{\ohm} across a
thermostated oil bath spanning \qtyrange[range-units=single,range-phrase=--]{273.15}{373.15}{\kelvin}~\cite{klitzing1980,bipm2019}.
Reference audits in \negctrl{Section 2A} archived the \negctrl{1st} and \negctrl{20th}
inter-laboratory transfers from the \negctrl{2020s} campaign~\cite{nist2022,taylor2008,jeanneret2009}.
Combined standard uncertainty propagates via Eq.~\eqref{eq:gum}:
\begin{equation}
u_c^2(y) = \sum_{i=1}^{N} \left(\frac{\partial f}{\partial x_i}\right)^2 u^2(x_i)
\label{eq:gum}
\end{equation}

\section{Reference Alloy Calibration Summary}
Table~\ref{tab:metrology} compiles thermal expansion, resistivity, and drift across reference alloys~\cite{bipm2019,jeanneret2009}.

\begin{table}[htbp]
\centering
\caption{Precision metrology alloy calibration coefficients and drift.}
\label{tab:metrology}
\begin{tabular}{lccc}
\toprule
Alloy & CTE (\unit{K^{-1}}) & Resistivity (\unit{\micro\ohm\cdot\centi\metre}) & Drift (\unit{ppm}) \\
\midrule
Invar-36 & 1.2e-6 & 78.5 & 0.85 \\
Zerodur-M & -3.4e-5 & 12.4 & 0.42 \\
Manganin-Cu & 1.5e-5 & 43.2 & 1.25 \\
\bottomrule
\end{tabular}
\end{table}

\begin{thebibliography}{9}
\bibitem{bipm2019} BIPM, \emph{The International System of Units (SI)}, 9th ed. (2019).
\bibitem{nist2022} NIST Special Publication 330, Guide for the Use of the SI (2022).
\bibitem{taylor2008} B. N. Taylor and A. Thompson, Uncertainty in Measurement, \emph{Metrologia} 45 (2008).
\bibitem{klitzing1980} K. v. Klitzing et al., New method for high-accuracy determination of fine-structure constant, \emph{Phys. Rev. Lett.} 45, 494 (1980).
\bibitem{jeanneret2009} B. Jeanneret and S. P. Benz, Application of the Josephson effect in electrical metrology, \emph{Eur. Phys. J. Spec. Top.} 172, 181 (2009).
\end{thebibliography}
\end{document}
"""


PDFLATEX_SPECS: list[tuple[str, str, str]] = [
    ("L1_physics_thermal_twocol", L1_PHYSICS_THERMAL_TWOCOL, "SiC-NW"),
    ("L2_biomed_pharmacology", L2_BIOMED_PHARMACOLOGY, "SXR-412"),
    ("L3_electrochem_batteries", L3_ELECTROCHEM_BATTERIES, "NMC-811"),
    ("L4_chemistry_catalysis_multipage", L4_CHEMISTRY_CATALYSIS_MULTIPAGE, "Pt1-CeO2"),
    ("L5_ml_systems_benchmarks", L5_ML_SYSTEMS_BENCHMARKS, "FlashAttn-3"),
    ("L6_metrology_uncertainty", L6_METROLOGY_UNCERTAINTY, "Zerodur-M"),
]


def generate_pdflatex_corpus(
    out_dir: str | Path = "benchmarks/pdflatex_corpus",
) -> dict[str, Any]:
    """Compile all 6 multi-domain LaTeX manuscripts via real ``pdflatex`` and write AST ground truth."""
    target = Path(out_dir)
    target.mkdir(parents=True, exist_ok=True)

    docs_meta: list[dict[str, Any]] = []
    for doc_id, tex_src, default_ent in PDFLATEX_SPECS:
        pdf_path = target / f"{doc_id}.pdf"
        tex_path = target / f"{doc_id}.tex"
        gt_path = target / f"{doc_id}.gt.json"

        pages = compile_pdflatex(tex_src, pdf_path, tex_out=tex_path, runs=2)
        gt = harvest_pdflatex_document(
            tex_src,
            doc_id=doc_id,
            pages=pages,
            active_entity_default=default_ent,
        )
        gt_path.write_text(
            json.dumps(gt, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        docs_meta.append(
            {
                "doc_id": gt["doc_id"],
                "pdf": gt["pdf"],
                "tex": gt["tex"],
                "gt": f"{doc_id}.gt.json",
                "pages": gt["pages"],
                "tables": len(gt["tables"]),
                "captions": len(gt["captions"]),
                "si_quantities": len(gt["si_quantities"]),
                "relational_measurements": len(gt["relational_measurements"]),
                "citations": len(gt["citations"]),
                "negative_controls": len(gt["negative_controls"]),
            }
        )

    manifest = {
        "corpus_name": "SuperExtract Real pdflatex Scientific Corpus (L1-L6)",
        "version": "1.0.0",
        "count": len(docs_meta),
        "documents": docs_meta,
    }
    (target / "index.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Compile real pdflatex scientific benchmark corpus (L1-L6) and harvest AST ground truth."
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("benchmarks/pdflatex_corpus"),
        help="Output directory for L1-L6 .pdf, .tex, .gt.json, and index.json.",
    )
    args = parser.parse_args()
    manifest = generate_pdflatex_corpus(args.out_dir)
    print(f"Generated {manifest['count']} real pdflatex documents in {args.out_dir}")


if __name__ == "__main__":
    main()
