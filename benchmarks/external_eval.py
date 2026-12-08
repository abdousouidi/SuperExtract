"""External zero-overlap wild-paper evaluation harness (PMC Open Access + arXiv LaTeX).

Evaluates SuperExtract v1.0.0 head-to-head against raw baselines (``pymupdf``,
``pdfplumber``, ``pdftotext``, ``pymupdf4llm``), any locally installed external neural
CLIs (``docling``, ``mineru``, ``marker``, ``grobid``), and hybrid external-JSON-to-SuperExtract
pipelines (``from_*_json -> Pipeline.run_on_graph``) on held-out published open-access papers:

1. **PubMed Central Open Access (PMC OA):** Official publisher ``.pdf`` paired with
   official JATS ``.nxml`` ground truth (parsed via stdlib ``xml.etree.ElementTree``).
2. **arXiv Open-Access Preprints:** Official ``.pdf`` paired with official ``.tex`` /
   ``.tar.gz`` / ``.gz`` LaTeX source bundles.

Every ``(extractor, document)`` evaluation executes inside an isolated child subprocess
via ``--worker`` so OS Peak RSS and wall-clock runtime reflect true memory/latency.
"""

from __future__ import annotations

import argparse
import contextlib
import gzip
import hashlib
import html
import json
import math
import os
from pathlib import Path
import re
import resource
import shutil
import subprocess
import sys
import tarfile
import tempfile
import time
from typing import Any, Sequence
import unicodedata
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET

_REPO_ROOT = str(Path(__file__).resolve().parent.parent)
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from benchmarks.benchmark_v1 import (  # noqa: E402
    EXTRACTOR_SPECS,
    _aggregate_records,
    _evaluate_prediction,
    _fmt,
    _macro_mean,
    _run_extractor_in_process,
    _serialize_item,
    ru_maxrss_to_mb,
)
from benchmarks.perf_guard import BottleneckMonitor  # noqa: E402
from benchmarks.pdflatex_corpus import (  # noqa: E402
    _SUBSCRIPT_MAP,
    _SUPERSCRIPT_MAP,
    _clean_simple_tex,
    _extract_balanced,
    _parse_bibliography,
    _parse_si_value_expr,
    _read_opt_and_req_args,
    _split_latex_table_row,
    _strip_tex_comments,
    resolve_siunitx_unit,
)
from superextract.eval.metrics import (  # noqa: E402
    _ATX_HEADING_RE,
    expected_calibration_error,
    heading_ast_f1,
    normalized_edit_similarity,
    strip_markdown_artifacts,
    token_f1,
)
from superextract.graph import adapters as adapters_mod  # noqa: E402
from superextract.layout.tables import infer_multicolumn_headers, parse_markdown_tables  # noqa: E402
from superextract.normalize.si import extract_si_quantities, extract_table_si_quantities  # noqa: E402

_HTTP_HEADERS = {
    "User-Agent": "SuperExtract-Eval/1.0 (https://github.com/superextract; mailto:eval@superextract.local)"
}

_COMMON_XML_ENTITIES = {
    "nbsp": "\u00a0",
    "ndash": "\u2013",
    "mdash": "\u2014",
    "minus": "\u2212",
    "times": "\u00d7",
    "plusmn": "\u00b1",
    "deg": "\u00b0",
    "micro": "\u00b5",
    "mu": "\u03bc",
    "alpha": "\u03b1",
    "beta": "\u03b2",
    "gamma": "\u03b3",
    "delta": "\u03b4",
    "Delta": "\u0394",
    "Omega": "\u03a9",
    "ohm": "\u2126",
    "le": "\u2264",
    "ge": "\u2265",
    "approx": "\u2248",
    "sim": "~",
    "thinsp": " ",
    "ensp": " ",
    "emsp": " ",
}

EXTERNAL_CLI_SPECS: list[tuple[str, str, str]] = [
    ("docling", "cli", "Docling CLI"),
    ("mineru", "cli", "MinerU CLI"),
    ("marker", "cli", "Marker CLI"),
    ("grobid", "service", "GROBID REST"),
]

# ---------------------------------------------------------------------------
# Non-circular scholarly metadata & metrology telemetry scorers
# ---------------------------------------------------------------------------


def _fold_ascii(text: str | None) -> str:
    if not text:
        return ""
    decomposed = unicodedata.normalize("NFKD", str(text))
    no_marks = "".join(ch for ch in decomposed if unicodedata.category(ch) != "Mn")
    return re.sub(r"\s+", " ", no_marks).strip().lower()


def title_similarity(pred_title: str | None, gt_title: str | None) -> float | None:
    """Compute bounded ``[0.0, 1.0]`` similarity between extracted and reference titles."""
    gt_clean = _fold_ascii(strip_markdown_artifacts(gt_title or ""))
    if not gt_clean:
        return None
    pred_clean = _fold_ascii(strip_markdown_artifacts(pred_title or ""))
    if not pred_clean:
        return 0.0
    return normalized_edit_similarity(pred_clean, gt_clean)


def _extract_surname(author_str: str) -> str:
    s = _fold_ascii(author_str)
    s = re.sub(r"\([^)]*\)|\[[^\]]*\]", " ", s)
    s = re.sub(r"[†‡§*#0-9]+", " ", s)
    s = re.sub(r"\s+", " ", s).strip(" ,.;:")
    if not s:
        return ""
    if "," in s:
        # Handle "Surname, Given Names" while ignoring trailing suffixes like "Jr."
        head, tail = [p.strip() for p in s.split(",", 1)]
        if tail.rstrip(".") in {"jr", "sr", "ii", "iii", "iv", "phd", "md"}:
            cand = head
        else:
            cand = head
    else:
        cand = s
    cand = cand.replace("'", "").replace("\u2019", "")
    tokens = [
        tok
        for tok in re.findall(r"[a-z]{2,}(?:-[a-z]{2,})*", cand)
        if tok not in {"and", "et", "al", "dr", "prof", "mr", "ms", "mrs", "jr", "sr", "phd", "md"}
    ]
    return tokens[-1] if tokens else ""


def author_f1(pred_authors: Sequence[str], gt_authors: Sequence[str]) -> float | None:
    """Compute multiset F1 over normalized author surnames."""
    gt_surnames = [s for s in (_extract_surname(a) for a in (gt_authors or [])) if s]
    if not gt_surnames:
        return None
    pred_surnames = [s for s in (_extract_surname(a) for a in (pred_authors or [])) if s]
    if not pred_surnames:
        return 0.0

    from collections import Counter

    pc = Counter(pred_surnames)
    gc = Counter(gt_surnames)
    tp = sum((pc & gc).values())
    precision = tp / len(pred_surnames)
    recall = tp / len(gt_surnames)
    return (2.0 * precision * recall / (precision + recall)) if (precision + recall) > 0.0 else 0.0


def _normalize_doi(doi: str | None) -> str:
    if not doi:
        return ""
    s = str(doi).strip()
    s = re.sub(r"^https?://(?:dx\.)?doi\.org/", "", s, flags=re.IGNORECASE)
    s = re.sub(r"^doi:\s*", "", s, flags=re.IGNORECASE)
    m = re.search(r"10\.\d{4,9}/[^\s,;\]\"'>]+", s)
    if m:
        s = m.group(0)
    return s.rstrip(".,;:)]").lower()


def doi_match(pred_doi: str | None, gt_doi: str | None) -> float | None:
    """Return 1.0 on exact normalized DOI match, 0.0 on miss/mismatch, None if GT absent."""
    gt_norm = _normalize_doi(gt_doi)
    if not gt_norm:
        return None
    pred_norm = _normalize_doi(pred_doi)
    if not pred_norm:
        return 0.0
    return 1.0 if pred_norm == gt_norm else 0.0


def rel_bound_rate(measurements: Sequence[dict[str, Any]]) -> float | None:
    """Fraction of extracted SI measurements bound to both an ``entity`` and ``property_name``."""
    if not measurements:
        return None
    bound = sum(
        1
        for m in measurements
        if str(m.get("entity") or "").strip() and str(m.get("property_name") or "").strip()
    )
    return bound / len(measurements)


# ---------------------------------------------------------------------------
# External neural CLI auto-detection
# ---------------------------------------------------------------------------


def detect_external_clis() -> dict[str, dict[str, Any]]:
    """Detect optional third-party scientific PDF tools on PATH / environment."""
    docling_bin = shutil.which("docling")
    mineru_bin = shutil.which("mineru") or shutil.which("magic-pdf")
    marker_bin = shutil.which("marker_single") or shutil.which("marker")
    grobid_url = os.environ.get("GROBID_URL", "").strip()

    return {
        "docling": {
            "available": bool(docling_bin),
            "path": docling_bin,
            "install_hint": "pip install docling",
        },
        "mineru": {
            "available": bool(mineru_bin),
            "path": mineru_bin,
            "install_hint": "pip install magic-pdf  # or mineru",
        },
        "marker": {
            "available": bool(marker_bin),
            "path": marker_bin,
            "install_hint": "pip install marker-pdf",
        },
        "grobid": {
            "available": bool(grobid_url),
            "path": grobid_url or None,
            "install_hint": "docker run -p 8070:8070 lfoppiano/grobid && export GROBID_URL=http://localhost:8070",
        },
    }


# ---------------------------------------------------------------------------
# Shared SI / Anchor Ground-Truth Helpers
# ---------------------------------------------------------------------------


def _serialize_si_quantity(q: Any) -> dict[str, Any] | None:
    val = getattr(q, "value", None)
    if val is None or not math.isfinite(float(val)):
        return None
    item: dict[str, Any] = {
        "value": float(val),
        "unit": str(getattr(q, "unit", "")),
        "source": str(getattr(q, "source", "prose")),
    }
    unc = getattr(q, "uncertainty", None)
    rmin = getattr(q, "range_min", None)
    rmax = getattr(q, "range_max", None)
    if unc is not None and math.isfinite(float(unc)):
        item["uncertainty"] = float(unc)
    if rmin is not None and math.isfinite(float(rmin)):
        item["range_min"] = float(rmin)
    if rmax is not None and math.isfinite(float(rmax)):
        item["range_max"] = float(rmax)
    return item


def _harvest_source_si_quantities(
    prose_segments: Sequence[str],
    tables: Sequence[Sequence[Sequence[str]]],
) -> list[dict[str, Any]]:
    """Harvest SI quantities from clean non-PDF source text + structured source tables."""
    out: list[dict[str, Any]] = []
    for seg in prose_segments:
        clean = seg.strip()
        if not clean:
            continue
        for q in extract_si_quantities(clean, source="prose"):
            ser = _serialize_si_quantity(q)
            if ser is not None:
                out.append(ser)
    for tbl in tables:
        rows = [[str(c or "") for c in row] for row in tbl]
        if len(rows) < 2:
            continue
        for q in extract_table_si_quantities(rows):
            ser = _serialize_si_quantity(q)
            if ser is not None:
                out.append(ser)
        for row in rows[1:]:
            for cell in row:
                clean_cell = cell.strip()
                if not clean_cell:
                    continue
                for q in extract_si_quantities(clean_cell, source="table_cell"):
                    ser = _serialize_si_quantity(q)
                    if ser is not None:
                        out.append(ser)
    return out


def _sample_ordered_anchors(paragraphs: Sequence[str], *, target: int = 16) -> list[str]:
    """Select distinctive ordered multi-word anchor phrases evenly across document paragraphs."""
    candidates: list[str] = []
    for para in paragraphs:
        words = [
            w.strip(".,;:!?()[]{}\"'")
            for w in strip_markdown_artifacts(para).split()
        ]
        words = [w for w in words if w and not re.fullmatch(r"[\d.,+\-*/=<>]+", w)]
        if len(words) < 6:
            continue
        for start in range(0, len(words) - 5, 12):
            phrase = " ".join(words[start : start + 6])
            alpha_chars = sum(c.isalpha() for c in phrase)
            if alpha_chars >= 18 and len(phrase) >= 24 and not re.search(r"\\[a-zA-Z]+", phrase):
                candidates.append(phrase.lower())
                break

    if not candidates:
        return []
    seen: set[str] = set()
    unique: list[str] = []
    for c in candidates:
        if c not in seen:
            seen.add(c)
            unique.append(c)
    if len(unique) <= target:
        return unique
    step = len(unique) / float(target)
    return [unique[min(len(unique) - 1, int(i * step))] for i in range(target)]


# ---------------------------------------------------------------------------
# PMC Open Access JATS (.nxml) Ground-Truth Harvester (stdlib ElementTree)
# ---------------------------------------------------------------------------


def _local_tag(el: ET.Element) -> str:
    tag = el.tag
    if "}" in tag:
        return tag.rsplit("}", 1)[1].lower()
    return tag.lower()


def _parse_xml_tolerant(raw_xml: str) -> ET.Element:
    try:
        return ET.fromstring(raw_xml)
    except ET.ParseError:
        cleaned = re.sub(r"<!DOCTYPE\s+[^[>]*(?:\[[\s\S]*?\])?\s*>", "", raw_xml, count=1)
        cleaned = re.sub(
            r"&([A-Za-z][A-Za-z0-9]*);",
            lambda m: _COMMON_XML_ENTITIES.get(
                m.group(1),
                f"&{m.group(1)};" if m.group(1) in {"amp", "lt", "gt", "quot", "apos"} else " ",
            ),
            cleaned,
        )
        return ET.fromstring(cleaned)


def _format_jats_citation_marker(raw_text: str) -> str:
    txt = re.sub(r"\s+", " ", raw_text or "").strip()
    if not txt:
        return ""
    txt_norm = txt.replace("\u2013", "-").replace("\u2014", "-").replace("\u2212", "-")
    stripped = txt_norm.strip("[]() ")
    if re.fullmatch(r"\d+(?:\s*[-,;\s]\s*\d+)*", stripped):
        return f"[{stripped}]"
    if re.search(r"\b(?:19|20)\d{2}[a-z]?\b", txt) or "et al" in txt.lower():
        if txt.startswith("(") and txt.endswith(")"):
            return txt
        return f"({stripped})"
    return f"[{stripped}]"


def _serialize_jats_inline(
    el: ET.Element,
    *,
    citations: list[str] | None = None,
    skip_floats: bool = True,
) -> str:
    """Serialize an XML element into clean inline text without duplicating <alternatives>."""
    parts: list[str] = []

    def _visit(node: ET.Element) -> None:
        tag = _local_tag(node)
        if skip_floats and tag in {"table-wrap", "table-wrap-group", "fig", "fig-group", "graphic", "media"}:
            return
        if tag == "alternatives":
            chosen: ET.Element | None = None
            for child in list(node):
                if _local_tag(child) == "tex-math" and "".join(child.itertext()).strip():
                    chosen = child
                    break
            if chosen is None:
                for child in list(node):
                    if _local_tag(child) == "math":
                        chosen = child
                        break
            if chosen is not None:
                _visit(chosen)
            return
        if tag == "tex-math":
            raw_tex = "".join(node.itertext())
            raw_tex = re.sub(r"\\documentclass[\s\S]*?\\begin\{document\}", "", raw_tex)
            raw_tex = raw_tex.replace(r"\end{document}", "")
            parts.append(" " + _clean_simple_tex(raw_tex, strip_edges=True) + " ")
            return
        if tag == "xref":
            ref_type = (node.attrib.get("ref-type") or "").lower()
            raw_x = "".join(node.itertext()).strip()
            if ref_type == "bibr" and raw_x:
                marker = _format_jats_citation_marker(raw_x)
                if citations is not None and marker:
                    citations.append(marker)
                # Avoid double-bracketing when surrounding XML text is "[<xref>1</xref>]".
                prev = "".join(parts)
                if prev.rstrip().endswith("[") or not marker.startswith("["):
                    parts.append(raw_x)
                else:
                    parts.append(marker)
                return
        if tag == "sup":
            has_xref = any(_local_tag(ch) == "xref" for ch in node.iter())
            if not has_xref and len(list(node)) == 0:
                txt = (node.text or "").strip()
                if txt and re.fullmatch(r"[-+0-9]+", txt):
                    parts.append(txt.translate(_SUPERSCRIPT_MAP))
                    return
        if tag == "sub" and len(list(node)) == 0:
            txt = (node.text or "").strip()
            if txt and re.fullmatch(r"[0-9]+", txt):
                parts.append(txt.translate(_SUBSCRIPT_MAP))
                return
        if tag == "break":
            parts.append("\n")
            return

        if node.text:
            parts.append(node.text)
        for child in list(node):
            _visit(child)
            if child.tail:
                parts.append(child.tail)

    _visit(el)
    joined = "".join(parts).replace("\u00a0", " ")
    return re.sub(r"[ \t]+", " ", joined).strip()


def _jats_table_to_html(table_el: ET.Element) -> str:
    """Convert a namespace-arbitrary JATS ``<table>`` into clean HTML for ``_parse_html_table``."""
    out: list[str] = ["<table>"]

    def _emit_row(row_el: ET.Element) -> None:
        out.append("<tr>")
        for cell_el in list(row_el):
            cell_tag = _local_tag(cell_el)
            if cell_tag not in {"th", "td"}:
                continue
            attrs = []
            for span_attr in ("rowspan", "colspan"):
                raw_sp = cell_el.attrib.get(span_attr)
                if raw_sp and raw_sp.isdigit() and int(raw_sp) > 1:
                    attrs.append(f'{span_attr}="{int(raw_sp)}"')
            attr_s = (" " + " ".join(attrs)) if attrs else ""
            txt = _serialize_jats_inline(cell_el, citations=None, skip_floats=True)
            txt = re.sub(r"\s+", " ", txt).strip()
            out.append(f"<{cell_tag}{attr_s}>{html.escape(txt)}</{cell_tag}>")
        out.append("</tr>")

    for child in list(table_el):
        ctag = _local_tag(child)
        if ctag in {"thead", "tbody", "tfoot"}:
            sect_tag = "tbody" if ctag == "tfoot" else ctag
            out.append(f"<{sect_tag}>")
            for sub in list(child):
                if _local_tag(sub) == "tr":
                    _emit_row(sub)
            out.append(f"</{sect_tag}>")
        elif ctag == "tr":
            _emit_row(child)
    out.append("</table>")
    return "".join(out)


def parse_pmc_jats_ground_truth(
    nxml_path: str | Path,
    *,
    doc_id: str | None = None,
) -> dict[str, Any]:
    """Parse an official PubMed Central Open Access JATS ``.nxml`` file into benchmark GT."""
    src = Path(nxml_path)
    raw_xml = src.read_text(encoding="utf-8", errors="replace")
    root = _parse_xml_tolerant(raw_xml)
    article_el = (
        root
        if _local_tag(root) == "article"
        else next((el for el in root.iter() if _local_tag(el) == "article"), root)
    )

    # Locate front/body/back/floats-group by local tag name
    front_el = next((el for el in list(article_el) if _local_tag(el) == "front"), None)
    body_el = next((el for el in list(article_el) if _local_tag(el) == "body"), None)
    back_el = next((el for el in list(article_el) if _local_tag(el) == "back"), None)
    floats_el = next((el for el in list(article_el) if _local_tag(el) == "floats-group"), None)

    title = ""
    authors: list[str] = []
    doi = ""
    pmcid = ""
    abstract_paras: list[str] = []

    if front_el is not None:
        for el in front_el.iter():
            tag = _local_tag(el)
            if tag == "article-title" and not title:
                title = _serialize_jats_inline(el)
            elif tag == "article-id":
                id_type = (el.attrib.get("pub-id-type") or "").lower()
                val = "".join(el.itertext()).strip()
                if id_type == "doi" and not doi and val:
                    doi = val
                elif id_type in {"pmc", "pmcid"} and not pmcid and val:
                    pmcid = val if val.upper().startswith("PMC") else f"PMC{val}"
            elif tag == "contrib" and (el.attrib.get("contrib-type") or "author").lower() == "author":
                given = ""
                surname = ""
                string_name = ""
                for sub in el.iter():
                    stag = _local_tag(sub)
                    if stag == "given-names" and not given:
                        given = " ".join("".join(sub.itertext()).split())
                    elif stag == "surname" and not surname:
                        surname = " ".join("".join(sub.itertext()).split())
                    elif stag == "string-name" and not string_name:
                        string_name = " ".join("".join(sub.itertext()).split())
                full_name = f"{given} {surname}".strip() if (given or surname) else string_name
                if full_name:
                    authors.append(full_name)
            elif tag == "abstract":
                for p_el in list(el):
                    ptag = _local_tag(p_el)
                    if ptag == "p":
                        ptxt = _serialize_jats_inline(p_el)
                        if ptxt:
                            abstract_paras.append(ptxt)
                    elif ptag == "sec":
                        st = next((c for c in list(p_el) if _local_tag(c) == "title"), None)
                        if st is not None:
                            st_txt = _serialize_jats_inline(st)
                            if st_txt:
                                abstract_paras.append(st_txt)
                        for sp in list(p_el):
                            if _local_tag(sp) == "p":
                                sptxt = _serialize_jats_inline(sp)
                                if sptxt:
                                    abstract_paras.append(sptxt)

    headings: list[list[Any]] = []
    if title:
        headings.append([1, title])
    if abstract_paras:
        headings.append([2, "Abstract"])

    citations: list[str] = []
    prose_segments: list[str] = []
    body_paragraphs: list[str] = []
    if title:
        prose_segments.append(title)
    if abstract_paras:
        prose_segments.extend(abstract_paras)
        body_paragraphs.extend(abstract_paras)

    def _walk_sec(sec_el: ET.Element, depth: int) -> None:
        title_el = next((c for c in list(sec_el) if _local_tag(c) == "title"), None)
        if title_el is not None:
            sec_title = _serialize_jats_inline(title_el, citations=None)
            if sec_title:
                headings.append([min(4, depth + 2), sec_title])
                prose_segments.append(sec_title)
        for child in list(sec_el):
            ctag = _local_tag(child)
            if ctag == "p":
                ptxt = _serialize_jats_inline(child, citations=citations, skip_floats=True)
                if ptxt:
                    prose_segments.append(ptxt)
                    body_paragraphs.append(ptxt)
            elif ctag == "list":
                for li in list(child):
                    litxt = _serialize_jats_inline(li, citations=citations, skip_floats=True)
                    if litxt:
                        prose_segments.append(litxt)
            elif ctag == "disp-quote":
                qtxt = _serialize_jats_inline(child, citations=citations, skip_floats=True)
                if qtxt:
                    prose_segments.append(qtxt)
            elif ctag == "sec":
                _walk_sec(child, depth + 1)

    if body_el is not None:
        for child in list(body_el):
            ctag = _local_tag(child)
            if ctag == "p":
                ptxt = _serialize_jats_inline(child, citations=citations, skip_floats=True)
                if ptxt:
                    prose_segments.append(ptxt)
                    body_paragraphs.append(ptxt)
            elif ctag == "sec":
                _walk_sec(child, 0)

    # Extract tables from <table-wrap> elements across body + floats-group (deduplicated by element id)
    tables: list[list[list[str]]] = []
    table_captions: list[str] = []
    image_only_table_count = 0
    seen_tw_ids: set[int] = set()
    search_roots = [el for el in (body_el, floats_el) if el is not None]
    for sroot in search_roots:
        for tw in sroot.iter():
            if _local_tag(tw) != "table-wrap" or id(tw) in seen_tw_ids:
                continue
            seen_tw_ids.add(id(tw))
            label_el = next((c for c in list(tw) if _local_tag(c) == "label"), None)
            cap_el = next((c for c in list(tw) if _local_tag(c) == "caption"), None)
            cap_txt = " ".join(
                part
                for part in (
                    _serialize_jats_inline(label_el) if label_el is not None else "",
                    _serialize_jats_inline(cap_el) if cap_el is not None else "",
                )
                if part
            ).strip()
            if cap_txt:
                table_captions.append(cap_txt)
                prose_segments.append(cap_txt)

            tbl_el = next((c for c in tw.iter() if _local_tag(c) == "table"), None)
            if tbl_el is None:
                if any(_local_tag(c) in {"graphic", "media"} for c in tw.iter()):
                    image_only_table_count += 1
                continue

            html_str = _jats_table_to_html(tbl_el)
            norm_rows, hdr_rows, col_headers, _ = adapters_mod._parse_html_table(html_str)
            if hdr_rows > 1 and col_headers and norm_rows and len(col_headers) == len(norm_rows[0]):
                flat_rows = [list(col_headers)] + [list(r) for r in norm_rows[hdr_rows:]]
            else:
                flat_rows = [list(r) for r in norm_rows]
            if len(flat_rows) >= 2 and max((len(r) for r in flat_rows), default=0) >= 2:
                tables.append(flat_rows)

    # Figure captions in prose
    seen_fig_ids: set[int] = set()
    for sroot in search_roots:
        for fig in sroot.iter():
            if _local_tag(fig) != "fig" or id(fig) in seen_fig_ids:
                continue
            seen_fig_ids.add(id(fig))
            label_el = next((c for c in list(fig) if _local_tag(c) == "label"), None)
            cap_el = next((c for c in list(fig) if _local_tag(c) == "caption"), None)
            fcap = " ".join(
                part
                for part in (
                    _serialize_jats_inline(label_el) if label_el is not None else "",
                    _serialize_jats_inline(cap_el) if cap_el is not None else "",
                )
                if part
            ).strip()
            if fcap:
                prose_segments.append(fcap)

    # Back matter and bibliography references (under <back> OR nested inside <body>/<sec> in Europe PMC XML)
    ref_texts: list[str] = []
    seen_ref_ids: set[int] = set()
    for rl_el in article_el.iter():
        if _local_tag(rl_el) != "ref-list":
            continue
        for ref_el in rl_el.iter():
            if _local_tag(ref_el) == "ref" and id(ref_el) not in seen_ref_ids:
                seen_ref_ids.add(id(ref_el))
                rtxt = _serialize_jats_inline(ref_el, citations=None, skip_floats=True)
                if rtxt:
                    ref_texts.append(rtxt)

    if back_el is not None:
        for child in list(back_el):
            ctag = _local_tag(child)
            if ctag in {"ack", "notes", "sec"}:
                btxt = _serialize_jats_inline(child, citations=None, skip_floats=True)
                if btxt:
                    prose_segments.append(btxt)

    all_ref_segments = list(prose_segments)
    for tbl in tables:
        all_ref_segments.append("\n".join(" ".join(c for c in row if c) for row in tbl))
    all_ref_segments.extend(ref_texts)
    reference_text = "\n\n".join(seg for seg in all_ref_segments if seg.strip())

    si_quantities = _harvest_source_si_quantities(prose_segments, tables)
    ordered_anchors = _sample_ordered_anchors(body_paragraphs)
    resolved_id = doc_id or pmcid or src.parent.name or src.stem

    return {
        "doc_id": resolved_id,
        "suite": "pmc_oa",
        "source_path": str(src),
        "has_body": body_el is not None,
        "title": title,
        "authors": authors,
        "doi": doi,
        "pmcid": pmcid,
        "reference_text": reference_text,
        "ordered_anchors": ordered_anchors,
        "headings": headings,
        "tables": tables,
        "table_captions": table_captions,
        "image_only_table_count": image_only_table_count,
        "si_quantities": si_quantities,
        "si_gt_source": "publisher_xml_source",
        "relational_measurements": [],
        "citations": citations,
        "negative_controls": [],
        "reference_count": len(ref_texts),
    }


# ---------------------------------------------------------------------------
# Wild arXiv LaTeX (.tex / .tar.gz / .gz) Ground-Truth Harvester
# ---------------------------------------------------------------------------


def _decode_bytes_tolerant(raw: bytes) -> str:
    try:
        return raw.decode("utf-8")
    except UnicodeDecodeError:
        return raw.decode("latin-1", errors="replace")


def _load_arxiv_tex_bundle(source_path: Path) -> tuple[str, dict[str, str], str]:
    """Load an arXiv LaTeX source bundle (dir, tar, gz, or ``.tex``) safely into memory."""
    if source_path.is_dir():
        files: dict[str, str] = {}
        for fpath in sorted(source_path.rglob("*")):
            if fpath.is_file() and fpath.suffix.lower() in {".tex", ".bbl", ".sty"}:
                rel = fpath.relative_to(source_path).as_posix()
                files[rel] = _decode_bytes_tolerant(fpath.read_bytes())
        return _select_main_tex(files), files, "directory"

    raw_bytes = source_path.read_bytes()
    if raw_bytes.startswith(b"%PDF-"):
        raise ValueError(f"arXiv source {source_path} is PDF-only (no LaTeX source available)")

    files = {}
    fmt = "tex"
    if tarfile.is_tarfile(source_path):
        fmt = "tar"
        with tarfile.open(source_path, "r:*") as tf:
            for member in tf.getmembers():
                if not member.isfile():
                    continue
                norm_name = os.path.normpath(member.name).replace("\\", "/")
                if norm_name.startswith("/") or norm_name.startswith("../") or "/../" in norm_name:
                    continue
                if norm_name.startswith("./"):
                    norm_name = norm_name[2:]
                if Path(norm_name).suffix.lower() in {".tex", ".bbl"}:
                    extracted = tf.extractfile(member)
                    if extracted is not None:
                        files[norm_name] = _decode_bytes_tolerant(extracted.read())
    elif raw_bytes[:2] == b"\x1f\x8b":
        fmt = "gz"
        dec = gzip.decompress(raw_bytes)
        if dec.startswith(b"%PDF-"):
            raise ValueError(f"arXiv gzipped payload {source_path} is PDF-only")
        files["main.tex"] = _decode_bytes_tolerant(dec)
    else:
        files[source_path.name] = _decode_bytes_tolerant(raw_bytes)

    return _select_main_tex(files), files, fmt


def _select_main_tex(files: dict[str, str]) -> str:
    tex_names = [k for k in files if k.lower().endswith(".tex")]
    if not tex_names:
        raise ValueError("No .tex files found inside arXiv source bundle")

    def _score(name: str) -> tuple[int, int, int, int]:
        src = files[name]
        has_docclass = 1 if re.search(r"\\documentclass\b", src) else 0
        has_begindoc = 1 if r"\begin{document}" in src else 0
        pref_name = 1 if Path(name).stem.lower() in {"main", "paper", "ms", "article", "manuscript"} else 0
        sec_count = len(re.findall(r"\\(?:section|input|include)\b", src))
        return (has_docclass + has_begindoc, pref_name, sec_count, len(src))

    return max(tex_names, key=_score)


def _expand_tex_inputs(
    entry_name: str,
    files: dict[str, str],
    *,
    depth: int = 0,
    visited: frozenset[str] = frozenset(),
) -> str:
    if depth >= 8 or entry_name in visited or entry_name not in files:
        return files.get(entry_name, "")
    new_visited = visited | {entry_name}
    src = _strip_tex_comments(files[entry_name])
    entry_dir = str(Path(entry_name).parent)

    def _resolve_target(raw_target: str) -> str | None:
        t = raw_target.strip().strip('"').strip("'")
        if not t:
            return None
        candidates = [t, f"{t}.tex"]
        if entry_dir and entry_dir != ".":
            candidates.extend([f"{entry_dir}/{t}", f"{entry_dir}/{t}.tex"])
        for cand in candidates:
            norm = os.path.normpath(cand).replace("\\", "/")
            if norm in files:
                return norm
        # Basename fallback if bundle has flat naming mismatch
        t_base = Path(t if t.endswith(".tex") else f"{t}.tex").name
        for fname in files:
            if Path(fname).name == t_base and fname.lower().endswith(".tex"):
                return fname
        return None

    pattern = re.compile(r"\\(?:input|include)\s*\{([^{}]+)\}")

    def _repl(m: re.Match[str]) -> str:
        resolved = _resolve_target(m.group(1))
        if resolved is None:
            return ""
        return _expand_tex_inputs(resolved, files, depth=depth + 1, visited=new_visited)

    return pattern.sub(_repl, src)


def _extract_preamble_macros(preamble: str) -> dict[str, str]:
    macros: dict[str, str] = {}
    pat = re.compile(r"\\(?:newcommand|renewcommand|providecommand)\*?\s*\{\\([A-Za-z]+)\}\s*")
    for m in pat.finditer(preamble):
        cur = m.end()
        if cur < len(preamble) and preamble[cur] == "[":
            # Skip macros with arguments for safety.
            continue
        parsed = _extract_balanced(preamble, cur, "{", "}")
        if not parsed:
            continue
        body, _ = parsed
        if len(body) <= 120 and "#" not in body and f"\\{m.group(1)}" not in body:
            macros[f"\\{m.group(1)}"] = body
    return macros


def _expand_simple_macros(text: str, macros: dict[str, str]) -> str:
    if not macros:
        return text
    ordered = sorted(macros.items(), key=lambda kv: len(kv[0]), reverse=True)
    out = text
    for _ in range(2):
        prev = out
        for name, body in ordered:
            out = re.sub(re.escape(name) + r"(?![A-Za-z])", lambda _m, b=body: b, out)
        if out == prev:
            break
    return out


_TEX_SYMBOL_MAP: tuple[tuple[str, str], ...] = (
    (r"\degreeCelsius", "°C"),
    (r"\degree", "°"),
    (r"\deg", "°"),
    (r"^{\circ}", "°"),
    (r"^\circ", "°"),
    (r"\circ", "°"),
    (r"\pm", "±"),
    (r"\mp", "∓"),
    (r"\times", "×"),
    (r"\cdot", "·"),
    (r"\approx", "≈"),
    (r"\sim", "~"),
    (r"\Omega", "Ω"),
    (r"\Delta", "Δ"),
    (r"\mu", "µ"),
    (r"\alpha", "α"),
    (r"\beta", "β"),
    (r"\gamma", "γ"),
    (r"\langle", "<"),
    (r"\rangle", ">"),
    (r"\leq", "≤"),
    (r"\le", "≤"),
    (r"\geq", "≥"),
    (r"\ge", "≥"),
)


def _strip_tex_commands_balanced(
    text: str,
    commands: Sequence[str],
    *,
    replace_with: str = "",
) -> str:
    """Remove TeX commands along with optional ``[...]`` and required balanced ``{...}`` args."""
    s = text
    for cmd in commands:
        pat = re.compile(rf"\\{re.escape(cmd)}\*?(?![A-Za-z])")
        chunks: list[str] = []
        idx = 0
        while True:
            m = pat.search(s, idx)
            if m is None:
                chunks.append(s[idx:])
                break
            chunks.append(s[idx : m.start()])
            parsed = _read_opt_and_req_args(s, m.end(), 1, allow_opt=True)
            if parsed is None:
                # Consume any trailing optional arg even when no brace arg follows.
                cur = m.end()
                while cur < len(s) and s[cur] in " \t\r\n":
                    cur += 1
                if cur < len(s) and s[cur] == "[":
                    opt = _extract_balanced(s, cur, "[", "]")
                    if opt is not None:
                        cur = opt[1]
                idx = cur
            else:
                _, req, next_pos = parsed
                if replace_with and req and req[0].strip():
                    chunks.append(replace_with)
                idx = next_pos
        s = "".join(chunks)
    return s


def _clean_wild_tex_text(
    raw_tex: str,
    *,
    cite_map: dict[str, str],
    citations: list[str] | None,
) -> str:
    """Clean wild arXiv LaTeX text, expanding ``siunitx``, ``\\cite``, formatting, and math."""
    if not raw_tex:
        return ""
    s = _strip_tex_commands_balanced(
        raw_tex,
        ("ref", "eqref", "pageref", "cref", "Cref"),
        replace_with="1",
    )
    s = _strip_tex_commands_balanced(
        s,
        (
            "label", "bibliographystyle", "bibliography", "usepackage",
            "vspace", "hspace", "setlength", "addtolength",
            "graphicspath", "includegraphics", "thanks", "footnote",
            "orcidlink", "orcid", "altaffilmark", "corref",
        ),
    )

    # Expand siunitx and cite macros cleanly
    macro_re = re.compile(
        r"\\(?P<cmd>qtyrange|SIrange|qty|SI|unit|si|num|citeauthor|citeyear|citenum|citep|citet|citealp|citealt|cite)\*?\b"
    )
    out: list[str] = []
    i = 0
    while i < len(s):
        m = macro_re.search(s, i)
        if m is None:
            out.append(s[i:])
            break
        if m.start() > i:
            out.append(s[i : m.start()])
        cmd = m.group("cmd")
        if cmd in {"qty", "SI"}:
            parsed = _read_opt_and_req_args(s, m.end(), 2, allow_opt=True)
            if parsed:
                _, args, next_pos = parsed
                unit = resolve_siunitx_unit(args[1])
                try:
                    disp = _parse_si_value_expr(args[0])["display"]
                except Exception:
                    disp = _clean_simple_tex(args[0], strip_edges=True)
                out.append(f"{disp}{'%' if unit == '%' else ' ' + unit}".strip())
                i = next_pos
                continue
        elif cmd in {"qtyrange", "SIrange"}:
            parsed = _read_opt_and_req_args(s, m.end(), 3, allow_opt=True)
            if parsed:
                _, args, next_pos = parsed
                unit = resolve_siunitx_unit(args[2])
                a0 = _clean_simple_tex(args[0], strip_edges=True)
                a1 = _clean_simple_tex(args[1], strip_edges=True)
                out.append(f"{a0}–{a1} {unit}".strip())
                i = next_pos
                continue
        elif cmd in {"unit", "si"}:
            parsed = _read_opt_and_req_args(s, m.end(), 1, allow_opt=True)
            if parsed:
                _, args, next_pos = parsed
                out.append(resolve_siunitx_unit(args[0]))
                i = next_pos
                continue
        elif cmd == "num":
            parsed = _read_opt_and_req_args(s, m.end(), 1, allow_opt=True)
            if parsed:
                _, args, next_pos = parsed
                try:
                    out.append(_parse_si_value_expr(args[0])["display"])
                except Exception:
                    out.append(_clean_simple_tex(args[0], strip_edges=True))
                i = next_pos
                continue
        elif "cite" in cmd:
            parsed = _read_opt_and_req_args(s, m.end(), 1, allow_opt=True)
            if parsed:
                _, args, next_pos = parsed
                keys = [k.strip() for k in args[0].split(",") if k.strip()]
                resolved = [cite_map[k] for k in keys if k in cite_map]
                if resolved and citations is not None:
                    citations.extend(resolved)
                if resolved and all(r.startswith("[") and r.endswith("]") for r in resolved):
                    out.append(" [" + ", ".join(r[1:-1] for r in resolved) + "]")
                elif resolved:
                    out.append(" [" + ", ".join(resolved) + "]")
                else:
                    # Keep spacing intact without emitting unresolved raw BibTeX keys like Zhang_2015.
                    out.append(" ")
                i = next_pos
                continue
        out.append(m.group(0))
        i = m.end()

    cleaned = "".join(out)
    # Replace common math/physics LaTeX symbols BEFORE accent unescaping and unknown-macro stripping.
    for tex_sym, uni_sym in _TEX_SYMBOL_MAP:
        cleaned = re.sub(re.escape(tex_sym) + r"(?![A-Za-z])", uni_sym, cleaned)
    # Safe LaTeX diacritic unescaping (does not clobber \circ, \cos, \cdot, \vspace, \hfill).
    cleaned = re.sub(r'\\["\'`^~=.](?:\{([A-Za-z])\}|([A-Za-z]))', r"\1\2", cleaned)
    cleaned = re.sub(r'\\(?:u|v|H|c)(?:\{([A-Za-z])\}|\s+([A-Za-z])(?![A-Za-z]))', r"\1\2", cleaned)
    cleaned = cleaned.replace(r"\ss", "ss").replace(r"\o", "o").replace(r"\O", "O").replace(r"\ae", "ae").replace(r"\l", "l").replace(r"\L", "L")
    # Remove remaining \begin{...} / \end{...} layout tags and clean common formatting
    cleaned = re.sub(r"\\(?:begin|end)\{[^{}]*\}(?:\[[^\]]*\])?", " ", cleaned)
    cleaned = _clean_simple_tex(cleaned, strip_edges=True)
    # Strip leftover unknown zero-arg control words (keeping numbers/units intact)
    cleaned = re.sub(r"\\[a-zA-Z]+\*?\b", " ", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned


def _split_tabular_rows_outside_braces(body: str) -> list[str]:
    rows: list[str] = []
    cur: list[str] = []
    depth = 0
    i = 0
    n = len(body)
    while i < n:
        ch = body[i]
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth = max(0, depth - 1)
        elif ch == "\\" and i + 1 < n and body[i + 1] == "\\" and depth == 0:
            j = i + 2
            while j < n and body[j] in " \t":
                j += 1
            if j < n and body[j] == "[":
                opt = _extract_balanced(body, j, "[", "]")
                if opt is not None:
                    j = opt[1]
            rows.append("".join(cur))
            cur = []
            i = j
            continue
        cur.append(ch)
        i += 1
    if "".join(cur).strip():
        rows.append("".join(cur))
    return rows


def _extract_wild_arxiv_tables(
    body_tex: str,
    *,
    cite_map: dict[str, str],
) -> tuple[list[list[list[str]]], list[str], str]:
    """Extract tables (``tabular``/``tabular*``/``tabularx``/``tabulary``) and captions."""
    tables: list[list[list[str]]] = []
    captions: list[str] = []

    cap_re = re.compile(r"\\begin\{table\*?\}(?:\[[^\]]*\])?([\s\S]*?)\\end\{table\*?\}")
    for cm in cap_re.finditer(body_tex):
        block = cm.group(1)
        mcap = re.search(r"\\caption\*?\b", block)
        if mcap:
            parsed = _read_opt_and_req_args(block, mcap.end(), 1, allow_opt=True)
            if parsed:
                c_txt = _clean_wild_tex_text(parsed[1][0], cite_map=cite_map, citations=None)
                if c_txt:
                    captions.append(c_txt)

    tab_start_re = re.compile(r"\\begin\{(?P<env>tabular\*|tabularx|tabulary|tabular)\}")
    pos = 0
    stripped_parts: list[str] = []
    while pos < len(body_tex):
        tm = tab_start_re.search(body_tex, pos)
        if tm is None:
            stripped_parts.append(body_tex[pos:])
            break
        stripped_parts.append(body_tex[pos : tm.start()])
        env_name = tm.group("env")
        end_tag = f"\\end{{{env_name}}}"
        end_idx = body_tex.find(end_tag, tm.end())
        if end_idx == -1:
            pos = tm.end()
            continue

        cur = tm.end()
        while cur < end_idx and body_tex[cur] in " \t\r\n":
            cur += 1
        if cur < end_idx and body_tex[cur] == "[":
            opt = _extract_balanced(body_tex, cur, "[", "]")
            if opt is not None:
                cur = opt[1]
        n_brace_args = 2 if env_name in {"tabular*", "tabularx", "tabulary"} else 1
        for _ in range(n_brace_args):
            while cur < end_idx and body_tex[cur] in " \t\r\n":
                cur += 1
            if cur < end_idx and body_tex[cur] == "{":
                arg_res = _extract_balanced(body_tex, cur, "{", "}")
                if arg_res is not None:
                    cur = arg_res[1]

        tab_body = body_tex[cur:end_idx]
        pos = end_idx + len(end_tag)

        # Clean rule macros and parse rows
        rule_less = re.sub(
            r"\\(?:toprule|midrule|bottomrule|hline|addlinespace|endfirsthead|endhead|endfoot|endlastfoot)\b",
            "",
            tab_body,
        )
        rule_less = re.sub(r"\\cmidrule(?:\([^)]*\))?\{[^{}]*\}", "", rule_less)
        rule_less = re.sub(r"\\cline\{[^{}]*\}", "", rule_less)
        rule_less = re.sub(r"\\rowcolor(?:\[[^\]]*\])?\{[^{}]*\}", "", rule_less)

        has_midrule = r"\midrule" in tab_body or r"\hline" in tab_body
        hdr_rows_raw = 1
        if r"\midrule" in tab_body:
            hdr_part = tab_body.split(r"\midrule", 1)[0]
            hdr_rows_raw = max(1, len([ln for ln in _split_tabular_rows_outside_braces(hdr_part) if ln.strip()]))

        raw_rows = _split_tabular_rows_outside_braces(rule_less)
        parsed_grid: list[list[str]] = []
        span_map: dict[tuple[int, int], tuple[int, int]] = {}

        for r_idx, raw_r in enumerate(raw_rows):
            if not raw_r.strip():
                continue
            raw_cells = _split_latex_table_row(raw_r)
            row_cells: list[str] = []
            c_idx = 0
            for raw_c in raw_cells:
                colspan = 1
                rowspan = 1
                inner = raw_c.strip()
                if inner.startswith(r"\multicolumn"):
                    mc = _read_opt_and_req_args(inner, len(r"\multicolumn"), 3, allow_opt=False)
                    if mc:
                        try:
                            colspan = max(1, int(mc[1][0].strip()))
                        except ValueError:
                            colspan = 1
                        inner = mc[1][2].strip()
                if inner.startswith(r"\multirow"):
                    mr = _read_opt_and_req_args(inner, len(r"\multirow"), 3, allow_opt=False)
                    if mr:
                        try:
                            rowspan = max(1, int(mr[1][0].strip()))
                        except ValueError:
                            rowspan = 1
                        inner = mr[1][2].strip()
                txt = _clean_wild_tex_text(inner, cite_map=cite_map, citations=None)
                if colspan > 1 or rowspan > 1:
                    span_map[(len(parsed_grid), c_idx)] = (rowspan, colspan)
                row_cells.append(txt)
                if colspan > 1:
                    row_cells.extend([""] * (colspan - 1))
                c_idx += colspan
            if any(c.strip() for c in row_cells):
                parsed_grid.append(row_cells)

        n_cols = max((len(r) for r in parsed_grid), default=0)
        if len(parsed_grid) >= 2 and n_cols >= 2:
            norm_input = [r + [""] * (n_cols - len(r)) for r in parsed_grid]
            if has_midrule and hdr_rows_raw > 1 and hdr_rows_raw < len(norm_input):
                hdr_rows, col_headers, norm_rows = infer_multicolumn_headers(
                    norm_input, header_row_count=hdr_rows_raw, span_map=span_map
                )
                flat = [list(col_headers)] + [list(r) for r in norm_rows[hdr_rows:]]
            else:
                flat = norm_input
            tables.append(flat)

    return tables, captions, "".join(stripped_parts)


def parse_arxiv_tex_ground_truth(
    source_path: str | Path,
    *,
    doc_id: str | None = None,
) -> dict[str, Any]:
    """Parse an official arXiv ``.tex`` / ``.tar.gz`` / ``.gz`` bundle into benchmark GT."""
    src = Path(source_path)
    main_name, files, src_fmt = _load_arxiv_tex_bundle(src)
    expanded = _expand_tex_inputs(main_name, files)

    m_begin = re.search(r"\\begin\{document\}", expanded)
    m_end = re.search(r"\\end\{document\}", expanded)
    preamble = expanded[: m_begin.start()] if m_begin else ""
    body = expanded[m_begin.end() : (m_end.start() if m_end else len(expanded))] if m_begin else expanded

    macros = _extract_preamble_macros(preamble)
    body = _expand_simple_macros(body, macros)

    # Inline .bbl file if no embedded \begin{thebibliography}
    if r"\begin{thebibliography}" not in body:
        bbl_contents = [
            _strip_tex_comments(txt)
            for fname, txt in sorted(files.items())
            if fname.lower().endswith(".bbl")
        ]
        if bbl_contents:
            body = body + "\n" + "\n".join(bbl_contents)

    cite_map, bib_entries, body_no_bib = _parse_bibliography(body)

    # Extract title, authors, DOI, abstract from full document (expanding preamble macros too)
    full_for_front = _expand_simple_macros(preamble, macros) + "\n" + body_no_bib
    title = ""
    tm = re.search(r"\\title\*?\b", full_for_front)
    if tm:
        parsed_t = _read_opt_and_req_args(full_for_front, tm.end(), 1, allow_opt=True)
        if parsed_t:
            title = _clean_wild_tex_text(parsed_t[1][0], cite_map=cite_map, citations=None)

    authors: list[str] = []
    for am in re.finditer(r"\\author\*?\b", full_for_front):
        parsed_a = _read_opt_and_req_args(full_for_front, am.end(), 1, allow_opt=True)
        if not parsed_a:
            continue
        raw_auth = _strip_tex_commands_balanced(
            parsed_a[1][0],
            (
                "affil", "affiliation", "address", "inst", "email",
                "orcid", "orcidlink", "altaffiliation", "altaffilmark",
                "thanks", "fnref", "corref",
            ),
        )
        raw_auth = re.sub(r"\$\^\{[^}]*\}\$|\^\d+", "", raw_auth)
        parts = re.split(r"\\and\b|\\\\|\n|,(?![^{]*\})", raw_auth)
        for p in parts:
            cand = _clean_wild_tex_text(p, cite_map=cite_map, citations=None).strip(" ,.;:")
            if cand and len(cand) >= 3 and re.search(r"[A-Za-z]{2,}", cand):
                authors.append(cand)

    doi = ""
    doi_m = re.search(r"10\.\d{4,9}/[^\s,;\]}\"'>]+", full_for_front)
    if doi_m:
        doi = doi_m.group(0).rstrip(".")

    abstract_text = ""
    abs_m = re.search(r"\\begin\{abstract\}([\s\S]*?)\\end\{abstract\}", body_no_bib)
    if abs_m:
        abstract_text = _clean_wild_tex_text(abs_m.group(1), cite_map=cite_map, citations=None)

    # Extract headings in order
    headings: list[list[Any]] = []
    if title:
        headings.append([1, title])
    if abstract_text:
        headings.append([2, "Abstract"])

    sec_re = re.compile(r"\\(?P<cmd>section|subsection|subsubsection)\*?\b")
    level_map = {"section": 2, "subsection": 3, "subsubsection": 4}
    sec_pos = 0
    while True:
        sm = sec_re.search(body_no_bib, sec_pos)
        if sm is None:
            break
        parsed_s = _read_opt_and_req_args(body_no_bib, sm.end(), 1, allow_opt=True)
        if parsed_s:
            htxt = _clean_wild_tex_text(parsed_s[1][0], cite_map=cite_map, citations=None)
            if htxt:
                headings.append([level_map[sm.group("cmd")], htxt])
            sec_pos = parsed_s[2]
        else:
            sec_pos = sm.end()

    # Extract tables before prose cleaning so table numbers are only counted once in tables
    tables, table_captions, body_no_tables = _extract_wild_arxiv_tables(
        body_no_bib, cite_map=cite_map
    )

    citations: list[str] = []
    # Strip frontmatter, affiliation blocks, and ORCID tags before prose/SI extraction
    prose_body = _strip_tex_commands_balanced(
        body_no_tables,
        (
            "title", "author", "affiliation", "affil", "address", "collaboration",
            "email", "homepage", "altaffiliation", "altaffilmark", "thanks",
            "orcidlink", "orcid", "keywords", "pacs", "preprint", "date",
            "maketitle", "tableofcontents", "noaffiliation", "cortext", "fnref", "fntext",
        ),
    )
    prose_body = re.sub(
        r"\\(?:maketitle|tableofcontents|noaffiliation|and)\*?(?![A-Za-z])",
        " ",
        prose_body,
    )
    paragraphs: list[str] = []
    if abstract_text:
        paragraphs.append(abstract_text)
    for raw_para in re.split(r"\n\s*\n", prose_body):
        cleaned_p = _clean_wild_tex_text(raw_para, cite_map=cite_map, citations=citations)
        if cleaned_p and len(cleaned_p) >= 8:
            paragraphs.append(cleaned_p)

    prose_segments = ([title] if title else []) + paragraphs + table_captions
    all_ref_segments = list(prose_segments)
    for tbl in tables:
        all_ref_segments.append("\n".join(" ".join(c for c in row if c) for row in tbl))
    for be in bib_entries:
        if be.get("raw"):
            all_ref_segments.append(str(be["raw"]))
    reference_text = "\n\n".join(seg for seg in all_ref_segments if seg.strip())

    si_quantities = _harvest_source_si_quantities(prose_segments, tables)
    ordered_anchors = _sample_ordered_anchors(paragraphs)
    resolved_id = doc_id or src.parent.name or src.stem

    return {
        "doc_id": resolved_id,
        "suite": "arxiv",
        "source_path": str(src),
        "source_format": src_fmt,
        "main_tex": main_name,
        "title": title,
        "authors": authors,
        "doi": doi,
        "reference_text": reference_text,
        "ordered_anchors": ordered_anchors,
        "headings": headings,
        "tables": tables,
        "table_captions": table_captions,
        "si_quantities": si_quantities,
        "si_gt_source": "arxiv_latex_source",
        "relational_measurements": [],
        "citations": citations,
        "negative_controls": [],
        "reference_count": len(bib_entries),
    }


# ---------------------------------------------------------------------------
# Open-Access Corpus Fetcher (--fetch)
# ---------------------------------------------------------------------------


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _http_get_bytes(
    url: str,
    *,
    timeout: int = 45,
    extra_headers: dict[str, str] | None = None,
) -> bytes:
    headers = dict(_HTTP_HEADERS)
    if extra_headers:
        headers.update(extra_headers)
    req = urllib.request.Request(url, headers=headers)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read()


def _log_fetch(msg: str) -> None:
    print(f"[fetch] {msg}", file=sys.stderr)


def _validate_pdf_and_gt(
    pdf_path: Path,
    gt: dict[str, Any],
    *,
    min_pages: int = 3,
    max_pages: int = 20,
    tag: str = "",
) -> int | None:
    import pymupdf

    if not pdf_path.is_file():
        _log_fetch(f"{tag or pdf_path.name}: missing PDF")
        return None
    header = pdf_path.read_bytes()[:5]
    if header != b"%PDF-":
        _log_fetch(f"{tag or pdf_path.name}: invalid PDF header {header!r}")
        return None
    doc = pymupdf.open(str(pdf_path))
    try:
        n_pages = len(doc)
        if not (min_pages <= n_pages <= max_pages):
            _log_fetch(f"{tag or pdf_path.name}: page count {n_pages} outside [{min_pages}, {max_pages}]")
            return None
        total_chars = sum(len(page.get_text("text")) for page in doc)
        if total_chars < 1500:
            _log_fetch(f"{tag or pdf_path.name}: extracted text too short ({total_chars} chars)")
            return None
    finally:
        doc.close()
    n_head = len(gt.get("headings") or [])
    n_tbl = len(gt.get("tables") or [])
    if n_head < 2 or n_tbl < 1:
        _log_fetch(f"{tag or pdf_path.name}: insufficient GT structure (headings={n_head}, tables={n_tbl})")
        return None
    return n_pages


def _fetch_one_pmc_article(pmcid: str, dest_dir: Path) -> dict[str, Any] | None:
    """Download a single PMC Open Access article's official PDF + JATS ``.nxml``."""
    pmcid_norm = pmcid.upper() if pmcid.upper().startswith("PMC") else f"PMC{pmcid}"
    work_dir = dest_dir / pmcid_norm
    work_dir.mkdir(parents=True, exist_ok=True)
    pdf_path = work_dir / "article.pdf"
    nxml_path = work_dir / "article.nxml"
    origin_url = f"https://europepmc.org/articles/{pmcid_norm}"

    # 1. Fetch official JATS XML from Europe PMC (fallback to NCBI efetch.fcgi)
    xml_url = f"https://www.ebi.ac.uk/europepmc/webservices/rest/{urllib.parse.quote(pmcid_norm)}/fullTextXML"
    try:
        xml_bytes = _http_get_bytes(xml_url, timeout=45, extra_headers={"Referer": "https://europepmc.org/"})
        if b"<article" in xml_bytes:
            nxml_path.write_bytes(xml_bytes)
    except Exception as exc:
        _log_fetch(f"pmc {pmcid_norm}: europepmc fullTextXML failed ({exc})")

    if not nxml_path.is_file():
        num_id = pmcid_norm[3:] if pmcid_norm.startswith("PMC") else pmcid_norm
        efetch_url = (
            "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi?"
            + urllib.parse.urlencode({"db": "pmc", "id": num_id, "retmode": "xml"})
        )
        try:
            xml_bytes = _http_get_bytes(efetch_url, timeout=45)
            if b"<article" in xml_bytes:
                nxml_path.write_bytes(xml_bytes)
        except Exception as exc:
            _log_fetch(f"pmc {pmcid_norm}: efetch XML failed ({exc})")

    # 2. Fetch official Open Access PDF from Europe PMC articles endpoint (fallback to NCBI oa.fcgi)
    time.sleep(0.8)
    pdf_url = f"https://europepmc.org/articles/{urllib.parse.quote(pmcid_norm)}?pdf=render"
    try:
        pdf_bytes = _http_get_bytes(
            pdf_url,
            timeout=60,
            extra_headers={
                "Referer": "https://europepmc.org/",
                "Accept": "application/pdf, */*",
            },
        )
        if pdf_bytes.startswith(b"%PDF-"):
            pdf_path.write_bytes(pdf_bytes)
        else:
            _log_fetch(f"pmc {pmcid_norm}: europepmc pdf=render returned non-PDF ({pdf_bytes[:32]!r})")
    except Exception as exc:
        _log_fetch(f"pmc {pmcid_norm}: europepmc pdf=render failed ({exc})")

    if not pdf_path.is_file():
        oa_api = (
            "https://www.ncbi.nlm.nih.gov/pmc/utils/oa/oa.fcgi?"
            + urllib.parse.urlencode({"id": pmcid_norm, "tool": "superextract_eval", "email": "eval@superextract.local"})
        )
        try:
            oa_xml = _http_get_bytes(oa_api, timeout=30).decode("utf-8", errors="replace")
            oa_root = ET.fromstring(oa_xml)
            tgz_url = ""
            for link in oa_root.iter("link"):
                fmt = (link.attrib.get("format") or "").lower()
                href = link.attrib.get("href") or ""
                if fmt == "pdf" and href:
                    dl_url = href.replace("ftp://ftp.ncbi.nlm.nih.gov/", "https://ftp.ncbi.nlm.nih.gov/")
                    data = _http_get_bytes(dl_url, timeout=60)
                    if data.startswith(b"%PDF-"):
                        pdf_path.write_bytes(data)
                        origin_url = dl_url
                        break
                elif fmt == "tgz" and href:
                    tgz_url = href.replace("ftp://ftp.ncbi.nlm.nih.gov/", "https://ftp.ncbi.nlm.nih.gov/")
            if not pdf_path.is_file() and tgz_url:
                tgz_bytes = _http_get_bytes(tgz_url, timeout=90)
                tgz_tmp = work_dir / "package.tar.gz"
                tgz_tmp.write_bytes(tgz_bytes)
                with tarfile.open(tgz_tmp, "r:*") as tf:
                    for member in tf.getmembers():
                        if not member.isfile():
                            continue
                        low = member.name.lower()
                        if low.endswith(".pdf") and not pdf_path.is_file():
                            fobj = tf.extractfile(member)
                            if fobj is not None:
                                data = fobj.read()
                                if data.startswith(b"%PDF-"):
                                    pdf_path.write_bytes(data)
                                    origin_url = tgz_url
                        elif low.endswith(".nxml") and not nxml_path.is_file():
                            fobj = tf.extractfile(member)
                            if fobj is not None:
                                nxml_path.write_bytes(fobj.read())
                tgz_tmp.unlink(missing_ok=True)
        except Exception as exc:
            _log_fetch(f"pmc {pmcid_norm}: oa.fcgi fallback failed ({exc})")

    if not pdf_path.is_file() or not nxml_path.is_file():
        _log_fetch(
            f"pmc {pmcid_norm}: incomplete files (pdf={pdf_path.is_file()}, nxml={nxml_path.is_file()})"
        )
        shutil.rmtree(work_dir, ignore_errors=True)
        return None

    try:
        gt = parse_pmc_jats_ground_truth(nxml_path, doc_id=pmcid_norm)
        n_pages = _validate_pdf_and_gt(pdf_path, gt, tag=f"pmc {pmcid_norm}")
        if n_pages is None:
            shutil.rmtree(work_dir, ignore_errors=True)
            return None
    except Exception as exc:
        _log_fetch(f"pmc {pmcid_norm}: parse/validate error ({exc})")
        shutil.rmtree(work_dir, ignore_errors=True)
        return None

    (work_dir / "gt.json").write_text(json.dumps(gt, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return {
        "doc_id": pmcid_norm,
        "suite": "pmc_oa",
        "title": gt["title"],
        "doi": gt["doi"],
        "pages": n_pages,
        "headings": len(gt["headings"]),
        "tables": len(gt["tables"]),
        "si_quantities": len(gt["si_quantities"]),
        "pdf": str(pdf_path),
        "gt_source": str(nxml_path),
        "pdf_sha256": _sha256_file(pdf_path),
        "source_sha256": _sha256_file(nxml_path),
        "origin_url": origin_url,
    }


def fetch_pmc_articles(
    out_dir: Path,
    *,
    count: int = 3,
    pmc_ids: Sequence[str] | None = None,
) -> list[dict[str, Any]]:
    """Fetch ``count`` validated PMC Open Access papers (PDF + JATS ``.nxml``)."""
    pmc_dir = out_dir / "pmc"
    pmc_dir.mkdir(parents=True, exist_ok=True)
    candidates: list[str] = list(pmc_ids or [])
    seen: set[str] = {c.upper() if c.upper().startswith("PMC") else f"PMC{c}" for c in candidates}

    if not candidates:
        # 1. Primary: Europe PMC Open Access search across 4 scientific domains (2020-2025, cited desc)
        epmc_queries = [
            'OPEN_ACCESS:y AND IN_PMC:y AND HAS_PDF:y AND HAS_FT:y AND PUB_YEAR:[2020 TO 2025] AND "thermal conductivity" AND "W/mK"',
            'OPEN_ACCESS:y AND IN_PMC:y AND HAS_PDF:y AND HAS_FT:y AND PUB_YEAR:[2020 TO 2025] AND "pharmacokinetics" AND "half-life"',
            'OPEN_ACCESS:y AND IN_PMC:y AND HAS_PDF:y AND HAS_FT:y AND PUB_YEAR:[2020 TO 2025] AND "battery" AND "mAh/g"',
            'OPEN_ACCESS:y AND IN_PMC:y AND HAS_PDF:y AND HAS_FT:y AND PUB_YEAR:[2020 TO 2025] AND "catalyst" AND "kJ/mol"',
        ]
        for q in epmc_queries:
            url = (
                "https://www.ebi.ac.uk/europepmc/webservices/rest/search?"
                + urllib.parse.urlencode(
                    {
                        "query": q,
                        "format": "json",
                        "pageSize": "12",
                        "sort": "CITED desc",
                    }
                )
            )
            try:
                payload = json.loads(
                    _http_get_bytes(url, timeout=30, extra_headers={"Referer": "https://europepmc.org/"}).decode("utf-8")
                )
                for rec in payload.get("resultList", {}).get("result", []):
                    pmcid = rec.get("pmcid")
                    if pmcid and pmcid not in seen:
                        seen.add(pmcid)
                        candidates.append(pmcid)
                time.sleep(0.4)
            except Exception as exc:
                _log_fetch(f"pmc epmc query failed ({exc})")

        # 2. Secondary fallback: NCBI E-utilities esearch over OA subset
        if len(candidates) < count * 4:
            ncbi_queries = [
                '"open access"[filter] AND ("2020"[DP] : "2025"[DP]) AND "thermal conductivity"[Title/Abstract]',
                '"open access"[filter] AND ("2020"[DP] : "2025"[DP]) AND "pharmacokinetics"[Title/Abstract]',
                '"open access"[filter] AND ("2020"[DP] : "2025"[DP]) AND "mAh/g"[Text Word]',
            ]
            for term in ncbi_queries:
                url = (
                    "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi?"
                    + urllib.parse.urlencode({"db": "pmc", "term": term, "retmode": "json", "retmax": "12"})
                )
                try:
                    payload = json.loads(_http_get_bytes(url, timeout=30).decode("utf-8"))
                    for raw_id in payload.get("esearchresult", {}).get("idlist", []):
                        pmcid = raw_id.upper() if str(raw_id).upper().startswith("PMC") else f"PMC{raw_id}"
                        if pmcid not in seen:
                            seen.add(pmcid)
                            candidates.append(pmcid)
                    time.sleep(0.4)
                except Exception as exc:
                    _log_fetch(f"pmc esearch query failed ({exc})")

    _log_fetch(f"pmc candidate pool size: {len(candidates)}")
    collected: list[dict[str, Any]] = []
    for pmcid in candidates:
        if len(collected) >= count:
            break
        entry = _fetch_one_pmc_article(pmcid, pmc_dir)
        if entry is not None:
            collected.append(entry)
    return collected


def _fetch_one_arxiv_article(arxiv_id: str, dest_dir: Path) -> dict[str, Any] | None:
    """Download a single arXiv paper's PDF and LaTeX source bundle."""
    safe_name = re.sub(r"[^A-Za-z0-9_-]+", "_", arxiv_id.strip())
    work_dir = dest_dir / safe_name
    work_dir.mkdir(parents=True, exist_ok=True)
    pdf_path = work_dir / "paper.pdf"

    src_url = f"https://arxiv.org/e-print/{urllib.parse.quote(arxiv_id)}"
    pdf_url = f"https://arxiv.org/pdf/{urllib.parse.quote(arxiv_id)}.pdf"
    try:
        src_bytes = _http_get_bytes(src_url, timeout=60)
        if src_bytes.startswith(b"%PDF-"):
            _log_fetch(f"arxiv {arxiv_id}: e-print is PDF-only")
            shutil.rmtree(work_dir, ignore_errors=True)
            return None
        if src_bytes[:2] == b"\x1f\x8b":
            tmp_gz = work_dir / "source.tar.gz"
            tmp_gz.write_bytes(src_bytes)
            if tarfile.is_tarfile(tmp_gz):
                src_path = tmp_gz
            else:
                src_path = work_dir / "source.tex.gz"
                tmp_gz.rename(src_path)
        else:
            src_path = work_dir / "main.tex"
            src_path.write_bytes(src_bytes)

        gt = parse_arxiv_tex_ground_truth(src_path, doc_id=f"arxiv_{safe_name}")
        if len(gt.get("headings") or []) < 2 or len(gt.get("tables") or []) < 1:
            _log_fetch(
                f"arxiv {arxiv_id}: insufficient GT structure (headings={len(gt.get('headings') or [])}, tables={len(gt.get('tables') or [])})"
            )
            shutil.rmtree(work_dir, ignore_errors=True)
            return None

        time.sleep(1.5)
        pdf_bytes = _http_get_bytes(pdf_url, timeout=60)
        if not pdf_bytes.startswith(b"%PDF-"):
            _log_fetch(f"arxiv {arxiv_id}: non-PDF download")
            shutil.rmtree(work_dir, ignore_errors=True)
            return None
        pdf_path.write_bytes(pdf_bytes)

        n_pages = _validate_pdf_and_gt(pdf_path, gt, tag=f"arxiv {arxiv_id}")
        if n_pages is None:
            shutil.rmtree(work_dir, ignore_errors=True)
            return None
    except Exception as exc:
        _log_fetch(f"arxiv {arxiv_id}: failed ({exc})")
        shutil.rmtree(work_dir, ignore_errors=True)
        return None

    (work_dir / "gt.json").write_text(json.dumps(gt, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return {
        "doc_id": f"arxiv_{safe_name}",
        "arxiv_id": arxiv_id,
        "suite": "arxiv",
        "title": gt["title"],
        "doi": gt["doi"],
        "pages": n_pages,
        "headings": len(gt["headings"]),
        "tables": len(gt["tables"]),
        "si_quantities": len(gt["si_quantities"]),
        "pdf": str(pdf_path),
        "gt_source": str(src_path),
        "pdf_sha256": _sha256_file(pdf_path),
        "source_sha256": _sha256_file(src_path),
        "origin_url": f"https://arxiv.org/abs/{arxiv_id}",
    }


def fetch_arxiv_articles(
    out_dir: Path,
    *,
    count: int = 3,
    arxiv_ids: Sequence[str] | None = None,
) -> list[dict[str, Any]]:
    """Fetch ``count`` validated arXiv preprints (PDF + LaTeX source bundle)."""
    arxiv_dir = out_dir / "arxiv"
    arxiv_dir.mkdir(parents=True, exist_ok=True)
    candidates: list[str] = list(arxiv_ids or [])

    if not candidates:
        cats = ["cat:cond-mat.mtrl-sci", "cat:physics.ins-det", "cat:cs.LG", "cat:q-bio.BM"]
        seen: set[str] = set()
        for cat in cats:
            q_url = "https://export.arxiv.org/api/query?" + urllib.parse.urlencode(
                {
                    "search_query": f"{cat} AND all:table",
                    "start": 0,
                    "max_results": 10,
                    "sortBy": "submittedDate",
                    "sortOrder": "descending",
                }
            )
            try:
                atom_xml = _http_get_bytes(q_url, timeout=30).decode("utf-8", errors="replace")
                root = ET.fromstring(atom_xml)
                ns = "{http://www.w3.org/2005/Atom}"
                for entry in root.findall(f"{ns}entry"):
                    id_el = entry.find(f"{ns}id")
                    if id_el is not None and id_el.text:
                        aid = id_el.text.rstrip("/").rsplit("/", 1)[-1]
                        if aid and aid not in seen:
                            seen.add(aid)
                            candidates.append(aid)
                time.sleep(1.0)
            except Exception as exc:
                _log_fetch(f"arxiv search failed ({exc})")
                continue

    collected: list[dict[str, Any]] = []
    for aid in candidates:
        if len(collected) >= count:
            break
        entry = _fetch_one_arxiv_article(aid, arxiv_dir)
        if entry is not None:
            collected.append(entry)
    return collected


def _manifest_entries_from_existing(corpus_dir: Path) -> list[dict[str, Any]]:
    """Rebuild manifest summaries for existing valid documents in ``corpus_dir``."""
    import pymupdf

    entries: list[dict[str, Any]] = []
    for doc in discover_external_documents(corpus_dir, refresh_gt=False):
        pdf_path = Path(doc["pdf_path"])
        gt = json.loads(Path(doc["gt_path"]).read_text(encoding="utf-8"))
        src_path = Path(gt.get("source_path") or "")
        with pymupdf.open(str(pdf_path)) as d:
            n_pages = len(d)
        entries.append(
            {
                "doc_id": gt.get("doc_id", doc["doc_id"]),
                "suite": doc["suite"],
                "title": gt.get("title", ""),
                "doi": gt.get("doi", ""),
                "pages": n_pages,
                "headings": len(gt.get("headings") or []),
                "tables": len(gt.get("tables") or []),
                "si_quantities": len(gt.get("si_quantities") or []),
                "pdf": str(pdf_path),
                "gt_source": str(src_path) if src_path.is_file() else "",
                "pdf_sha256": _sha256_file(pdf_path),
                "source_sha256": _sha256_file(src_path) if src_path.is_file() else "",
            }
        )
    return entries


def fetch_external_corpus(
    corpus_dir: Path,
    *,
    pmc_count: int = 3,
    arxiv_count: int = 3,
    pmc_ids: Sequence[str] | None = None,
    arxiv_ids: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Download real PMC OA + arXiv papers and record a reproducible SHA256 manifest."""
    corpus_dir.mkdir(parents=True, exist_ok=True)
    if pmc_count > 0:
        fetch_pmc_articles(corpus_dir, count=pmc_count, pmc_ids=pmc_ids)
    if arxiv_count > 0:
        fetch_arxiv_articles(corpus_dir, count=arxiv_count, arxiv_ids=arxiv_ids)

    all_entries = _manifest_entries_from_existing(corpus_dir)
    manifest = {
        "fetched_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "pmc_count": sum(1 for e in all_entries if e["suite"] == "pmc_oa"),
        "arxiv_count": sum(1 for e in all_entries if e["suite"] == "arxiv"),
        "documents": all_entries,
    }
    (corpus_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return manifest


# ---------------------------------------------------------------------------
# Corpus discovery & sidecar detection
# ---------------------------------------------------------------------------


def _find_sidecars(doc_dir: Path) -> list[dict[str, str]]:
    sidecars: list[dict[str, str]] = []
    for tool, adapter_fn in (
        ("docling", "from_docling_json"),
        ("mineru", "from_mineru_json"),
        ("marker", "from_marker_json"),
    ):
        for cand in sorted(doc_dir.glob(f"*.{tool}.json")):
            sidecars.append({"tool": tool, "adapter_fn": adapter_fn, "path": str(cand)})
    return sidecars


def discover_external_documents(
    corpus_dir: Path,
    *,
    refresh_gt: bool = False,
) -> list[dict[str, Any]]:
    """Discover paired ``(PDF, JATS/arXiv source)`` bundles under ``corpus_dir``."""
    docs: list[dict[str, Any]] = []
    pmc_root = corpus_dir / "pmc"
    if pmc_root.is_dir():
        for doc_dir in sorted(p for p in pmc_root.iterdir() if p.is_dir()):
            pdfs = sorted(doc_dir.glob("*.pdf"))
            nxmls = sorted(doc_dir.glob("*.nxml"))
            if not pdfs or not nxmls:
                continue
            gt_path = doc_dir / "gt.json"
            if refresh_gt or not gt_path.is_file():
                gt = parse_pmc_jats_ground_truth(nxmls[0], doc_id=doc_dir.name)
                gt_path.write_text(json.dumps(gt, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
            else:
                gt = json.loads(gt_path.read_text(encoding="utf-8"))
            if not gt.get("has_body", True):
                print(f"[discover] skipping {doc_dir.name}: JATS XML has no <body>", file=sys.stderr)
                continue
            docs.append(
                {
                    "doc_id": doc_dir.name,
                    "suite": "pmc_oa",
                    "pdf_path": pdfs[0],
                    "gt_path": gt_path,
                    "sidecars": _find_sidecars(doc_dir),
                }
            )

    arxiv_root = corpus_dir / "arxiv"
    if arxiv_root.is_dir():
        for doc_dir in sorted(p for p in arxiv_root.iterdir() if p.is_dir()):
            pdfs = sorted(doc_dir.glob("*.pdf"))
            srcs = (
                sorted(doc_dir.glob("*.tar.gz"))
                + sorted(doc_dir.glob("*.tgz"))
                + sorted(doc_dir.glob("*.gz"))
                + sorted(doc_dir.glob("*.tex"))
            )
            if not pdfs or not srcs:
                continue
            gt_path = doc_dir / "gt.json"
            if refresh_gt or not gt_path.is_file():
                gt = parse_arxiv_tex_ground_truth(srcs[0], doc_id=doc_dir.name)
                gt_path.write_text(json.dumps(gt, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
            docs.append(
                {
                    "doc_id": doc_dir.name,
                    "suite": "arxiv",
                    "pdf_path": pdfs[0],
                    "gt_path": gt_path,
                    "sidecars": _find_sidecars(doc_dir),
                }
            )
    return docs


# ---------------------------------------------------------------------------
# Isolated worker, external CLIs, and hybrid sidecar evaluation
# ---------------------------------------------------------------------------


def _run_external_cli(cli_name: str, pdf_path: Path) -> dict[str, Any]:
    clis = detect_external_clis()
    info = clis.get(cli_name) or {}
    if not info.get("available"):
        raise RuntimeError(f"External tool {cli_name!r} not available ({info.get('install_hint', '')})")

    with tempfile.TemporaryDirectory(prefix=f"se_ext_{cli_name}_") as tmpdir:
        tmp = Path(tmpdir)
        md = ""
        tables: list[list[list[str]]] = []
        exe = str(info["path"])
        if cli_name == "docling":
            subprocess.run(
                [exe, "convert", str(pdf_path), "--to", "md", "--no-ocr", "--output", str(tmp)],
                capture_output=True,
                text=True,
                timeout=180,
                check=True,
            )
            md_files = sorted(tmp.rglob("*.md"))
            md = md_files[0].read_text(encoding="utf-8", errors="replace") if md_files else ""
            tables = parse_markdown_tables(md)
        elif cli_name == "mineru":
            subprocess.run(
                [exe, "-p", str(pdf_path), "-o", str(tmp)],
                capture_output=True,
                text=True,
                timeout=180,
                check=True,
            )
            md_files = sorted(tmp.rglob("*.md"))
            md = md_files[0].read_text(encoding="utf-8", errors="replace") if md_files else ""
            tables = parse_markdown_tables(md)
        elif cli_name == "marker":
            subprocess.run(
                [exe, str(pdf_path), "--output_dir", str(tmp)],
                capture_output=True,
                text=True,
                timeout=180,
                check=True,
            )
            md_files = sorted(tmp.rglob("*.md"))
            md = md_files[0].read_text(encoding="utf-8", errors="replace") if md_files else ""
            tables = parse_markdown_tables(md)
        elif cli_name == "grobid":
            curl_bin = shutil.which("curl") or "curl"
            tei_proc = subprocess.run(
                [curl_bin, "-sS", "-F", f"input=@{pdf_path}", f"{exe.rstrip('/')}/api/processFulltextDocument"],
                capture_output=True,
                text=True,
                timeout=180,
                check=True,
            )
            md = re.sub(r"<[^>]+>", " ", tei_proc.stdout)
            md = re.sub(r"\s+", " ", md).strip()
        else:
            raise ValueError(f"Unsupported external CLI: {cli_name!r}")

    return {
        "markdown": md,
        "tables": tables,
        "quantities": None,
        "measurements": [],
        "blocks": [],
        "citations": [],
        "bib_metadata": None,
        "ocr_pages": [],
        "verification_stats": {},
    }


def _run_external_worker_in_process(extractor: str, pdf_path: Path, mode_arg: str) -> dict[str, Any]:
    if extractor in {"docling", "mineru", "marker", "grobid"}:
        return _run_external_cli(extractor, pdf_path)

    if extractor in {
        "superextract_v1",
        "superextract_v1_verify_auto",
        "superextract_v1_verify_all",
        "superextract_v1_phase3",
        "superextract_v1_phase4",
        "superextract_v2",
    }:
        from superextract.pipeline import Pipeline

        verify_val = {"verify_auto": "auto", "verify_all": "all"}.get(mode_arg, "off")
        phase3 = extractor in {"superextract_v1_phase3", "superextract_v1_phase4"}
        phase4 = extractor == "superextract_v1_phase4"
        pipe = Pipeline(
            backend="auto",
            mode="auto",
            verify_numbers=verify_val,
            cmap_decrypt=extractor == "superextract_v2",
            excise_vector_plots=phase3,
            use_visibility_tables=phase3,
            physics_factor_decode=phase4,
            closed_loop_pv_repair=phase4,
        )
        res = pipe.run(pdf_path, si_normalize=True)
        graph = res.graph
        bib = res.bib_metadata or (graph.bib_metadata if graph is not None else None)
        bib_dict = (
            {
                "title": bib.title,
                "authors": list(bib.authors),
                "doi": bib.doi,
                "reference_count": len(bib.references),
            }
            if bib is not None
            else None
        )
        raw_meas = res.measurements or (graph.measurements if graph is not None else [])
        raw_quants = res.quantities or []
        raw_blocks = (graph.nodes if graph is not None else None) or res.blocks or []
        raw_cits = res.citations or (graph.citations if graph is not None else [])
        ocr_pages = list((res.metadata or {}).get("ocr_pages") or [])
        vstats = dict((res.metadata or {}).get("verification_stats") or {})
        return {
            "markdown": res.markdown or (graph.to_markdown() if graph is not None else ""),
            "tables": list(res.tables) if res.tables else (list(graph.raw_tables) if graph is not None else []),
            "measurements": [_serialize_item(m) for m in raw_meas],
            "quantities": [_serialize_item(m) for m in (raw_meas if raw_meas else raw_quants)],
            "blocks": [_serialize_item(b) for b in raw_blocks],
            "citations": [
                (c.get("marker") if isinstance(c, dict) else getattr(c, "marker", str(c)))
                for c in (raw_cits or [])
            ],
            "bib_metadata": bib_dict,
            "ocr_pages": ocr_pages,
            "verification_stats": vstats,
        }

    payload = _run_extractor_in_process(extractor, pdf_path, mode_arg)
    payload.setdefault("bib_metadata", None)
    payload.setdefault("ocr_pages", [])
    payload.setdefault("verification_stats", {})
    return payload


def _worker_entrypoint(extractor: str, pdf_path: Path, mode_arg: str) -> int:
    t0 = time.perf_counter()
    sys.stdout.flush()
    saved_stdout_fd = os.dup(1)
    try:
        os.dup2(2, 1)
        with contextlib.redirect_stdout(sys.stderr):
            try:
                payload = _run_external_worker_in_process(extractor, pdf_path, mode_arg)
                dt = time.perf_counter() - t0
                status = "ok"
                error_msg = None
            except Exception as exc:
                dt = time.perf_counter() - t0
                payload = {
                    "markdown": "",
                    "tables": [],
                    "quantities": None,
                    "measurements": [],
                    "blocks": [],
                    "citations": [],
                    "bib_metadata": None,
                    "ocr_pages": [],
                    "verification_stats": {},
                }
                status = "error"
                error_msg = str(exc)
    finally:
        sys.stdout.flush()
        os.dup2(saved_stdout_fd, 1)
        os.close(saved_stdout_fd)

    self_rss = ru_maxrss_to_mb(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    child_rss = ru_maxrss_to_mb(resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss)
    out = {
        "status": status,
        "error": error_msg,
        "extractor": extractor,
        "mode_arg": mode_arg,
        "time_s": dt,
        "peak_rss_mb": max(self_rss, child_rss),
        **payload,
    }
    sys.stdout.write(json.dumps(out, ensure_ascii=False) + "\n")
    sys.stdout.flush()
    return 0 if status == "ok" else 1


def run_external_worker_subprocess(
    extractor: str,
    pdf_path: Path,
    mode_arg: str,
    *,
    timeout: int = 180,
) -> dict[str, Any]:
    cmd = [
        sys.executable,
        str(Path(__file__).resolve()),
        "--worker",
        extractor,
        str(pdf_path),
        mode_arg,
    ]
    try:
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout,
            check=False,
        )
    except subprocess.TimeoutExpired:
        return {
            "status": "timeout",
            "error": f"Worker timed out after {timeout}s",
            "extractor": extractor,
            "mode_arg": mode_arg,
            "time_s": float(timeout),
            "peak_rss_mb": 0.0,
            "markdown": "",
            "tables": [],
            "quantities": None,
            "measurements": [],
            "blocks": [],
            "citations": [],
            "bib_metadata": None,
            "ocr_pages": [],
            "verification_stats": {},
        }
    lines = [ln.strip() for ln in (proc.stdout or "").splitlines() if ln.strip()]
    if not lines:
        return {
            "status": "error",
            "error": (proc.stderr or f"Empty worker output (exit {proc.returncode})").strip(),
            "extractor": extractor,
            "mode_arg": mode_arg,
            "time_s": 0.0,
            "peak_rss_mb": 0.0,
            "markdown": "",
            "tables": [],
            "quantities": None,
            "measurements": [],
            "blocks": [],
            "citations": [],
            "bib_metadata": None,
            "ocr_pages": [],
            "verification_stats": {},
        }
    try:
        return json.loads(lines[-1])
    except json.JSONDecodeError as exc:
        return {
            "status": "error",
            "error": f"Invalid JSON from worker: {exc}",
            "extractor": extractor,
            "mode_arg": mode_arg,
            "time_s": 0.0,
            "peak_rss_mb": 0.0,
            "markdown": "",
            "tables": [],
            "quantities": None,
            "measurements": [],
            "blocks": [],
            "citations": [],
            "bib_metadata": None,
            "ocr_pages": [],
            "verification_stats": {},
        }


_LEADING_SEC_NUM_ROMAN_RE = re.compile(
    r"^\s*(?:Appendix\s+[A-Z]\.?|[IVXLCDM]+\.?)\s+",
)
_LEADING_SEC_NUM_LETTER_RE = re.compile(
    r"^\s*[A-Z]\.\s+",
)
_LEADING_SEC_NUM_ARABIC_RE = re.compile(
    r"^\s*\d+(?:\.\d+)*\.?(?:\s*\|\s*|\s+)",
)


def _strip_leading_section_number(heading_text: str) -> str:
    s = _LEADING_SEC_NUM_ARABIC_RE.sub("", heading_text.strip(), count=1)
    s = _LEADING_SEC_NUM_ROMAN_RE.sub("", s.strip(), count=1)
    s = _LEADING_SEC_NUM_LETTER_RE.sub("", s.strip(), count=1)
    return s.strip()


def _heading_f1_section_number_agnostic(
    pred_md: str,
    ref_headings: Sequence[Any],
) -> dict[str, float]:
    """Compare Markdown ATX headings against reference headings ignoring stylesheet numbering."""
    rewritten_lines: list[str] = []
    for line in (pred_md or "").splitlines():
        m = _ATX_HEADING_RE.match(line)
        if m:
            hashes, raw_t = m.group(1), m.group(2)
            stripped_t = _strip_leading_section_number(raw_t) or raw_t
            rewritten_lines.append(f"{hashes} {stripped_t}")
        else:
            rewritten_lines.append(line)

    norm_refs: list[Any] = []
    for item in ref_headings or []:
        if isinstance(item, str):
            norm_refs.append(_strip_leading_section_number(item) or item)
        elif isinstance(item, (tuple, list)) and len(item) >= 2:
            raw_t = str(item[1])
            norm_refs.append([item[0], _strip_leading_section_number(raw_t) or raw_t])
        else:
            norm_refs.append(item)

    return heading_ast_f1("\n".join(rewritten_lines), norm_refs)


def _evaluate_external_prediction(
    worker_out: dict[str, Any],
    gt: dict[str, Any],
) -> tuple[dict[str, Any], list[float], list[bool]]:
    rec, confs, corrs = _evaluate_prediction(worker_out, gt)
    # Only report negative preservation when explicit negative controls exist.
    if not gt.get("negative_controls"):
        rec["negative_preservation_rate"] = None

    strict_head_f1 = rec.get("heading_f1")
    agn_head = _heading_f1_section_number_agnostic(
        str(worker_out.get("markdown", "")),
        gt.get("headings") or [],
    )
    rec["heading_f1_strict"] = strict_head_f1
    rec["heading_f1"] = agn_head["f1"]
    rec["heading_precision"] = agn_head["precision"]
    rec["heading_recall"] = agn_head["recall"]
    rec["heading_level_accuracy"] = agn_head["level_accuracy"]

    bib = worker_out.get("bib_metadata") or {}
    measurements = list(worker_out.get("measurements") or [])
    vstats = dict(worker_out.get("verification_stats") or {})
    ocr_pages = list(worker_out.get("ocr_pages") or [])

    rec.update(
        {
            "suite": gt.get("suite", ""),
            "title_sim": title_similarity(bib.get("title"), gt.get("title")) if bib else None,
            "author_f1": author_f1(bib.get("authors") or [], gt.get("authors") or []) if bib else None,
            "doi_match": doi_match(bib.get("doi"), gt.get("doi")) if bib else None,
            "rel_bound_rate": rel_bound_rate(measurements) if measurements else None,
            "ocr_flagged_pages": len(ocr_pages),
            "verify_checked": int(vstats.get("verified", 0)) + int(vstats.get("mismatched", 0)),
            "verify_mismatched": int(vstats.get("mismatched", 0)),
        }
    )
    return rec, confs, corrs


def _aggregate_external_records(
    per_doc: list[dict[str, Any]],
    all_confs: list[float],
    all_corrs: list[bool],
) -> dict[str, Any]:
    macro = _aggregate_records(per_doc, all_confs, all_corrs)
    for k in ("title_sim", "author_f1", "doi_match", "rel_bound_rate"):
        macro[k] = _macro_mean([d.get(k) for d in per_doc])
    macro["ocr_flagged_pages_total"] = sum(int(d.get("ocr_flagged_pages", 0)) for d in per_doc)
    macro["verify_mismatched_total"] = sum(int(d.get("verify_mismatched", 0)) for d in per_doc)
    return macro


def evaluate_sidecar_hybrids(documents: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    """Evaluate raw external JSON graphs vs ``Pipeline.run_on_graph`` enrichment when sidecars exist."""
    from superextract.pipeline import Pipeline

    pipe = Pipeline(verify_numbers="off")
    results: list[dict[str, Any]] = []
    for doc in documents:
        sidecars = doc.get("sidecars") or []
        if not sidecars:
            continue
        gt = json.loads(Path(doc["gt_path"]).read_text(encoding="utf-8"))
        for sc in sidecars:
            tool = sc["tool"]
            fn = getattr(adapters_mod, sc["adapter_fn"], None)
            if fn is None:
                continue
            raw_obj = json.loads(Path(sc["path"]).read_text(encoding="utf-8"))

            t0 = time.perf_counter()
            raw_graph = fn(raw_obj)
            dt_raw = time.perf_counter() - t0
            raw_payload = {
                "status": "ok",
                "extractor": f"raw_{tool}_json",
                "markdown": raw_graph.to_markdown(),
                "tables": list(raw_graph.raw_tables),
                "quantities": None,
                "measurements": [],
                "blocks": [_serialize_item(n) for n in raw_graph.nodes],
                "citations": [],
                "bib_metadata": None,
                "time_s": dt_raw,
                "peak_rss_mb": 0.0,
            }
            raw_rec, _, _ = _evaluate_external_prediction(raw_payload, gt)
            raw_rec["mode"] = f"Raw {tool} JSON"
            results.append(raw_rec)

            t1 = time.perf_counter()
            hyb_graph = fn(raw_obj)
            res = pipe.run_on_graph(hyb_graph)
            dt_hyb = time.perf_counter() - t1
            g = res.graph or hyb_graph
            bib = res.bib_metadata or g.bib_metadata
            hyb_payload = {
                "status": "ok",
                "extractor": f"hybrid_{tool}_superextract",
                "markdown": res.markdown or g.to_markdown(),
                "tables": list(res.tables) if res.tables else list(g.raw_tables),
                "quantities": [_serialize_item(m) for m in (res.measurements or res.quantities)],
                "measurements": [_serialize_item(m) for m in res.measurements],
                "blocks": [_serialize_item(n) for n in g.nodes],
                "citations": [c.marker for c in res.citations],
                "bib_metadata": (
                    {"title": bib.title, "authors": list(bib.authors), "doi": bib.doi}
                    if bib is not None
                    else None
                ),
                "time_s": dt_hyb,
                "peak_rss_mb": 0.0,
            }
            hyb_rec, _, _ = _evaluate_external_prediction(hyb_payload, gt)
            hyb_rec["mode"] = f"Hybrid {tool} + SuperExtract"
            results.append(hyb_rec)
    return results


# ---------------------------------------------------------------------------
# Reports & CLI runner
# ---------------------------------------------------------------------------


def format_external_markdown_report(payload: dict[str, Any]) -> str:
    lines = [
        "# SuperExtract v1.0.0 External Zero-Overlap Wild-Paper Evaluation",
        "",
        "Ground truth is derived directly from official publisher JATS `.nxml` (PMC Open Access) and author `.tex` bundles (arXiv) in isolated child subprocesses.",
        "",
        "| Suite | Extractor | Docs | Edit Sim | Token F1 | Order τ | Order τ (v2, punct-norm) | Anchor Cov | Head F1 | Table F1 | TEDS | SI F1 | Cite F1 | Page Prov | BBox Prov | ECE | Time (s) | Peak RSS (MB) |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for suite_key, suite_data in payload.get("suites", {}).items():
        doc_count = suite_data.get("doc_count", 0)
        for ext_key, ext_data in suite_data.get("extractors", {}).items():
            m = ext_data.get("macro_metrics", {})
            label = ext_data.get("label", ext_key)
            lines.append(
                "| "
                + " | ".join(
                    [
                        suite_key,
                        label,
                        str(doc_count),
                        _fmt(m.get("normalized_edit_similarity")),
                        _fmt(m.get("token_f1")),
                        _fmt(m.get("reading_order_tau")),
                        _fmt(m.get("reading_order_tau_v2")),
                        _fmt(m.get("anchor_coverage")),
                        _fmt(m.get("heading_f1")),
                        _fmt(m.get("table_f1")),
                        _fmt(m.get("table_teds")),
                        _fmt(m.get("si_f1")),
                        _fmt(m.get("citation_f1")),
                        _fmt(m.get("page_provenance")),
                        _fmt(m.get("bbox_provenance")),
                        _fmt(m.get("ece")),
                        _fmt(m.get("time_s")),
                        _fmt(m.get("peak_rss_mb"), 1),
                    ]
                )
                + " |"
            )

    lines.extend(
        [
            "",
            "## Scholarly Metadata, Relational Binding & Verifier Telemetry (SuperExtract Modes)",
            "",
            "| Suite | Mode | Title Sim | Author F1 | DOI Match | Rel Bound Rate | OCR Pages | Verify Mismatches |",
            "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for suite_key, suite_data in payload.get("suites", {}).items():
        for ext_key, ext_data in suite_data.get("extractors", {}).items():
            if not ext_key.startswith("superextract_"):
                continue
            m = ext_data.get("macro_metrics", {})
            lines.append(
                "| "
                + " | ".join(
                    [
                        suite_key,
                        str(ext_data.get("label", ext_key)),
                        _fmt(m.get("title_sim")),
                        _fmt(m.get("author_f1")),
                        _fmt(m.get("doi_match")),
                        _fmt(m.get("rel_bound_rate")),
                        str(int(m.get("ocr_flagged_pages_total", 0))),
                        str(int(m.get("verify_mismatched_total", 0))),
                    ]
                )
                + " |"
            )

    lines.extend(
        [
            "",
            "## External Neural CLI Availability",
            "",
            "| Tool | Status | Executable / Endpoint | Install / Run Note |",
            "| --- | --- | --- | --- |",
        ]
    )
    for tool, info in (payload.get("external_clis") or {}).items():
        status_str = "available" if info.get("available") else "unavailable"
        path_str = str(info.get("path") or "-")
        hint_str = str(info.get("install_hint") or "")
        lines.append(f"| {tool} | {status_str} | `{path_str}` | `{hint_str}` |")

    sidecars = payload.get("sidecar_hybrids") or []
    if sidecars:
        lines.extend(
            [
                "",
                "## Sidecar External-JSON + SuperExtract Hybrid Results",
                "",
                "| Doc | Pipeline | Edit Sim | Token F1 | Head F1 | Table F1 | TEDS | SI F1 | Rel Bound | DOI Match |",
                "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        for r in sidecars:
            lines.append(
                "| "
                + " | ".join(
                    [
                        str(r.get("doc_id", "")),
                        str(r.get("mode", "")),
                        _fmt(r.get("normalized_edit_similarity")),
                        _fmt(r.get("token_f1")),
                        _fmt(r.get("heading_f1")),
                        _fmt(r.get("table_f1")),
                        _fmt(r.get("table_teds")),
                        _fmt(r.get("si_f1")),
                        _fmt(r.get("rel_bound_rate")),
                        _fmt(r.get("doi_match")),
                    ]
                )
                + " |"
            )

    lines.append("")
    perf = payload.get("performance_audit") or {}
    if perf:
        lines.extend(
            [
                "## Performance & Bottleneck Audit",
                "",
                f"- **Total jobs:** {perf.get('total_jobs', 0)} | **Total extract:** {_fmt(perf.get('total_extract_s'), 2)}s | **Total eval:** {_fmt(perf.get('total_eval_s'), 2)}s | **Bottleneck warnings:** {perf.get('warning_count', 0)} (budgets: extract <= {_fmt(perf.get('extract_warn_s'), 1)}s, eval <= {_fmt(perf.get('eval_warn_s'), 1)}s)",
                "",
            ]
        )
        slowest_ext = perf.get("slowest_extract") or []
        if slowest_ext:
            lines.extend(
                [
                    "| Top Slowest Steps (Extract) | Suite | Extractor | Extract (s) | Eval (s) | Peak RSS (MB) | Status |",
                    "| --- | --- | --- | ---: | ---: | ---: | --- |",
                ]
            )
            for row in slowest_ext:
                lines.append(
                    f"| {row.get('doc_id', '')} | {row.get('suite', '')} | {row.get('extractor', '')} | {_fmt(row.get('extract_s'), 2)} | {_fmt(row.get('eval_s'), 2)} | {_fmt(row.get('peak_rss_mb'), 1)} | {row.get('status', '')} |"
                )
            lines.append("")
        warnings_list = perf.get("warnings") or []
        if warnings_list:
            lines.append("**Flagged Bottlenecks:**")
            for w in warnings_list:
                lines.append(f"- `{w.get('stage', '')}`: {w.get('message', '')}")
            lines.append("")
    return "\n".join(lines)


def format_external_latex_table(payload: dict[str, Any]) -> str:
    lines = [
        "\\begin{table*}[t]",
        "\\centering",
        "\\caption{Zero-overlap wild-paper evaluation across PMC Open Access (JATS XML) and arXiv (\\LaTeX{} source) corpora.}",
        "\\label{tab:superextract_external_eval}",
        "\\begin{tabular}{llrrrrrrrrrrrrrrr}",
        "\\toprule",
        "Suite & Extractor & Edit & Tok F1 & $\\tau$ & $\\tau$ v2 & Cov & Head & Tbl F1 & TEDS & SI F1 & Cite F1 & Pg Prov & BBox & ECE & Time & RSS \\\\",
        "\\midrule",
    ]
    for suite_key, suite_data in payload.get("suites", {}).items():
        s_tex = suite_key.replace("_", "\\_")
        for ext_key, ext_data in suite_data.get("extractors", {}).items():
            m = ext_data.get("macro_metrics", {})
            lbl_tex = str(ext_data.get("label", ext_key)).replace("_", "\\_")
            lines.append(
                f"{s_tex} & {lbl_tex} & "
                f"{_fmt(m.get('normalized_edit_similarity'))} & "
                f"{_fmt(m.get('token_f1'))} & "
                f"{_fmt(m.get('reading_order_tau'))} & "
                f"{_fmt(m.get('reading_order_tau_v2'))} & "
                f"{_fmt(m.get('anchor_coverage'))} & "
                f"{_fmt(m.get('heading_f1'))} & "
                f"{_fmt(m.get('table_f1'))} & "
                f"{_fmt(m.get('table_teds'))} & "
                f"{_fmt(m.get('si_f1'))} & "
                f"{_fmt(m.get('citation_f1'))} & "
                f"{_fmt(m.get('page_provenance'))} & "
                f"{_fmt(m.get('bbox_provenance'))} & "
                f"{_fmt(m.get('ece'))} & "
                f"{_fmt(m.get('time_s'))} & "
                f"{_fmt(m.get('peak_rss_mb'), 1)} \\\\"
            )
    lines.extend(["\\bottomrule", "\\end{tabular}", "\\end{table*}", ""])
    return "\n".join(lines)


def run_external_eval(
    *,
    corpus_dir: Path = Path("benchmarks/external_corpus"),
    out_dir: Path = Path("results"),
    extractors: list[str] | None = None,
    include_external_clis: bool = True,
    refresh_gt: bool = False,
    timeout: int = 180,
) -> dict[str, Any]:
    """Run isolated-subprocess evaluation over external PMC OA and arXiv papers."""
    docs = discover_external_documents(corpus_dir, refresh_gt=refresh_gt)
    clis = detect_external_clis()

    active_specs = list(EXTRACTOR_SPECS)
    # Repair-off (v1) and repair-on (v2) rows over the same papers, so the
    # external gate measures the Phase 2 delta directly.
    active_specs.append(("superextract_v2", "verify_auto", "SuperExtract v2 (CMap repair)"))
    if include_external_clis:
        for cli_name, mode_arg, label in EXTERNAL_CLI_SPECS:
            if clis.get(cli_name, {}).get("available"):
                active_specs.append((cli_name, mode_arg, label))

    if extractors:
        allowed = set(extractors)
        active_specs = [s for s in active_specs if s[0] in allowed]

    by_suite: dict[str, list[dict[str, Any]]] = {}
    for d in docs:
        by_suite.setdefault(d["suite"], []).append(d)

    monitor = BottleneckMonitor(
        total_jobs=len(docs) * len(active_specs),
        extract_warn_s=30.0,
        eval_warn_s=3.0,
        live_progress=True,
    )

    suites_out: dict[str, Any] = {}
    all_macro_per_ext: dict[str, tuple[list[dict[str, Any]], list[float], list[bool], str]] = {
        ext: ([], [], [], lbl) for ext, _, lbl in active_specs
    }

    for suite_key, suite_docs in by_suite.items():
        suite_extractors: dict[str, Any] = {}
        for ext_name, mode_arg, label in active_specs:
            per_doc: list[dict[str, Any]] = []
            confs_suite: list[float] = []
            corrs_suite: list[bool] = []
            for doc in suite_docs:
                gt = json.loads(Path(doc["gt_path"]).read_text(encoding="utf-8"))
                w_out = run_external_worker_subprocess(
                    ext_name, Path(doc["pdf_path"]), mode_arg, timeout=timeout
                )
                t_eval0 = time.perf_counter()
                rec, doc_confs, doc_corrs = _evaluate_external_prediction(w_out, gt)
                eval_s = time.perf_counter() - t_eval0
                rec["eval_s"] = round(eval_s, 4)
                monitor.record(
                    suite_key,
                    str(doc["doc_id"]),
                    ext_name,
                    float(rec.get("time_s", 0.0)),
                    eval_s,
                    status=str(rec.get("status", "ok")),
                    peak_rss_mb=float(rec.get("peak_rss_mb", 0.0)),
                )
                per_doc.append(rec)
                confs_suite.extend(doc_confs)
                corrs_suite.extend(doc_corrs)

            suite_extractors[ext_name] = {
                "label": label,
                "mode_arg": mode_arg,
                "macro_metrics": _aggregate_external_records(per_doc, confs_suite, corrs_suite),
                "per_doc": per_doc,
            }
            all_macro_per_ext[ext_name][0].extend(per_doc)
            all_macro_per_ext[ext_name][1].extend(confs_suite)
            all_macro_per_ext[ext_name][2].extend(corrs_suite)

        suites_out[suite_key] = {
            "doc_count": len(suite_docs),
            "extractors": suite_extractors,
        }

    if len(by_suite) >= 1 and docs:
        combined_ext: dict[str, Any] = {}
        for ext_name, _, label in active_specs:
            docs_all, confs_all, corrs_all, _ = all_macro_per_ext[ext_name]
            combined_ext[ext_name] = {
                "label": label,
                "macro_metrics": _aggregate_external_records(docs_all, confs_all, corrs_all),
            }
        suites_out["macro_external"] = {
            "doc_count": len(docs),
            "extractors": combined_ext,
        }

    sidecar_hybrids = evaluate_sidecar_hybrids(docs) if docs else []
    payload: dict[str, Any] = {
        "version": "1.0.0",
        "platform": sys.platform,
        "corpus_dir": str(corpus_dir),
        "doc_count": len(docs),
        "external_clis": clis,
        "suites": suites_out,
        "sidecar_hybrids": sidecar_hybrids,
        "performance_audit": monitor.summary(),
    }

    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "external_eval_results.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    md_report = format_external_markdown_report(payload)
    (out_dir / "EXTERNAL_EVAL_REPORT.md").write_text(md_report, encoding="utf-8")
    (out_dir / "external_eval_table.tex").write_text(
        format_external_latex_table(payload), encoding="utf-8"
    )
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(
        description="External zero-overlap wild-paper evaluation harness (PMC OA + arXiv)."
    )
    parser.add_argument(
        "--worker",
        nargs=3,
        metavar=("EXTRACTOR", "PDF_PATH", "MODE_ARG"),
        default=None,
        help="Run a single extractor on a single PDF in an isolated subprocess.",
    )
    parser.add_argument(
        "--fetch",
        action="store_true",
        help="Download open-access PMC OA + arXiv papers into --corpus-dir before exit.",
    )
    parser.add_argument("--pmc-count", type=int, default=3)
    parser.add_argument("--arxiv-count", type=int, default=3)
    parser.add_argument("--pmc-ids", nargs="*", default=None)
    parser.add_argument("--arxiv-ids", nargs="*", default=None)
    parser.add_argument("--corpus-dir", type=Path, default=Path("benchmarks/external_corpus"))
    parser.add_argument("--out-dir", type=Path, default=Path("results"))
    parser.add_argument("--extractors", nargs="*", default=None)
    parser.add_argument("--no-external-clis", action="store_true")
    parser.add_argument("--refresh-gt", action="store_true")
    parser.add_argument("--timeout", type=int, default=180)
    args = parser.parse_args()

    if args.worker is not None:
        ext_name, pdf_str, mode_arg = args.worker
        sys.exit(_worker_entrypoint(ext_name, Path(pdf_str), mode_arg))

    if args.fetch:
        manifest = fetch_external_corpus(
            args.corpus_dir,
            pmc_count=args.pmc_count,
            arxiv_count=args.arxiv_count,
            pmc_ids=args.pmc_ids,
            arxiv_ids=args.arxiv_ids,
        )
        print(json.dumps(manifest, indent=2, ensure_ascii=False))
        return

    payload = run_external_eval(
        corpus_dir=args.corpus_dir,
        out_dir=args.out_dir,
        extractors=args.extractors,
        include_external_clis=not args.no_external_clis,
        refresh_gt=args.refresh_gt,
        timeout=args.timeout,
    )
    print(format_external_markdown_report(payload))


if __name__ == "__main__":
    main()
