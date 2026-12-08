"""Paragraph, style, span-script, and virtual-layout extraction for native ``.docx`` files."""

from __future__ import annotations

import re
import unicodedata
import xml.etree.ElementTree as ET
import zipfile

from .docx_omml import omml_to_latex
from .docx_ooxml import DC_NS, local, read_xml_part, w
from .model import BBox, SpanNode

PAGE_W = 612.0
PAGE_H = 792.0
MARGIN_L = 72.0
MARGIN_R = 72.0
TOP = 72.0
BOTTOM = 720.0
CHARS_PER_LINE = 84

_SKIP_SEGMENTS = frozenset(
    {
        "pPr",
        "rPr",
        "del",
        "moveFrom",
        "bookmarkStart",
        "bookmarkEnd",
        "proofErr",
        "commentRangeStart",
        "commentRangeEnd",
        "commentReference",
        "footnoteReference",
        "endnoteReference",
    }
)


class VirtualLayout:
    """Deterministic top-to-bottom virtual page placement for pageless OOXML content."""

    def __init__(self) -> None:
        self.page = 1
        self.y = TOP

    def page_break(self) -> None:
        self.page += 1
        self.y = TOP

    def place(self, height: float) -> tuple[int, BBox]:
        h = max(12.0, min(float(height), BOTTOM - TOP))
        if self.y + h > BOTTOM and self.y > TOP:
            self.page_break()
        bbox: BBox = (MARGIN_L, self.y, PAGE_W - MARGIN_R, self.y + h)
        self.y += h + 6.0
        return self.page, bbox


def estimate_height(kind: str, text: str, level: int | None) -> float:
    """Estimate a virtual block height in points from its kind and text length."""
    if kind == "heading":
        return 28.0 if (level or 1) <= 1 else 22.0
    if kind == "equation":
        return 30.0
    explicit_lines = text.count("\n") + 1
    wrapped = max(1, len(text) // CHARS_PER_LINE + 1)
    return min(240.0, max(16.0, 16.0 * max(explicit_lines, wrapped)))


def load_styles(zf: zipfile.ZipFile) -> dict[str, tuple[str, int | None]]:
    """Map ``w:styleId`` to ``(style name, heading level)`` from ``word/styles.xml``."""
    root = read_xml_part(zf, "word/styles.xml", required=False)
    if root is None:
        return {}
    styles: dict[str, tuple[str, int | None]] = {}
    for style in root:
        if local(style.tag) != "style":
            continue
        if style.get(w("type")) not in (None, "paragraph"):
            continue
        style_id = style.get(w("styleId"))
        if not style_id:
            continue
        name_el = style.find(w("name"))
        name = (name_el.get(w("val")) if name_el is not None else "") or ""
        level: int | None = None
        match = re.search(r"(?i)\bheading\s*([1-6])\b", name)
        if match:
            level = int(match.group(1))
        if level is None:
            ppr = style.find(w("pPr"))
            if ppr is not None:
                outline = ppr.find(w("outlineLvl"))
                if outline is not None:
                    try:
                        level = max(1, min(6, int(outline.get(w("val"), "0")) + 1))
                    except ValueError:
                        level = None
        styles[style_id] = (name, level)
    return styles


def load_core(zf: zipfile.ZipFile) -> tuple[str | None, str | None]:
    """Read ``dc:title`` and ``dc:creator`` from optional package core properties."""
    root = read_xml_part(zf, "docProps/core.xml", required=False)
    if root is None:
        return None, None
    title = root.findtext(f"{{{DC_NS}}}title")
    creator = root.findtext(f"{{{DC_NS}}}creator")
    clean_title = title.strip() if isinstance(title, str) and title.strip() else None
    clean_creator = creator.strip() if isinstance(creator, str) and creator.strip() else None
    return clean_title, clean_creator


def run_text(run: ET.Element) -> tuple[str, str | None]:
    """Return literal run text and its exact ``vertAlign`` script, if any."""
    script: str | None = None
    rpr = run.find(w("rPr"))
    if rpr is not None:
        vert = rpr.find(w("vertAlign"))
        if vert is not None:
            value = vert.get(w("val"))
            if value == "superscript":
                script = "super"
            elif value == "subscript":
                script = "sub"
    parts: list[str] = []
    for child in run:
        name = local(child.tag)
        if name == "t":
            parts.append(child.text or "")
        elif name == "tab":
            parts.append("\t")
        elif name in {"br", "cr"}:
            parts.append("\n")
        elif name == "noBreakHyphen":
            parts.append("-")
    return unicodedata.normalize("NFC", "".join(parts)), script


def paragraph_segments(paragraph: ET.Element) -> list[tuple[str, ET.Element, bool]]:
    """Flatten a paragraph into ordered text-run and OMML math segments."""
    segments: list[tuple[str, ET.Element, bool]] = []

    def walk(element: ET.Element) -> None:
        for child in element:
            name = local(child.tag)
            if name == "r":
                math_children = [c for c in child if local(c.tag) == "oMath"]
                if math_children:
                    for math_el in math_children:
                        segments.append(("math", math_el, False))
                else:
                    segments.append(("text", child, False))
            elif name == "oMathPara":
                for math_el in child:
                    if local(math_el.tag) == "oMath":
                        segments.append(("math", math_el, True))
            elif name == "oMath":
                segments.append(("math", child, False))
            elif name in _SKIP_SEGMENTS:
                continue
            else:
                walk(child)

    walk(paragraph)
    return segments


def paragraph_payload(
    paragraph: ET.Element,
) -> tuple[str, str, list[tuple[str, str | None, int, int]], list[tuple[str, bool]]]:
    """Render a paragraph to text with caret scripts, returning span and math metadata."""
    raw_parts: list[str] = []
    plain_parts: list[str] = []
    span_specs: list[tuple[str, str | None, int, int]] = []
    math_items: list[tuple[str, bool]] = []
    cursor = 0

    for kind, element, display in paragraph_segments(paragraph):
        if kind == "text":
            raw_text, script = run_text(element)
            if not raw_text:
                continue
            script_text = raw_text.replace("\u2212", "-").replace("\u2013", "-")
            if script == "super":
                rendered = f"^{{{script_text}}}"
            elif script == "sub":
                rendered = f"_{{{script_text}}}"
            else:
                rendered = raw_text
            span_specs.append((raw_text, script, cursor, cursor + len(rendered)))
            plain_parts.append(rendered)
        else:
            latex = omml_to_latex(element)
            if not latex:
                continue
            rendered = f"${latex}$"
            math_items.append((latex, display))
            span_specs.append((rendered, None, cursor, cursor + len(rendered)))
        raw_parts.append(rendered)
        cursor += len(rendered)

    raw_text = unicodedata.normalize("NFC", "".join(raw_parts)).replace("\u00a0", " ")
    text = raw_text.strip()
    lead = len(raw_text) - len(raw_text.lstrip())
    if lead or len(text) != len(raw_text):
        span_specs = [
            (span_text, script, max(0, start - lead), max(0, end - lead))
            for span_text, script, start, end in span_specs
        ]
    span_specs = [
        (span_text, script, min(start, len(text)), min(end, len(text)))
        for span_text, script, start, end in span_specs
        if start < len(text)
    ]
    plain_text = unicodedata.normalize("NFC", "".join(plain_parts)).replace("\u00a0", " ")
    return text, plain_text, span_specs, math_items


def has_page_break(paragraph: ET.Element) -> bool:
    """Return True when a paragraph contains an explicit or rendered page break."""
    for element in paragraph.iter():
        name = local(element.tag)
        if name == "lastRenderedPageBreak":
            return True
        if name == "br" and element.get(w("type")) == "page":
            return True
    return False


def leading_page_break(paragraph: ET.Element) -> bool:
    """Return True when a page break precedes all substantive paragraph content."""
    for element in paragraph.iter():
        name = local(element.tag)
        if name == "lastRenderedPageBreak":
            return True
        if name == "br" and element.get(w("type")) == "page":
            return True
        if name == "t" and (element.text or "").strip():
            return False
        if name == "oMath":
            return False
    return False


def heading_level(paragraph: ET.Element, styles: dict[str, tuple[str, int | None]]) -> int | None:
    """Resolve a paragraph's heading level from direct formatting, style id, or style name."""
    ppr = paragraph.find(w("pPr"))
    if ppr is not None:
        outline = ppr.find(w("outlineLvl"))
        if outline is not None:
            try:
                return max(1, min(6, int(outline.get(w("val"), "0")) + 1))
            except ValueError:
                pass
        style_el = ppr.find(w("pStyle"))
        if style_el is not None:
            style_id = style_el.get(w("val")) or ""
            name, level = styles.get(style_id, ("", None))
            if level is not None:
                return level
            for candidate in (style_id, name):
                match = re.match(r"(?i)^heading\s*([1-6])$", candidate.strip())
                if match:
                    return int(match.group(1))
            if name.strip().lower() in {"title", "subtitle"}:
                return 1 if name.strip().lower() == "title" else 2
    return None


def spans_for(
    text: str,
    span_specs: list[tuple[str, str | None, int, int]],
    page: int,
    bbox: BBox,
) -> list[SpanNode]:
    """Project rendered run spans onto proportional virtual-page bounding boxes."""
    spans: list[SpanNode] = []
    n_chars = max(len(text), 1)
    width = max(1.0, bbox[2] - bbox[0])
    for span_text, script, start, end in span_specs:
        if not span_text:
            continue
        x0 = bbox[0] + width * (start / n_chars)
        x1 = bbox[0] + width * (end / n_chars)
        spans.append(
            SpanNode(
                text=span_text,
                page=page,
                bbox=(x0, bbox[1], max(x0, x1), bbox[3]),
                char_start=start,
                char_end=end,
                script=script,
                confidence=1.0,
            )
        )
    return spans


__all__ = [
    "VirtualLayout",
    "estimate_height",
    "load_styles",
    "load_core",
    "run_text",
    "paragraph_segments",
    "paragraph_payload",
    "has_page_break",
    "leading_page_break",
    "heading_level",
    "spans_for",
]
