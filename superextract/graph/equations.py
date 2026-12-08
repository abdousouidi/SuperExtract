"""Region-level equation recognition and heuristic span-to-LaTeX plugin."""

from __future__ import annotations

import importlib.util
from pathlib import Path
import re
import shutil
import tempfile
from typing import Any, Protocol, runtime_checkable

from ..backends import _import_pymupdf
from .model import DocumentGraph, GraphNode

_EQ_TAG_RE = re.compile(r"^\((\d+(?:\.\d+)*)\)$")
_TRAILING_EQ_TAG_RE = re.compile(r"\s*\((\d+(?:\.\d+)*)\)\s*$")
_SUP_CHARS = "⁰¹²³⁴⁵⁶⁷⁸⁹⁺⁻"
_SUP_ASCII = "0123456789+-"
_SUB_CHARS = "₀₁₂₃₄₅₆₇₈₉"
_SUB_ASCII = "0123456789"

_UNICODE_TO_LATEX: dict[str, str] = {
    "α": r"\alpha",
    "β": r"\beta",
    "γ": r"\gamma",
    "δ": r"\delta",
    "ε": r"\varepsilon",
    "ζ": r"\zeta",
    "η": r"\eta",
    "θ": r"\theta",
    "ι": r"\iota",
    "κ": r"\kappa",
    "λ": r"\lambda",
    "μ": r"\mu",
    "µ": r"\mu",
    "ν": r"\nu",
    "ξ": r"\xi",
    "π": r"\pi",
    "ρ": r"\rho",
    "σ": r"\sigma",
    "τ": r"\tau",
    "υ": r"\upsilon",
    "φ": r"\phi",
    "χ": r"\chi",
    "ψ": r"\psi",
    "ω": r"\omega",
    "Γ": r"\Gamma",
    "Δ": r"\Delta",
    "∆": r"\Delta",
    "Θ": r"\Theta",
    "Λ": r"\Lambda",
    "Ξ": r"\Xi",
    "Π": r"\Pi",
    "Σ": r"\Sigma",
    "∑": r"\sum",
    "Φ": r"\Phi",
    "Ψ": r"\Psi",
    "Ω": r"\Omega",
    "Ω": r"\Omega",
    "∫": r"\int",
    "∂": r"\partial",
    "∇": r"\nabla",
    "√": r"\sqrt",
    "±": r"\pm",
    "×": r"\times",
    "÷": r"\div",
    "·": r"\cdot",
    "⋅": r"\cdot",
    "∙": r"\cdot",
    "≤": r"\le",
    "≥": r"\ge",
    "≠": r"\ne",
    "≈": r"\approx",
    "→": r"\to",
    "←": r"\leftarrow",
    "∞": r"\infty",
    "∈": r"\in",
    "∉": r"\notin",
    "−": "-",
}

_SUP_MAP = dict(zip(_SUP_CHARS, _SUP_ASCII))
_SUB_MAP = dict(zip(_SUB_CHARS, _SUB_ASCII))


@runtime_checkable
class EquationOCRProvider(Protocol):
    """Plugin interface for region-level PDF equation recognition."""

    name: str

    def available(self) -> bool:
        """Return True if this provider's runtime dependencies are ready."""
        ...

    def recognize(self, image_path: Path, node: GraphNode) -> str | None:
        """Recognize an equation image crop and/or ``GraphNode`` into ``$$...$$`` LaTeX."""
        ...


def _text_to_latex_tokens(text: str) -> str:
    """Convert Unicode math symbols and superscripts/subscripts into clean LaTeX."""
    if not text:
        return ""
    out: list[str] = []
    i = 0
    n = len(text)
    while i < n:
        ch = text[i]
        if ch in _SUP_MAP:
            run = [_SUP_MAP[ch]]
            i += 1
            while i < n and text[i] in _SUP_MAP:
                run.append(_SUP_MAP[text[i]])
                i += 1
            out.append(f"^{{{''.join(run)}}}")
            continue
        if ch in _SUB_MAP:
            run = [_SUB_MAP[ch]]
            i += 1
            while i < n and text[i] in _SUB_MAP:
                run.append(_SUB_MAP[text[i]])
                i += 1
            out.append(f"_{{{''.join(run)}}}")
            continue
        cmd = _UNICODE_TO_LATEX.get(ch)
        if cmd is not None:
            if out and out[-1] and out[-1][-1].isalnum() and cmd.startswith("\\"):
                out.append(" ")
            out.append(cmd)
            # Ensure a space after backslash command if followed immediately by a letter.
            if cmd.startswith("\\") and i + 1 < n and text[i + 1].isalpha():
                out.append(" ")
        else:
            out.append(ch)
        i += 1
    return " ".join("".join(out).split())


def _render_span_sequence_to_latex(spans: list[dict[str, Any]]) -> str:
    """Render a horizontal list of raw PDF span dicts into LaTeX with super/subscripts."""
    non_ws = [sp for sp in spans if str(sp.get("text", "") or "").strip()]
    if not non_ws:
        return ""

    non_ws.sort(key=lambda sp: float(sp.get("bbox", (0.0, 0.0, 0.0, 0.0))[0]))
    sizes = [max(float(sp.get("size", 10.0) or 10.0), 1.0) for sp in non_ws]
    main_size = max(sizes)
    main_spans = [sp for sp in non_ws if float(sp.get("size", main_size) or main_size) >= 0.85 * main_size]
    if not main_spans:
        main_spans = non_ws

    line_cy = sum(
        0.5 * (float(sp["bbox"][1]) + float(sp["bbox"][3])) for sp in main_spans
    ) / len(main_spans)
    orig_ys = [float(sp["origin"][1]) for sp in main_spans if sp.get("origin")]
    line_orig_y = (sum(orig_ys) / len(orig_ys)) if orig_ys else None
    shift_thr = 0.14 * main_size

    pieces: list[str] = []
    script_mode: str | None = None
    script_buf: list[str] = []

    def _flush_script() -> None:
        nonlocal script_mode
        if script_mode and script_buf:
            inner = "".join(script_buf).strip()
            if inner:
                prefix = "^" if script_mode == "super" else "_"
                if pieces and pieces[-1].endswith(" "):
                    pieces[-1] = pieces[-1].rstrip()
                pieces.append(f"{prefix}{{{inner}}}")
        script_mode = None
        script_buf.clear()

    prev_x1: float | None = None
    for sp in non_ws:
        raw_txt = str(sp.get("text", "") or "")
        s_txt = raw_txt.strip()
        bbox = sp.get("bbox", (0.0, 0.0, 0.0, 0.0))
        sx0, sy0, sx1, sy1 = float(bbox[0]), float(bbox[1]), float(bbox[2]), float(bbox[3])
        size = max(float(sp.get("size", main_size) or main_size), 1.0)
        span_cy = 0.5 * (sy0 + sy1)
        span_orig_y = float(sp["origin"][1]) if sp.get("origin") else None

        is_small = size <= 0.82 * main_size
        is_up = (span_cy <= line_cy - shift_thr) or (
            span_orig_y is not None and line_orig_y is not None and span_orig_y <= line_orig_y - shift_thr
        )
        is_down = (span_cy >= line_cy + shift_thr) or (
            span_orig_y is not None and line_orig_y is not None and span_orig_y >= line_orig_y + shift_thr
        )

        cur_script: str | None = None
        if pieces and is_small and is_up:
            cur_script = "super"
        elif pieces and is_small and is_down:
            cur_script = "sub"

        latex_tok = _text_to_latex_tokens(s_txt)
        if cur_script is not None:
            if script_mode == cur_script:
                script_buf.append(latex_tok)
            else:
                _flush_script()
                script_mode = cur_script
                script_buf.append(latex_tok)
        else:
            _flush_script()
            if pieces:
                gap = (sx0 - prev_x1) if prev_x1 is not None else 0.0
                if raw_txt[0].isspace() or gap >= 0.15 * main_size or (
                    pieces[-1].endswith("}") and latex_tok[:1].isalnum()
                ):
                    pieces.append(" ")
                elif pieces[-1].startswith("\\") and latex_tok[:1].isalpha():
                    pieces.append(" ")
            pieces.append(latex_tok)
        prev_x1 = sx1

    _flush_script()
    return " ".join("".join(pieces).split())


class HeuristicLatexEquationProvider:
    """Zero-weight heuristic converter turning equation spans & fraction rules into ``$$...$$`` LaTeX."""

    name = "heuristic-latex"

    def available(self) -> bool:
        return True

    def node_to_latex(self, node: GraphNode) -> str | None:
        """Convert a ``kind == 'equation'`` ``GraphNode`` into clean ``$$...$$`` LaTeX."""
        existing_latex = node.metadata.get("latex")
        if isinstance(existing_latex, str) and existing_latex.strip():
            s = existing_latex.strip()
            if s.startswith("$$") and s.endswith("$$"):
                return s
            return f"$${s.strip('$').strip()}$$"

        raw_spans: list[dict[str, Any]] = list(node.metadata.get("equation_spans") or [])
        fraction_bars: list[list[float]] = list(node.metadata.get("fraction_bars") or [])

        if raw_spans and 1 <= len(fraction_bars) <= 4:
            # Extract optional right-aligned equation tag like (1).
            tag_num: str | None = None
            filtered_spans: list[dict[str, Any]] = []
            ordered_spans = sorted(
                raw_spans,
                key=lambda s: float(s.get("bbox", (0, 0, 0, 0))[0]),
            )
            for idx, sp in enumerate(ordered_spans):
                st = str(sp.get("text", "") or "").strip()
                m_tag = _EQ_TAG_RE.match(st)
                if m_tag and idx == len(ordered_spans) - 1:
                    tag_num = m_tag.group(1)
                else:
                    filtered_spans.append(sp)

            # Handle primary (or left-to-right sequential) fraction bars.
            bars_sorted = sorted(fraction_bars, key=lambda b: float(b[0]))
            body_parts: list[str] = []
            cursor_x = float("-inf")
            for bar in bars_sorted:
                fx0, fy, fx1 = float(bar[0]), float(bar[1]), float(bar[2])
                if fx0 < cursor_x - 2.0:
                    continue
                left_sp = [
                    sp
                    for sp in filtered_spans
                    if cursor_x < 0.5 * (sp["bbox"][0] + sp["bbox"][2]) < fx0 - 2.0
                ]
                num_sp = [
                    sp
                    for sp in filtered_spans
                    if fx0 - 4.0 <= 0.5 * (sp["bbox"][0] + sp["bbox"][2]) <= fx1 + 4.0
                    and 0.5 * (sp["bbox"][1] + sp["bbox"][3]) < fy
                ]
                den_sp = [
                    sp
                    for sp in filtered_spans
                    if fx0 - 4.0 <= 0.5 * (sp["bbox"][0] + sp["bbox"][2]) <= fx1 + 4.0
                    and 0.5 * (sp["bbox"][1] + sp["bbox"][3]) > fy
                ]
                lhs_txt = _render_span_sequence_to_latex(left_sp)
                num_txt = _render_span_sequence_to_latex(num_sp)
                den_txt = _render_span_sequence_to_latex(den_sp)
                if lhs_txt:
                    body_parts.append(lhs_txt)
                if num_txt or den_txt:
                    body_parts.append(f"\\frac{{{num_txt}}}{{{den_txt}}}")
                cursor_x = fx1 + 4.0

            trailing_sp = [
                sp
                for sp in filtered_spans
                if 0.5 * (sp["bbox"][0] + sp["bbox"][2]) > cursor_x
            ]
            trailing_txt = _render_span_sequence_to_latex(trailing_sp)
            if trailing_txt:
                body_parts.append(trailing_txt)

            body = " ".join(p for p in body_parts if p).strip()
            if body:
                if tag_num is not None:
                    body = f"{body} \\tag{{{tag_num}}}"
                return f"$${body}$$"

        if raw_spans:
            tag_num = None
            ordered_spans = sorted(
                raw_spans,
                key=lambda s: (
                    0.5 * (float(s["bbox"][1]) + float(s["bbox"][3])),
                    float(s["bbox"][0]),
                ),
            )
            if ordered_spans:
                last_txt = str(ordered_spans[-1].get("text", "") or "").strip()
                m_tag = _EQ_TAG_RE.match(last_txt)
                if m_tag:
                    tag_num = m_tag.group(1)
                    ordered_spans = ordered_spans[:-1]
            body = _render_span_sequence_to_latex(ordered_spans)
            if body:
                if tag_num is not None:
                    body = f"{body} \\tag{{{tag_num}}}"
                return f"$${body}$$"

        raw_txt = node.text.strip()
        if not raw_txt:
            return None
        if raw_txt.startswith("$$") and raw_txt.endswith("$$"):
            return raw_txt

        tag_num = None
        m_trail = _TRAILING_EQ_TAG_RE.search(raw_txt)
        if m_trail:
            tag_num = m_trail.group(1)
            raw_txt = raw_txt[: m_trail.start()].strip()

        body = _text_to_latex_tokens(" ".join(raw_txt.splitlines()))
        if not body:
            return None
        if tag_num is not None:
            body = f"{body} \\tag{{{tag_num}}}"
        return f"$${body}$$"

    def recognize(self, image_path: Path, node: GraphNode) -> str | None:
        del image_path
        return self.node_to_latex(node)


class RapidLatexOCREquationProvider:
    """Optional visual equation OCR plugin backed by ``rapid_latex_ocr`` or ``pix2tex``."""

    name = "rapid-latex-ocr"

    def __init__(self) -> None:
        self._engine: Any = None
        self._backend_kind: str | None = None

    def available(self) -> bool:
        if importlib.util.find_spec("rapid_latex_ocr") is not None:
            return True
        if importlib.util.find_spec("pix2tex") is not None:
            return True
        return False

    def _get_engine(self) -> Any:
        if self._engine is not None:
            return self._engine
        if importlib.util.find_spec("rapid_latex_ocr") is not None:
            from rapid_latex_ocr import LatexOCR  # type: ignore[import-not-found]

            self._engine = LatexOCR()
            self._backend_kind = "rapid_latex_ocr"
            return self._engine
        if importlib.util.find_spec("pix2tex") is not None:
            from pix2tex.cli import LatexOCR  # type: ignore[import-not-found]

            self._engine = LatexOCR()
            self._backend_kind = "pix2tex"
            return self._engine
        raise RuntimeError("Neither rapid_latex_ocr nor pix2tex is installed")

    def recognize(self, image_path: Path, node: GraphNode) -> str | None:
        del node
        if not image_path.exists():
            return None
        engine = self._get_engine()
        if self._backend_kind == "rapid_latex_ocr":
            res = engine(str(image_path))
            latex = res[0] if isinstance(res, tuple) else res
        else:
            from PIL import Image

            with Image.open(image_path) as img:
                latex = engine(img)
        if not latex:
            return None
        cleaned = str(latex).strip().strip("$").strip()
        return f"$${cleaned}$$" if cleaned else None


def enrich_graph_equations(
    graph: DocumentGraph,
    pdf_path: str | Path | None = None,
    *,
    provider: EquationOCRProvider | None = None,
    dpi: int = 250,
) -> DocumentGraph:
    """Enrich ``kind == 'equation'`` nodes with clean ``$$...$$`` LaTeX metadata."""
    eq_nodes = [n for n in graph.nodes if n.kind == "equation"]
    if not eq_nodes:
        return graph

    heuristic = HeuristicLatexEquationProvider()
    if provider is not None and provider.available():
        active_provider: EquationOCRProvider = provider
    else:
        rapid = RapidLatexOCREquationProvider()
        if pdf_path is not None and Path(pdf_path).exists() and rapid.available():
            active_provider = rapid
        else:
            active_provider = heuristic

    needs_crop = (
        not isinstance(active_provider, HeuristicLatexEquationProvider)
        and pdf_path is not None
        and Path(pdf_path).exists()
    )

    if needs_crop:
        pymupdf = _import_pymupdf()
        tmp_dir = tempfile.mkdtemp(prefix="superextract_eq_")
        try:
            with pymupdf.open(str(pdf_path)) as doc:
                for idx, node in enumerate(eq_nodes):
                    latex: str | None = None
                    if node.bbox is not None and 1 <= node.page <= len(doc):
                        page = doc[node.page - 1]
                        pad = 4.0
                        clip = pymupdf.Rect(
                            max(0.0, node.bbox[0] - pad),
                            max(0.0, node.bbox[1] - pad),
                            min(float(page.rect.width), node.bbox[2] + pad),
                            min(float(page.rect.height), node.bbox[3] + pad),
                        )
                        crop_path = Path(tmp_dir) / f"eq_p{node.page}_{idx}.png"
                        pix = page.get_pixmap(dpi=dpi, clip=clip)
                        pix.save(str(crop_path))
                        pix = None
                        try:
                            latex = active_provider.recognize(crop_path, node)
                        except Exception:
                            latex = None
                    if not latex:
                        latex = heuristic.node_to_latex(node)
                        used_name = heuristic.name
                    else:
                        used_name = active_provider.name
                    if latex:
                        node.metadata["latex"] = latex
                        node.metadata["equation_provider"] = used_name
                        if "\n" in node.text or node.metadata.get("fraction_bars"):
                            node.metadata.setdefault("raw_text", node.text)
                            node.text = latex
        finally:
            shutil.rmtree(tmp_dir, ignore_errors=True)
    else:
        dummy_path = Path(pdf_path) if pdf_path is not None else Path(".")
        for node in eq_nodes:
            latex = active_provider.recognize(dummy_path, node)
            used_name = active_provider.name
            if not latex and active_provider is not heuristic:
                latex = heuristic.node_to_latex(node)
                used_name = heuristic.name
            if latex:
                node.metadata["latex"] = latex
                node.metadata["equation_provider"] = used_name
                if "\n" in node.text or node.metadata.get("fraction_bars"):
                    node.metadata.setdefault("raw_text", node.text)
                    node.text = latex

    return graph
