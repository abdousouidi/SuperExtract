"""Minimal OMML (Office Math Markup Language) to LaTeX conversion for ``.docx`` equations."""

from __future__ import annotations

import xml.etree.ElementTree as ET

from .docx_ooxml import is_on, local, m

_SYMBOLS = {
    "×": r"\times ",
    "·": r"\cdot ",
    "⋅": r"\cdot ",
    "−": "-",
    "–": "-",
    "—": "-",
    "±": r"\pm ",
    "∓": r"\mp ",
    "≤": r"\le ",
    "≥": r"\ge ",
    "≠": r"\neq ",
    "≈": r"\approx ",
    "≡": r"\equiv ",
    "∞": r"\infty ",
    "∂": r"\partial ",
    "∇": r"\nabla ",
    "→": r"\to ",
    "←": r"\leftarrow ",
    "↔": r"\leftrightarrow ",
    "√": r"\surd ",
    "∑": r"\sum ",
    "∏": r"\prod ",
    "∫": r"\int ",
    "°": r"^{\circ}",
    "α": r"\alpha ",
    "β": r"\beta ",
    "γ": r"\gamma ",
    "δ": r"\delta ",
    "ε": r"\epsilon ",
    "ζ": r"\zeta ",
    "η": r"\eta ",
    "θ": r"\theta ",
    "κ": r"\kappa ",
    "λ": r"\lambda ",
    "μ": r"\mu ",
    "µ": r"\mu ",
    "ν": r"\nu ",
    "ξ": r"\xi ",
    "π": r"\pi ",
    "ρ": r"\rho ",
    "σ": r"\sigma ",
    "τ": r"\tau ",
    "φ": r"\phi ",
    "χ": r"\chi ",
    "ψ": r"\psi ",
    "ω": r"\omega ",
    "Γ": r"\Gamma ",
    "Δ": r"\Delta ",
    "Θ": r"\Theta ",
    "Λ": r"\Lambda ",
    "Ξ": r"\Xi ",
    "Π": r"\Pi ",
    "Σ": r"\Sigma ",
    "Φ": r"\Phi ",
    "Ψ": r"\Psi ",
    "Ω": r"\Omega ",
}

_ACCENTS = {
    "\u0302": r"\hat",
    "\u0303": r"\tilde",
    "\u0304": r"\bar",
    "\u0305": r"\bar",
    "\u0307": r"\dot",
    "\u0308": r"\ddot",
    "\u20d7": r"\vec",
}

_NARY = {
    "∑": r"\sum",
    "∏": r"\prod",
    "∫": r"\int",
    "∮": r"\oint",
    "⋃": r"\bigcup",
    "⋂": r"\bigcap",
}

_CONTAINER_TAGS = frozenset(
    {
        "oMathPara",
        "oMath",
        "e",
        "num",
        "den",
        "sub",
        "sup",
        "deg",
        "fName",
        "lim",
        "box",
        "borderBox",
        "phant",
        "groupChr",
        "sdtContent",
    }
)


def _delimiter(char: str) -> str:
    return {"{": r"\{", "}": r"\}", "‖": r"\|"}.get(char, char)


def _latex_text(text: str) -> str:
    out: list[str] = []
    for char in text:
        if char in _SYMBOLS:
            out.append(_SYMBOLS[char])
        elif char in "\\%&#_{}$":
            out.append("\\" + char)
        elif char == "\u2061":
            continue
        else:
            out.append(char)
    return "".join(out)


def _children(element: ET.Element) -> str:
    return "".join(_node(child) for child in element)


def _child(element: ET.Element, name: str) -> str:
    for child in element:
        if local(child.tag) == name:
            return _node(child)
    return ""


def _prop(element: ET.Element, prop: str, name: str, default: str = "") -> str:
    for child in element:
        if local(child.tag) == prop:
            for item in child:
                if local(item.tag) == name:
                    return item.get(m("val"), default) or default
    return default


def _run(run: ET.Element) -> str:
    parts: list[str] = []
    for child in run:
        name = local(child.tag)
        if name == "t":
            parts.append(_latex_text(child.text or ""))
        elif name in {"br", "cr"}:
            parts.append(" ")
    return "".join(parts)


def _node(element: ET.Element) -> str:
    name = local(element.tag)
    if not name or name.endswith("Pr") or name == "ctrlPr":
        return ""
    if name in _CONTAINER_TAGS:
        return _children(element)
    if name == "r":
        return _run(element)
    if name == "t":
        return _latex_text(element.text or "")
    if name == "f":
        numerator = _child(element, "num")
        denominator = _child(element, "den")
        if _prop(element, "fPr", "type", "bar") == "lin":
            return f"{numerator}/{denominator}"
        return rf"\frac{{{numerator}}}{{{denominator}}}"
    if name == "sSup":
        base = _child(element, "e")
        sup = _child(element, "sup")
        return f"{{{base}}}^{{{sup}}}" if base or sup else ""
    if name == "sSub":
        base = _child(element, "e")
        sub = _child(element, "sub")
        return f"{{{base}}}_{{{sub}}}" if base or sub else ""
    if name == "sSubSup":
        return (
            f"{{{_child(element, 'e')}}}_{{{_child(element, 'sub')}}}"
            f"^{{{_child(element, 'sup')}}}"
        )
    if name == "sPre":
        return (
            f"{{}}_{{{_child(element, 'sub')}}}^{{{_child(element, 'sup')}}}"
            f"{{{_child(element, 'e')}}}"
        )
    if name == "rad":
        body = _child(element, "e")
        degree = _child(element, "deg")
        hidden = is_on(_prop(element, "radPr", "degHide", "0"))
        if degree and not hidden:
            return rf"\sqrt[{degree}]{{{body}}}"
        return rf"\sqrt{{{body}}}"
    if name == "d":
        begin = _prop(element, "dPr", "begChr", "(")
        end = _prop(element, "dPr", "endChr", ")")
        separator = _prop(element, "dPr", "sepChr", "|")
        parts = [_node(child) for child in element if local(child.tag) == "e"]
        body = f" {separator} ".join(parts)
        if not begin and not end:
            return body
        return rf"\left{_delimiter(begin)} {body} \right{_delimiter(end)}"
    if name == "nary":
        command = _NARY.get(_prop(element, "naryPr", "chr", "∑"), r"\sum")
        sub = _child(element, "sub")
        sup = _child(element, "sup")
        body = _child(element, "e")
        out = command
        if sub:
            out += f"_{{{sub}}}"
        if sup:
            out += f"^{{{sup}}}"
        if body:
            out += f" {body}"
        return out
    if name == "func":
        return f"{_child(element, 'fName')}{_child(element, 'e')}"
    if name == "limLow":
        return rf"\underset{{{_child(element, 'lim')}}}{{{_child(element, 'e')}}}"
    if name == "limUpp":
        return rf"\overset{{{_child(element, 'lim')}}}{{{_child(element, 'e')}}}"
    if name == "acc":
        accent = _prop(element, "accPr", "chr", "\u0302")
        command = _ACCENTS.get(accent, r"\hat")
        return rf"{command}{{{_child(element, 'e')}}}"
    if name == "bar":
        position = _prop(element, "barPr", "pos", "bot")
        command = r"\overline" if position == "top" else r"\underline"
        return rf"{command}{{{_child(element, 'e')}}}"
    if name == "m":
        rows: list[str] = []
        for row in element:
            if local(row.tag) != "mr":
                continue
            cells = [_node(cell) for cell in row if local(cell.tag) == "e"]
            rows.append(" & ".join(cells))
        return r"\begin{matrix} " + r" \\ ".join(rows) + r" \end{matrix}"
    if name == "eqArr":
        rows = [_node(child) for child in element if local(child.tag) == "e"]
        return r"\begin{aligned} " + r" \\ ".join(rows) + r" \end{aligned}"
    if name in {"brk", "aln"}:
        return ""
    return _children(element)


def omml_to_latex(element: ET.Element) -> str:
    """Convert one OMML expression element to a compact LaTeX string."""
    return _node(element).strip()


__all__ = ["omml_to_latex"]
