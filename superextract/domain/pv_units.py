"""Property normalization, cell parsing, and grounded measurement construction for PV data."""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Collection

from ..metrology.units import parse_compound_unit
from ..normalize import convert_to_si_base, extract_si_quantities
from ..graph.model import MeasurementRecord, TableNode
from .pv_priors import classify_role

INTERFACE_PROPS = frozenset({"N_it", "sigma", "sigma_n", "sigma_p", "N_t", "v_th"})
INTERFACE_EVIDENCE_PROPS = INTERFACE_PROPS | frozenset({"bandgap", "defect_energy"})
INTERFACE_ONLY_PROPS = frozenset({"N_it"})
INTERFACE_ENTITY_RE = re.compile(r"\b(?:idl\s*\d+|interface)\b")

_NUMBER_RE = re.compile(r"[-+]?\d+(?:[.,]\d+)?(?:[eE][-+]?\d+)?")
_SCI_RE = re.compile(
    r"([-+]?\d+(?:[.,]\d+)?)\s*(?:[×xX*]\s*10\s*\^?\s*([-+]?\d+))"
)
_UNIT_PAREN_RE = re.compile(r"[\(\[]\s*([^\)\]]+?)\s*[\)\]]\s*$")
_UNIT_TEXT_RE = re.compile(r"[A-Za-zµμ°Ω%][A-Za-z0-9µμ°Ω%^²³⁻¹·/\.\-\s]*$")

OUTPUT_KEYS = frozenset({"efficiency", "voc", "jsc", "fill_factor"})
GENERIC_ENTITIES = frozenset(
    {
        "device",
        "cell",
        "sample",
        "film",
        "thin film",
        "layer",
        "results",
        "discussion",
        "introduction",
        "conclusion",
        "experimental",
        "methods",
        "open circuit",
        "short circuit",
        "fill",
        "voltage",
        "current",
        "density",
        "efficiency",
        "parameter",
        "value",
        "unit",
        "baseline",
        "optimized",
        "optimised",
        "literature",
        "reference",
        "sweep",
    }
)


def norm(text: str | None) -> str:
    """Normalize text for keyword matching without losing unit symbols."""
    s = unicodedata.normalize("NFKC", str(text or "")).lower()
    s = s.replace("_", " ").replace("-", " ")
    for char in "{}[]$\\":
        s = s.replace(char, " ")
    return re.sub(r"\s+", " ", s).strip()


def clean_name(text: str | None) -> str:
    """Collapse a layer or entity label into a stable display name."""
    s = re.sub(r"\s+", " ", str(text or "")).strip()
    s = s.strip(" \t\r\n,;:.")
    if s.lower().startswith("the "):
        s = s[4:].strip()
    return s[:80]


def normalise_property(
    raw: str | None,
    *,
    dimension: str | None = None,
    unit: str | None = None,
) -> str | None:
    """Map a measurement property label to a canonical SCAPS-oriented key."""
    s = norm(raw)
    if not s:
        return None
    # Interface and defect quantities first; these names contain substrings
    # that would otherwise be captured by the doping or thickness rules.
    if re.search(r"\bn\s*it\b", s) or "interface defect" in s or "interface trap" in s:
        return "N_it"
    if "dit" in s and "density" in s:
        return "N_it"
    if re.search(r"\bsigma\s*n\b", s) or "electron capture" in s:
        return "sigma_n"
    if re.search(r"\bsigma\s*p\b", s) or "hole capture" in s:
        return "sigma_p"
    if "capture cross" in s or re.search(r"\bsigma\b", s):
        return "sigma"
    if re.search(r"\bn\s*c\b", s) or ("effective density of states" in s and "conduction" in s):
        return "N_c"
    if re.search(r"\bn\s*v\b", s) or ("effective density of states" in s and "valence" in s):
        return "N_v"
    if re.search(r"\bn\s*t\b", s) or "trap density" in s or "defect density" in s:
        return "N_t"
    if re.search(r"\bv\s*th\b", s) or "thermal velocity" in s:
        return "v_th"
    if "work function" in s or re.search(r"\bfi\s*m\b", s) or re.search(r"\bphi\s*m\b", s):
        return "work_function"
    if any(k in s for k in ("band gap", "bandgap", "energy gap", "optical gap")):
        return "bandgap"
    if re.search(r"\be\s*g\b", s):
        return "bandgap"
    if "electron affinity" in s or re.search(r"\bchi\b", s):
        return "electron_affinity"
    if "dielectric" in s or "permittivity" in s or re.search(r"\beps(ilon)?\b", s):
        return "dielectric_constant"
    if "electron mobility" in s or "mobility electron" in s or re.search(r"\bmu\s*n\b", s):
        return "mobility_electron"
    if "hole mobility" in s or "mobility hole" in s or re.search(r"\bmu\s*p\b", s):
        return "mobility_hole"
    if "acceptor" in s or re.search(r"\bna\b", s):
        return "doping_acceptor"
    if "donor" in s or re.search(r"\bnd\b", s):
        return "doping_donor"
    if "doping" in s or "carrier concentration" in s:
        return "doping"
    if "mobility" in s:
        return "mobility"
    if "thickness" in s or "thick" in s or s in {"d", "film", "layer"}:
        return "thickness"
    if "lifetime" in s or "tau" in s:
        return "lifetime"

    # Dimension-aware fallback for generic headers such as ``value``.
    if dimension == "L" and any(k in s for k in ("layer", "film", "thickness", "thick")):
        return "thickness"
    if dimension == "L⁻³" and s in {"value", "concentration", "carrier"}:
        return "doping"
    if dimension == "L⁻²" and (
        s == "value" or any(k in s for k in ("interface", "trap", "defect", "density"))
    ):
        return "N_it"
    if dimension == "L²" and (
        s == "value" or any(k in s for k in ("capture", "cross section", "sigma", "defect"))
    ):
        return "sigma"
    if dimension == "L·T⁻¹" and (
        s == "value" or any(k in s for k in ("thermal", "velocity", "recombination"))
    ):
        return "v_th"
    if dimension == "carrier_mobility":
        return "mobility"
    if dimension in {"M·L²·T⁻²", "J"}:
        if "work" in s:
            return "work_function"
        if "affinity" in s:
            return "electron_affinity"
        if "gap" in s:
            return "bandgap"
    return None


def output_key(raw: str | None) -> str | None:
    """Return the reported-output key for a property/entity phrase, if any."""
    s = norm(raw)
    if not s:
        return None
    if "efficiency" in s or "pce" in s or "power conversion" in s:
        return "efficiency"
    if "fill" in s and "factor" in s:
        return "fill_factor"
    if re.search(r"\bff\b", s):
        return "fill_factor"
    if re.search(r"\bv\s*oc\b", s) or ("open circuit" in s and "voltage" in s):
        return "voc"
    if re.search(r"\bj\s*sc\b", s) or ("short circuit" in s and "current" in s):
        return "jsc"
    return None


def output_score(key: str, raw: str) -> int:
    """Prefer explicit, unambiguous output labels over incidental mentions."""
    s = norm(raw)
    if key == "efficiency":
        return 3 if "power conversion" in s else (2 if "pce" in s else 1)
    if key == "voc":
        return 3 if "open circuit" in s else (2 if "voc" in s else 1)
    if key == "jsc":
        return 3 if "short circuit" in s else (2 if "jsc" in s else 1)
    return 2 if "fill" in s else 1


def unit_from_header(text: str) -> str | None:
    """Extract a trailing parenthesized unit from a table header."""
    match = _UNIT_PAREN_RE.search(str(text or ""))
    return match.group(1).strip() if match else None


def looks_like_unit(text: str) -> bool:
    """Return True when a cell is a compact unit token rather than a number."""
    s = str(text or "").strip()
    if not s or len(s) > 24 or _NUMBER_RE.search(s):
        return False
    return bool(_UNIT_TEXT_RE.fullmatch(s))


def parse_number(text: str) -> float | None:
    """Parse a decimal or scientific-notation number from a cell."""
    s = str(text or "").strip()
    sci = _SCI_RE.search(s)
    if sci:
        try:
            return float(sci.group(1).replace(",", ".")) * 10.0 ** int(sci.group(2))
        except ValueError:
            return None
    match = _NUMBER_RE.search(s)
    if not match:
        return None
    try:
        return float(match.group(0).replace(",", "."))
    except ValueError:
        return None


def parse_cell(text: str, default_unit: str | None = None) -> tuple[str, float, str] | None:
    """Parse one table cell into ``(raw, value, unit)`` with a header fallback."""
    s = str(text or "").strip()
    if not s:
        return None
    quantities = extract_si_quantities(s)
    if quantities:
        q = quantities[0]
        return q.raw, float(q.value), str(q.unit or "")
    value = parse_number(s)
    if value is None:
        return None
    unit = default_unit or unit_from_header(s) or ""
    if not unit:
        return None
    raw = f"{value:g} {unit}".strip()
    return raw, value, unit


def si_fields(value: float, unit: str) -> tuple[float | None, str | None, str | None]:
    """Convert a value/unit pair to SI fields, including a mobility fallback."""
    conv = convert_to_si_base(value, unit)
    if conv is not None:
        return conv
    candidate = (
        unit.replace("cm2", "cm²")
        .replace("cm^2", "cm²")
        .replace("m2", "m²")
        .replace("m^2", "m²")
        .replace("Vs", "V·s")
    )
    parsed = parse_compound_unit(candidate)
    if parsed is not None:
        return value * parsed.scale_to_si, parsed.si_base_unit, parsed.dimension
    return None, None, None


def make_record(
    *,
    raw: str,
    value: float,
    unit: str,
    entity: str,
    prop: str,
    page: int,
    bbox: tuple[float, float, float, float] | None,
    node_id: str,
    start: int = 0,
    confidence: float = 1.0,
    regime: str = "BASELINE",
    source: str = "table_cell",
) -> MeasurementRecord:
    """Build a grounded record for a table- or prose-derived parameter."""
    si_value, si_unit, dimension = si_fields(value, unit)
    return MeasurementRecord(
        raw=raw,
        value=value,
        unit=unit,
        canonical=f"{value:g} {unit}".strip(),
        page=max(1, int(page or 1)),
        bbox=bbox,
        node_id=node_id,
        entity=entity,
        property_name=prop,
        si_base_value=si_value,
        si_base_unit=si_unit,
        dimension=dimension,
        source=source,
        confidence=confidence,
        start=start,
        end=start + 1,
        regime=regime,
    )


def dense_grid(table: TableNode) -> list[list[str]]:
    """Expand a table's spans into a dense text grid."""
    rows = len(table.rows)
    cols = max((len(r) for r in table.rows), default=0)
    for cell in table.cells:
        rows = max(rows, cell.row + max(1, cell.rowspan))
        cols = max(cols, cell.col + max(1, cell.colspan))
    if rows == 0 or cols == 0:
        return []
    grid = [["" for _ in range(cols)] for _ in range(rows)]
    for cell in table.cells:
        text = str(cell.text or "").strip()
        if not text:
            continue
        for r in range(cell.row, min(rows, cell.row + max(1, cell.rowspan))):
            for c in range(cell.col, min(cols, cell.col + max(1, cell.colspan))):
                grid[r][c] = text
    if not any(any(row) for row in grid):
        for r, row in enumerate(table.rows[:rows]):
            for c, text in enumerate(row[:cols]):
                grid[r][c] = str(text or "").strip()
    return grid


def _slash_norm(text: str | None) -> str:
    return re.sub(r"\s*/\s*", "/", norm(text))


def _layer_token_matches(side: str, name: str) -> bool:
    s_norm = _slash_norm(side)
    n_norm = _slash_norm(name)
    if not s_norm or not n_norm:
        return False
    if s_norm == n_norm:
        return True
    s_words = s_norm.split()
    n_words = n_norm.split()
    return (
        len(n_words) >= len(s_words) and n_words[: len(s_words)] == s_words
    ) or (
        len(s_words) >= len(n_words) and s_words[: len(n_words)] == n_words
    )


def split_interface_pair(
    entity: str | None,
    known_layers: Collection[str] = (),
) -> tuple[str, str] | None:
    """Split ``left/right`` when it separates two distinct layers or layer roles."""
    text = clean_name(entity)
    if "/" not in text:
        return None
    parts = [clean_name(p) for p in text.split("/") if clean_name(p)]
    if len(parts) < 2:
        return None
    for split_idx in range(1, len(parts)):
        left = "/".join(parts[:split_idx])
        right = "/".join(parts[split_idx:])
        left_role = classify_role(left)
        right_role = classify_role(right)
        if left_role != "UNKNOWN" and right_role != "UNKNOWN" and left_role != right_role:
            return left, right
        left_match = next((name for name in known_layers if _layer_token_matches(left, name)), None)
        right_match = next((name for name in known_layers if _layer_token_matches(right, name)), None)
        if (
            left_match is not None
            and right_match is not None
            and _slash_norm(left_match) != _slash_norm(right_match)
        ):
            return left, right
    return None


def is_interface_entity(
    entity: str | None,
    prop: str | None,
    *,
    bulk_entities: Collection[str] = (),
    known_layers: Collection[str] = (),
    interface_entities: Collection[str] = (),
) -> bool:
    """Distinguish real layer/layer interfaces from bulk blend names containing ``/``."""
    if prop in INTERFACE_ONLY_PROPS:
        return True
    if prop not in INTERFACE_EVIDENCE_PROPS:
        return False
    text = clean_name(entity)
    key = norm(text)
    if not key:
        return False
    if INTERFACE_ENTITY_RE.search(key) or key in interface_entities:
        return True
    if "/" not in text:
        return False
    if any(_layer_token_matches(text, b) for b in bulk_entities):
        return False
    return split_interface_pair(text, known_layers) is not None


__all__ = [
    "GENERIC_ENTITIES",
    "INTERFACE_ENTITY_RE",
    "INTERFACE_EVIDENCE_PROPS",
    "INTERFACE_ONLY_PROPS",
    "INTERFACE_PROPS",
    "OUTPUT_KEYS",
    "clean_name",
    "dense_grid",
    "is_interface_entity",
    "looks_like_unit",
    "make_record",
    "norm",
    "normalise_property",
    "output_key",
    "output_score",
    "parse_cell",
    "parse_number",
    "si_fields",
    "split_interface_pair",
    "unit_from_header",
]
