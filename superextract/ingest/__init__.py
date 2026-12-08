"""Ingest-side text-layer integrity helpers.

Public surface for the CMap repair path:

``audit_fonts`` / ``plan_cmap_repair`` detect corrupted ``/ToUnicode`` CMaps,
``patch_tounicode_streams`` repairs them copy-on-write, and ``repaired_bytes``
returns a re-openable PDF whose text layer is clean.
"""

from .cmap_audit import FontAudit, NameMismatch, audit_fonts
from .cmap_decrypt import (
    CmapRepairPlan,
    GlyphRepair,
    GlyphSample,
    TraceChar,
    plan_cmap_repair,
    rosetta_votes,
)
from .cmap_repair import (
    emit_cmap,
    patch_tounicode_streams,
    repaired_bytes,
)

__all__ = [
    "CmapRepairPlan",
    "FontAudit",
    "GlyphRepair",
    "GlyphSample",
    "NameMismatch",
    "TraceChar",
    "audit_fonts",
    "emit_cmap",
    "patch_tounicode_streams",
    "plan_cmap_repair",
    "repaired_bytes",
    "rosetta_votes",
]
