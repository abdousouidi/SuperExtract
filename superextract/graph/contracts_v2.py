"""Typed v2 device-physics contracts shared by scenario compilation, consistency, and repair.

These declarations are split out of :mod:`superextract.graph.model` so the core IR
module stays small. ``model`` re-exports every name here, and references back to
``SpanNode`` / ``MeasurementRecord`` are resolved lazily to avoid an import cycle.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field, fields
from typing import TYPE_CHECKING, Any

from ..utils.geometry import coerce_bbox as _coerce_bbox

if TYPE_CHECKING:
    from .model import BBox, MeasurementRecord, SpanNode

#: SI exponent tuple order used by :mod:`superextract.metrology.units`: (L, M, T, I, Θ, N, J).
Exponents = tuple[int, int, int, int, int, int, int]

#: Closed vocabularies for the v2 device-physics contracts.
LAYER_ROLES = frozenset(
    {
        "FRONT_CONTACT",
        "ETL",
        "ABSORBER",
        "HTL",
        "BACK_CONTACT",
        "CONTACT",
        "BUFFER",
        "SUBSTRATE",
        "UNKNOWN",
    }
)
SCENARIO_REGIMES = frozenset({"BASELINE", "SWEEP_GRID", "OPTIMIZED", "LITERATURE_REF"})


def _field_names(cls: type) -> frozenset[str]:
    """Return the declared dataclass field names for tolerant ``from_dict`` construction."""
    return frozenset(f.name for f in fields(cls))


@dataclass
class ValueHypothesis:
    """One competing decoded value for a measurement, with geometric and physical log-likelihoods."""

    value: float
    unit: str
    si_dim: Exponents
    origin: str
    log_p_geo: float
    log_p_phys: float
    raw_text: str = ""

    def __post_init__(self) -> None:
        dim = tuple(int(v) for v in self.si_dim)
        if len(dim) != 7:
            raise ValueError(
                "si_dim must contain 7 SI exponents (L, M, T, I, Θ, N, J); "
                f"got {dim!r}"
            )
        self.si_dim = (dim[0], dim[1], dim[2], dim[3], dim[4], dim[5], dim[6])

    def to_dict(self) -> dict[str, Any]:
        """Serialize this hypothesis to a JSON-compatible dictionary."""
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ValueHypothesis:
        """Build a hypothesis from a serialized dictionary, restoring the exponent tuple."""
        payload = {k: v for k, v in data.items() if k in _field_names(cls)}
        dim = payload.get("si_dim")
        if isinstance(dim, (list, tuple)):
            payload["si_dim"] = tuple(int(v) for v in dim)
        return cls(**payload)


@dataclass
class FigureRegion:
    """A quarantined vector/raster figure region whose glyphs must not leak into prose."""

    region_id: str
    page: int
    bbox: BBox
    kind: str = "unknown"
    caption_node_id: str | None = None
    quarantined_spans: list[SpanNode] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        """Serialize this figure region to a JSON-compatible dictionary."""
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> FigureRegion:
        """Build a figure region from a serialized dictionary, restoring span bboxes."""
        from .model import SpanNode

        payload = {k: v for k, v in data.items() if k in _field_names(cls)}
        payload["bbox"] = _coerce_bbox(payload.get("bbox"))
        spans: list[SpanNode] = []
        for item in payload.get("quarantined_spans") or []:
            if isinstance(item, dict):
                span_data = {k: v for k, v in item.items() if k in _field_names(SpanNode)}
                span_data["bbox"] = _coerce_bbox(span_data.get("bbox"))
                spans.append(SpanNode(**span_data))
            else:
                spans.append(item)
        payload["quarantined_spans"] = spans
        return cls(**payload)


@dataclass
class LayerSpec:
    """One physical layer in a device stack with typed per-layer measurements."""

    name: str
    role: str
    order_idx: int
    params: dict[str, MeasurementRecord] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.role not in LAYER_ROLES:
            raise ValueError(
                f"Invalid layer role {self.role!r}; expected one of {sorted(LAYER_ROLES)}"
            )

    def to_dict(self) -> dict[str, Any]:
        """Serialize this layer specification to a JSON-compatible dictionary."""
        return {
            "name": self.name,
            "role": self.role,
            "order_idx": self.order_idx,
            "params": {k: v.to_dict() for k, v in self.params.items()},
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> LayerSpec:
        """Build a layer specification from a serialized dictionary."""
        from .model import MeasurementRecord

        payload = {k: v for k, v in data.items() if k in _field_names(cls)}
        payload["params"] = {
            str(k): MeasurementRecord.from_dict(v) if isinstance(v, dict) else v
            for k, v in (payload.get("params") or {}).items()
        }
        return cls(**payload)


@dataclass
class InterfaceSpec:
    """A physical interface between two adjacent layers with interface-specific measurements."""

    left_layer: str
    right_layer: str
    params: dict[str, MeasurementRecord] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """Serialize this interface specification to a JSON-compatible dictionary."""
        return {
            "left_layer": self.left_layer,
            "right_layer": self.right_layer,
            "params": {k: v.to_dict() for k, v in self.params.items()},
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> InterfaceSpec:
        """Build an interface specification from a serialized dictionary."""
        from .model import MeasurementRecord

        payload = {k: v for k, v in data.items() if k in _field_names(cls)}
        payload["params"] = {
            str(k): MeasurementRecord.from_dict(v) if isinstance(v, dict) else v
            for k, v in (payload.get("params") or {}).items()
        }
        return cls(**payload)


@dataclass
class PhysicsResidual:
    """A physics-consistency finding attached to a scenario or measurement."""

    check_id: str
    severity: str
    message: str
    involved_records: list[str] = field(default_factory=list)
    suggested_repairs: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        """Serialize this physics residual to a JSON-compatible dictionary."""
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> PhysicsResidual:
        """Build a physics residual from a serialized dictionary."""
        payload = {k: v for k, v in data.items() if k in _field_names(cls)}
        return cls(**payload)


@dataclass
class DeviceScenario:
    """A complete simulated or reported device scenario with its stack, outputs, and residuals."""

    scenario_id: str
    parent_id: str | None
    regime: str
    layer_stack: list[LayerSpec] = field(default_factory=list)
    interfaces: list[InterfaceSpec] = field(default_factory=list)
    reported_outputs: dict[str, MeasurementRecord] = field(default_factory=dict)
    physics_residuals: list[PhysicsResidual] = field(default_factory=list)
    repairs_applied: list[str] = field(default_factory=list)

    def __post_init__(self) -> None:
        if self.regime not in SCENARIO_REGIMES:
            raise ValueError(
                f"Invalid scenario regime {self.regime!r}; expected one of {sorted(SCENARIO_REGIMES)}"
            )

    def to_dict(self) -> dict[str, Any]:
        """Serialize this device scenario to a JSON-compatible dictionary."""
        return {
            "scenario_id": self.scenario_id,
            "parent_id": self.parent_id,
            "regime": self.regime,
            "layer_stack": [layer.to_dict() for layer in self.layer_stack],
            "interfaces": [iface.to_dict() for iface in self.interfaces],
            "reported_outputs": {k: v.to_dict() for k, v in self.reported_outputs.items()},
            "physics_residuals": [r.to_dict() for r in self.physics_residuals],
            "repairs_applied": list(self.repairs_applied),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> DeviceScenario:
        """Build a device scenario from a serialized dictionary."""
        from .model import MeasurementRecord

        payload = {k: v for k, v in data.items() if k in _field_names(cls)}
        payload["layer_stack"] = [
            LayerSpec.from_dict(x) if isinstance(x, dict) else x
            for x in (payload.get("layer_stack") or [])
        ]
        payload["interfaces"] = [
            InterfaceSpec.from_dict(x) if isinstance(x, dict) else x
            for x in (payload.get("interfaces") or [])
        ]
        payload["reported_outputs"] = {
            str(k): MeasurementRecord.from_dict(v) if isinstance(v, dict) else v
            for k, v in (payload.get("reported_outputs") or {}).items()
        }
        payload["physics_residuals"] = [
            PhysicsResidual.from_dict(x) if isinstance(x, dict) else x
            for x in (payload.get("physics_residuals") or [])
        ]
        return cls(**payload)


__all__ = [
    "Exponents",
    "LAYER_ROLES",
    "SCENARIO_REGIMES",
    "DeviceScenario",
    "FigureRegion",
    "InterfaceSpec",
    "LayerSpec",
    "PhysicsResidual",
    "ValueHypothesis",
]
