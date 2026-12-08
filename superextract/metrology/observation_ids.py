"""Canonical, reading-only observation identities shared by binding and replay."""
from collections import defaultdict
from collections.abc import Mapping
from hashlib import sha256

_FIELDS = (
    "node_id", "page", "bbox", "raw", "value", "unit", "canonical", "start", "end",
    "uncertainty", "range_min", "range_max", "si_base_value", "si_base_unit", "dimension", "source",
)


def canonical_observation_key(record):
    get = record.get if isinstance(record, Mapping) else lambda key: getattr(record, key)
    return tuple(tuple(value) if key == "bbox" and value is not None else value
                 for key in _FIELDS for value in (get(key),))


def canonical_observation_id(record, ordinal):
    return sha256(repr((canonical_observation_key(record), ordinal)).encode()).hexdigest()


def canonical_observations(records):
    """Stable reading order; duplicate ordinals count identical canonical keys."""
    ordinals = defaultdict(int)
    for record in records:
        key = canonical_observation_key(record)
        ordinal = ordinals[key]
        ordinals[key] += 1
        yield record, ordinal
