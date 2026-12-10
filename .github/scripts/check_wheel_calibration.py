"""Compare real Apex CLI outputs; invoke with the isolated wheel interpreter."""
from __future__ import annotations

import json
import sys
from collections import Counter
from importlib.resources import files
from pathlib import Path

import superextract


def scores(path: Path) -> Counter:
    records = json.loads(path.read_text(encoding="utf-8"))["measurements"]
    if not any("conf_calibrated" in rec.get("review_flags", []) for rec in records):
        raise AssertionError(f"{path}: no calibrated measurements in the Apex fixture")
    return Counter(
        (
            rec["page"], rec["raw"], tuple(rec.get("bbox") or ()), rec["confidence"],
            "conf_calibrated" in rec.get("review_flags", []), rec.get("auto_accept"),
        )
        for rec in records
    )


def main() -> None:
    checkout, source_output, wheel_output = map(Path, sys.argv[1:])
    origin = Path(superextract.__file__).resolve()
    if not origin.is_relative_to(Path(sys.prefix).resolve()) or origin.is_relative_to(checkout.resolve()):
        raise AssertionError(f"Not using the installed wheel: {origin}")
    resource = files("superextract.metrology").joinpath("calibration_map.json")
    if resource.read_bytes() != (checkout / "superextract/metrology/calibration_map.json").read_bytes():
        raise AssertionError("Wheel and source calibration maps differ")
    source, wheel = scores(source_output), scores(wheel_output)
    if source != wheel:
        raise AssertionError(f"Score mismatch: source-only {source - wheel}; wheel-only {wheel - source}")
    print(f"Installed wheel matches all {sum(source.values())} source Apex measurement scores.")


if __name__ == "__main__":
    main()
