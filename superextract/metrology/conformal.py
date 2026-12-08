"""Exploratory threshold statistics and explicit measurement gating."""

from __future__ import annotations

import math
from typing import Any, Sequence

from ..graph.model import DocumentGraph

_HARD_REVIEW_FLAGS = frozenset(
    {
        "bbox_token_missing",
        "ocr_mismatch",
        "weak_property",
        "weak_entity",
        "fallback_entity",
        "contaminated_property",
        "empty_unit_header",
        "table_conservation_alarm",
    }
)


def calibrate_conformal_threshold(
    confidences: Sequence[float],
    is_correct: Sequence[bool],
    *,
    alpha: float = 0.05,
    grid_step: float = 0.01,
) -> dict[str, Any]:
    """Select a threshold using a corrected empirical error heuristic.

    The result is exploratory and does not provide a statistical risk guarantee.
    Evaluating it on the same data used to select it is optimistically biased.
    """
    pairs = [
        (float(c), bool(ok))
        for c, ok in zip(confidences, is_correct)
        if c is not None and not math.isnan(float(c))
    ]
    n = len(pairs)
    if n == 0:
        return {
            "alpha": float(alpha),
            "threshold": 0.90,
            "coverage": 0.0,
            "accepted": 0,
            "n_cal": 0,
            "empirical_risk": 0.0,
            "conformal_risk_ub": 1.0,
            "feasible": False,
        }

    candidates = sorted({round(i * grid_step, 4) for i in range(50, 100)} | {round(c, 4) for c, _ in pairs})
    best: dict[str, Any] | None = None
    safest: dict[str, Any] | None = None

    for tau in candidates:
        accepted = [(c, ok) for c, ok in pairs if c >= tau]
        k = len(accepted)
        if k == 0:
            continue
        errs = sum(1 for _, ok in accepted if not ok)
        emp_risk = errs / k
        ub_risk = (errs + 1.0) / (k + 1.0)
        cov = k / n
        entry = {
            "alpha": float(alpha),
            "threshold": float(tau),
            "coverage": round(cov, 4),
            "accepted": k,
            "n_cal": n,
            "empirical_risk": round(emp_risk, 4),
            "conformal_risk_ub": round(ub_risk, 4),
            "feasible": ub_risk <= alpha,
        }
        if ub_risk <= alpha:
            if best is None or k > best["accepted"]:
                best = entry
        if safest is None or (ub_risk, -k) < (safest["conformal_risk_ub"], -safest["accepted"]):
            safest = entry

    return best or safest or {
        "alpha": float(alpha),
        "threshold": 0.95,
        "coverage": 0.0,
        "accepted": 0,
        "n_cal": n,
        "empirical_risk": 0.0,
        "conformal_risk_ub": 1.0,
        "feasible": False,
    }


def compute_calibration_metrics(
    confidences: Sequence[float],
    is_correct: Sequence[bool],
    *,
    n_bins: int = 10,
) -> dict[str, Any]:
    """Compute Expected Calibration Error (ECE) and Brier score."""
    pairs = [(max(0.0, min(1.0, float(c))), 1.0 if ok else 0.0) for c, ok in zip(confidences, is_correct)]
    n = len(pairs)
    if n == 0:
        return {"ece": 0.0, "brier": 0.0, "n": 0}
    brier = sum((c - y) ** 2 for c, y in pairs) / n
    ece = 0.0
    for b in range(n_bins):
        lo = b / n_bins
        hi = (b + 1) / n_bins
        bucket = [
            (c, y)
            for c, y in pairs
            if (lo <= c < hi) or (b == n_bins - 1 and c == 1.0)
        ]
        if not bucket:
            continue
        avg_c = sum(c for c, _ in bucket) / len(bucket)
        avg_y = sum(y for _, y in bucket) / len(bucket)
        ece += (len(bucket) / n) * abs(avg_c - avg_y)
    return {"ece": round(ece, 4), "brier": round(brier, 4), "n": n}


def apply_conformal_gate(
    graph: DocumentGraph,
    *,
    threshold: float = 0.88,
) -> dict[str, Any]:
    """Apply a caller-selected heuristic threshold and review flags."""
    accepted = 0
    needs_review = 0
    for m in graph.measurements:
        flags = set(getattr(m, "review_flags", None) or [])
        has_hard_flag = bool(flags & _HARD_REVIEW_FLAGS) or m.verification_status == "mismatch"
        has_hard_flag = has_hard_flag or bool(m.observation_id)
        ok = float(m.confidence) >= threshold and not has_hard_flag
        m.auto_accept = ok
        if ok:
            accepted += 1
        else:
            needs_review += 1
    summary = {
        "risk_guarantee": False,
        "threshold": float(threshold),
        "accepted": accepted,
        "needs_review": needs_review,
        "total": accepted + needs_review,
        "auto_accept_rate": round(accepted / max(1, accepted + needs_review), 4),
    }
    graph.metadata["conformal_gate"] = summary
    return summary


__all__ = [
    "apply_conformal_gate",
    "calibrate_conformal_threshold",
    "compute_calibration_metrics",
]
