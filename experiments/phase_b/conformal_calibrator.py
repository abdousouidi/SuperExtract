#!/usr/bin/env python3
"""Phase B2: Entity/Condition-Binding Uncertainty Model & Split-Conformal Gating.

Strictly respects AGENTS.md anti-leakage boundaries:
  - Feature-model training split : Dev Claims (v9_dev) + Diagnostic Cohort A (v10)
  - Split-conformal calibration  : Locked Audit (v8)
  - Zero-touch evaluation splits : Holdout Cohort B (v11) and Pub-Eval (v12_pub)
                                   (and later v13_unseen)

Replaces the degenerate 4-knot piecewise-linear confidence map ([0.8111, 0.8500],
1-bin ECE, 0% auto-acceptance) with an L2-regularized logistic uncertainty model
explicitly penalizing entity/condition-binding uncertainty + split-conformal
thresholding.
"""

from __future__ import annotations

import json
import math
import pathlib
import sys
from typing import Dict, List, Tuple

ROOT = pathlib.Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT / "benchmarks" / "v9_unseen"))
import score as frozen_score  # type: ignore

OUT_MODEL = pathlib.Path(__file__).resolve().parent / "phase_b_conformal_model.json"
OUT_EVAL = pathlib.Path(__file__).resolve().parent / "phase_b2_calibrator_eval.json"


# ---------------------------------------------------------------------------
# 1. Interpretable Entity/Condition-Binding Uncertainty Features
# ---------------------------------------------------------------------------

FEATURE_NAMES = [
    "bias",
    "is_abstained",
    "has_fallback_or_unresolved",
    "entity_missing",
    "entity_long_prose",
    "entity_compact_id",
    "has_conservation_alarm",
    "has_cross_corroborated",
    "column_property_true",
    "polarity_margin_pos",
    "ocr_verified",
    "ocr_mismatch",
    "has_condition",
    "table_has_multiple_cols",
    "prop_missing_or_generic",
]


def extract_features(m: dict, table_map: dict, alarmed_tables: set) -> List[float]:
    flags = set(m.get("review_flags") or [])
    ent = (m.get("entity") or "").strip()
    prop = (m.get("property_name") or "").strip()
    cond = m.get("condition")
    nid = m.get("node_id") or ""
    tbl = table_map.get(nid, {})
    rows = tbl.get("rows") or []
    ncols = max((len(r) for r in rows), default=0)

    is_abstained = 1.0 if ("scope_binding_abstained" in flags or m.get("abstained") or not ent) else 0.0
    has_fallback = 1.0 if any("fallback" in f or "unresolved" in f or "ambig" in f for f in flags) else 0.0
    entity_missing = 1.0 if not ent else 0.0
    entity_long = 1.0 if len(ent) > 40 else 0.0
    entity_compact = 1.0 if (1 <= len(ent) <= 24 and " " not in ent or (1 <= len(ent) <= 20)) else 0.0
    has_alarm = 1.0 if ("table_conservation_alarm" in flags or nid in alarmed_tables) else 0.0
    has_corrob = 1.0 if "cross_corroborated" in flags else 0.0
    col_prop = 1.0 if m.get("column_property") else 0.0
    pol_pos = 1.0 if float(m.get("polarity_margin") or 0.0) > 0.0 else 0.0
    vstat = str(m.get("verification_status") or "").lower()
    ocr_ver = 1.0 if (vstat == "verified" or m.get("verified_by_ocr") is True) else 0.0
    ocr_mis = 1.0 if ("mismatch" in vstat or any("mismatch" in f for f in flags)) else 0.0
    has_cond = 1.0 if (cond and str(cond).strip() not in ("", "[]", "{}")) else 0.0
    multi_col = 1.0 if ncols >= 3 else 0.0
    prop_bad = 1.0 if (not prop or prop.lower() in ("value", "unknown", "measurement", "parameter")) else 0.0

    return [
        1.0,
        is_abstained,
        has_fallback,
        entity_missing,
        entity_long,
        entity_compact,
        has_alarm,
        has_corrob,
        col_prop,
        pol_pos,
        ocr_ver,
        ocr_mis,
        has_cond,
        multi_col,
        prop_bad,
    ]


# ---------------------------------------------------------------------------
# 2. Label Extraction via Frozen Claim Scorer (1-to-1 Bipartite Match)
# ---------------------------------------------------------------------------

def label_cohort(gold_path: pathlib.Path, raw_dir: pathlib.Path, subfile: str | None) -> List[dict]:
    """Return list of labeled in-scope table observations: {pmcid, y, old_conf, x, abstained}."""
    gold_raw = json.loads(gold_path.read_text())
    if "claims" in gold_raw and isinstance(gold_raw["claims"], list):
        # v8 exhaustive_gold format: group claims by doc_id and scope by page_specs
        gold_all: Dict[str, dict] = {}
        pages_by_doc: Dict[str, set] = {}
        for ps in gold_raw.get("page_specs") or []:
            did = ps.get("doc_id")
            if did and ps.get("page") is not None:
                pages_by_doc.setdefault(did, set()).add(ps["page"])
        for c in gold_raw["claims"]:
            did = c.get("doc_id") or c.get("pmcid")
            if not did:
                continue
            nc = dict(c)
            nc.setdefault("property", (c.get("property_aliases") or [c.get("raw_header") or ""])[0])
            nc.setdefault("header", [c.get("raw_header") or ""])
            nc.setdefault("entity", (c.get("entity_aliases") or [c.get("raw_row0") or ""])[0])
            if not nc.get("condition_aliases"):
                nc["condition_aliases"] = [""]
            entry = gold_all.setdefault(did, {"claims": [], "regions": [], "allowed_pages": pages_by_doc.get(did, set())})
            entry["claims"].append(nc)
    else:
        gold_all = gold_raw
    examples = []
    for pmcid in sorted(gold_all.keys()):
        gdoc = gold_all[pmcid]
        truth = gdoc.get("claims") or []
        if not truth:
            continue
        pfile = (raw_dir / pmcid / subfile) if subfile else (raw_dir / f"{pmcid}.json")
        if not pfile.exists():
            continue
        raw = json.loads(pfile.read_text())
        graph = raw.get("graph", raw)
        meas = graph.get("measurements") or []
        regions = gdoc.get("regions") or []
        allowed_pages = gdoc.get("allowed_pages") or set()
        if regions:
            pred = frozen_score.scoped_claims(meas, regions)
        elif allowed_pages:
            pred = [m for m in meas if "table" in str(m.get("source", "")) and m.get("page") in allowed_pages]
        else:
            pred = [m for m in meas if "table" in str(m.get("source", ""))]
        if not pred:
            continue

        # Build table lookup & alarmed table set
        table_map = {t.get("node_id"): t for t in (graph.get("tables") or []) if t.get("node_id")}
        audit = (graph.get("metadata") or {}).get("conservation_audit") or {}
        alarmed = {ev.get("table_id") for ev in (audit.get("events") or audit.get("alarms") or []) if isinstance(ev, dict) and ev.get("table_id")}

        # Exact same bipartite matching as frozen_score.claim_score
        weights = [[0.0] * len(pred) for _ in truth]
        for i, g in enumerate(truth):
            for j, p in enumerate(pred):
                grounded = frozen_score.grounds(p, g) if g.get("bbox") else (p.get("page") == g.get("page"))
                if frozen_score.same_value(p, g) and grounded:
                    weights[i][j] = 2.0 if frozen_score.binding(p, g) else 1.0
        matches = frozen_score._max_weight_matching(weights) if pred and truth else []
        full_matched_pred_idxs = {j for i, j in matches if weights[i][j] >= 2.0}

        for j, m in enumerate(pred):
            flags = set(m.get("review_flags") or [])
            abstained = ("scope_binding_abstained" in flags) or (not (m.get("entity") or "").strip())
            y = 1 if (j in full_matched_pred_idxs and not abstained) else 0
            x = extract_features(m, table_map, alarmed)
            examples.append({
                "pmcid": pmcid,
                "y": y,
                "old_conf": float(m.get("confidence") or 0.5),
                "abstained": abstained,
                "x": x,
            })
    return examples


# ---------------------------------------------------------------------------
# 3. Pure-Python L2-Regularized Logistic Regression + Split Conformal
# ---------------------------------------------------------------------------

def _sigmoid(z: float) -> float:
    if z >= 0:
        return 1.0 / (1.0 + math.exp(-min(z, 40.0)))
    ez = math.exp(max(z, -40.0))
    return ez / (1.0 + ez)


def fit_logistic(examples: List[dict], l2: float = 1.5, lr: float = 0.25, epochs: int = 600) -> List[float]:
    d = len(FEATURE_NAMES)
    w = [0.0] * d
    n = max(1, len(examples))
    for _ in range(epochs):
        grad = [0.0] * d
        for ex in examples:
            z = sum(wi * xi for wi, xi in zip(w, ex["x"]))
            err = _sigmoid(z) - ex["y"]
            for k in range(d):
                grad[k] += err * ex["x"][k]
        for k in range(d):
            reg = (l2 * w[k]) if k > 0 else 0.0
            w[k] -= lr * (grad[k] / n + reg / n)
    return w


def predict_prob(w: List[float], x: List[float]) -> float:
    return _sigmoid(sum(wi * xi for wi, xi in zip(w, x)))


def eval_calibration(probs: List[float], ys: List[int], n_bins: int = 10) -> dict:
    n = len(ys)
    if n == 0:
        return {}
    base_rate = sum(ys) / n
    brier = sum((p - y) ** 2 for p, y in zip(probs, ys)) / n
    brier_base = base_rate * (1.0 - base_rate)
    # 10-bin ECE + occupied bin count
    bins = [[] for _ in range(n_bins)]
    for p, y in zip(probs, ys):
        b = min(n_bins - 1, max(0, int(p * n_bins)))
        bins[b].append((p, y))
    ece = 0.0
    occ = 0
    for b in bins:
        if b:
            occ += 1
            acc = sum(y for _, y in b) / len(b)
            conf = sum(p for p, _ in b) / len(b)
            ece += (len(b) / n) * abs(acc - conf)
    # Exact AUROC (Mann-Whitney U)
    pos = [p for p, y in zip(probs, ys) if y == 1]
    neg = [p for p, y in zip(probs, ys) if y == 0]
    if pos and neg:
        wins = 0.0
        for pp in pos:
            for pn in neg:
                if pp > pn:
                    wins += 1.0
                elif pp == pn:
                    wins += 0.5
        auroc = wins / (len(pos) * len(neg))
    else:
        auroc = 0.5
    return {
        "n": n,
        "base_rate": round(base_rate, 4),
        "ece_10bin": round(ece, 4),
        "occupied_bins": occ,
        "brier": round(brier, 4),
        "brier_base_rate": round(brier_base, 4),
        "brier_skill_score": round(1.0 - (brier / brier_base), 4) if brier_base > 0 else 0.0,
        "auroc": round(auroc, 4),
        "prob_min": round(min(probs), 4),
        "prob_max": round(max(probs), 4),
    }


def conformal_threshold_for_error(cal_probs: List[float], cal_ys: List[int], target_alpha: float) -> float:
    """Split-conformal selective threshold: find lowest tau such that the
    empirical upper Clopper-Pearson/conformal error bound on {p >= tau} <= target_alpha,
    using standard split-conformal nonconformity scores on error events s_i = p_i for y_i=0."""
    # Nonconformity score for false positives (y=0): s = p (higher p on wrong item is more nonconforming)
    # Standard split-conformal: quantile of p among all y=0 calibration items is overly conservative;
    # instead use selective risk control (CRC / Angelopoulos & Bates 2023):
    # find smallest tau in sorted unique cal_probs such that (errors_above + 1) / (n_above + 1) <= target_alpha.
    cands = sorted(set(cal_probs))
    best_tau = 1.01
    for tau in cands:
        sel = [y for p, y in zip(cal_probs, cal_ys) if p >= tau]
        if not sel:
            continue
        n_sel = len(sel)
        errs = sum(1 - y for y in sel)
        # Finite-sample conformal risk upper bound (Bates et al. / CRC)
        crc_risk = (errs + 1.0) / (n_sel + 1.0)
        if crc_risk <= target_alpha:
            best_tau = tau
            break
    return round(best_tau, 4)


def eval_selective(examples: List[dict], probs: List[float], tau: float) -> dict:
    n = len(examples)
    sel = [(ex, p) for ex, p in zip(examples, probs) if (p >= tau and not ex["abstained"])]
    cov = len(sel) / n if n else 0.0
    if not sel:
        return {"tau": tau, "accepted": 0, "coverage_pct": 0.0, "precision_pct": None, "error_pct": None}
    correct = sum(ex["y"] for ex, _ in sel)
    prec = correct / len(sel)
    return {
        "tau": tau,
        "accepted": len(sel),
        "correct": correct,
        "coverage_pct": round(100.0 * cov, 1),
        "precision_pct": round(100.0 * prec, 1),
        "error_pct": round(100.0 * (1.0 - prec), 1),
    }


def lopo_oof_probs(examples: List[dict], l2: float = 2.0, lr: float = 0.25, epochs: int = 800) -> List[float]:
    """Leave-One-Paper-Out out-of-fold probabilities (prevents document-level leakage)."""
    pmcids = sorted({ex["pmcid"] for ex in examples})
    oof = [0.5] * len(examples)
    for held in pmcids:
        tr = [ex for ex in examples if ex["pmcid"] != held]
        w_fold = fit_logistic(tr, l2=l2, lr=lr, epochs=epochs)
        for idx, ex in enumerate(examples):
            if ex["pmcid"] == held:
                oof[idx] = predict_prob(w_fold, ex["x"])
    return oof


def main() -> None:
    print("Loading labeled observations from frozen archived graphs...")
    train_v9 = label_cohort(ROOT / "benchmarks/v9_unseen/gold.json", ROOT / "results/milestone_6_4/raw/v9_dev", "on.json")
    train_v10 = label_cohort(ROOT / "benchmarks/v10_blind/gold.json", ROOT / "results/milestone_6_3/v10_blind/raw", None)
    cal_v8 = label_cohort(ROOT / "benchmarks/blind_holdout_v8/exhaustive_gold.json", ROOT / "results/milestone_6_4/raw/v8", "on.json")
    test_v11 = label_cohort(ROOT / "benchmarks/v11_blind/gold.json", ROOT / "results/milestone_6_3_v11_blind/raw", "m6_3_on.json")
    test_v12 = label_cohort(ROOT / "benchmarks/v12_pub/gold.json", ROOT / "results/milestone_6_4_v12_pub/raw", "m6_4_on.json")

    train_all = train_v9 + train_v10
    print(f"Split sizes: dev_cal(v9+v10)={len(train_all)} ({len(train_v9)}+{len(train_v10)}), audit_v8={len(cal_v8)}, test_v11={len(test_v11)}, test_v12={len(test_v12)}")

    # Paper-grouped LOPO out-of-fold predictions strictly on dev (v9_dev + v10)
    oof_probs = lopo_oof_probs(train_all, l2=2.0, lr=0.25, epochs=800)
    oof_ys = [ex["y"] for ex in train_all]

    # Fit final deployed weights on full dev (v9_dev + v10); zero-touch on v8, v11, v12_pub, v13_unseen
    w = fit_logistic(train_all, l2=2.0, lr=0.25, epochs=800)

    taus = {
        "alpha_0.10": conformal_threshold_for_error(oof_probs, oof_ys, 0.10),
        "alpha_0.15": conformal_threshold_for_error(oof_probs, oof_ys, 0.15),
        "alpha_0.20": conformal_threshold_for_error(oof_probs, oof_ys, 0.20),
    }

    report = {
        "method": "L2-logistic entity/condition uncertainty + LOPO cross-conformal risk control on v9_dev+v10",
        "weights": {k: round(v, 4) for k, v in zip(FEATURE_NAMES, w)},
        "conformal_thresholds_lopo_v9_v10": taus,
        "oof_v9_v10_calibration": eval_calibration(oof_probs, oof_ys),
        "splits": {},
    }
    for name, exs in [("audit_v8", cal_v8), ("test_v11_holdout_b", test_v11), ("test_v12_pub_eval", test_v12), ("test_pooled_unseen_22", test_v11 + test_v12)]:
        ys = [ex["y"] for ex in exs]
        old_p = [ex["old_conf"] for ex in exs]
        new_p = [predict_prob(w, ex["x"]) for ex in exs]
        report["splits"][name] = {
            "old_m6_4_calibrator": eval_calibration(old_p, ys),
            "phase_b2_calibrator": eval_calibration(new_p, ys),
            "selective_auto_accept": {ak: eval_selective(exs, new_p, tv) for ak, tv in taus.items()},
        }

    OUT_MODEL.write_text(json.dumps({"feature_names": FEATURE_NAMES, "weights": w, "taus": taus}, indent=2))
    OUT_EVAL.write_text(json.dumps(report, indent=2))

    print(f"\nSaved model -> {OUT_MODEL}")
    print(f"Saved eval  -> {OUT_EVAL}\n")
    print("LOPO Cross-Conformal thresholds (strictly on v9_dev+v10):", taus)
    for name, sd in report["splits"].items():
        o = sd["old_m6_4_calibrator"]
        n_ = sd["phase_b2_calibrator"]
        print(f"\n=== {name} (n={o['n']}, base_rate={o['base_rate']}) ===")
        print(f"  OLD M6.4 : ECE={o['ece_10bin']} ({o['occupied_bins']} bins), Brier={o['brier']} (BSS={o['brier_skill_score']}), AUROC={o['auroc']}, range=[{o['prob_min']},{o['prob_max']}] | auto-accept=0.0%")
        print(f"  PHASE B2 : ECE={n_['ece_10bin']} ({n_['occupied_bins']} bins), Brier={n_['brier']} (BSS={n_['brier_skill_score']}), AUROC={n_['auroc']}, range=[{n_['prob_min']},{n_['prob_max']}]")
        for ak, sv in sd["selective_auto_accept"].items():
            print(f"    {ak} (tau={sv['tau']}): cov={sv['coverage_pct']}% ({sv['accepted']}/{o['n']}), prec={sv['precision_pct']}%, err={sv['error_pct']}%")


if __name__ == "__main__":
    main()
