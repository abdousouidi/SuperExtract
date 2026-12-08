"""Hand-checked scientific claim 6-tuple & PDF bbox-enclosure + selective-automation evaluator."""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
import math
import re
from unittest.mock import patch
import os
from pathlib import Path
import sys
from typing import Any

import pymupdf

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from benchmarks.external_eval import discover_external_documents  # noqa: E402
from superextract.eval.metrics import _max_weight_matching
from superextract.graph.model import MeasurementRecord  # noqa: E402
from superextract.pipeline import Pipeline  # noqa: E402


def _norm(s: str | None) -> str:
    return " ".join(str(s or "").replace("\u00a0", " ").replace("\u2009", " ").split()).lower()


def _unit_matches(rec_unit: str, claim: dict[str, Any]) -> bool:
    def normalize(unit: str) -> str:
        return "".join(unit.split()).replace("μ", "µ")

    allowed = [claim["unit"], *(claim.get("unit_aliases") or [])]
    return bool(rec_unit) and normalize(rec_unit) in {normalize(a) for a in allowed}


def _value_matches(rec_val: float, target_val: float) -> bool:
    return math.isclose(rec_val, target_val, rel_tol=1e-9)


def _field_matches(aliases: list[str], field: str | None) -> bool:
    text = _norm(field)
    return not aliases or any(
        re.search(r"(?<!\w)" + re.escape(_norm(alias)) + r"(?!\w)", text)
        for alias in aliases if _norm(alias)
    )


def _printed_token_present(tokens: list[str], text: str) -> bool:
    # Distinguish 1.55 from 11.55, -1.55, and 1.5501.
    text = _norm(text).replace("−", "-")
    return any(
        re.search(r"(?<![\d.+-])" + re.escape(_norm(t).replace("−", "-")) + r"(?!\d|\.\d|[eE][+-]?\d)", text)
        for t in tokens if t
    )


def check_bbox_encloses_evidence(
    pdf_doc: Any,
    page_num: int,
    bbox: tuple[float, float, float, float] | list[float] | None,
    printed_tokens: list[str],
    *,
    pad: float = 4.0,
) -> bool:
    """Verify that ``pdf_doc`` literally contains at least one printed token inside ``bbox``."""
    if bbox is None or len(bbox) < 4 or page_num < 1 or page_num > len(pdf_doc):
        return False
    page = pdf_doc[page_num - 1]
    clip = pymupdf.Rect(
        max(0.0, float(bbox[0]) - pad),
        max(0.0, float(bbox[1]) - pad),
        min(float(page.rect.width), float(bbox[2]) + pad),
        min(float(page.rect.height), float(bbox[3]) + pad),
    )
    txt = _norm(page.get_text("text", clip=clip) or "")
    return _printed_token_present(printed_tokens, txt)


def provenance_bucket(rec: MeasurementRecord) -> str:
    """Classify a MeasurementRecord into native, OCR-verified, OCR-mismatch, or physics-repaired."""
    if rec.repair_audit:
        return "physics_repaired"
    if rec.verification_status == "verified" or rec.verified_by_ocr is True:
        return "ocr_verified"
    if rec.verification_status == "mismatch" or rec.verified_by_ocr is False:
        return "ocr_mismatch"
    return "native_unverified"


def score_claim_against_records(
    claim: dict[str, Any],
    records: list[MeasurementRecord],
    pdf_doc: Any | None = None,
) -> dict[str, Any]:
    """Evaluate a single gold scientific claim against extracted MeasurementRecords."""
    c_page = int(claim["page"])
    cand_recs = [r for r in records if int(r.page) == c_page]

    best_score = -1
    best_rec: MeasurementRecord | None = None
    best_flags = {
        "value_unit_hit": False,
        "property_hit": False,
        "entity_hit": False,
        "condition_hit": False,
        "full_claim_hit": False,
        "bbox_evidence_enclosed": False,
    }

    prop_aliases = [_norm(a) for a in claim.get("property_aliases") or []]
    ent_aliases = [_norm(a) for a in claim.get("entity_aliases") or []]
    cond_aliases = [_norm(a) for a in claim.get("condition_aliases") or []]

    for r in cand_recs:
        vu = _value_matches(float(r.value), float(claim["value"])) and _unit_matches(r.unit, claim)
        if not vu:
            continue
        p_hit = _field_matches(prop_aliases, r.property_name)
        e_hit = _field_matches(ent_aliases, r.entity)
        c_hit = _field_matches(cond_aliases, r.condition)
        full = vu and p_hit and e_hit and c_hit
        bbox_ok = (
            check_bbox_encloses_evidence(pdf_doc, int(r.page), r.bbox, claim.get("printed_tokens") or [])
            if pdf_doc is not None
            else False
        )
        page_exact = int(r.page) == c_page
        sc = (100 if full else 0) + (20 if page_exact else 0) + (10 if bbox_ok else 0) + int(p_hit) + int(e_hit) + int(c_hit)
        if sc > best_score:
            best_score = sc
            best_rec = r
            best_flags = {
                "value_unit_hit": True,
                "property_hit": p_hit,
                "entity_hit": e_hit,
                "condition_hit": c_hit,
                "full_claim_hit": full,
                "bbox_evidence_enclosed": bbox_ok,
            }

    return {
        "claim_id": claim["claim_id"],
        "doc_id": claim["doc_id"],
        "page": c_page,
        "category": claim["category"],
        **best_flags,
        "matched_confidence": float(best_rec.confidence) if best_rec else None,
        "matched_provenance": provenance_bucket(best_rec) if best_rec else None,
        "matched_page": int(best_rec.page) if best_rec else None,
        "matched_entity": best_rec.entity if best_rec else None,
        "matched_property": best_rec.property_name if best_rec else None,
    }


def _score_document(
    claims: list[dict[str, Any]],
    records: list[MeasurementRecord],
    pdf_doc: Any | None,
) -> list[dict[str, Any]]:
    # One extracted observation may support at most one annotated source cell.
    weights = [[0] * len(records) for _ in claims]
    candidates = {}
    results = []
    for i, claim in enumerate(claims):
        results.append(score_claim_against_records(claim, [], pdf_doc))
        for j, rec in enumerate(records):
            if rec.page != claim["page"] or not _value_matches(rec.value, claim["value"]):
                continue
            row = score_claim_against_records(claim, [rec], pdf_doc)
            if row["value_unit_hit"]:
                field_count = sum(row[k] for k in ("entity_hit", "property_hit", "condition_hit"))
                weight = 10 * row["full_claim_hit"] + 5 * row["bbox_evidence_enclosed"] + field_count
                weights[i][j] = 20 * len(claims) + weight
                candidates[i, j] = row
    for i, j in _max_weight_matching(weights):
        if (i, j) in candidates:
            results[i] = candidates[i, j]
    return results


def compute_selective_automation(
    claim_results: list[dict[str, Any]],
    all_records_by_doc: dict[str, list[MeasurementRecord]],
    claims_by_doc: dict[str, list[dict[str, Any]]],
    thresholds: tuple[float, ...] = (0.50, 0.70, 0.80, 0.85, 0.90, 0.95),
) -> dict[str, Any]:
    """Compute risk-coverage, provenance breakdown, and wrong automatic rewrites."""
    matched = [c for c in claim_results if c["value_unit_hit"] and c["matched_confidence"] is not None]
    n_matched = max(1, len(matched))

    risk_coverage: list[dict[str, Any]] = []
    for tau in thresholds:
        accepted = [c for c in matched if float(c["matched_confidence"]) >= tau]
        acc_rate = len(accepted) / n_matched
        err_cnt = sum(1 for c in accepted if not (c["full_claim_hit"] and c["bbox_evidence_enclosed"]))
        err_rate = (err_cnt / len(accepted)) if accepted else 0.0
        risk_coverage.append(
            {
                "threshold": tau,
                "accepted": len(accepted),
                "total_matched": len(matched),
                "auto_accept_rate": round(acc_rate, 4),
                "auto_accept_errors": err_cnt,
                "auto_accept_error_rate": round(err_rate, 4),
            }
        )

    by_prov: dict[str, dict[str, Any]] = {}
    for bucket in ("native_unverified", "ocr_verified", "ocr_mismatch", "physics_repaired"):
        sub = [c for c in matched if c["matched_provenance"] == bucket]
        acc85 = [c for c in sub if float(c["matched_confidence"]) >= 0.85]
        err85 = sum(1 for c in acc85 if not (c["full_claim_hit"] and c["bbox_evidence_enclosed"]))
        by_prov[bucket] = {
            "matched_count": len(sub),
            "full_claim_accuracy": round(sum(1 for c in sub if c["full_claim_hit"]) / len(sub), 4) if sub else None,
            "auto_accept_at_085": len(acc85),
            "auto_accept_errors_at_085": err85,
        }

    # Count physics-repaired records across the 7 papers and check if any rewrite broke a gold claim
    total_repairs = 0
    wrong_rewrites = 0
    for doc_id, recs in all_records_by_doc.items():
        gold_claims = claims_by_doc.get(doc_id, [])
        for r in recs:
            if not r.repair_audit:
                continue
            total_repairs += 1
            prior = r.repair_audit.get("prior_readings") or []
            orig_val = prior[0].get("value") if prior else None
            if orig_val is not None:
                # Was original value a gold claim that the repair moved away from?
                for gc in gold_claims:
                    if int(gc["page"]) == int(r.page) and _unit_matches(prior[0].get("unit", ""), gc):
                        if _value_matches(float(orig_val), float(gc["value"])) and not (_value_matches(float(r.value), float(gc["value"])) and _unit_matches(r.unit, gc)):
                            wrong_rewrites += 1
                            break

    from superextract.metrology.conformal import calibrate_conformal_threshold, compute_calibration_metrics

    confs = [float(c["matched_confidence"]) for c in matched]
    corrects = [bool(c["full_claim_hit"] and c["bbox_evidence_enclosed"]) for c in matched]
    cal_metrics = compute_calibration_metrics(confs, corrects)
    scrc_05 = calibrate_conformal_threshold(confs, corrects, alpha=0.05)
    scrc_10 = calibrate_conformal_threshold(confs, corrects, alpha=0.10)

    return {
        "risk_coverage": risk_coverage,
        "by_provenance": by_prov,
        "total_physics_repairs": total_repairs,
        "wrong_automatic_rewrites": wrong_rewrites,
        "calibration": cal_metrics,
        "conformal_alpha_05": scrc_05,
        "conformal_alpha_10": scrc_10,
    }


def evaluate_claims_benchmark(
    *,
    gold_path: Path = Path("benchmarks/claims_gold_v1.json"),
    corpus_dir: Path = Path("benchmarks/external_corpus"),
    legacy_table_filters: bool = False,
    universal: bool = False,
    ultra: bool = False,
    apex: bool = False,
) -> dict[str, Any]:
    with patch.dict(os.environ, {"SUPEREXTRACT_LEGACY_TABLE_FILTERS": "1" if legacy_table_filters else "0"}):
        return _evaluate_claims(gold_path, corpus_dir, legacy_table_filters, universal=universal, ultra=ultra, apex=apex)


def _evaluate_claims(
    gold_path: Path, corpus_dir: Path, legacy_table_filters: bool, *, universal: bool = False, ultra: bool = False, apex: bool = False
) -> dict[str, Any]:
    gold = json.loads(gold_path.read_text(encoding="utf-8"))
    claims = gold["claims"]
    docs_by_id = {d["doc_id"]: d for d in discover_external_documents(corpus_dir, refresh_gt=False)}

    claims_by_doc: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for cl in claims:
        claims_by_doc[cl["doc_id"]].append(cl)

    claim_results: list[dict[str, Any]] = []
    all_records_by_doc: dict[str, list[MeasurementRecord]] = {}

    for doc_id, doc_claims in sorted(claims_by_doc.items()):
        pdf_path = Path(docs_by_id[doc_id]["pdf_path"])
        pipe = (
            Pipeline(preset="apex")
            if apex
            else (
                Pipeline(preset="ultra")
                if ultra
                else (
                    Pipeline(preset="universal")
                    if universal
                    else Pipeline(
                    backend="auto",
                    mode="auto",
                    verify_numbers="auto",
                    excise_vector_plots=True,
                    use_visibility_tables=True,
                    physics_factor_decode=True,
                    closed_loop_pv_repair=True,
                    guard_dense_vector_pages=False,
                )
            )
            )
        )
        res = pipe.run(pdf_path, si_normalize=True)
        recs = list(res.measurements or (res.graph.measurements if res.graph else []))
        all_records_by_doc[doc_id] = recs
        with pymupdf.open(str(pdf_path)) as pdf_doc:
            for cl in doc_claims:
                # Sanity check that gold printed token is genuinely on the PDF page
                p_txt = _norm(pdf_doc[int(cl["page"]) - 1].get_text("text") or "")
                if not _printed_token_present(cl["printed_tokens"], p_txt):
                    raise ValueError(
                        f"Gold sanity check failed for {cl['claim_id']} on p{cl['page']}"
                    )
            claim_results.extend(_score_document(doc_claims, recs, pdf_doc))

    n = max(1, len(claim_results))
    agg = {
        "total_claims": len(claim_results),
        "value_unit_recall": round(sum(1 for c in claim_results if c["value_unit_hit"]) / n, 4),
        "property_recall": round(sum(1 for c in claim_results if c["property_hit"]) / n, 4),
        "entity_recall": round(sum(1 for c in claim_results if c["entity_hit"]) / n, 4),
        "condition_recall": round(sum(1 for c in claim_results if c["condition_hit"]) / n, 4),
        "full_claim_recall": round(sum(1 for c in claim_results if c["full_claim_hit"]) / n, 4),
        "bbox_evidence_rate": round(sum(1 for c in claim_results if c["bbox_evidence_enclosed"]) / n, 4),
        "full_claim_with_evidence": round(sum(c["full_claim_hit"] and c["bbox_evidence_enclosed"] for c in claim_results) / n, 4),
    }

    by_cat: dict[str, dict[str, float]] = {}
    cats = sorted({c["category"] for c in claim_results})
    for cat in cats:
        sub = [c for c in claim_results if c["category"] == cat]
        m = max(1, len(sub))
        by_cat[cat] = {
            "n": len(sub),
            "value_unit_recall": round(sum(1 for c in sub if c["value_unit_hit"]) / m, 4),
            "full_claim_recall": round(sum(1 for c in sub if c["full_claim_hit"]) / m, 4),
            "bbox_evidence_rate": round(sum(1 for c in sub if c["bbox_evidence_enclosed"]) / m, 4),
        }

    selective = compute_selective_automation(claim_results, all_records_by_doc, claims_by_doc)
    return {
        "legacy_table_filters": legacy_table_filters,
        "aggregate": agg,
        "by_category": by_cat,
        "selective_automation": selective,
        "claims": claim_results,
    }


def format_claims_report(cur: dict[str, Any], leg: dict[str, Any] | None = None) -> str:
    ca = cur["aggregate"]
    lines = [
        "# Scientific Claim 6-Tuple & Selective Automation Benchmark (`claims_gold_v1`)",
        "",
        f"Evaluated **{ca['total_claims']} hand-checked claims** across **7 hard wild papers** (verifying value, unit, property, entity, condition, and PDF `clip=bbox` evidence enclosure).",
        "",
        "## 1. Overall Claim & BBox Enclosure Results",
        "",
        "| Metric | Current Filters |" + (" Legacy Filters | Delta |" if leg else ""),
        "| --- | ---: |" + (" ---: | ---: |" if leg else ""),
    ]
    for k, lbl in (
        ("value_unit_recall", "Value + Unit Recall"),
        ("property_recall", "Property Match"),
        ("entity_recall", "Entity / Material Match"),
        ("condition_recall", "Condition Match"),
        ("full_claim_recall", "**Full 5-Field Claim Recall**"),
        ("bbox_evidence_rate", "**Printed token in padded box**"),
        ("full_claim_with_evidence", "**Full claim with printed token in box**"),
    ):
        row = f"| {lbl} | {ca[k]:.3f} |"
        if leg:
            lv = leg["aggregate"][k]
            row += f" {lv:.3f} | {ca[k] - lv:+.3f} |"
        lines.append(row)

    lines.extend(["", "## 2. Breakdown by Table Failure Category", "", "| Category | N | Value+Unit | Full Claim | BBox Enclosed |", "| --- | ---: | ---: | ---: | ---: |"])
    for cat, stats in cur["by_category"].items():
        lines.append(
            f"| `{cat}` | {stats['n']} | {stats['value_unit_recall']:.3f} | {stats['full_claim_recall']:.3f} | {stats['bbox_evidence_rate']:.3f} |"
        )

    sel = cur["selective_automation"]
    lines.extend(["", "## 3. Confidence among matched gold claims", ""])
    lines.append("Acceptance and error rates below cover only gold claims matched by value and unit. Unannotated predictions are outside this denominator. A gold field with no required aliases imposes no constraint. The box check tests printed token presence with a 4-point margin. Gold data do not identify exact source rectangles.")
    lines.append("")
    lines.append(f"- **Total physics-based repairs on 7 papers:** `{sel['total_physics_repairs']}`")
    lines.append(f"- **Wrong automatic rewrites on gold claims:** `{sel['wrong_automatic_rewrites']}`")
    lines.extend(["", "| Confidence Threshold (τ) | Accepted / Matched | Auto-Accept Rate | Auto-Accept Error Rate |", "| ---: | ---: | ---: | ---: |"])
    for rc in sel["risk_coverage"]:
        lines.append(
            f"| {rc['threshold']:.2f} | {rc['accepted']}/{rc['total_matched']} | {rc['auto_accept_rate']:.3f} | {rc['auto_accept_error_rate']:.3f} |"
        )
    lines.extend(["", "| Provenance Bucket | Matched | Full-Claim Acc | Auto-Accept @0.85 | Errors @0.85 |", "| --- | ---: | ---: | ---: | ---: |"])
    for bkt, bs in sel["by_provenance"].items():
        acc_s = f"{bs['full_claim_accuracy']:.3f}" if bs["full_claim_accuracy"] is not None else "N/A"
        lines.append(f"| `{bkt}` | {bs['matched_count']} | {acc_s} | {bs['auto_accept_at_085']} | {bs['auto_accept_errors_at_085']} |")
    cal = sel.get("calibration") or {}
    s05 = sel.get("conformal_alpha_05") or {}
    s10 = sel.get("conformal_alpha_10") or {}
    if cal:
        lines.extend([
            "",
            f"- **Calibration:** ECE = `{cal.get('ece', 0.0):.4f}`, Brier = `{cal.get('brier', 0.0):.4f}`",
            "- Thresholds below are exploratory and evaluated on the same matched claims used to select them. They do not provide a risk guarantee.",
            f"- **Exploratory threshold (α=0.05):** τ = `{s05.get('threshold', 0):.2f}`, coverage = `{s05.get('coverage', 0):.3f}`, empirical risk = `{s05.get('empirical_risk', 0):.3f}`, feasible = `{s05.get('feasible', False)}`",
            f"- **Exploratory threshold (α=0.10):** τ = `{s10.get('threshold', 0):.2f}`, coverage = `{s10.get('coverage', 0):.3f}`, empirical risk = `{s10.get('empirical_risk', 0):.3f}`, feasible = `{s10.get('feasible', False)}`",
        ])
    lines.append("")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate hand-checked 6-tuple scientific claims")
    parser.add_argument("--gold", type=Path, default=Path("benchmarks/claims_gold_v1.json"))
    parser.add_argument("--corpus-dir", type=Path, default=Path("benchmarks/external_corpus"))
    parser.add_argument("--compare-legacy", action="store_true")
    parser.add_argument("--universal", action="store_true")
    parser.add_argument("--ultra", action="store_true")
    parser.add_argument("--apex", action="store_true")
    parser.add_argument("--out-json", type=Path, default=Path("results/claims_benchmark_results.json"))
    parser.add_argument("--out-md", type=Path, default=Path("results/CLAIMS_BENCHMARK_REPORT.md"))
    args = parser.parse_args()

    cur = evaluate_claims_benchmark(
        gold_path=args.gold,
        corpus_dir=args.corpus_dir,
        legacy_table_filters=False,
        universal=args.universal,
        ultra=args.ultra,
        apex=args.apex,
    )
    leg = (
        evaluate_claims_benchmark(gold_path=args.gold, corpus_dir=args.corpus_dir, legacy_table_filters=True)
        if args.compare_legacy
        else None
    )
    payload = {"current": cur, "legacy": leg}
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    md = format_claims_report(cur, leg)
    args.out_md.write_text(md, encoding="utf-8")
    print(md)


if __name__ == "__main__":
    main()
