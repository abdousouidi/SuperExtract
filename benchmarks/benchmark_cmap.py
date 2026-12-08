"""Corrupted-CMap vs Clean-pdflatex verifier benchmark harness for SuperExtract v1.0.0.

Measures:
  1. Silent text-layer corruption impact (`True-GT SI F1` across PyMuPDF, pdfplumber,
     pdftotext, pymupdf4llm, and SuperExtract `off`/`auto`/`all`).
  2. Real CMap corruption detection Precision, Recall, and F1 (comparing `C1`-`C4`
     corrupted targets against clean controls in `C1`-`C4` plus clean `pdflatex`
     documents `L1`-`L6` for false positives).
  3. Confidence calibration (`ECE`) under corrupted PDFs (`C1`-`C4`) vs. clean
     `pdflatex` PDFs (`L1`-`L6`) across `off`, `auto`, and `all`.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys
from typing import Any, Sequence

_REPO_ROOT = str(Path(__file__).resolve().parent.parent)
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from benchmarks.benchmark_v1 import (  # noqa: E402
    EXTRACTOR_SPECS,
    _macro_mean,
    _match_measurements_correctness,
    run_worker_subprocess,
)
from superextract.eval.metrics import (  # noqa: E402
    _canonicalize_unit,
    _max_weight_matching,
    expected_calibration_error,
    si_quantity_f1,
)

# ``superextract_v2`` is the Phase 2 repair row.  It is registered here rather
# than in ``EXTRACTOR_SPECS`` so the locked v1 baseline keeps its exact row set.
CMAP_EXTRACTOR_SPECS: list[tuple[str, str, str]] = [
    *EXTRACTOR_SPECS,
    ("superextract_v2", "verify_auto", "SuperExtract v2 (auto)"),
]
_V2_KEY = "superextract_v2"
_DETECTION_BASELINE_KEY = "superextract_v1_verify_auto"


def _match_true_gt_corrupted(
    measurements: Sequence[dict[str, Any]],
    corrupted_targets: Sequence[dict[str, Any]],
    clean_controls: Sequence[dict[str, Any]],
) -> dict[str, int]:
    """Classify predicted measurements into TP / FP / FN against CMap target ground truth."""
    if not measurements:
        return {
            "tp": 0,
            "fp": 0,
            "fn": len(corrupted_targets),
            "tp_auto_scope": 0,
            "total_auto_scope": sum(1 for c in corrupted_targets if c.get("high_risk_auto")),
        }

    # First align each measurement against clean controls vs corrupted targets by (corrupted_value, unit)
    target_pairs = [
        (float(c["corrupted_value"]), _canonicalize_unit(str(c["unit"])), bool(c.get("high_risk_auto")))
        for c in corrupted_targets
    ]
    clean_pairs = [
        (float(c["value"]), _canonicalize_unit(str(c["unit"])))
        for c in clean_controls
    ]

    tp_weights = [
        [
            1.0
            if (
                _canonicalize_unit(str(m.get("unit", ""))) == tu
                and math.isclose(float(m["value"]), tv, rel_tol=1e-3, abs_tol=1e-6)
            )
            else 0.0
            for tv, tu, _hr in target_pairs
        ]
        for m in measurements
    ]
    matched_target_indices: dict[int, int] = {}
    for m_idx, t_idx in _max_weight_matching(tp_weights):
        if tp_weights[m_idx][t_idx] > 0.0:
            matched_target_indices[m_idx] = t_idx

    clean_weights = [
        [
            1.0
            if (
                m_idx not in matched_target_indices
                and _canonicalize_unit(str(m.get("unit", ""))) == cu
                and math.isclose(float(m["value"]), cv, rel_tol=1e-3, abs_tol=1e-6)
            )
            else 0.0
            for cv, cu in clean_pairs
        ]
        for m_idx, m in enumerate(measurements)
    ]
    matched_clean = {m_idx for m_idx, c_idx in _max_weight_matching(clean_weights) if clean_weights[m_idx][c_idx] > 0.0}

    tp = 0
    tp_auto_scope = 0
    fp = 0
    for m_idx, m in enumerate(measurements):
        is_mismatch = m.get("verification_status") == "mismatch"
        if m_idx in matched_target_indices:
            if is_mismatch:
                tp += 1
                t_idx = matched_target_indices[m_idx]
                if target_pairs[t_idx][2]:
                    tp_auto_scope += 1
        elif m_idx in matched_clean or m_idx not in matched_target_indices:
            if is_mismatch:
                fp += 1

    fn = max(0, len(corrupted_targets) - tp)
    total_auto_scope = sum(1 for c in corrupted_targets if c.get("high_risk_auto"))
    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tp_auto_scope": tp_auto_scope,
        "total_auto_scope": total_auto_scope,
    }


def _evaluate_cmap_and_clean(
    cmap_dir: Path,
    pdflatex_dir: Path,
) -> dict[str, Any]:
    cmap_gts = sorted(cmap_dir.glob("*.gt.json"))
    latex_gts = sorted(pdflatex_dir.glob("*.gt.json"))

    results: dict[str, Any] = {
        "cmap_docs": [g.name[:-8] for g in cmap_gts],
        "pdflatex_docs": [g.name[:-8] for g in latex_gts],
        "extractors": {},
        "repair_audit": {},
    }

    for ext_key, mode_arg, label in CMAP_EXTRACTOR_SPECS:
        cmap_per_doc: list[dict[str, Any]] = []
        cmap_confs: list[float] = []
        cmap_corrs: list[bool] = []
        tp_sum = 0
        fp_cmap_sum = 0
        fn_sum = 0
        tp_auto_sum = 0
        tot_auto_sum = 0

        for gt_path in cmap_gts:
            stem = gt_path.name[:-8]
            pdf_path = cmap_dir / f"{stem}.pdf"
            gt = json.loads(gt_path.read_text(encoding="utf-8"))
            w_out = run_worker_subprocess(ext_key, pdf_path, mode_arg)
            meas = list(w_out.get("measurements", []))
            true_qs = list(gt.get("true_quantities", []))

            si_res = si_quantity_f1(
                str(w_out.get("markdown", "")),
                true_qs,
                pred_quantities=meas if meas else w_out.get("quantities"),
            )
            confs, corrs = _match_measurements_correctness(meas, true_qs)
            doc_ece = expected_calibration_error(confs, corrs) if confs else None
            cmap_confs.extend(confs)
            cmap_corrs.extend(corrs)

            det = _match_true_gt_corrupted(
                meas,
                gt.get("corrupted_targets", []),
                gt.get("clean_controls", []),
            )
            tp_sum += det["tp"]
            fp_cmap_sum += det["fp"]
            fn_sum += det["fn"]
            tp_auto_sum += det["tp_auto_scope"]
            tot_auto_sum += det["total_auto_scope"]

            cmap_per_doc.append(
                {
                    "doc_id": stem,
                    "corruption_kind": gt.get("corruption_kind"),
                    "true_si_f1": si_res["f1"],
                    "true_si_precision": si_res["precision"],
                    "true_si_recall": si_res["recall"],
                    "ece": doc_ece,
                    "time_s": w_out.get("time_s", 0.0),
                    "peak_rss_mb": w_out.get("peak_rss_mb", 0.0),
                    **det,
                }
            )
            if ext_key == _V2_KEY:
                results["repair_audit"][stem] = w_out.get("cmap_repair") or {
                    "enabled": True,
                    "repairs": [],
                }

        clean_per_doc: list[dict[str, Any]] = []
        clean_confs: list[float] = []
        clean_corrs: list[bool] = []
        fp_clean_sum = 0

        if ext_key.startswith("superextract_"):
            for gt_path in latex_gts:
                stem = gt_path.name[:-8]
                pdf_path = pdflatex_dir / f"{stem}.pdf"
                gt = json.loads(gt_path.read_text(encoding="utf-8"))
                w_out = run_worker_subprocess(ext_key, pdf_path, mode_arg)
                meas = list(w_out.get("measurements", []))
                confs, corrs = _match_measurements_correctness(meas, gt.get("si_quantities", []))
                clean_confs.extend(confs)
                clean_corrs.extend(corrs)
                fp_doc = sum(1 for m in meas if m.get("verification_status") == "mismatch")
                fp_clean_sum += fp_doc
                clean_per_doc.append({"doc_id": stem, "fp_mismatches": fp_doc})
                if ext_key == _V2_KEY:
                    results["repair_audit"][stem] = w_out.get("cmap_repair") or {
                        "enabled": True,
                        "repairs": [],
                    }

        total_fp = fp_cmap_sum + fp_clean_sum
        prec = (tp_sum / (tp_sum + total_fp)) if (tp_sum + total_fp) > 0 else 0.0
        rec = (tp_sum / (tp_sum + fn_sum)) if (tp_sum + fn_sum) > 0 else 0.0
        f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        rec_auto_scope = (tp_auto_sum / tot_auto_sum) if tot_auto_sum > 0 else 0.0

        results["extractors"][ext_key] = {
            "label": label,
            "mode_arg": mode_arg,
            "summary": {
                "true_si_f1": _macro_mean([d["true_si_f1"] for d in cmap_per_doc]),
                "cmap_ece": expected_calibration_error(cmap_confs, cmap_corrs) if cmap_confs else None,
                "clean_pdflatex_ece": expected_calibration_error(clean_confs, clean_corrs) if clean_confs else None,
                "detection_precision": prec if ext_key.startswith("superextract_") else None,
                "detection_recall": rec if ext_key.startswith("superextract_") else None,
                "detection_f1": f1 if ext_key.startswith("superextract_") else None,
                "auto_scope_recall": rec_auto_scope if ext_key.startswith("superextract_") else None,
                "tp": tp_sum,
                "fp_cmap_clean": fp_cmap_sum,
                "fp_pdflatex_clean": fp_clean_sum,
                "fn": fn_sum,
                "tp_auto_scope": tp_auto_sum,
                "total_auto_scope": tot_auto_sum,
                "mean_time_s": _macro_mean([d["time_s"] for d in cmap_per_doc]),
                "max_peak_rss_mb": max((d["peak_rss_mb"] for d in cmap_per_doc), default=0.0),
            },
            "cmap_per_doc": cmap_per_doc,
            "clean_pdflatex_per_doc": clean_per_doc,
        }

    _annotate_repair_rows(results)
    return results


def _annotate_repair_rows(results: dict[str, Any]) -> None:
    """Separate *as-extracted* from *post-repair* numbers for the v2 row.

    Detection asks "did the verifier flag the corrupted value?", so it can only
    be measured on the pre-repair pass: once the text layer is repaired the
    corrupted value no longer exists to be flagged.  The v2 row therefore
    borrows its detection/FP confusion matrix from the ``cmap_decrypt=False``
    baseline row and keeps its own post-repair SI F1 and calibration.
    """
    extractors = results.get("extractors", {})
    for ext_key, entry in extractors.items():
        summary = entry["summary"]
        summary["post_repair_true_si_f1"] = summary["true_si_f1"]
        summary["pre_repair_true_si_f1"] = summary["true_si_f1"]
        summary["detection_basis"] = (
            "post-repair pass" if ext_key == _V2_KEY else "as-extracted"
        )
        for doc in entry.get("cmap_per_doc", []):
            doc["post_repair_true_si_f1"] = doc["true_si_f1"]

    v2 = extractors.get(_V2_KEY)
    baseline = extractors.get(_DETECTION_BASELINE_KEY)
    if v2 is None or baseline is None:
        return

    base_summary = baseline["summary"]
    v2_summary = v2["summary"]
    for key in (
        "detection_precision",
        "detection_recall",
        "detection_f1",
        "auto_scope_recall",
        "tp",
        "fp_cmap_clean",
        "fn",
        "tp_auto_scope",
        "total_auto_scope",
    ):
        v2_summary[key] = base_summary[key]
    v2_summary["pre_repair_true_si_f1"] = base_summary["true_si_f1"]
    v2_summary["detection_basis"] = "pre-repair pass (cmap_decrypt=False)"

    baseline_docs = {d["doc_id"]: d for d in baseline.get("cmap_per_doc", [])}
    for doc in v2.get("cmap_per_doc", []):
        base_doc = baseline_docs.get(doc["doc_id"])
        if base_doc is None:
            continue
        doc["pre_repair_true_si_f1"] = base_doc["true_si_f1"]
        for key in ("tp", "fp", "fn", "tp_auto_scope", "total_auto_scope"):
            doc[key] = base_doc[key]


def _fmt(val: float | None, digits: int = 3) -> str:
    return "N/A" if val is None else f"{val:.{digits}f}"


def format_cmap_report(payload: dict[str, Any]) -> str:
    docs = payload.get("cmap_docs", [])
    span = f"{docs[0]}..{docs[-1]}" if docs else "C1-C5"
    lines = [
        "# SuperExtract Corrupted-CMap Stress & Calibration Report",
        "",
        "Evaluated across real `pdflatex` PDFs with patched `/ToUnicode` CMaps "
        f"({span}: sign flip, e-notation exponent flip, digit swap `5->8`, decimal point "
        "drop, and a multi-digit permutation cipher) and clean `pdflatex` PDFs (`L1`-`L6`).",
        "",
        "`Post-Repair True SI F1` is the headline metric: it is measured after the "
        "`cmap_decrypt` repair pass. `Detect F1` is measured on the pre-repair pass, "
        "because a repaired document no longer contains the corrupted value to flag.",
        "",
        "| Extractor | True SI F1 (as-extracted) | Post-Repair True SI F1 | Detect Prec | Detect Recall | Detect F1 | High-Risk Recall | TP | FP (C1-C5 / L1-L6) | FN | CMap ECE | Clean L1-L6 ECE | Time (s) | Peak RSS (MB) |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for _ext_key, ext_data in payload.get("extractors", {}).items():
        s = ext_data["summary"]
        fp_str = f"{s['fp_cmap_clean']} / {s['fp_pdflatex_clean']}"
        lines.append(
            f"| {ext_data['label']} "
            f"| {_fmt(s['true_si_f1'])} "
            f"| {_fmt(s.get('post_repair_true_si_f1'))} "
            f"| {_fmt(s['detection_precision'])} "
            f"| {_fmt(s['detection_recall'])} "
            f"| {_fmt(s['detection_f1'])} "
            f"| {_fmt(s['auto_scope_recall'])} "
            f"| {s['tp']} "
            f"| {fp_str} "
            f"| {s['fn']} "
            f"| {_fmt(s['cmap_ece'])} "
            f"| {_fmt(s['clean_pdflatex_ece'])} "
            f"| {_fmt(s['mean_time_s'])} "
            f"| {_fmt(s['max_peak_rss_mb'], 1)} |"
        )

    audit = payload.get("repair_audit") or {}
    if audit:
        lines.extend(
            [
                "",
                "## CMap repair audit",
                "",
                "| Document | Repaired glyphs | Rewritten chars | Rewritten codes | Evidence |",
                "| --- | ---: | ---: | ---: | --- |",
            ]
        )
        for doc_id, entry in audit.items():
            repairs = entry.get("repairs", []) or []
            evidence = ", ".join(
                sorted({str(r.get("evidence")) for r in repairs}) or ["none"]
            )
            lines.append(
                f"| {doc_id} | {len(repairs)} | {entry.get('rewritten_chars', 0)} "
                f"| {entry.get('rewritten_codes', 0)} | {evidence} |"
            )
    return "\n".join(lines) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser(description="Run SuperExtract v1.0.0 Corrupted-CMap benchmark.")
    parser.add_argument("--cmap-dir", default="benchmarks/cmap_corpus")
    parser.add_argument("--pdflatex-dir", default="benchmarks/pdflatex_corpus")
    parser.add_argument("--out-dir", default="results")
    args = parser.parse_args()

    payload = _evaluate_cmap_and_clean(Path(args.cmap_dir), Path(args.pdflatex_dir))
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "benchmark_cmap_results.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    md = format_cmap_report(payload)
    (out_dir / "BENCHMARK_CMAP_REPORT.md").write_text(md, encoding="utf-8")
    print(md)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
