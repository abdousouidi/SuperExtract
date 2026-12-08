#!/usr/bin/env python3
"""Post-hoc analyses addressing two key reviewer questions without fabricating data:
1. Pooled unseen claim evaluation combining Holdout Cohort B (n=7, 703 claims)
   and Pub-Eval (n=15, 411 claims) -> n=22 unseen papers, 1,114 gold claims,
   including paired 95% bootstrap CIs, Wilcoxon signed-rank p-values, and
   leave-one-paper-out (omitting PMC13566085) sensitivity.
2. Condition-binding recall on the 133 gold claims carrying non-empty
   experimental conditions across Dev Claims (77/162) and Diagnostic Cohort A
   (56/151), contrasting Binder OFF vs. Binder ON and Prior vs. Revised Binder.
"""

from __future__ import annotations

import json
import math
import pathlib
import random
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "benchmarks" / "v9_unseen"))
import score as frozen_score  # type: ignore

OUT_PATH = ROOT / "results" / "milestone_6_4_v12_pub" / "pooled_claims_and_conditions.json"


def bootstrap_ci(diffs: list[float], n_boot: int = 10000, seed: int = 42) -> tuple[float, float, float]:
    n = len(diffs)
    mean_d = sum(diffs) / n
    rng = random.Random(seed)
    boots = sorted(sum(diffs[rng.randrange(n)] for _ in range(n)) / n for _ in range(n_boot))
    return round(mean_d, 4), round(boots[int(0.025 * n_boot)], 4), round(boots[int(0.975 * n_boot)], 4)


def wilcoxon_p(diffs: list[float]) -> tuple[float, int, int, int]:
    wins = sum(1 for d in diffs if d > 1e-12)
    losses = sum(1 for d in diffs if d < -1e-12)
    ties = len(diffs) - wins - losses
    nz = [d for d in diffs if abs(d) > 1e-12]
    n = len(nz)
    if n == 0:
        return 1.0, wins, ties, losses
    abs_nz = sorted((abs(d), 1 if d > 0 else -1) for d in nz)
    ranks, tie_counts = [], []
    i = 0
    while i < n:
        j = i
        while j < n and abs(abs_nz[j][0] - abs_nz[i][0]) <= 1e-12:
            j += 1
        mr = 0.5 * (i + 1 + j)
        for k in range(i, j):
            ranks.append((mr, abs_nz[k][1]))
        if j - i > 1:
            tie_counts.append(j - i)
        i = j
    w_plus = sum(r for r, s in ranks if s > 0)
    mean_w = n * (n + 1) / 4.0
    var_w = n * (n + 1) * (2 * n + 1) / 24.0 - sum((t ** 3 - t) / 48.0 for t in tie_counts)
    if var_w <= 0:
        return 1.0, wins, ties, losses
    z = max(0.0, (abs(w_plus - mean_w) - 0.5) / math.sqrt(var_w))
    return round(math.erfc(z / math.sqrt(2.0)), 6), wins, ties, losses


def pooled_unseen_claims() -> dict:
    m11 = json.loads((ROOT / "results" / "milestone_6_3_v11_blind" / "metrics.json").read_text())
    m12 = json.loads((ROOT / "results" / "milestone_6_4_v12_pub" / "metrics.json").read_text())

    rows = []
    for cohort, m, rev_key in [("Cohort B", m11, "m6_3_on"), ("Pub-Eval", m12, "m6_4_on")]:
        for pmcid in sorted(m["per_paper"].keys()):
            rec = m["per_paper"][pmcid]
            c_base = rec["m3b"].get("claims")
            c_rev = rec[rev_key].get("claims")
            if not c_base or not c_rev or c_base.get("gold", 0) == 0:
                continue
            rows.append({
                "cohort": cohort,
                "pmcid": pmcid,
                "gold": c_base["gold"],
                "base_correct": c_base["correct"],
                "base_emitted": c_base["emitted"],
                "base_abstained": c_base.get("abstained", 0),
                "base_f1": c_base["f1"],
                "rev_correct": c_rev["correct"],
                "rev_emitted": c_rev["emitted"],
                "rev_abstained": c_rev.get("abstained", 0),
                "rev_f1": c_rev["f1"],
            })

    def summarize(subset: list[dict]) -> dict:
        tot_gold = sum(r["gold"] for r in subset)
        b_cor = sum(r["base_correct"] for r in subset)
        b_em = sum(r["base_emitted"] for r in subset)
        b_ret = sum(r["base_emitted"] - r["base_abstained"] for r in subset)
        r_cor = sum(r["rev_correct"] for r in subset)
        r_em = sum(r["rev_emitted"] for r in subset)
        r_ret = sum(r["rev_emitted"] - r["rev_abstained"] for r in subset)
        r_abs = sum(r["rev_abstained"] for r in subset)

        b_prec = b_cor / b_ret if b_ret else 0.0
        r_prec = r_cor / r_ret if r_ret else 0.0
        b_rec = b_cor / tot_gold if tot_gold else 0.0
        r_rec = r_cor / tot_gold if tot_gold else 0.0
        b_pf1 = 2 * b_cor / (b_em + tot_gold) if (b_em + tot_gold) else 0.0
        r_pf1 = 2 * r_cor / (r_em + tot_gold) if (r_em + tot_gold) else 0.0
        b_mf1 = sum(r["base_f1"] for r in subset) / len(subset)
        r_mf1 = sum(r["rev_f1"] for r in subset) / len(subset)

        # Paper-level pooled precision bootstrap (resampling papers with replacement)
        rng = random.Random(42)
        n = len(subset)
        prec_boots, pf1_boots = [], []
        for _ in range(10000):
            draw = [subset[rng.randrange(n)] for _ in range(n)]
            bc = sum(x["base_correct"] for x in draw)
            br = sum(x["base_emitted"] - x["base_abstained"] for x in draw)
            rc = sum(x["rev_correct"] for x in draw)
            rr = sum(x["rev_emitted"] - x["rev_abstained"] for x in draw)
            be = sum(x["base_emitted"] for x in draw)
            re_ = sum(x["rev_emitted"] for x in draw)
            gd = sum(x["gold"] for x in draw)
            bp = bc / br if br else 0.0
            rp = rc / rr if rr else 0.0
            prec_boots.append(100.0 * (rp - bp))
            pf1_boots.append((2 * rc / (re_ + gd) if (re_ + gd) else 0.0) - (2 * bc / (be + gd) if (be + gd) else 0.0))
        prec_boots.sort()
        pf1_boots.sort()

        f1_diffs = [r["rev_f1"] - r["base_f1"] for r in subset]
        mf1_d, mf1_lo, mf1_hi = bootstrap_ci(f1_diffs)
        mf1_p, mf1_w, mf1_t, mf1_l = wilcoxon_p(f1_diffs)

        # Retained-only precision diff on papers with >=1 retained rev prediction
        ret_papers = [r for r in subset if (r["rev_emitted"] - r["rev_abstained"]) > 0]
        p_diffs = [
            100.0 * (r["rev_correct"] / (r["rev_emitted"] - r["rev_abstained"]) - r["base_correct"] / max(1, r["base_emitted"] - r["base_abstained"]))
            for r in ret_papers
        ]
        p_wilc, pw, pt, pl = wilcoxon_p(p_diffs)

        return {
            "n_papers": len(subset),
            "total_gold": tot_gold,
            "base_correct": b_cor, "base_emitted": b_em, "base_retained": b_ret,
            "rev_correct": r_cor, "rev_emitted": r_em, "rev_retained": r_ret, "rev_abstained": r_abs,
            "base_precision_pct": round(100 * b_prec, 1),
            "rev_precision_pct": round(100 * r_prec, 1),
            "precision_lift_pp": round(100 * (r_prec - b_prec), 1),
            "precision_lift_ci95_pp": [round(prec_boots[250], 1), round(prec_boots[9750], 1)],
            "non_abstention_pct": round(100 * r_ret / r_em, 1) if r_em else 0.0,
            "base_recall_pct": round(100 * b_rec, 1),
            "rev_recall_pct": round(100 * r_rec, 1),
            "base_pooled_f1": round(b_pf1, 4),
            "rev_pooled_f1": round(r_pf1, 4),
            "pooled_f1_ci95": [round(pf1_boots[250], 4), round(pf1_boots[9750], 4)],
            "base_macro_f1": round(b_mf1, 4),
            "rev_macro_f1": round(r_mf1, 4),
            "macro_f1_diff_ci95": [mf1_lo, mf1_hi],
            "macro_f1_wilcoxon_p": mf1_p,
            "macro_f1_wtl": f"{mf1_w}/{mf1_t}/{mf1_l}",
            "paper_prec_wilcoxon_p_retained_papers": p_wilc,
            "paper_prec_wtl_retained_papers": f"{pw}/{pt}/{pl}",
        }

    all_22 = summarize(rows)
    loo_21 = summarize([r for r in rows if r["pmcid"] != "PMC13566085"])
    return {"all_22_unseen": all_22, "loo_21_without_PMC13566085": loo_21}


def condition_binding_recall() -> dict:
    """Measure exact recall on gold claims with non-empty experimental conditions
    across Dev Claims (v9_dev: 77 positive conditions) and Diagnostic Cohort A
    (v10: 56 positive conditions)."""
    out = {}

    def eval_cohort(name: str, gold_path: pathlib.Path, arm_paths: dict[str, tuple[pathlib.Path, str | None]]) -> dict:
        gold_all = json.loads(gold_path.read_text())
        res = {"gold_total": 0, "gold_with_conditions": 0, "arms": {}}
        cond_gold_by_paper = {}
        for pmcid, gdoc in gold_all.items():
            claims = gdoc.get("claims") or []
            res["gold_total"] += len(claims)
            pos = [c for c in claims if (c.get("conditions") or c.get("condition") or c.get("condition_aliases"))]
            res["gold_with_conditions"] += len(pos)
            if pos:
                cond_gold_by_paper[pmcid] = {**gdoc, "claims": pos}

        for arm_label, (rdir, subfile) in arm_paths.items():
            tot_correct = 0
            tot_gold_cond = 0
            papers_scored = 0
            for pmcid, gdoc in cond_gold_by_paper.items():
                pfile = (rdir / pmcid / subfile) if subfile else (rdir / f"{pmcid}.json")
                if not pfile.exists():
                    continue
                papers_scored += 1
                raw = json.loads(pfile.read_text())
                meas = (raw.get("graph") or raw).get("measurements") or []
                regions = gdoc.get("regions") or []
                pred = frozen_score.scoped_claims(meas, regions) if regions else meas
                sc = frozen_score.claim_score(pred, gdoc["claims"])
                tot_correct += sc.get("correct", 0)
                tot_gold_cond += sc.get("gold", len(gdoc["claims"]))
            res["arms"][arm_label] = {
                "papers_with_pos_cond": papers_scored,
                "correct": tot_correct,
                "gold_with_conditions": tot_gold_cond,
                "condition_claim_recall_pct": round(100.0 * tot_correct / tot_gold_cond, 1) if tot_gold_cond else 0.0,
            }
        return res

    v9_raw = ROOT / "results" / "milestone_6_4" / "raw" / "v9_dev"
    out["dev_claims_v9"] = eval_cohort(
        "Dev Claims",
        ROOT / "benchmarks" / "v9_unseen" / "gold.json",
        {"binder_off": (v9_raw, "off.json"), "binder_on": (v9_raw, "on.json")},
    )
    v10_arms = {"revised_arm": (ROOT / "results" / "milestone_6_3" / "v10_blind" / "raw", None)}
    m5_v10 = ROOT / "results" / "milestone_5_v10_blind" / "raw"
    if m5_v10.exists():
        sample = next(m5_v10.iterdir(), None)
        if sample and sample.is_dir():
            # find m5 json inside subdir
            cand = next((p.name for p in sample.glob("*.json") if not p.name.endswith(".stats.json")), None)
            if cand:
                v10_arms["prior_arm"] = (m5_v10, cand)
        elif sample:
            v10_arms["prior_arm"] = (m5_v10, None)
    out["diag_cohort_a_v10"] = eval_cohort(
        "Diagnostic Cohort A",
        ROOT / "benchmarks" / "v10_blind" / "gold.json",
        v10_arms,
    )
    return out


def main() -> None:
    pooled = pooled_unseen_claims()
    conds = condition_binding_recall()
    data = {"pooled_unseen_claims": pooled, "positive_condition_binding": conds}
    OUT_PATH.write_text(json.dumps(data, indent=2))
    print(f"\nSaved {OUT_PATH}\n")
    print("=== POOLED UNSEEN CLAIMS (Cohort B + Pub-Eval: n=22 papers, 1,114 gold claims) ===")
    for k, v in pooled.items():
        print(f"  {k}:")
        print(f"    Precision: {v['base_precision_pct']}% -> {v['rev_precision_pct']}% ({v['precision_lift_pp']:+.1f} pp, 95% CI {v['precision_lift_ci95_pp']}) | Non-abst: {v['non_abstention_pct']}% | Recall: {v['base_recall_pct']}% -> {v['rev_recall_pct']}%")
        print(f"    Pooled F1: {v['base_pooled_f1']} -> {v['rev_pooled_f1']} (CI {v['pooled_f1_ci95']}) | Macro F1: {v['base_macro_f1']} -> {v['rev_macro_f1']} (CI {v['macro_f1_diff_ci95']}, p={v['macro_f1_wilcoxon_p']}, W/T/L={v['macro_f1_wtl']})")
    print("\n=== POSITIVE-CONDITION CLAIM RECALL (Dev Claims + Diagnostic Cohort A: 133 positive conditions) ===")
    for k, v in conds.items():
        print(f"  {k} ({v['gold_with_conditions']}/{v['gold_total']} claims with non-empty conditions):")
        for arm, av in v["arms"].items():
            print(f"    {arm:14s}: {av['correct']}/{av['gold_with_conditions']} ({av['condition_claim_recall_pct']}%) across {av['papers_with_pos_cond']} papers")


if __name__ == "__main__":
    main()
