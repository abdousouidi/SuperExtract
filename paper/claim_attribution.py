"""Report post-hoc claim attribution using the frozen Pub-Eval prediction archive."""

from collections import Counter
from hashlib import file_digest
import json
from pathlib import Path
from random import Random
import sys

ROOT = Path(__file__).resolve().parents[1]
ARCHIVE = ROOT / "results/milestone_6_4_v12_pub"
COHORT = ROOT / "benchmarks/v12_pub"
SCORER = ROOT / "benchmarks/v9_unseen/score.py"
BOOTSTRAP_DRAWS = 10_000
BOOTSTRAP_SEED = 42

sys.path[:0] = [str(SCORER.parent), str(ROOT)]

import score as scoring
from superextract.eval.metrics import _max_weight_matching


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def observation_key(record):
    box = record.get("bbox")
    return record["page"], tuple(box) if box else None, record["value"], record["unit"]


def abstained(record):
    return bool(
        "scope_binding_abstained" in record.get("review_flags", ())
        or (record.get("binding") or {}).get("unresolved_fields")
    )


def correct_keys(predictions, gold):
    # Recover prediction identities under the frozen scorer's matching rule.
    weights = [
        [
            (2 if scoring.binding(prediction, claim) else 1)
            if scoring.same_value(prediction, claim) and scoring.grounds(prediction, claim)
            else 0
            for prediction in predictions
        ]
        for claim in gold
    ]
    matches = _max_weight_matching(weights) if predictions and gold else []
    correct = {observation_key(predictions[j]) for i, j in matches if weights[i][j] == 2}
    if len(correct) != scoring.claim_score(predictions, gold)["correct"]:
        raise ValueError("Claim identities disagree with the frozen scorer")
    return correct


def compare_paper(pmcid, reference, archived_scores):
    outputs = {}
    for arm in ("m3b", "m6_4_on"):
        graph = read_json(ARCHIVE / "raw" / pmcid / f"{arm}.json")["graph"]
        outputs[arm] = scoring.apex_records(graph)["claims"]

    before = outputs["m3b"]
    after = outputs["m6_4_on"]
    if Counter(map(observation_key, before)) != Counter(map(observation_key, after)):
        raise ValueError(f"Different numeric observation multisets for {pmcid}")

    claims = reference["claims"]
    if not claims:
        return len(before), None
    before = scoring.scoped_claims(before, reference["regions"])
    after = scoring.scoped_claims(after, reference["regions"])
    if len({observation_key(record) for record in before}) != len(before):
        raise ValueError(f"Ambiguous in-scope observation keys for {pmcid}")
    for arm, predictions in (("m3b", before), ("m6_4_on", after)):
        if scoring.claim_score(predictions, claims) != archived_scores[arm]["claims"]:
            raise ValueError(f"Frozen claim scores disagree for {pmcid} {arm}")

    retained = [record for record in after if not abstained(record)]
    retained_keys = {observation_key(record) for record in retained}
    before_retained = [record for record in before if observation_key(record) in retained_keys]
    before_all_correct = correct_keys(before, claims)
    before_correct = correct_keys(before_retained, claims)
    after_correct = correct_keys(retained, claims)
    return len(outputs["m3b"]), {
        "pmcid": pmcid,
        "emitted": len(after),
        "retained": len(retained),
        "abstained": len(after) - len(retained),
        "m3b_correct_all": len(before_all_correct),
        "m3b_correct_retained": len(before_correct),
        "m6_4_correct_retained": len(after_correct),
        "wrong_to_right": len(after_correct - before_correct),
        "right_to_wrong": len(before_correct - after_correct),
    }


def pooled_precision_lift(papers):
    """Percentage-point difference at each arm's observed operating point."""
    return 100 * (
        sum(row["m6_4_correct_retained"] for row in papers) / sum(row["retained"] for row in papers)
        - sum(row["m3b_correct_all"] for row in papers) / sum(row["emitted"] for row in papers)
    )


def retained_bootstrap(papers):
    """Resample paired paper clusters and recompute the pooled retained contrast."""
    rng = Random(BOOTSTRAP_SEED)
    contrasts = []
    for _ in range(BOOTSTRAP_DRAWS):
        sample = [papers[rng.randrange(len(papers))] for _ in papers]
        denominator = sum(row["retained"] for row in sample)
        if denominator:
            difference = sum(row["m6_4_correct_retained"] - row["m3b_correct_retained"] for row in sample)
            contrasts.append(100 * difference / denominator)
    contrasts.sort()
    return {
        "draws": BOOTSTRAP_DRAWS,
        "seed": BOOTSTRAP_SEED,
        "paper_order": "ascending PMCID",
        "draws_without_retained_claims": BOOTSTRAP_DRAWS - len(contrasts),
        "percentile_95_ci_pp": [contrasts[int(p * len(contrasts))] for p in (0.025, 0.975)],
    }


def main():
    seal = read_json(ARCHIVE / "freeze.json")["inputs"]
    for key, path in (("manifest", COHORT / "manifest.json"), ("gold", COHORT / "gold.json"), ("scorer", SCORER)):
        with path.open("rb") as source:
            if file_digest(source, "sha256").hexdigest() != seal[key]:
                raise ValueError(f"Frozen {key} digest mismatch")

    manifest = read_json(COHORT / "manifest.json")["papers"]
    reference = read_json(COHORT / "gold.json")
    archived_scores = read_json(ARCHIVE / "metrics.json")["per_paper"]
    all_emitted = 0
    papers = []
    for pmcid in sorted(row["pmcid"] for row in manifest):
        emitted, comparison = compare_paper(pmcid, reference[pmcid], archived_scores[pmcid])
        all_emitted += emitted
        if comparison is not None:
            papers.append(comparison)

    totals = {field: sum(row[field] for row in papers) for field in papers[0] if field != "pmcid"}
    retained_difference = totals["m6_4_correct_retained"] - totals["m3b_correct_retained"]
    most_abstentions = max(papers, key=lambda row: row["abstained"])
    report = {
        "papers_with_numeric_multiset_parity": len(manifest),
        "all_emitted_per_arm": all_emitted,
        "claim_scored_papers": len(papers),
        "papers_with_all_in_scope_observations_abstained": [
            row["pmcid"] for row in papers if row["abstained"] and row["retained"] == 0
        ],
        "largest_abstention_share": most_abstentions["abstained"] / totals["abstained"],
        "largest_abstention_paper": most_abstentions["pmcid"],
        "in_scope_totals": totals,
        "pooled_precision_lift_pp": pooled_precision_lift(papers),
        "pooled_precision_lift_pp_leaving_out_each_paper": {
            row["pmcid"]: pooled_precision_lift([other for other in papers if other is not row]) for row in papers
        },
        "retained_precision_lift_pp": 100 * retained_difference / totals["retained"],
        "retained_precision_lift_bootstrap": retained_bootstrap(papers),
        "per_paper": papers,
    }
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
