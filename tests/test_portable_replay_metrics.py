"""Regression checks for the public replay: never mutate the frozen scorer."""
from pathlib import Path
import subprocess
import sys

import pytest

import reproduce_paper as driver


@pytest.fixture
def scoring(monkeypatch):
    monkeypatch.syspath_prepend(str(driver.ROOT / "benchmarks/v9_unseen"))
    import score
    return score


GOLD = {"value": 2.0, "unit": "K", "page": 1, "bbox": [10, 10, 18, 18],
        "entity": "A", "property": "temperature", "header": ["temperature"]}
BASE = {"value": 2.0, "unit": "K", "page": 1, "bbox": [10, 10, 18, 18],
        "entity": "A", "property_name": "temperature"}


def run_case(scoring, *predictions):
    claims = driver._score_claims(scoring, list(predictions), [GOLD])
    return claims, driver._pooled_claim_summary([claims])


def test_correct_abstention_not_in_retained_precision(scoring):
    claims, summary = run_case(scoring, {**BASE, "review_flags": ["scope_binding_abstained"]},
                                {**BASE, "value": 3.0})
    assert claims["correct"] == 1 and claims["abstained_correct"] == 1
    assert summary["coverage"] == 0.5 and summary["retained"] == 1
    assert summary["selective_precision"] == summary["retained_reference_recall"] == 0.0


def test_retained_duplicate_rematched_one_to_one(scoring):
    claims, summary = run_case(scoring, {**BASE, "binding": {"unresolved_fields": ["entity"]}}, BASE)
    assert claims["correct"] == claims["abstained_correct"] == 1
    assert summary["retained_correct"] == summary["retained"] == 1
    assert summary["selective_precision"] == summary["retained_reference_recall"] == 1.0
    _, duplicates = run_case(scoring, BASE, BASE)
    assert duplicates["retained_correct"] == 1 and duplicates["selective_precision"] == 0.5


def test_zero_retention_and_zero_emissions(scoring):
    _, none_kept = run_case(scoring, {**BASE, "review_flags": ["scope_binding_abstained"]})
    assert none_kept["selective_precision"] is None
    assert none_kept["coverage"] == none_kept["retained_reference_recall"] == 0.0
    _, none_emitted = run_case(scoring)
    assert none_emitted["coverage"] is None and none_emitted["retained_reference_recall"] == 0.0
    assert driver._pooled_claim_summary([])["retained_reference_recall"] is None


def test_no_arguments_prints_guide_without_claiming_verification(tmp_path):
    run = subprocess.run([sys.executable, str(Path(driver.__file__).resolve())], cwd=tmp_path,
                         capture_output=True, text=True, check=True)
    assert "--suite pub_eval" in " ".join(run.stdout.split())
    assert "no checks are run" in run.stdout
    assert "Reproducibility run complete" not in run.stdout
    assert not list(tmp_path.iterdir())


def test_explicit_archive_verify_fails_if_missing_or_changed(tmp_path, monkeypatch):
    missing = tmp_path / "addendum.json"
    monkeypatch.setattr(driver, "V8_ADDENDUM", missing)
    with pytest.raises(SystemExit, match="original v8 audit inputs"):
        driver.verify_locked_hashes()
    missing.write_text("{}")
    with pytest.raises(SystemExit, match="SHA-256 mismatch"):
        driver.verify_locked_hashes()
