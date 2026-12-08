"""Automated scaling and complexity guardrail tests to prevent O(N^2)/O(N^3) bottlenecks."""

from __future__ import annotations

import math
import os
import random
import time

from benchmarks.perf_guard import macos_rss_pair, run_bottleneck_self_check
from superextract.eval.metrics import (
    _hungarian_dense,
    _max_weight_matching,
    exact_levenshtein_cer,
    normalized_edit_similarity,
    table_teds,
)

_CI_SCALE = 2.0 if os.environ.get("CI") else 1.0


def test_macos_paired_rss_checks_both_limits() -> None:
    assert macos_rss_pair(241.0, 256.0)["passed"]
    assert not macos_rss_pair(240.9, 256.0)["passed"]
    assert not macos_rss_pair(250.0, 256.1)["passed"]
    assert macos_rss_pair(188.86, 178.45)["passed"]


def test_large_text_metrics_stay_linear_and_accurate() -> None:
    # Short strings preserve exact SequenceMatcher identity
    s1 = "Thermal conductivity reached 12.5 W/mK at 300 K across epitaxial SiC."
    s2 = "Thermal conductivity reached 12.4 W/mK at 300 K across epitaxial SiC!"
    assert normalized_edit_similarity(s1, s1) == 1.0
    assert 0.90 < normalized_edit_similarity(s1, s2) < 1.0

    # Long 220k-char documents (comparable to 60+ page review articles) must stay sub-1.5s
    rng = random.Random(7)
    vocab = ["graphene", "copper", "substrate", "methane", "conductivity", "thermal", "mobility", "annealing"]
    words_ref = [rng.choice(vocab) for _ in range(25_000)]
    words_pred = list(words_ref)
    for i in range(0, len(words_pred), 20):
        words_pred[i] = "changed"
    ref_220k = " ".join(words_ref)
    pred_220k = " ".join(words_pred)

    t0 = time.perf_counter()
    sim = normalized_edit_similarity(pred_220k, ref_220k)
    dt_sim = time.perf_counter() - t0
    assert dt_sim < 1.5 * _CI_SCALE
    assert 0.80 < sim < 0.99

    t1 = time.perf_counter()
    cer = exact_levenshtein_cer(pred_220k, ref_220k)
    dt_cer = time.perf_counter() - t1
    assert dt_cer < 1.5 * _CI_SCALE
    assert 0.01 < cer < 0.25


def test_sparse_hungarian_matches_dense_and_scales() -> None:
    rng = random.Random(123)
    # Compare exact total weight against dense Kuhn-Munkres on 50x45 sparse graphs > 32 cutoff
    mat = [[0.0] * 45 for _ in range(50)]
    for i in range(50):
        for j in range(45):
            if (i // 5) == (j // 5) and rng.random() < 0.7:
                mat[i][j] = round(rng.uniform(0.1, 1.0), 4)

    fast_matches = _max_weight_matching(mat)
    dense_matches = _hungarian_dense(mat)
    fast_total = sum(mat[i][j] for i, j in fast_matches)
    dense_total = sum(mat[i][j] for i, j in dense_matches)
    assert math.isclose(fast_total, dense_total, rel_tol=1e-9, abs_tol=1e-9)

    # Disconnected asymmetric component sanity check
    mat2 = [[0.0] * 40 for _ in range(40)]
    for b in range(8):
        for i in range(b * 5, b * 5 + 5):
            for j in range(b * 5, b * 5 + 4):
                mat2[i][j] = 0.5 + 0.05 * ((i + j) % 5)
    assert math.isclose(
        sum(mat2[i][j] for i, j in _max_weight_matching(mat2)),
        sum(mat2[i][j] for i, j in _hungarian_dense(mat2)),
        rel_tol=1e-9,
        abs_tol=1e-9,
    )

    # 800x800 sparse unit-bucket matrix must run in well under 0.5s
    mat800 = [[0.0] * 800 for _ in range(800)]
    for b in range(40):
        for i in range(b * 20, b * 20 + 20):
            for j in range(b * 20, b * 20 + 20):
                mat800[i][j] = 1.0 if i == j else 0.2
    t0 = time.perf_counter()
    m800 = _max_weight_matching(mat800)
    dt = time.perf_counter() - t0
    assert dt < 0.5 * _CI_SCALE
    assert sum(mat800[i][j] for i, j in m800) == 800.0


def test_large_review_table_teds_fast() -> None:
    tbl_a = [["Material", "Method", "Notes", "Value", "Unit", "Temp"]]
    tbl_b = [list(tbl_a[0])]
    for r in range(1, 45):
        note = f"CVD graphene growth on copper foil batch {r} with plasma cleaning and nitrogen anneal cycle"
        tbl_a.append([f"Sample-{r}", f"CVD-{r}", note, f"{100 + r}", "W/mK", "300 K"])
        tbl_b.append([f"Sample-{r}", f"CVD-{r}", note + " verified", f"{100 + r}", "W/mK", "300 K"])
    t0 = time.perf_counter()
    score = table_teds(tbl_a, tbl_b)
    dt = time.perf_counter() - t0
    assert dt < 1.0 * _CI_SCALE
    assert score > 0.85


def test_multipage_pipeline_and_perf_guard_self_check() -> None:
    report = run_bottleneck_self_check()
    if os.environ.get("CI"):
        # Allow 2x wall-clock headroom on shared GitHub Actions runners (esp. Python 3.10).
        assert all(c["elapsed_s"] <= c["budget_s"] * 2.0 for c in report["checks"]), report
    else:
        assert report["all_passed"] is True, report
    assert len(report["checks"]) == 9
    names = {c["name"] for c in report["checks"]}
    assert {
        "visibility_grid_50row_table_plus_plots",
        "factor_decoder_and_pv_consistency_500_meas",
        "cmap_decrypt_50_gids",
    } <= names
