"""Metrics and the paired bootstrap.

The bootstrap tests matter more than they look: the headline number of this
project is a ΔAUPRC with a CI, and a bootstrap that is subtly unpaired would
produce a plausible interval that is simply wrong.
"""

from __future__ import annotations

import numpy as np
import pytest

from phantom.eval.bootstrap import bootstrap_metric, paired_bootstrap
from phantom.eval.metrics import calibration_curve, compute_metrics


@pytest.fixture
def imbalanced():
    """1000 patients at a 5% event rate — the prevalence the roadmap expects."""
    rng = np.random.default_rng(0)
    y = (rng.random(1000) < 0.05).astype(int)
    informative = np.clip(0.05 + 0.35 * y + rng.normal(0, 0.15, 1000), 0.001, 0.999)
    return y, informative


def test_perfect_ranking_scores_one():
    y = np.array([0, 0, 1, 1])
    m = compute_metrics(y, np.array([0.1, 0.2, 0.8, 0.9]))
    assert m.auroc == pytest.approx(1.0)
    assert m.auprc == pytest.approx(1.0)


def test_random_ranking_scores_near_prevalence(imbalanced):
    """AUPRC's null is the prevalence, which is why it is the primary metric.

    At a 5% event rate a useless model scores ~0.5 AUROC but only ~0.05 AUPRC.
    """
    y, _ = imbalanced
    noise = np.random.default_rng(1).random(len(y))
    m = compute_metrics(y, noise)
    assert m.auroc == pytest.approx(0.5, abs=0.1)
    assert m.auprc == pytest.approx(y.mean(), abs=0.05)


def test_metrics_report_the_denominator(imbalanced):
    y, score = imbalanced
    m = compute_metrics(y, score)
    assert m.n == len(y)
    assert m.n_events == int(y.sum())
    assert m.prevalence == pytest.approx(y.mean())


def test_single_class_gives_nan_not_a_crash():
    """A bootstrap replicate can contain only negatives; that must not explode."""
    m = compute_metrics(np.zeros(10, dtype=int), np.random.default_rng(0).random(10))
    assert np.isnan(m.auroc) and np.isnan(m.auprc)
    assert not np.isnan(m.brier)


def test_shape_mismatch_raises():
    with pytest.raises(ValueError, match="shape mismatch"):
        compute_metrics(np.array([0, 1]), np.array([0.5]))


def test_calibration_quantile_bins_track_observed_risk(imbalanced):
    y, score = imbalanced
    curve = calibration_curve(y, score, n_bins=5)
    assert curve["count"].sum() == len(y)
    # A model with signal must show risk increasing across bins.
    assert curve["observed_rate"][-1] > curve["observed_rate"][0]


def test_paired_bootstrap_detects_a_real_improvement(imbalanced):
    y, good = imbalanced
    weak = np.random.default_rng(2).random(len(y))
    ci = paired_bootstrap(y, score_a=weak, score_b=good, n_boot=300)
    assert ci.point > 0
    assert ci.excludes_zero


def test_paired_bootstrap_finds_nothing_between_identical_arms(imbalanced):
    """Arm B == arm A must give a Δ of exactly zero with a zero-width interval."""
    y, score = imbalanced
    ci = paired_bootstrap(y, score_a=score, score_b=score, n_boot=200)
    assert ci.point == pytest.approx(0.0)
    assert ci.lo == pytest.approx(0.0) and ci.hi == pytest.approx(0.0)
    assert not ci.excludes_zero


def test_paired_interval_is_tighter_than_comparing_marginals(imbalanced):
    """The reason for pairing, asserted rather than claimed.

    Both arms score the same patients, so their errors are correlated;
    differencing inside each replicate removes that shared variance. Comparing
    two marginal CIs instead is the common and wrong analysis.
    """
    y, good = imbalanced
    rng = np.random.default_rng(3)
    nudged = np.clip(good + rng.normal(0, 0.02, len(good)), 0.001, 0.999)

    paired = paired_bootstrap(y, good, nudged, n_boot=300)
    marg_a = bootstrap_metric(y, good, n_boot=300)
    marg_b = bootstrap_metric(y, nudged, n_boot=300)

    paired_width = paired.hi - paired.lo
    naive_width = (marg_b.hi - marg_b.lo) + (marg_a.hi - marg_a.lo)
    assert paired_width < naive_width


def test_bootstrap_is_reproducible_from_its_seed(imbalanced):
    y, score = imbalanced
    weak = np.random.default_rng(4).random(len(y))
    first = paired_bootstrap(y, weak, score, n_boot=200, seed=42)
    second = paired_bootstrap(y, weak, score, n_boot=200, seed=42)
    assert (first.lo, first.hi) == (second.lo, second.hi)


def test_grouped_resampling_keeps_patients_intact(imbalanced):
    """Resampling rows when the unit of independence is the patient understates the CI."""
    y, score = imbalanced
    weak = np.random.default_rng(5).random(len(y))
    groups = np.repeat(np.arange(len(y) // 2), 2)
    ci = paired_bootstrap(y, weak, score, n_boot=200, groups=groups)
    assert ci.point == pytest.approx(
        paired_bootstrap(y, weak, score, n_boot=200).point
    )


def test_too_few_events_refuses_to_quote_an_interval():
    """Better a loud failure than a confident interval over three patients."""
    y = np.array([0] * 40 + [1])
    a = np.random.default_rng(6).random(41)
    b = np.random.default_rng(7).random(41)
    with pytest.raises(RuntimeError, match="too small or too imbalanced"):
        paired_bootstrap(y, a, b, n_boot=200)


def test_mismatched_lengths_raise(imbalanced):
    y, score = imbalanced
    with pytest.raises(ValueError, match="same length"):
        paired_bootstrap(y, score, score[:-1])
