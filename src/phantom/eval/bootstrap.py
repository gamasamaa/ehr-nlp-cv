"""Paired bootstrap for arm comparison — roadmap §7.

The comparison that matters is ΔAUPRC of one arm over another, with a 95% CI.
It must be **paired**: resample test patients once, recompute *both* arms'
metrics on that same resample, and take the difference.

Comparing two marginal CIs and checking whether they overlap is a common and
wrong analysis — it is badly underpowered, because the two arms score the same
patients and their errors are strongly correlated. Pairing removes that shared
variance and the CI tightens accordingly.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from phantom.eval.metrics import compute_metrics

#: Fraction of replicates that must contain both classes for an interval to be
#: quotable. Not 0.5: with a single positive in the test set, ~63% of ordinary
#: resamples still contain it (1 - 1/e), so a majority rule would happily quote
#: a CI computed from one patient. Ten percent degenerate is already a warning.
MIN_USABLE_FRACTION = 0.9


@dataclass(frozen=True)
class Interval:
    point: float
    lo: float
    hi: float
    level: float = 0.95

    @property
    def excludes_zero(self) -> bool:
        return (self.lo > 0) or (self.hi < 0)

    def __str__(self) -> str:
        return f"{self.point:+.4f} [{self.lo:+.4f}, {self.hi:+.4f}] ({self.level:.0%} CI)"


def _resample_indices(n: int, rng: np.random.Generator, groups: np.ndarray | None) -> np.ndarray:
    """Row indices for one bootstrap replicate.

    When `groups` is given (patient ids), resample *groups* and take all their
    rows. With one admission per patient this is the same thing, but the cohort
    definition is a config value and could change; resampling rows when the
    unit of independence is the patient would understate the CI.
    """
    if groups is None:
        return rng.integers(0, n, size=n)
    unique = np.unique(groups)
    picked = rng.choice(unique, size=len(unique), replace=True)
    order = np.argsort(groups, kind="stable")
    sorted_groups = groups[order]
    starts = np.searchsorted(sorted_groups, picked, side="left")
    ends = np.searchsorted(sorted_groups, picked, side="right")
    return np.concatenate([order[s:e] for s, e in zip(starts, ends, strict=True)])


def paired_bootstrap(
    y_true: np.ndarray,
    score_a: np.ndarray,
    score_b: np.ndarray,
    metric: str = "auprc",
    n_boot: int = 2000,
    level: float = 0.95,
    seed: int = 20260813,
    groups: np.ndarray | None = None,
) -> Interval:
    """CI for `metric(B) - metric(A)` over the same resampled patients.

    Positive means arm B is better. Uses the percentile interval, which is the
    honest default here: BCa's bias correction is unstable when a replicate can
    contain very few events, which happens routinely at this prevalence.
    """
    y_true = np.asarray(y_true).astype(int)
    score_a = np.asarray(score_a, dtype=float)
    score_b = np.asarray(score_b, dtype=float)
    if not (len(y_true) == len(score_a) == len(score_b)):
        raise ValueError("y_true, score_a and score_b must be the same length")

    rng = np.random.default_rng(seed)
    point = getattr(compute_metrics(y_true, score_b), metric) - getattr(
        compute_metrics(y_true, score_a), metric
    )

    deltas = np.empty(n_boot)
    deltas.fill(np.nan)
    for i in range(n_boot):
        idx = _resample_indices(len(y_true), rng, groups)
        yt = y_true[idx]
        if yt.sum() == 0 or yt.sum() == len(yt):
            continue  # a replicate with one class has no AUPRC to speak of
        deltas[i] = getattr(compute_metrics(yt, score_b[idx]), metric) - getattr(
            compute_metrics(yt, score_a[idx]), metric
        )

    usable = deltas[~np.isnan(deltas)]
    if len(usable) < MIN_USABLE_FRACTION * n_boot:
        raise RuntimeError(
            f"only {len(usable)}/{n_boot} bootstrap replicates contained both classes. "
            "The test set is too small or too imbalanced for this comparison to mean "
            "anything — report it as such rather than quoting the interval."
        )

    alpha = (1 - level) / 2
    lo, hi = np.quantile(usable, [alpha, 1 - alpha])
    return Interval(point=float(point), lo=float(lo), hi=float(hi), level=level)


def bootstrap_metric(
    y_true: np.ndarray,
    y_score: np.ndarray,
    metric: str = "auprc",
    n_boot: int = 2000,
    level: float = 0.95,
    seed: int = 20260813,
    groups: np.ndarray | None = None,
) -> Interval:
    """Marginal CI for a single arm. For reporting, never for comparing arms."""
    y_true = np.asarray(y_true).astype(int)
    y_score = np.asarray(y_score, dtype=float)
    rng = np.random.default_rng(seed)

    point = getattr(compute_metrics(y_true, y_score), metric)
    values = []
    for _ in range(n_boot):
        idx = _resample_indices(len(y_true), rng, groups)
        yt = y_true[idx]
        if yt.sum() == 0 or yt.sum() == len(yt):
            continue
        values.append(getattr(compute_metrics(yt, y_score[idx]), metric))

    if len(values) < MIN_USABLE_FRACTION * n_boot:
        raise RuntimeError("too few usable bootstrap replicates; see paired_bootstrap")

    alpha = (1 - level) / 2
    lo, hi = np.quantile(values, [alpha, 1 - alpha])
    return Interval(point=float(point), lo=float(lo), hi=float(hi), level=level)
