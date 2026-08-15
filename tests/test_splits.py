"""Split assignment. The patient-overlap check is the point of this file."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from phantom.cohort.splits import (
    SPLIT_NAMES,
    assert_no_patient_overlap,
    assign_splits,
    split_summary,
)


@pytest.fixture
def big_cohort() -> pd.DataFrame:
    rng = np.random.default_rng(0)
    n = 400
    return pd.DataFrame(
        {
            "subject_id": np.arange(n),
            "hadm_id": np.arange(1000, 1000 + n),
            "label": (rng.random(n) < 0.06).astype(int),
            "anchor_year_group": rng.choice(
                ["2008 - 2010", "2011 - 2013", "2014 - 2016", "2017 - 2019"], n
            ),
        }
    )


def test_every_row_gets_a_split(big_cohort):
    splits = assign_splits(big_cohort)
    assert splits.notna().all()
    assert set(splits.unique()) == set(SPLIT_NAMES)


def test_fractions_are_respected(big_cohort):
    splits = assign_splits(big_cohort, fractions=(0.6, 0.2, 0.2))
    shares = splits.value_counts(normalize=True)
    assert shares["train"] == pytest.approx(0.6, abs=0.03)
    assert shares["val"] == pytest.approx(0.2, abs=0.03)
    assert shares["test"] == pytest.approx(0.2, abs=0.03)


def test_no_patient_spans_two_splits(big_cohort):
    """The quietest leak in the project: the same patient in train and test."""
    repeated = pd.concat([big_cohort, big_cohort], ignore_index=True)
    repeated["split"] = assign_splits(repeated)
    assert_no_patient_overlap(repeated)


def test_overlap_assertion_actually_fires():
    leaky = pd.DataFrame({"subject_id": [1, 1], "label": [0, 1], "split": ["train", "test"]})
    with pytest.raises(AssertionError, match="more than one split"):
        assert_no_patient_overlap(leaky)


def test_splits_are_reproducible_from_the_seed(big_cohort):
    """The split is frozen to disk; regenerating it must not move patients."""
    a = assign_splits(big_cohort, seed=7)
    b = assign_splits(big_cohort, seed=7)
    assert a.equals(b)
    assert not a.equals(assign_splits(big_cohort, seed=8))


def test_stratification_spreads_the_rare_class(big_cohort):
    splits = assign_splits(big_cohort, stratify_on="label")
    rates = big_cohort.assign(split=splits).groupby("split")["label"].mean()
    assert rates.max() - rates.min() < 0.05


def test_temporal_split_puts_the_recent_years_in_test(big_cohort):
    """A temporal test set is the stronger generalisation claim (roadmap §7)."""
    splits = assign_splits(big_cohort, strategy="temporal")
    grouped = big_cohort.assign(split=splits).groupby("split")["anchor_year_group"]
    assert grouped.min()["test"] > grouped.max()["train"]
    assert set(splits.unique()) == set(SPLIT_NAMES)


def test_temporal_split_never_straddles_a_year_group(big_cohort):
    """Splitting an era across train and test leaks the era itself."""
    cohort = big_cohort.assign(split=assign_splits(big_cohort, strategy="temporal"))
    assert (cohort.groupby("anchor_year_group")["split"].nunique() == 1).all()


def test_temporal_split_refuses_when_there_is_too_little_spread():
    """Better a loud failure than a silently empty test set."""
    cohort = pd.DataFrame(
        {
            "subject_id": range(50),
            "label": [0] * 50,
            "anchor_year_group": ["2011 - 2013"] * 50,
        }
    )
    with pytest.raises(ValueError, match="left .* empty"):
        assign_splits(cohort, strategy="temporal")


def test_fractions_must_sum_to_one(big_cohort):
    with pytest.raises(ValueError, match="sum to 1"):
        assign_splits(big_cohort, fractions=(0.5, 0.2, 0.2))


def test_single_member_stratum_does_not_crash():
    """Routine on demo-scale data; must degrade rather than explode."""
    tiny = pd.DataFrame({"subject_id": [1, 2, 3, 4, 5], "label": [0, 0, 0, 0, 1]})
    splits = assign_splits(tiny)
    assert splits.notna().all()


def test_summary_reports_event_rate_per_split(big_cohort):
    cohort = big_cohort.assign(split=assign_splits(big_cohort))
    summary = split_summary(cohort)
    assert list(summary.index) == list(SPLIT_NAMES)
    assert summary["n"].sum() == len(cohort)
    assert (summary["event_rate"] <= 1).all()
