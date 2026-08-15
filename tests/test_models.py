"""Arm A baseline. Preprocessing discipline, mostly.

The model choice is close to irrelevant here -- LightGBM and a regularized
logistic regression will land within noise of each other, and that is the
point of having both. What is not irrelevant is *where the preprocessing is
fitted*. An imputer or a scaler is a model: fit it on everything and every
evaluation row has already influenced the transform applied to it, which is
split leakage wearing a preprocessing costume.

So these tests mostly poke at the seam between fit and transform.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from phantom.models.baseline import (
    HeldOutAccessError,
    build_pipeline,
    fit_arm,
    prepare_arm_matrices,
    score_arm,
)


@pytest.fixture
def features() -> pd.DataFrame:
    """Ten admissions. Train medians differ sharply from val values on purpose."""
    return pd.DataFrame(
        {
            "hadm_id": list(range(101, 111)),
            # train rows (first 6) have median 1.0; val rows are 100 or missing
            "lab_creatinine_last": [1.0, 1.0, 1.0, 1.0, 9.0, 1.0, 100.0, np.nan, 100.0, 100.0],
            "triage_heartrate": [80.0, 82.0, 78.0, 90.0, 88.0, 84.0, 70.0, 72.0, np.nan, 74.0],
            "gender": ["F", "M", "F", "M", "F", "M", "F", "M", "F", "M"],
            "insurance": ["Medicare"] * 6 + ["Medicare", "Medicare", "Medicare", "Rare Plan"],
            "cmb_diabetes": [0, 1, 0, 1, 0, 1, 0, 1, 0, 1],
        }
    )


@pytest.fixture
def cohort() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "hadm_id": list(range(101, 111)),
            "subject_id": list(range(1, 11)),
            "label": [0, 1, 0, 1, 0, 0, 0, 1, 0, 0],
            "split": ["train"] * 6 + ["val"] * 2 + ["test"] * 2,
        }
    )


# --- the split boundary ---------------------------------------------------


def test_prepare_returns_only_the_requested_splits(features, cohort):
    mats = prepare_arm_matrices(features, cohort, splits=("train", "val"))
    assert set(mats) == {"train", "val"}
    assert len(mats["train"].X) == 6
    assert len(mats["val"].X) == 2


def test_asking_for_test_without_opting_in_raises(features, cohort):
    """CLAUDE.md: the test set is touched once, and not during development.

    Making that a runtime error rather than a convention means an accidental
    `--split test` fails instead of quietly burning the one evaluation.
    """
    with pytest.raises(HeldOutAccessError, match="test"):
        prepare_arm_matrices(features, cohort, splits=("train", "test"))


def test_test_split_is_reachable_only_through_an_explicit_flag(features, cohort):
    mats = prepare_arm_matrices(features, cohort, splits=("train", "test"), allow_test=True)
    assert set(mats) == {"train", "test"}


def test_identifiers_and_label_are_not_features(features, cohort):
    mats = prepare_arm_matrices(features, cohort, splits=("train",))
    assert "hadm_id" not in mats["train"].X.columns
    assert "subject_id" not in mats["train"].X.columns
    assert "label" not in mats["train"].X.columns


def test_rows_align_with_their_labels(features, cohort):
    mats = prepare_arm_matrices(features, cohort, splits=("train", "val"))
    assert list(mats["val"].hadm_id) == [107, 108]
    assert list(mats["val"].y) == [0, 1]


# --- fit on train only ----------------------------------------------------


def test_imputation_uses_the_training_median_not_the_evaluation_median(features, cohort):
    """The sharpest available test of fit/transform discipline.

    Train `lab_creatinine_last` has median 1.0. The val rows are 100.0 and
    missing. If the imputer were fitted on all the data, or refitted on val,
    the missing value would be filled with something near 100.
    """
    mats = prepare_arm_matrices(features, cohort, splits=("train", "val"))
    pipeline = build_pipeline("logistic", seed=0)
    pipeline.fit(mats["train"].X, mats["train"].y)

    pre = pipeline.named_steps["prepare"]
    imputed = pd.DataFrame(
        pre.transform(mats["val"].X),
        columns=pre.get_feature_names_out(),
    )
    col = [c for c in imputed.columns if c.endswith("lab_creatinine_last")][0]

    # Standardized against train statistics: the filled row lands at the train
    # median, which after scaling is close to zero, not out with the 100s.
    filled = imputed.loc[1, col]
    observed = imputed.loc[0, col]
    assert abs(filled) < abs(observed), (
        "the missing val value was not filled from the training distribution"
    )


def test_scaler_is_fitted_on_train_only(features, cohort):
    """Train and val have very different means. A scaler fitted on train must
    leave val off-centre -- if val comes out centred, it was fitted on val."""
    mats = prepare_arm_matrices(features, cohort, splits=("train", "val"))
    pipeline = build_pipeline("logistic", seed=0)
    pipeline.fit(mats["train"].X, mats["train"].y)
    pre = pipeline.named_steps["prepare"]

    val = pd.DataFrame(pre.transform(mats["val"].X), columns=pre.get_feature_names_out())
    col = [c for c in val.columns if c.endswith("lab_creatinine_last")][0]
    assert abs(val[col].mean()) > 0.5


def test_unseen_category_in_evaluation_does_not_crash(features, cohort):
    """`Rare Plan` appears only in test. One-hot must ignore it, not explode."""
    mats = prepare_arm_matrices(features, cohort, splits=("train", "test"), allow_test=True)
    model = fit_arm(mats["train"], kind="logistic", seed=0)
    scores = score_arm(model, mats["test"])
    assert len(scores) == 2
    assert np.isfinite(scores).all()


def test_transformed_column_space_is_identical_across_splits(features, cohort):
    """If train and val disagree on width, something is being fitted twice."""
    mats = prepare_arm_matrices(features, cohort, splits=("train", "val"))
    pipeline = build_pipeline("lightgbm", seed=0)
    pipeline.fit(mats["train"].X, mats["train"].y)
    pre = pipeline.named_steps["prepare"]
    assert pre.transform(mats["train"].X).shape[1] == pre.transform(mats["val"].X).shape[1]


# --- models behave -------------------------------------------------------


@pytest.mark.parametrize("kind", ["lightgbm", "logistic"])
def test_scores_are_probabilities(features, cohort, kind):
    mats = prepare_arm_matrices(features, cohort, splits=("train", "val"))
    model = fit_arm(mats["train"], kind=kind, seed=0)
    scores = score_arm(model, mats["val"])
    assert scores.shape == (2,)
    assert ((scores >= 0) & (scores <= 1)).all()


@pytest.mark.parametrize("kind", ["lightgbm", "logistic"])
def test_fitting_is_deterministic_given_a_seed(features, cohort, kind):
    """Every number in this project has to survive being recomputed."""
    mats = prepare_arm_matrices(features, cohort, splits=("train", "val"))
    a = score_arm(fit_arm(mats["train"], kind=kind, seed=11), mats["val"])
    b = score_arm(fit_arm(mats["train"], kind=kind, seed=11), mats["val"])
    np.testing.assert_array_equal(a, b)


def test_unknown_model_kind_is_rejected():
    with pytest.raises(ValueError, match="unknown model"):
        build_pipeline("random forest of my dreams", seed=0)
