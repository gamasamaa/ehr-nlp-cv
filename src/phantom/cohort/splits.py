"""Train/val/test splitting — roadmap §7.

Patient-level, 60/20/20, frozen to disk. **The test set is touched once.** All
development happens on validation; that is a discipline the code can support
but not enforce, so the split lives in a file with a hash and a date rather
than being recomputed on every run.

A temporal split on `anchor_year_group` is the stronger claim and costs
nothing when the cohort spans enough years — it tests generalisation forward
in time, which is the only kind that matters for deployment. Switch
`split.strategy` in `config/cohort.yaml` once the full cohort supports it.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

SPLIT_NAMES = ("train", "val", "test")


def assign_splits(
    cohort: pd.DataFrame,
    fractions: tuple[float, float, float] = (0.6, 0.2, 0.2),
    seed: int = 20260813,
    strategy: str = "patient",
    stratify_on: str | None = "label",
) -> pd.Series:
    """Return a `split` Series aligned to `cohort`'s index."""
    if not np.isclose(sum(fractions), 1.0):
        raise ValueError(f"fractions must sum to 1, got {fractions}")
    if strategy == "temporal":
        return _temporal_split(cohort, fractions)
    if strategy != "patient":
        raise ValueError(f"unknown split strategy {strategy!r}")

    patients = cohort["subject_id"].drop_duplicates().to_numpy()
    # Stratify at the patient level on whether the patient has any event, so
    # the rare class is spread across splits rather than pooling by luck.
    strat = None
    if stratify_on and stratify_on in cohort:
        strat = cohort.groupby("subject_id")[stratify_on].max().reindex(patients).to_numpy()

    train_frac, val_frac, test_frac = fractions
    train_ids, rest_ids, *_ = _split_ids(patients, strat, test_size=val_frac + test_frac, seed=seed)
    rest_strat = None
    if strat is not None:
        lookup = dict(zip(patients, strat, strict=True))
        rest_strat = np.array([lookup[p] for p in rest_ids])
    val_ids, test_ids, *_ = _split_ids(
        rest_ids, rest_strat, test_size=test_frac / (val_frac + test_frac), seed=seed
    )

    mapping = {}
    for name, ids in zip(SPLIT_NAMES, (train_ids, val_ids, test_ids), strict=True):
        mapping.update(dict.fromkeys(ids, name))
    return cohort["subject_id"].map(mapping).rename("split")


def _split_ids(ids: np.ndarray, strat: np.ndarray | None, test_size: float, seed: int):
    # A stratum with a single member breaks sklearn's stratification, which is
    # routine on demo-scale data. Fall back rather than crash.
    if strat is not None:
        _, counts = np.unique(strat, return_counts=True)
        if counts.min() < 2:
            strat = None
    a, b = train_test_split(ids, test_size=test_size, random_state=seed, stratify=strat)
    return a, b


def _temporal_split(cohort: pd.DataFrame, fractions: tuple[float, float, float]) -> pd.Series:
    """Assign whole `anchor_year_group`s in time order. Test is the recent block.

    A year group is never split across train and test — that would leak the
    era, which is exactly what a temporal split exists to test against. Groups
    are therefore assigned by where their *midpoint* falls in the cumulative
    share, so the realised fractions only approximate the requested ones. With
    a handful of coarse groups they can be well off; that is a property of the
    data, not a bug, and it is why this raises rather than quietly returning an
    empty test set.
    """
    if "anchor_year_group" not in cohort:
        raise KeyError("temporal split needs `anchor_year_group`; is `patients` merged in?")

    sizes = cohort["anchor_year_group"].value_counts().sort_index()
    boundaries = (fractions[0], fractions[0] + fractions[1])
    total = int(sizes.sum())

    assignment: dict[object, str] = {}
    cumulative = 0
    for group, size in sizes.items():
        midpoint = (cumulative + size / 2) / total
        cumulative += size
        if midpoint < boundaries[0]:
            assignment[group] = "train"
        elif midpoint < boundaries[1]:
            assignment[group] = "val"
        else:
            assignment[group] = "test"

    split = cohort["anchor_year_group"].map(assignment).rename("split")
    missing = set(SPLIT_NAMES) - set(split.unique())
    if missing:
        raise ValueError(
            f"temporal split left {sorted(missing)} empty: the cohort spans only "
            f"{len(sizes)} year group(s) ({list(sizes.index)}). Use a patient-level "
            "split until the full release provides enough temporal spread."
        )
    return split


def split_summary(cohort: pd.DataFrame) -> pd.DataFrame:
    """Counts and event rate per split, plus a patient-overlap check."""
    summary = (
        cohort.groupby("split")
        .agg(n=("label", "size"), events=("label", "sum"), patients=("subject_id", "nunique"))
        .reindex(list(SPLIT_NAMES))
        .dropna(how="all")
    )
    summary["event_rate"] = summary["events"] / summary["n"]
    return summary


def assert_no_patient_overlap(cohort: pd.DataFrame) -> None:
    """The leak that produces a beautiful AUROC and means nothing."""
    per_patient = cohort.groupby("subject_id")["split"].nunique()
    offenders = per_patient[per_patient > 1]
    if len(offenders):
        raise AssertionError(
            f"{len(offenders)} patients appear in more than one split "
            f"(e.g. {list(offenders.index[:5])}). Splits must be patient-level."
        )
