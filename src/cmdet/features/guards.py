"""Leakage guards — roadmap §5.

Every trap in that table produces a beautiful AUROC that means nothing. These
assertions are how the pipeline fails *loudly* instead.

Call `assert_before_landmark` in every feature builder. It costs microseconds
and it is the difference between a defensible result and a retracted one.
"""

from __future__ import annotations

import pandas as pd

#: Tables that must never be read for features. `chartevents` is ICU-only in
#: MIMIC-IV, so a patient having rows in it *is* the outcome. Discharge
#: summaries are written at discharge and contain the outcome verbatim.
FORBIDDEN_SOURCES = frozenset(
    {
        "chartevents",
        "discharge",
        "outputevents",
        "inputevents",
        "procedureevents",
        "datetimeevents",
        "ingredientevents",
        "icustays",  # legitimate for labels; never for features
    }
)


class LeakageError(AssertionError):
    """Raised when a feature source could not have been known at the landmark."""


def assert_before_landmark(
    df: pd.DataFrame,
    time_col: str,
    landmark_col: str = "admittime",
    *,
    source: str = "<unnamed>",
    inclusive: bool = True,
) -> pd.DataFrame:
    """Assert every row's source timestamp is at or before its landmark.

    Returns `df` unchanged so it can be dropped into a method chain.
    """
    if df.empty:
        return df
    if time_col not in df or landmark_col not in df:
        raise KeyError(f"{source}: expected columns {time_col!r} and {landmark_col!r}")

    times = pd.to_datetime(df[time_col])
    landmarks = pd.to_datetime(df[landmark_col])
    violating = (times > landmarks) if inclusive else (times >= landmarks)
    violating &= times.notna() & landmarks.notna()

    if violating.any():
        n = int(violating.sum())
        worst = (times[violating] - landmarks[violating]).max()
        raise LeakageError(
            f"{source}: {n} of {len(df)} rows have {time_col} after {landmark_col} "
            f"(worst offender +{worst}). Post-landmark data is leakage — filter it "
            "at the source, do not drop it here."
        )
    return df


def assert_source_allowed(source: str) -> None:
    """Refuse to build features from a table that encodes the outcome."""
    table = source.split("/")[-1].split(".")[0]
    if table in FORBIDDEN_SOURCES:
        raise LeakageError(
            f"{table!r} must not be used for features (roadmap §5). "
            "ICU event tables are ICU-only — their presence is the outcome. "
            "Use MIMIC-IV-ED vitals and pre-admission labs instead."
        )


def clip_to_window(
    df: pd.DataFrame,
    time_col: str,
    start: pd.Series | pd.Timestamp,
    end: pd.Series | pd.Timestamp,
) -> pd.DataFrame:
    """Keep rows with `start <= time_col <= end`. The filter, not the assertion.

    Guards catch mistakes; this is how you avoid making them. Filter at the
    source with this, then assert with `assert_before_landmark`.
    """
    times = pd.to_datetime(df[time_col])
    return df[(times >= start) & (times <= end)]
