"""Outcome derivation. Isolated and testable, on purpose.

The outcome (roadmap §3) is binary. An admission is positive if **either**
happens within `horizon_hours` of the landmark:

- transfer to an ICU (`icustays.intime`), or
- in-hospital death (`admissions.deathtime`).

Two conventions, both stated rather than hidden:

**Window is half-open at the landmark, closed at the horizon:**
`(landmark, landmark + horizon]`. Open at the landmark because an ICU stay
starting *at* admission is a direct ICU admission — an excluded patient, not a
deteriorating one (see `cohort.build`). Closed at the horizon because "within
48 hours" in a clinical protocol includes hour 48; the alternative is an
arbitrary tie-break at a boundary that real data lands on constantly, since
MIMIC timestamps are minute-resolution.

**Discharge alive before the horizon closes is a negative.** This is the
standard convention. It is not censoring-free: a patient discharged at hour 40
had only 40 hours of observation. Stated in the README as a limitation.

This module never reads a file. It takes frames and returns a frame, so its
edge cases can be hand-constructed in a test rather than hunted for in data.
"""

from __future__ import annotations

import pandas as pd

LABEL_COLUMNS = ["label", "event_type", "event_time", "hours_to_event"]


def _first_event_after(
    events: pd.DataFrame,
    landmark: pd.Series,
    time_col: str,
    key: str,
) -> pd.Series:
    """Earliest `time_col` strictly after each key's landmark. NaT if none.

    Returned indexed by `key`, aligned to `landmark`'s index by the caller.
    """
    if events.empty:
        return pd.Series(pd.NaT, index=landmark.index, dtype="datetime64[ns]")

    ev = events[[key, time_col]].dropna(subset=[time_col]).copy()
    # `map`, not `merge`: `landmark` is indexed by `key`, and merging a frame
    # that also carries a `key` column makes pandas refuse the join as
    # ambiguous between index level and column label.
    ev["_landmark"] = ev[key].map(landmark)
    ev = ev[ev["_landmark"].notna() & (ev[time_col] > ev["_landmark"])]

    first = ev.groupby(key)[time_col].min()
    # `to_datetime` is not redundant: when no event survives the filter the
    # groupby yields an empty float series, and a later `min` across a mixed
    # float/Timestamp frame raises instead of returning NaT.
    return pd.to_datetime(first.reindex(landmark.index))


def derive_labels(
    cohort: pd.DataFrame,
    icustays: pd.DataFrame,
    admissions: pd.DataFrame,
    horizon_hours: int = 48,
    key: str = "hadm_id",
    landmark_col: str = "admittime",
) -> pd.DataFrame:
    """Attach `label`, `event_type`, `event_time`, `hours_to_event` to a cohort.

    Args:
        cohort: one row per admission; must carry `key` and `landmark_col`.
        icustays: MIMIC-IV `icustays`; needs `key` and `intime`.
        admissions: MIMIC-IV `admissions`; needs `key` and `deathtime`.
        horizon_hours: outcome window length. From `config/cohort.yaml`.

    Returns:
        `cohort` with the label columns appended. `event_type` is one of
        `icu_transfer`, `death`, or `none`. When both events fall inside the
        window the *earlier* one is reported — death after an ICU transfer is
        still an ICU transfer for the purpose of "what happened first".
    """
    if cohort.empty:
        empty = cohort.copy()
        for col in LABEL_COLUMNS:
            empty[col] = pd.Series(dtype="object" if col == "event_type" else "float64")
        return empty

    if cohort[key].duplicated().any():
        raise ValueError(
            f"cohort has duplicate {key} values; label derivation expects one row each"
        )

    out = cohort.copy()
    landmark = out.set_index(key)[landmark_col]
    horizon = landmark + pd.Timedelta(hours=horizon_hours)

    icu_time = _first_event_after(icustays, landmark, "intime", key)
    death_time = _first_event_after(admissions, landmark, "deathtime", key)

    icu_in_window = icu_time.notna() & (icu_time <= horizon)
    death_in_window = death_time.notna() & (death_time <= horizon)

    # Earlier of the two in-window events decides `event_type`.
    icu_at = icu_time.where(icu_in_window)
    death_at = death_time.where(death_in_window)
    # `min` over the two columns rather than `Series.combine(min)`: NaT compares
    # False against everything, so a plain `min()` would happily return NaT for
    # a row that has exactly one event.
    event_time = pd.concat([icu_at, death_at], axis=1).min(axis=1)

    event_type = pd.Series("none", index=landmark.index, dtype="object")
    event_type[death_in_window] = "death"
    event_type[icu_in_window] = "icu_transfer"
    # Both present: whichever is strictly earlier wins; ties go to ICU transfer
    # (a patient who arrives in the ICU and dies in the same minute deteriorated
    # by transfer first).
    both = icu_in_window & death_in_window
    event_type[both & (death_at < icu_at)] = "death"

    label = (icu_in_window | death_in_window).astype("int8")
    hours = (event_time - landmark).dt.total_seconds() / 3600.0

    out["label"] = label.reindex(out[key]).to_numpy()
    out["event_type"] = event_type.reindex(out[key]).to_numpy()
    out["event_time"] = event_time.reindex(out[key]).to_numpy()
    out["hours_to_event"] = hours.reindex(out[key]).to_numpy()
    return out


def label_summary(cohort: pd.DataFrame) -> dict:
    """The M2 GO/NO-GO numbers, in one call."""
    n = len(cohort)
    k = int(cohort["label"].sum()) if n else 0
    counts = cohort["event_type"].value_counts().to_dict() if n else {}
    return {
        "n_admissions": n,
        "n_events": k,
        "event_rate": (k / n) if n else 0.0,
        "n_patients": int(cohort["subject_id"].nunique()) if "subject_id" in cohort else None,
        "event_types": {k_: int(v) for k_, v in counts.items() if k_ != "none"},
        "decision": decision_rule(k),
    }


def decision_rule(n_events: int) -> str:
    """Roadmap §4/M2. Written down before any model is fit, on purpose."""
    if n_events >= 1000:
        return "GO — proceed as designed; ablation adequately powered"
    if n_events >= 300:
        return (
            "GO (constrained) — proceed, but pre-commit to reporting the ablation "
            "with paired bootstrap CIs and interpreting small differences as null"
        )
    return (
        "NO-GO as specified — loosen the CXR window to ±24h of admittime, or broaden "
        "the outcome (vasopressor initiation / mechanical ventilation). Once, before "
        "seeing any model results."
    )
