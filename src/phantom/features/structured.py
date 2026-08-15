"""Structured feature block — arm A (M3).

Everything after this is measured against arm A, so it is built first and
built plainly:

- demographics (age, sex, insurance, race/ethnicity — the last for the M7
  subgroup breakdown, not necessarily as a model input)
- ED triage vitals and the ED `vitalsign` series
- ED-window labs over ~20 common analytes, aggregated first/last/min/max/count
- comorbidity flags from **prior** admissions only

The comorbidity restriction is not a detail. ICD codes on the *current*
admission are assigned at discharge for billing, so they encode the outcome
(roadmap §5). Only codes from admissions that closed before the landmark are
admissible.

Every builder here filters at the source with `guards.clip_to_window` and then
asserts with `guards.assert_before_landmark`. Both, not either: the filter
prevents the mistake, the assertion catches the one you did not think of.
"""

from __future__ import annotations

import re

import pandas as pd

from phantom.features.guards import assert_before_landmark, clip_to_window

# Analytes chosen for coverage in the ED, not for expected predictive value —
# picking them by association with the outcome would be selection on the label.
COMMON_ANALYTES = (
    "Hematocrit",
    "Hemoglobin",
    "Platelet Count",
    "White Blood Cells",
    "Neutrophils",
    "Sodium",
    "Potassium",
    "Chloride",
    "Bicarbonate",
    "Anion Gap",
    "Urea Nitrogen",
    "Creatinine",
    "Glucose",
    "Calcium, Total",
    "Magnesium",
    "Phosphate",
    "Lactate",
    "pH",
    "pO2",
    "pCO2",
)

AGGREGATIONS = ("first", "last", "min", "max", "count")

#: Numeric vitals shared by ED `triage` and ED `vitalsign`.
VITAL_SIGNS = ("temperature", "heartrate", "resprate", "o2sat", "sbp", "dbp")

#: Demographics and arrival context. An **allowlist**, deliberately: the cohort
#: frame also carries `hospital_expire_flag`, `discharge_location`,
#: `disposition` and the label columns, so "everything except label" is a
#: near-perfect model and a worthless one.
DEMOGRAPHIC_COLUMNS = (
    "age",
    "gender",
    "insurance",
    "race",
    "marital_status",
    "language",
    "arrival_transport",
)

#: Columns that must never appear in a feature matrix, whatever route they take
#: to get there. Enforced by `assert_no_outcome_columns`, which the assembler
#: calls on its own output. `race` is a feature *and* an M7 subgroup axis; it is
#: not here because using it is a modelling decision, not a leak.
NEVER_A_FEATURE = frozenset(
    {
        # post-landmark timestamps
        "dischtime",
        "deathtime",
        "event_time",
        "first_icu_intime",
        "intime",
        "outtime",
        "ed_outtime",
        # outcome, or a direct function of it
        "label",
        "event_type",
        "hours_to_event",
        "hospital_expire_flag",
        "discharge_location",
        "disposition",
        # bookkeeping that encodes cohort construction
        "has_cxr",
        "split",
    }
)

#: Comorbidity flags from ICD code prefixes, ICD-9 and ICD-10.
#:
#: Provisional and deliberately small. A published grouper (Elixhauser or
#: Charlson via `icd`/`comorbidipy`) is the right eventual answer; this covers
#: the common conditions without adding a dependency before the cohort size is
#: known. Prefixes are matched against the code with punctuation stripped.
COMORBIDITY_PREFIXES: dict[str, dict[int, tuple[str, ...]]] = {
    "diabetes": {9: ("250",), 10: ("E08", "E09", "E10", "E11", "E13")},
    "heart_failure": {9: ("428", "39891", "4025", "4275"), 10: ("I50", "I110")},
    "ischemic_heart": {
        9: ("410", "411", "412", "413", "414"),
        10: ("I20", "I21", "I22", "I24", "I25"),
    },
    "hypertension": {
        9: ("401", "402", "403", "404", "405"),
        10: ("I10", "I11", "I12", "I13", "I15"),
    },
    "copd": {
        9: ("490", "491", "492", "493", "494", "495", "496"),
        10: ("J40", "J41", "J42", "J43", "J44", "J45", "J47"),
    },
    "renal_disease": {9: ("585", "586", "5880"), 10: ("N18", "N19")},
    "liver_disease": {
        9: ("571", "5722", "5723", "5724"),
        10: ("K70", "K71", "K72", "K73", "K74", "K76"),
    },
    "malignancy": {9: tuple(str(n) for n in range(140, 210)), 10: ("C",)},
    "stroke": {
        9: ("430", "431", "432", "433", "434", "436", "438"),
        10: ("I60", "I61", "I62", "I63", "I69"),
    },
    "dementia": {9: ("290", "3310", "3312"), 10: ("F00", "F01", "F02", "F03", "G30")},
}


def _slug(label: str) -> str:
    """`"Calcium, Total"` -> `"calcium_total"`. Column names are contracts."""
    return re.sub(r"_+", "_", re.sub(r"[^0-9a-z]+", "_", label.lower())).strip("_")


def assert_no_outcome_columns(features: pd.DataFrame, *, source: str = "features") -> pd.DataFrame:
    """Fail loudly if anything on the denylist reached the feature matrix."""
    from phantom.features.guards import LeakageError

    leaked = sorted(set(features.columns) & NEVER_A_FEATURE)
    if leaked:
        raise LeakageError(
            f"{source}: {leaked} must never be features. They are post-landmark "
            "or encode the outcome directly. Select an allowlist, not a drop-list."
        )
    return features


def _windowed(
    cohort: pd.DataFrame,
    events: pd.DataFrame,
    join_on: str,
    *,
    source: str,
    skip_filter: bool = False,
) -> pd.DataFrame:
    """Attach each event to its admission and clip it to `[ed_intime, admittime]`.

    The filter and the assertion are both here on purpose. The filter is how you
    avoid the mistake; the assertion is how you find out when the filter was the
    thing that was wrong.
    """
    keys = cohort[[join_on, "hadm_id", "ed_intime", "admittime"]]
    # `labevents` carries its own `hadm_id`, frequently null for ED-drawn labs.
    # The cohort's is the authoritative one; drop the source's rather than let
    # the merge produce `hadm_id_x` / `hadm_id_y` and break every groupby below.
    collisions = [c for c in ("hadm_id", "ed_intime", "admittime") if c in events.columns]
    merged = events.drop(columns=collisions).merge(keys, on=join_on, how="inner")
    if merged.empty:
        return merged
    if not skip_filter:
        merged = clip_to_window(merged, "charttime", merged["ed_intime"], merged["admittime"])
    return assert_before_landmark(merged, "charttime", source=source)


def _aggregate(
    windowed: pd.DataFrame,
    value_col: str,
    prefix: str,
    hadm_ids: pd.Series,
) -> pd.DataFrame:
    """first/last/min/max/count for one measurement, ordered by `charttime`.

    Sorting is not optional. A groupby over an unsorted frame gives you row
    order, which is arrival order in the file, which is not time order.
    """
    out = pd.DataFrame({"hadm_id": hadm_ids.to_numpy()})
    valid = windowed
    if len(windowed):
        valid = windowed.dropna(subset=[value_col]).sort_values("charttime")

    if len(valid):
        grouped = valid.groupby("hadm_id")[value_col]
        stats = pd.DataFrame(
            {
                f"{prefix}_first": grouped.first(),
                f"{prefix}_last": grouped.last(),
                f"{prefix}_min": grouped.min(),
                f"{prefix}_max": grouped.max(),
                f"{prefix}_count": grouped.count(),
            }
        )
        out = out.merge(stats, left_on="hadm_id", right_index=True, how="left")
    else:
        for agg in AGGREGATIONS:
            out[f"{prefix}_{agg}"] = pd.NA

    # Absent is zero observations, not an unknown number of them.
    out[f"{prefix}_count"] = out[f"{prefix}_count"].fillna(0).astype("int64")
    for agg in ("first", "last", "min", "max"):
        out[f"{prefix}_{agg}"] = pd.to_numeric(out[f"{prefix}_{agg}"], errors="coerce")
    return out


def build_demographics(cohort: pd.DataFrame) -> pd.DataFrame:
    """Age, sex, and arrival context. Known at the landmark by construction."""
    present = [c for c in DEMOGRAPHIC_COLUMNS if c in cohort.columns]
    return assert_no_outcome_columns(
        cohort[["hadm_id", *present]].copy(), source="demographics"
    )


def build_triage_features(cohort: pd.DataFrame, triage: pd.DataFrame) -> pd.DataFrame:
    """ED triage observations — recorded at ED arrival, before the landmark.

    `chiefcomplaint` is free text and is left out: it belongs to the text arm
    or nowhere, and quietly one-hot encoding it here would blur the ablation.
    """
    numeric = [c for c in (*VITAL_SIGNS, "acuity", "pain") if c in triage.columns]
    out = cohort[["hadm_id", "stay_id"]].merge(
        triage[["stay_id", *numeric]], on="stay_id", how="left"
    )
    for col in numeric:
        out[col] = pd.to_numeric(out[col], errors="coerce")
    out = out.drop(columns=["stay_id"]).rename(columns={c: f"triage_{c}" for c in numeric})
    return assert_no_outcome_columns(out, source="triage")


def build_ed_vital_features(
    cohort: pd.DataFrame, vitalsign: pd.DataFrame, *, _skip_filter: bool = False
) -> pd.DataFrame:
    """Serial ED vitals, aggregated over `[ed_intime, admittime]`.

    `_skip_filter` exists so the tests can prove the assertion fires on its own.
    Nothing in the pipeline sets it.
    """
    windowed = _windowed(
        cohort, vitalsign, "stay_id", source="ed/vitalsign", skip_filter=_skip_filter
    )
    out = cohort[["hadm_id"]].copy()
    for vital in VITAL_SIGNS:
        if vital not in vitalsign.columns:
            continue
        stats = _aggregate(windowed, vital, f"edvital_{vital}", cohort["hadm_id"])
        out = out.merge(stats, on="hadm_id", how="left")
    return assert_no_outcome_columns(out, source="ed/vitalsign")


def build_lab_features(
    cohort: pd.DataFrame,
    labevents: pd.DataFrame,
    d_labitems: pd.DataFrame,
    *,
    _skip_filter: bool = False,
) -> pd.DataFrame:
    """ED-window labs over `COMMON_ANALYTES`, first/last/min/max/count each.

    Joined on `subject_id`, not `hadm_id`: labs drawn in the ED are frequently
    filed before the hospital admission exists, so their `hadm_id` is null.
    The window filter is what makes that join safe.
    """
    wanted = d_labitems[d_labitems["label"].isin(COMMON_ANALYTES)][["itemid", "label"]]
    labs = labevents.merge(wanted, on="itemid", how="inner")
    windowed = _windowed(
        cohort, labs, "subject_id", source="hosp/labevents", skip_filter=_skip_filter
    )

    out = cohort[["hadm_id"]].copy()
    for analyte in COMMON_ANALYTES:
        subset = windowed[windowed["label"] == analyte] if len(windowed) else windowed
        stats = _aggregate(subset, "valuenum", f"lab_{_slug(analyte)}", cohort["hadm_id"])
        out = out.merge(stats, on="hadm_id", how="left")
    return assert_no_outcome_columns(out, source="hosp/labevents")


def build_comorbidity_features(
    cohort: pd.DataFrame,
    admissions: pd.DataFrame,
    diagnoses_icd: pd.DataFrame,
) -> pd.DataFrame:
    """Comorbidity flags and prior utilisation, from **prior** admissions only.

    An admission counts as prior when it discharged at or before the landmark.
    Codes are assigned by coders at discharge, so an admission still open at the
    landmark has no codes yet — and the current admission's codes describe what
    this admission turned out to be, which is the outcome (roadmap §5).
    """
    out = cohort[["hadm_id"]].copy()
    flags = list(COMORBIDITY_PREFIXES)

    landmarks = cohort[["subject_id", "hadm_id", "admittime"]]
    prior = admissions[["subject_id", "hadm_id", "dischtime"]].rename(
        columns={"hadm_id": "prior_hadm_id"}
    )
    prior = landmarks.merge(prior, on="subject_id", how="left")
    prior = prior[
        prior["dischtime"].notna()
        & (prior["dischtime"] <= prior["admittime"])
        & (prior["prior_hadm_id"] != prior["hadm_id"])
    ]

    counts = prior.groupby("hadm_id")["prior_hadm_id"].nunique()
    out["prior_n_admissions"] = (
        out["hadm_id"].map(counts).fillna(0).astype("int64")
    )

    if prior.empty or diagnoses_icd.empty:
        for flag in flags:
            out[f"cmb_{flag}"] = 0
        return assert_no_outcome_columns(out, source="comorbidities")

    dx = diagnoses_icd.merge(
        prior[["hadm_id", "prior_hadm_id"]],
        left_on="hadm_id",
        right_on="prior_hadm_id",
        how="inner",
        suffixes=("_dx", ""),
    )
    codes = dx["icd_code"].astype(str).str.replace(r"[^0-9A-Za-z]", "", regex=True).str.upper()
    version = pd.to_numeric(dx["icd_version"], errors="coerce")

    for flag, by_version in COMORBIDITY_PREFIXES.items():
        hit = pd.Series(False, index=dx.index)
        for icd_version, prefixes in by_version.items():
            hit |= (version == icd_version) & codes.str.startswith(tuple(prefixes))
        flagged = dx.loc[hit, "hadm_id"].unique()
        out[f"cmb_{flag}"] = out["hadm_id"].isin(flagged).astype("int64")

    return assert_no_outcome_columns(out, source="comorbidities")


def build_structured_features(
    cohort: pd.DataFrame,
    *,
    triage: pd.DataFrame,
    vitalsign: pd.DataFrame,
    labevents: pd.DataFrame,
    d_labitems: pd.DataFrame,
    admissions: pd.DataFrame,
    diagnoses_icd: pd.DataFrame,
) -> pd.DataFrame:
    """Arm A: one row per admission, in cohort order, no outcome anywhere in it."""
    blocks = [
        build_demographics(cohort),
        build_triage_features(cohort, triage),
        build_ed_vital_features(cohort, vitalsign),
        build_lab_features(cohort, labevents, d_labitems),
        build_comorbidity_features(cohort, admissions, diagnoses_icd),
    ]

    features = blocks[0]
    for block in blocks[1:]:
        features = features.merge(block, on="hadm_id", how="left", validate="one_to_one")

    # Order is the cohort's, not the merge's.
    features = (
        cohort[["hadm_id"]].merge(features, on="hadm_id", how="left", validate="one_to_one").copy()
    )

    datetimes = [c for c in features.columns if pd.api.types.is_datetime64_any_dtype(features[c])]
    if datetimes:
        raise ValueError(
            f"{datetimes} are timestamps and must not be model inputs. Admission "
            "date correlates with everything that drifted over the study period."
        )
    return assert_no_outcome_columns(features, source="arm A")
