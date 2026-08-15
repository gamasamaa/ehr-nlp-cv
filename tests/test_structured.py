"""Structured feature block — arm A. Time windows and leakage, mostly.

Three things are being tested here, in descending order of how much damage
they do when wrong:

1. No feature is derived from anything the landmark could not have seen. The
   cohort frame itself carries `hospital_expire_flag`, `discharge_location`,
   `disposition` and the label columns, so "every column except label" is a
   catastrophic way to pick features. There is an explicit denylist and it is
   tested.
2. Every window filter uses `[ed_intime, admittime]` and nothing wider.
3. The aggregations mean what they say -- `first`/`last` order by `charttime`,
   not by row order, which is the bug you get for free from a groupby.
"""

from __future__ import annotations

import pandas as pd
import pytest
from tests.conftest import LANDMARK, hours

from phantom.features.guards import LeakageError
from phantom.features.structured import (
    NEVER_A_FEATURE,
    build_comorbidity_features,
    build_demographics,
    build_ed_vital_features,
    build_lab_features,
    build_structured_features,
    build_triage_features,
)

# --- fixtures -------------------------------------------------------------
# Two admissions. 101 arrives in the ED six hours before the landmark; 102
# arrives two hours before. Both are hand-built so every boundary below is a
# boundary somebody chose, not one that happened to be in the data.


@pytest.fixture
def cohort() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "subject_id": [1, 2],
            "hadm_id": [101, 102],
            "stay_id": [9001, 9002],
            "admittime": [LANDMARK, LANDMARK],
            "ed_intime": [LANDMARK - hours(6), LANDMARK - hours(2)],
            "age": [64, 31],
            "gender": ["F", "M"],
            "insurance": ["Medicare", "Other"],
            "race": ["WHITE", "BLACK/AFRICAN AMERICAN"],
            "marital_status": ["MARRIED", "SINGLE"],
            "language": ["English", "English"],
            "arrival_transport": ["AMBULANCE", "WALK IN"],
            # Everything below is post-landmark or outcome-encoding. It rides
            # along in the real cohort parquet, so it rides along here.
            "dischtime": [LANDMARK + hours(200), LANDMARK + hours(40)],
            "deathtime": [pd.NaT, pd.NaT],
            "hospital_expire_flag": [0, 0],
            "discharge_location": ["SNF", "HOME"],
            "disposition": ["ADMITTED", "ADMITTED"],
            "first_icu_intime": [LANDMARK + hours(9), pd.NaT],
            "label": [1, 0],
            "event_type": ["icu_transfer", "none"],
            "event_time": [LANDMARK + hours(9), pd.NaT],
            "hours_to_event": [9.0, float("nan")],
        }
    )


def vitals(rows: list[tuple[int, float, float]]) -> pd.DataFrame:
    """`(stay_id, hours_from_landmark, heartrate)` -> a vitalsign frame."""
    return pd.DataFrame(
        {
            "subject_id": [1 if s == 9001 else 2 for s, _, _ in rows],
            "stay_id": [s for s, _, _ in rows],
            "charttime": [LANDMARK + hours(h) for _, h, _ in rows],
            "heartrate": [hr for _, _, hr in rows],
            "sbp": [120.0 for _ in rows],
            "temperature": [98.6 for _ in rows],
            "resprate": [16.0 for _ in rows],
            "o2sat": [98.0 for _ in rows],
            "dbp": [70.0 for _ in rows],
        }
    )


def labs(rows: list[tuple[int, float, int, float]]) -> pd.DataFrame:
    """`(subject_id, hours_from_landmark, itemid, valuenum)` -> labevents."""
    return pd.DataFrame(
        {
            "subject_id": [s for s, _, _, _ in rows],
            "hadm_id": [101 if s == 1 else 102 for s, _, _, _ in rows],
            "charttime": [LANDMARK + hours(h) for _, h, _, _ in rows],
            "itemid": [i for _, _, i, _ in rows],
            "valuenum": [v for _, _, _, v in rows],
        }
    )


@pytest.fixture
def d_labitems() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "itemid": [50912, 50931, 51222, 99999],
            "label": ["Creatinine", "Glucose", "Hemoglobin", "Not An Analyte"],
            "fluid": ["Blood"] * 4,
            "category": ["Chemistry"] * 4,
        }
    )


@pytest.fixture
def triage() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "subject_id": [1, 2],
            "stay_id": [9001, 9002],
            "temperature": [101.2, 98.1],
            "heartrate": [112.0, 74.0],
            "resprate": [22.0, 14.0],
            "o2sat": [93.0, 99.0],
            "sbp": [98.0, 128.0],
            "dbp": [58.0, 76.0],
            "pain": ["8", "denies"],
            "acuity": [2.0, 4.0],
            "chiefcomplaint": ["Shortness of breath", "Ankle pain"],
        }
    )


# --- the denylist ---------------------------------------------------------


def test_outcome_columns_never_reach_the_feature_matrix(
    cohort, triage, d_labitems
):
    """The single most expensive mistake available in this module.

    `hospital_expire_flag` alone would produce a near-perfect model. It sits in
    the cohort frame two columns away from the demographics, so the selection
    has to be an allowlist.
    """
    features = build_structured_features(
        cohort,
        triage=triage,
        vitalsign=vitals([]),
        labevents=labs([]),
        d_labitems=d_labitems,
        admissions=pd.DataFrame(columns=["subject_id", "hadm_id", "dischtime"]),
        diagnoses_icd=pd.DataFrame(columns=["subject_id", "hadm_id", "icd_code", "icd_version"]),
    )
    leaked = sorted(set(features.columns) & NEVER_A_FEATURE)
    assert leaked == [], f"outcome-encoding columns reached the feature matrix: {leaked}"


def test_denylist_covers_every_outcome_column_the_cohort_carries(cohort):
    """If `build.py` starts emitting a new outcome column, this fails.

    A denylist that silently falls behind the frame it guards is worse than no
    denylist, because it reads like protection.
    """
    outcome_ish = {
        "dischtime",
        "deathtime",
        "hospital_expire_flag",
        "discharge_location",
        "disposition",
        "first_icu_intime",
        "label",
        "event_type",
        "event_time",
        "hours_to_event",
    }
    assert outcome_ish <= NEVER_A_FEATURE
    assert outcome_ish <= set(cohort.columns), "fixture drifted from the real cohort frame"


def test_demographics_are_an_allowlist_not_a_drop_list(cohort):
    demo = build_demographics(cohort)
    assert set(demo.columns) & NEVER_A_FEATURE == set()
    assert "age" in demo.columns
    assert "gender" in demo.columns
    assert list(demo["hadm_id"]) == [101, 102]


# --- ED vitals: the window ------------------------------------------------


def test_ed_vitals_outside_the_window_are_excluded(cohort):
    """Before ED arrival and after the landmark are both out."""
    frame = vitals(
        [
            (9001, -8, 200.0),   # before ed_intime  -> excluded
            (9001, -5, 80.0),    # in window
            (9001, -1, 90.0),    # in window
            (9001, 3, 300.0),    # after landmark    -> excluded
        ]
    )
    out = build_ed_vital_features(cohort, frame).set_index("hadm_id")
    assert out.loc[101, "edvital_heartrate_count"] == 2
    assert out.loc[101, "edvital_heartrate_max"] == 90.0
    assert out.loc[101, "edvital_heartrate_min"] == 80.0


def test_ed_vitals_at_the_window_edges_are_included(cohort):
    """Closed on both ends. ED arrival and admission are real observations."""
    frame = vitals([(9001, -6, 70.0), (9001, 0, 110.0)])
    out = build_ed_vital_features(cohort, frame).set_index("hadm_id")
    assert out.loc[101, "edvital_heartrate_count"] == 2
    assert out.loc[101, "edvital_heartrate_first"] == 70.0
    assert out.loc[101, "edvital_heartrate_last"] == 110.0


def test_ed_vitals_first_and_last_order_by_charttime_not_row_order(cohort):
    """The bug a groupby hands you for free if the frame is not sorted."""
    frame = vitals([(9001, -1, 99.0), (9001, -5, 55.0), (9001, -3, 77.0)])
    out = build_ed_vital_features(cohort, frame).set_index("hadm_id")
    assert out.loc[101, "edvital_heartrate_first"] == 55.0
    assert out.loc[101, "edvital_heartrate_last"] == 99.0


def test_admission_with_no_ed_vitals_gets_nan_and_zero_count(cohort):
    out = build_ed_vital_features(cohort, vitals([(9001, -3, 88.0)])).set_index("hadm_id")
    assert out.loc[102, "edvital_heartrate_count"] == 0
    assert pd.isna(out.loc[102, "edvital_heartrate_max"])


def test_ed_vitals_never_cross_between_admissions(cohort):
    """Joined on stay_id. 102's window is wider in wall-clock terms; that must
    not let it pick up 101's observations."""
    frame = vitals([(9001, -5, 50.0), (9002, -1, 150.0)])
    out = build_ed_vital_features(cohort, frame).set_index("hadm_id")
    assert out.loc[101, "edvital_heartrate_max"] == 50.0
    assert out.loc[102, "edvital_heartrate_max"] == 150.0


# --- labs -----------------------------------------------------------------


def test_labs_are_filtered_to_the_ed_window(cohort, d_labitems):
    frame = labs(
        [
            (1, -7, 50912, 9.9),   # before ed_intime -> out
            (1, -4, 50912, 1.2),   # in
            (1, -2, 50912, 1.8),   # in
            (1, 6, 50912, 4.0),    # after landmark   -> out
        ]
    )
    out = build_lab_features(cohort, frame, d_labitems).set_index("hadm_id")
    assert out.loc[101, "lab_creatinine_count"] == 2
    assert out.loc[101, "lab_creatinine_first"] == 1.2
    assert out.loc[101, "lab_creatinine_last"] == 1.8
    assert out.loc[101, "lab_creatinine_max"] == 1.8


def test_labs_outside_the_analyte_list_are_ignored(cohort, d_labitems):
    """Analytes are chosen for ED coverage, in advance. Anything else is noise
    with a column name."""
    frame = labs([(1, -3, 99999, 42.0)])
    out = build_lab_features(cohort, frame, d_labitems)
    assert not [c for c in out.columns if "not_an_analyte" in c]


def test_unmapped_itemids_do_not_crash(cohort, d_labitems):
    frame = labs([(1, -3, 12345, 1.0), (1, -3, 50912, 2.0)])
    out = build_lab_features(cohort, frame, d_labitems).set_index("hadm_id")
    assert out.loc[101, "lab_creatinine_count"] == 1


def test_lab_rows_with_no_numeric_value_are_dropped(cohort, d_labitems):
    frame = labs([(1, -4, 50912, float("nan")), (1, -3, 50912, 2.0)])
    out = build_lab_features(cohort, frame, d_labitems).set_index("hadm_id")
    assert out.loc[101, "lab_creatinine_count"] == 1
    assert out.loc[101, "lab_creatinine_first"] == 2.0


def test_every_configured_analyte_gets_a_column_even_when_absent(cohort, d_labitems):
    """A feature matrix whose columns depend on which analytes happened to be
    present cannot be reused across splits."""
    out = build_lab_features(cohort, labs([]), d_labitems)
    assert "lab_creatinine_first" in out.columns
    assert "lab_hemoglobin_max" in out.columns
    assert out["lab_creatinine_count"].tolist() == [0, 0]


# --- comorbidities: prior admissions only ---------------------------------


def _admissions(rows: list[tuple[int, int, float]]) -> pd.DataFrame:
    """`(subject_id, hadm_id, dischtime_hours_from_landmark)`."""
    return pd.DataFrame(
        {
            "subject_id": [s for s, _, _ in rows],
            "hadm_id": [h for _, h, _ in rows],
            "admittime": [LANDMARK + hours(d - 24) for _, _, d in rows],
            "dischtime": [LANDMARK + hours(d) for _, _, d in rows],
        }
    )


def _diagnoses(rows: list[tuple[int, int, str]]) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "subject_id": [s for s, _, _ in rows],
            "hadm_id": [h for _, h, _ in rows],
            "icd_code": [c for _, _, c in rows],
            "icd_version": [10 for _ in rows],
        }
    )


def test_current_admission_codes_never_become_features(cohort):
    """Roadmap §5. ICD codes are assigned at discharge, for billing -- a
    diabetes code on this admission exists because of this admission."""
    adm = _admissions([(1, 101, 200)])
    dx = _diagnoses([(1, 101, "E119")])
    out = build_comorbidity_features(cohort, adm, dx).set_index("hadm_id")
    assert out.loc[101, "cmb_diabetes"] == 0
    assert out.loc[101, "prior_n_admissions"] == 0


def test_prior_admission_codes_do_become_features(cohort):
    adm = _admissions([(1, 55, -720), (1, 101, 200)])
    dx = _diagnoses([(1, 55, "E119")])
    out = build_comorbidity_features(cohort, adm, dx).set_index("hadm_id")
    assert out.loc[101, "cmb_diabetes"] == 1
    assert out.loc[101, "prior_n_admissions"] == 1


def test_an_admission_still_open_at_the_landmark_is_not_prior(cohort):
    """Its codes are assigned when it discharges, which has not happened yet."""
    adm = _admissions([(1, 55, 12), (1, 101, 200)])
    dx = _diagnoses([(1, 55, "E119")])
    out = build_comorbidity_features(cohort, adm, dx).set_index("hadm_id")
    assert out.loc[101, "cmb_diabetes"] == 0
    assert out.loc[101, "prior_n_admissions"] == 0


def test_comorbidities_do_not_cross_patients(cohort):
    adm = _admissions([(1, 55, -720), (2, 66, -400)])
    dx = _diagnoses([(1, 55, "E119"), (2, 66, "I509")])
    out = build_comorbidity_features(cohort, adm, dx).set_index("hadm_id")
    assert out.loc[101, "cmb_diabetes"] == 1
    assert out.loc[101, "cmb_heart_failure"] == 0
    assert out.loc[102, "cmb_diabetes"] == 0
    assert out.loc[102, "cmb_heart_failure"] == 1


def test_icd9_and_icd10_both_map(cohort):
    adm = _admissions([(1, 55, -720)])
    dx = pd.DataFrame(
        {
            "subject_id": [1],
            "hadm_id": [55],
            "icd_code": ["25000"],  # ICD-9 diabetes
            "icd_version": [9],
        }
    )
    out = build_comorbidity_features(cohort, adm, dx).set_index("hadm_id")
    assert out.loc[101, "cmb_diabetes"] == 1


# --- triage ---------------------------------------------------------------


def test_triage_joins_on_stay_id(cohort, triage):
    out = build_triage_features(cohort, triage).set_index("hadm_id")
    assert out.loc[101, "triage_heartrate"] == 112.0
    assert out.loc[102, "triage_acuity"] == 4.0


def test_triage_free_text_pain_is_coerced_not_crashed(cohort, triage):
    out = build_triage_features(cohort, triage).set_index("hadm_id")
    assert out.loc[101, "triage_pain"] == 8.0
    assert pd.isna(out.loc[102, "triage_pain"])


def test_triage_chiefcomplaint_is_not_a_structured_feature(cohort, triage):
    """It is free text. It belongs to the text arm or nowhere."""
    out = build_triage_features(cohort, triage)
    assert "triage_chiefcomplaint" not in out.columns


# --- guards fire ----------------------------------------------------------


def test_post_landmark_vitals_that_evade_the_filter_raise(cohort):
    """Belt and braces: if the window filter is ever removed, the assertion
    still fails loudly rather than quietly training on the future."""
    frame = vitals([(9001, 5, 130.0)])
    with pytest.raises(LeakageError, match="charttime"):
        build_ed_vital_features(cohort, frame, _skip_filter=True)


def test_post_landmark_labs_that_evade_the_filter_raise(cohort, d_labitems):
    frame = labs([(1, 5, 50912, 3.0)])
    with pytest.raises(LeakageError, match="charttime"):
        build_lab_features(cohort, frame, d_labitems, _skip_filter=True)


# --- assembly -------------------------------------------------------------


def test_feature_matrix_is_one_row_per_admission_in_cohort_order(
    cohort, triage, d_labitems
):
    features = build_structured_features(
        cohort,
        triage=triage,
        vitalsign=vitals([(9001, -3, 88.0)]),
        labevents=labs([(1, -3, 50912, 1.1)]),
        d_labitems=d_labitems,
        admissions=_admissions([(1, 55, -720), (1, 101, 200)]),
        diagnoses_icd=_diagnoses([(1, 55, "E119")]),
    )
    assert list(features["hadm_id"]) == list(cohort["hadm_id"])
    assert len(features) == len(cohort)
    assert features["hadm_id"].is_unique


def test_feature_matrix_carries_no_datetime_columns(cohort, triage, d_labitems):
    """A raw timestamp as a model input is a leak waiting to be discovered --
    admission date correlates with everything that changed over the years."""
    features = build_structured_features(
        cohort,
        triage=triage,
        vitalsign=vitals([]),
        labevents=labs([]),
        d_labitems=d_labitems,
        admissions=pd.DataFrame(columns=["subject_id", "hadm_id", "admittime", "dischtime"]),
        diagnoses_icd=pd.DataFrame(columns=["subject_id", "hadm_id", "icd_code", "icd_version"]),
    )
    datetimes = [c for c in features.columns if pd.api.types.is_datetime64_any_dtype(features[c])]
    assert datetimes == []
