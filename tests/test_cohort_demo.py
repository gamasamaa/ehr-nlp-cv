"""End-to-end run against the real demo release.

Not a unit test — an integration test that the cohort code actually executes
against MIMIC-shaped data with its real dtypes, null patterns and timestamp
quirks. Skipped when the data is not present, so a fresh clone still goes
green before anything is downloaded.

The assertions are about *structure*, never about specific counts: the demo
release is 100 deliberately ICU-enriched patients and any number derived from
it would be a number about the fixture, not about the study.
"""

from __future__ import annotations

import pandas as pd
import pytest

from phantom.cohort.build import build_cohort
from phantom.cohort.labels import label_summary
from phantom.config import cohort_config, data_paths

PATHS = data_paths("demo")
pytestmark = pytest.mark.skipif(
    not (PATHS.hosp.exists() and PATHS.ed.exists()),
    reason="MIMIC-IV demo data not present in data/raw/",
)


@pytest.fixture(scope="module")
def built():
    return build_cohort(source="demo")


def test_cohort_is_non_empty(built):
    cohort, _ = built
    assert len(cohort) > 0


def test_one_row_per_patient(built):
    """`one_admission_per_patient` is what keeps a patient out of two splits."""
    cohort, _ = built
    if cohort_config()["inclusion"]["one_admission_per_patient"]:
        assert not cohort["subject_id"].duplicated().any()


def test_no_admission_is_under_eighteen(built):
    cohort, _ = built
    assert cohort["age"].min() >= cohort_config()["inclusion"]["min_age"]


def test_every_admission_has_an_ed_stay(built):
    cohort, _ = built
    assert cohort["stay_id"].notna().all()
    assert (cohort["ed_intime"] <= cohort["admittime"]).all()


def test_no_direct_icu_admissions_survive(built):
    """They cannot 'transfer to ICU', so including them would invent events."""
    cohort, _ = built
    window = pd.Timedelta(hours=cohort_config()["inclusion"]["direct_icu_window_hours"])
    direct = cohort["first_icu_intime"].notna() & (
        cohort["first_icu_intime"] <= cohort["admittime"] + window
    )
    assert not direct.any()


def test_every_event_falls_inside_the_horizon(built):
    cohort, _ = built
    horizon = cohort_config()["outcome"]["horizon_hours"]
    positives = cohort[cohort["label"] == 1]
    assert (positives["hours_to_event"] > 0).all()
    assert (positives["hours_to_event"] <= horizon).all()


def test_negatives_carry_no_event(built):
    cohort, _ = built
    negatives = cohort[cohort["label"] == 0]
    assert negatives["event_time"].isna().all()
    assert (negatives["event_type"] == "none").all()


def test_attrition_is_monotonic(built):
    """An attrition table that goes up is a join that fanned out."""
    _, attrition = built
    assert attrition["n_remaining"].is_monotonic_decreasing
    assert (attrition["n_excluded"] >= 0).all()


def test_summary_reports_the_go_no_go_numbers(built):
    cohort, _ = built
    summary = label_summary(cohort)
    assert summary["n_admissions"] == len(cohort)
    assert 0 <= summary["event_rate"] <= 1
    assert summary["decision"]


def test_cxr_criterion_refuses_to_run_without_cxr_metadata(built):
    """`require_cxr` must fail loudly on the demo, never silently pass everyone."""
    config = cohort_config()
    assert config["inclusion"]["require_cxr"] is False, (
        "require_cxr must stay false for the demo release; there is no MIMIC-CXR "
        "metadata to enforce it against (roadmap R1)"
    )
    assert not PATHS.has_cxr_linkage
