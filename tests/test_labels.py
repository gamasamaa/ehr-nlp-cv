"""Outcome derivation edge cases.

Labels are the smallest piece of the project with the highest bug density, and
a label bug is the kind that survives all the way to a published number. Every
boundary here is one a real cohort lands on.
"""

from __future__ import annotations

import pandas as pd
import pytest
from tests.conftest import LANDMARK, hours

from phantom.cohort.labels import decision_rule, derive_labels, label_summary


def icustays(**offsets: float) -> pd.DataFrame:
    """`icustays(**{"101": 12})` -> one ICU stay 12h after the landmark."""
    return pd.DataFrame(
        {
            "hadm_id": [int(k) for k in offsets],
            "intime": [LANDMARK + hours(v) for v in offsets.values()],
        }
    )


def admissions(**offsets: float | None) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "hadm_id": [int(k) for k in offsets],
            "deathtime": [None if v is None else LANDMARK + hours(v) for v in offsets.values()],
        }
    )


def test_icu_transfer_inside_window_is_positive(cohort):
    out = derive_labels(cohort, icustays(**{"101": 12}), admissions(**{"101": None}))
    row = out.set_index("hadm_id").loc[101]
    assert row["label"] == 1
    assert row["event_type"] == "icu_transfer"
    assert row["hours_to_event"] == pytest.approx(12.0)


def test_icu_transfer_at_exactly_48h_is_positive(cohort):
    """The window closes at 48h inclusive — stated in `labels` and tested here.

    Minute-resolution timestamps land on the boundary constantly; an exclusive
    horizon would flip real patients on an arbitrary convention.
    """
    out = derive_labels(cohort, icustays(**{"101": 48}), admissions(**{"101": None}))
    assert out.set_index("hadm_id").loc[101, "label"] == 1


def test_icu_transfer_one_minute_past_the_horizon_is_negative(cohort):
    just_late = LANDMARK + hours(48) + pd.Timedelta(minutes=1)
    late = pd.DataFrame({"hadm_id": [101], "intime": [just_late]})
    out = derive_labels(cohort, late, admissions(**{"101": None}))
    row = out.set_index("hadm_id").loc[101]
    assert row["label"] == 0
    assert row["event_type"] == "none"
    assert pd.isna(row["event_time"])


def test_icu_stay_at_the_landmark_is_not_an_outcome(cohort):
    """A stay starting at the landmark is a direct ICU admission, not deterioration.

    Those patients are excluded upstream in `cohort.build`; if one reaches this
    function it must not be counted as an event.
    """
    out = derive_labels(cohort, icustays(**{"101": 0}), admissions(**{"101": None}))
    assert out.set_index("hadm_id").loc[101, "label"] == 0


def test_death_inside_window_without_icu_is_positive(cohort):
    out = derive_labels(cohort, icustays(), admissions(**{"101": 20}))
    row = out.set_index("hadm_id").loc[101]
    assert row["label"] == 1
    assert row["event_type"] == "death"
    assert row["hours_to_event"] == pytest.approx(20.0)


def test_death_at_exactly_48h_is_positive(cohort):
    """Same closed horizon as ICU transfer. Tested separately so a refactor
    that special-cases one event type cannot pass on the other's coverage."""
    out = derive_labels(cohort, icustays(), admissions(**{"101": 48}))
    row = out.set_index("hadm_id").loc[101]
    assert row["label"] == 1
    assert row["event_type"] == "death"
    assert row["hours_to_event"] == pytest.approx(48.0)


def test_death_one_minute_past_the_horizon_is_negative(cohort):
    just_late = LANDMARK + hours(48) + pd.Timedelta(minutes=1)
    late = pd.DataFrame({"hadm_id": [101], "deathtime": [just_late]})
    out = derive_labels(cohort, icustays(), late)
    row = out.set_index("hadm_id").loc[101]
    assert row["label"] == 0
    assert row["event_type"] == "none"
    assert pd.isna(row["event_time"])


def test_death_before_icu_transfer_reports_death(cohort):
    """Both events in-window: the earlier one is what happened."""
    out = derive_labels(cohort, icustays(**{"101": 30}), admissions(**{"101": 10}))
    row = out.set_index("hadm_id").loc[101]
    assert row["label"] == 1
    assert row["event_type"] == "death"
    assert row["hours_to_event"] == pytest.approx(10.0)


def test_icu_transfer_before_death_reports_icu_transfer(cohort):
    out = derive_labels(cohort, icustays(**{"101": 6}), admissions(**{"101": 30}))
    row = out.set_index("hadm_id").loc[101]
    assert row["event_type"] == "icu_transfer"
    assert row["hours_to_event"] == pytest.approx(6.0)


def test_death_outside_window_after_icu_inside_window_is_positive(cohort):
    """Late death must not overwrite the in-window ICU transfer."""
    out = derive_labels(cohort, icustays(**{"101": 5}), admissions(**{"101": 200}))
    row = out.set_index("hadm_id").loc[101]
    assert row["label"] == 1
    assert row["event_type"] == "icu_transfer"


def test_discharge_alive_before_horizon_is_a_definite_negative(cohort):
    """Roadmap §3 censoring convention: truncated observation is a 0, not a gap.

    The contrast is what makes this test say anything. Both patients leave at
    40h, ten hours before the horizon closes: 101 with nothing having happened,
    102 having transferred to the ICU at 10h, before discharge. Discharge must
    decide neither — it must not suppress 102's event, and it must not turn
    101 into a dropped row or a missing label. An earlier version of this test
    passed an event-free frame and asserted only `label.sum() == 0`, which any
    implementation satisfies.
    """
    discharged = cohort.assign(dischtime=LANDMARK + hours(40))
    out = derive_labels(discharged, icustays(**{"102": 10}), admissions()).set_index("hadm_id")

    assert out.loc[101, "label"] == 0
    assert out.loc[101, "event_type"] == "none"
    assert pd.isna(out.loc[101, "event_time"])

    assert out.loc[102, "label"] == 1
    assert out.loc[102, "event_type"] == "icu_transfer"
    assert out.loc[102, "hours_to_event"] == pytest.approx(10.0)

    assert len(out) == len(cohort)
    assert out["label"].notna().all()


def test_multiple_icu_stays_takes_the_first_after_the_landmark(cohort):
    stays = pd.DataFrame(
        {
            "hadm_id": [101, 101, 101],
            "intime": [LANDMARK - hours(5), LANDMARK + hours(30), LANDMARK + hours(9)],
        }
    )
    out = derive_labels(cohort, stays, admissions(**{"101": None}))
    assert out.set_index("hadm_id").loc[101, "hours_to_event"] == pytest.approx(9.0)


def test_admissions_with_no_events_are_all_negative(cohort):
    out = derive_labels(cohort, icustays(), admissions())
    assert (out["label"] == 0).all()
    assert (out["event_type"] == "none").all()
    assert out["event_time"].isna().all()


def test_labels_do_not_reorder_or_drop_rows(cohort):
    out = derive_labels(cohort, icustays(**{"103": 4}), admissions(**{"105": 4}))
    assert list(out["hadm_id"]) == list(cohort["hadm_id"])
    assert len(out) == len(cohort)
    assert list(out.loc[out["label"] == 1, "hadm_id"]) == [103, 105]


def test_duplicate_admissions_are_rejected(cohort):
    doubled = pd.concat([cohort, cohort.head(1)], ignore_index=True)
    with pytest.raises(ValueError, match="duplicate"):
        derive_labels(doubled, icustays(), admissions())


def test_empty_cohort_returns_label_columns():
    empty = pd.DataFrame({"subject_id": [], "hadm_id": [], "admittime": []})
    out = derive_labels(empty, icustays(), admissions())
    assert {"label", "event_type", "event_time", "hours_to_event"} <= set(out.columns)
    assert len(out) == 0


def test_horizon_is_configurable(cohort):
    stays = icustays(**{"101": 60})
    assert derive_labels(cohort, stays, admissions())["label"].sum() == 0
    assert derive_labels(cohort, stays, admissions(), horizon_hours=72)["label"].sum() == 1


def test_label_summary_counts_events(cohort):
    out = derive_labels(cohort, icustays(**{"101": 3, "102": 9}), admissions(**{"103": 5}))
    summary = label_summary(out)
    assert summary["n_admissions"] == 6
    assert summary["n_events"] == 3
    assert summary["event_rate"] == pytest.approx(0.5)
    assert summary["event_types"] == {"icu_transfer": 2, "death": 1}


@pytest.mark.parametrize(
    ("n_events", "expected"),
    [
        (0, "NO-GO"),
        (299, "NO-GO"),
        (300, "GO (constrained)"),
        (999, "GO (constrained)"),
        (1000, "GO —"),
        (5000, "GO —"),
    ],
)
def test_m2_decision_rule_boundaries(n_events, expected):
    """The rule is written down before any model is fit. Boundaries included."""
    assert decision_rule(n_events).startswith(expected)
