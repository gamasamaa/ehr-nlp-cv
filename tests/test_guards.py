"""Leakage guards must fail loudly — roadmap §5."""

from __future__ import annotations

import pandas as pd
import pytest
from tests.conftest import LANDMARK, hours

from phantom.features.guards import (
    LeakageError,
    assert_before_landmark,
    assert_source_allowed,
    clip_to_window,
)


def frame(*offsets: float) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "hadm_id": range(len(offsets)),
            "charttime": [LANDMARK + hours(o) for o in offsets],
            "admittime": [LANDMARK] * len(offsets),
        }
    )


def test_data_before_the_landmark_passes():
    df = frame(-5, -1, -0.25)
    assert assert_before_landmark(df, "charttime") is df


def test_data_at_the_landmark_passes():
    assert_before_landmark(frame(0), "charttime")


def test_data_after_the_landmark_raises():
    with pytest.raises(LeakageError, match="after admittime"):
        assert_before_landmark(frame(-1, 0.5), "charttime")


def test_the_error_names_the_source_and_the_worst_offender():
    with pytest.raises(LeakageError) as excinfo:
        assert_before_landmark(frame(2, 30), "charttime", source="labevents")
    message = str(excinfo.value)
    assert "labevents" in message
    assert "2 of 2" in message
    assert "1 days 06:00:00" in message


def test_exclusive_mode_rejects_data_at_the_landmark():
    with pytest.raises(LeakageError):
        assert_before_landmark(frame(0), "charttime", inclusive=False)


def test_missing_timestamps_do_not_trip_the_guard():
    df = frame(-1)
    df.loc[0, "charttime"] = pd.NaT
    assert_before_landmark(df, "charttime")


def test_empty_frame_passes():
    assert_before_landmark(pd.DataFrame(), "charttime")


@pytest.mark.parametrize("table", ["chartevents", "discharge", "icustays", "inputevents"])
def test_outcome_bearing_tables_are_refused(table):
    """`chartevents` is ICU-only in MIMIC-IV: its presence *is* the outcome."""
    with pytest.raises(LeakageError, match="must not be used for features"):
        assert_source_allowed(f"data/raw/mimic-iv/icu/{table}.csv.gz")


@pytest.mark.parametrize("table", ["labevents", "triage", "vitalsign", "radiology"])
def test_admissible_tables_are_allowed(table):
    assert_source_allowed(table)


def test_clip_to_window_keeps_the_closed_interval():
    df = frame(-10, -5, 0, 5)
    kept = clip_to_window(df, "charttime", LANDMARK - hours(5), LANDMARK)
    assert list(kept["hadm_id"]) == [1, 2]


def test_clip_then_assert_is_the_intended_pattern():
    df = frame(-10, 5)
    kept = clip_to_window(df, "charttime", LANDMARK - hours(24), LANDMARK)
    assert_before_landmark(kept, "charttime", source="labevents")
    assert len(kept) == 1
