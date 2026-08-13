"""Shared fixtures.

Everything here is hand-constructed and tiny. Tests that need real data are
not unit tests; they are the `--source demo` CLI run.
"""

from __future__ import annotations

import pandas as pd
import pytest

LANDMARK = pd.Timestamp("2150-01-01 12:00:00")


def hours(n: float) -> pd.Timedelta:
    return pd.Timedelta(hours=n)


@pytest.fixture
def landmark() -> pd.Timestamp:
    return LANDMARK


@pytest.fixture
def cohort() -> pd.DataFrame:
    """Six admissions, one per patient, all sharing a landmark."""
    return pd.DataFrame(
        {
            "subject_id": [1, 2, 3, 4, 5, 6],
            "hadm_id": [101, 102, 103, 104, 105, 106],
            "admittime": [LANDMARK] * 6,
        }
    )
