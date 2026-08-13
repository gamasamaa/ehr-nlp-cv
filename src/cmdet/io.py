"""Table readers.

MIMIC ships some tables as `.csv` and some as `.csv.gz`, and the demo and full
releases disagree about which. Resolve that here once so no caller ever writes
a suffix.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

# Columns that are timestamps in MIMIC and must never arrive as strings — a
# string comparison against a landmark silently does the wrong thing.
TIME_COLUMNS = frozenset(
    {
        "admittime",
        "dischtime",
        "deathtime",
        "edregtime",
        "edouttime",
        "intime",
        "outtime",
        "charttime",
        "storetime",
        "starttime",
        "endtime",
        "transfertime",
        "dod",
    }
)


def resolve(directory: Path, table: str) -> Path:
    """Find `<table>.csv` or `<table>.csv.gz` inside `directory`."""
    for suffix in (".csv", ".csv.gz"):
        candidate = directory / f"{table}{suffix}"
        if candidate.exists():
            return candidate
    raise FileNotFoundError(
        f"table {table!r} not found in {directory} (looked for .csv and .csv.gz). "
        "Is the dataset downloaded into data/raw/?"
    )


def read_table(
    directory: Path,
    table: str,
    columns: list[str] | None = None,
    **kwargs,
) -> pd.DataFrame:
    """Read a MIMIC table, parsing every known timestamp column as datetime."""
    path = resolve(directory, table)
    df = pd.read_csv(path, usecols=columns, low_memory=False, **kwargs)
    for col in df.columns:
        if col in TIME_COLUMNS:
            df[col] = pd.to_datetime(df[col], errors="coerce")
    return df
