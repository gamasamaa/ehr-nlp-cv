"""Config and path resolution.

Every tunable that defines the *science* lives in `config/*.yaml`, not in code.
Paths live here so that pointing the pipeline at the full PhysioNet release is
a `--source full` flag rather than an edit.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml

# repo root = three levels up from src/phantom/config.py
REPO_ROOT = Path(__file__).resolve().parents[2]
CONFIG_DIR = REPO_ROOT / "config"
DATA_DIR = REPO_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
INTERIM_DIR = DATA_DIR / "interim"
EMBEDDINGS_DIR = DATA_DIR / "embeddings"


@dataclass(frozen=True)
class DataPaths:
    """Where each release lives on disk.

    `demo` is the open, non-credentialed data the whole pipeline is developed
    against. `full` is the credentialed PhysioNet release; the directory names
    are the ones PhysioNet ships, so the switch is a path change and nothing
    else (roadmap §0).
    """

    source: str
    hosp: Path
    icu: Path
    ed: Path
    openi: Path | None = None
    cxr_metadata: Path | None = None
    notes: Path | None = None

    @property
    def has_cxr_linkage(self) -> bool:
        """True when MIMIC-CXR study timestamps are available to link on.

        The demo release ships no CXR metadata, so the `require_cxr` inclusion
        criterion is unenforceable there (roadmap R1).
        """
        return self.cxr_metadata is not None and self.cxr_metadata.exists()


def data_paths(source: str = "demo", root: Path | None = None) -> DataPaths:
    root = root or RAW_DIR
    if source == "demo":
        return DataPaths(
            source="demo",
            hosp=root / "mimic-iv-demo" / "hosp",
            icu=root / "mimic-iv-demo" / "icu",
            ed=root / "mimic-iv-ed-demo" / "ed",
            openi=root / "openi",
        )
    if source == "full":
        return DataPaths(
            source="full",
            hosp=root / "mimic-iv" / "hosp",
            icu=root / "mimic-iv" / "icu",
            ed=root / "mimic-iv-ed" / "ed",
            openi=root / "openi",
            cxr_metadata=root / "mimic-cxr" / "mimic-cxr-2.0.0-metadata.csv.gz",
            notes=root / "mimic-iv-note" / "note",
        )
    raise ValueError(f"unknown source {source!r}; expected 'demo' or 'full'")


@lru_cache(maxsize=8)
def load_yaml(name: str) -> dict[str, Any]:
    """Load `config/<name>.yaml`. Cached — configs are frozen at runtime."""
    path = CONFIG_DIR / f"{name}.yaml"
    with path.open() as fh:
        return yaml.safe_load(fh)


def cohort_config() -> dict[str, Any]:
    return load_yaml("cohort")


def encoder_config() -> dict[str, Any]:
    return load_yaml("encoders")
