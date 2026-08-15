"""Cohort assembly — admissions to cohort rows (roadmap §3).

Landmark: hospital admission time for an admission originating in the ED.
The ED chest radiograph is already taken at this moment, it corresponds to a
real clinical decision (ward or ICU?), and it avoids the mess of a 24h
observation window where patients who deteriorate inside the window must be
excluded.

Written against the demo release, which is the point: the demo `subject_id`s
were chosen to overlap MIMIC-CXR, so this code scales to the full release with
a `--source full` flag and nothing else.

Each inclusion criterion is applied as its own step and its own line in the
attrition table. An attrition table you cannot read is a cohort you cannot
defend.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

from phantom.cohort.labels import derive_labels
from phantom.config import DataPaths, cohort_config, data_paths
from phantom.features.guards import clip_to_window
from phantom.io import read_table


@dataclass
class Attrition:
    """Every exclusion, in order, with what it cost."""

    steps: list[tuple[str, int, int]] = field(default_factory=list)

    def record(self, name: str, n: int) -> None:
        previous = self.steps[-1][1] if self.steps else n
        self.steps.append((name, n, previous - n))

    def to_frame(self) -> pd.DataFrame:
        return pd.DataFrame(self.steps, columns=["step", "n_remaining", "n_excluded"])


def _age_at_admission(admissions: pd.DataFrame, patients: pd.DataFrame) -> pd.Series:
    """MIMIC-IV ages are date-shifted per patient; recover age via the anchor.

    `anchor_age` is the patient's age in `anchor_year`, and every timestamp for
    that patient is shifted by the same offset, so the year difference between
    `admittime` and `anchor_year` is preserved exactly.
    """
    anchors = patients[["subject_id", "anchor_age", "anchor_year"]]
    merged = admissions.merge(anchors, on="subject_id")
    return merged["anchor_age"] + (merged["admittime"].dt.year - merged["anchor_year"])


def build_cohort(
    source: str = "demo",
    paths: DataPaths | None = None,
    config: dict | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Assemble the cohort. Returns `(cohort, attrition)`."""
    config = config or cohort_config()
    paths = paths or data_paths(source)
    inc = config["inclusion"]
    att = Attrition()

    admissions = read_table(paths.hosp, "admissions")
    patients = read_table(paths.hosp, "patients")
    icustays = read_table(paths.icu, "icustays")
    edstays = read_table(paths.ed, "edstays")

    cohort = admissions.copy()
    att.record("all hospital admissions", len(cohort))

    # --- age >= 18 --------------------------------------------------------
    cohort["age"] = _age_at_admission(cohort, patients).to_numpy()
    cohort = cohort[cohort["age"] >= inc["min_age"]]
    att.record(f"age >= {inc['min_age']}", len(cohort))

    # --- ED origin --------------------------------------------------------
    if inc["require_ed_origin"]:
        ed = edstays[edstays["hadm_id"].notna()].copy()
        ed["hadm_id"] = ed["hadm_id"].astype("int64")
        # One ED stay per admission: the one that ends closest to admission.
        ed = ed.sort_values("outtime").drop_duplicates("hadm_id", keep="last")
        cohort = cohort.merge(
            ed[["hadm_id", "stay_id", "intime", "outtime", "disposition", "arrival_transport"]]
            .rename(columns={"intime": "ed_intime", "outtime": "ed_outtime"}),
            on="hadm_id",
            how="inner",
        )
        att.record("admitted via the ED (linkable ED stay_id)", len(cohort))

    # --- not a direct ICU admission ---------------------------------------
    # They cannot "transfer to ICU". An ICU stay beginning within a few hours
    # of admission is the same clinical event as a direct ICU admission, so the
    # window is configurable rather than an exact-equality test.
    if inc["exclude_direct_icu_admission"]:
        window = pd.Timedelta(hours=inc["direct_icu_window_hours"])
        first_icu = icustays.groupby("hadm_id")["intime"].min().rename("first_icu_intime")
        cohort = cohort.merge(first_icu, on="hadm_id", how="left")
        direct = cohort["first_icu_intime"].notna() & (
            cohort["first_icu_intime"] <= cohort["admittime"] + window
        )
        cohort = cohort[~direct]
        att.record(
            f"not a direct ICU admission (<= {inc['direct_icu_window_hours']}h)", len(cohort)
        )

    # --- >= 1 lab in the ED window ----------------------------------------
    # Filtered on `charttime` in [ed_intime, admittime]. Labs resulted after the
    # landmark are trivially post-hoc (roadmap §5) and are excluded here at the
    # source, not downstream.
    if inc["min_labs_in_ed"]:
        labs = read_table(
            paths.hosp, "labevents", columns=["subject_id", "hadm_id", "charttime", "itemid"]
        )
        # Join on subject_id, not hadm_id: ED labs are frequently drawn before
        # the hospital admission exists and carry a null hadm_id.
        labs = labs.merge(cohort[["subject_id", "ed_intime", "admittime"]], on="subject_id")
        labs = clip_to_window(labs, "charttime", labs["ed_intime"], labs["admittime"])
        n_labs = labs.groupby("subject_id").size().rename("n_ed_labs")
        cohort = cohort.merge(n_labs, on="subject_id", how="left")
        cohort["n_ed_labs"] = cohort["n_ed_labs"].fillna(0).astype(int)
        cohort = cohort[cohort["n_ed_labs"] >= inc["min_labs_in_ed"]]
        att.record(f">= {inc['min_labs_in_ed']} lab result in the ED window", len(cohort))

    # --- >= 1 CXR in [ed_intime, admittime] -------------------------------
    # The demo release ships no MIMIC-CXR metadata, so this criterion is
    # unenforceable there and the config switches it off. Flip `require_cxr` to
    # true together with `--source full`; the code path is identical.
    if inc["require_cxr"]:
        if not paths.has_cxr_linkage:
            raise FileNotFoundError(
                "inclusion.require_cxr is true but no MIMIC-CXR metadata is available at "
                f"{paths.cxr_metadata}. Set require_cxr: false for the demo release."
            )
        cohort = _apply_cxr_criterion(cohort, paths)
        att.record("has a CXR in [ED arrival, admission]", len(cohort))
    else:
        cohort["has_cxr"] = pd.NA

    # --- one admission per patient ----------------------------------------
    # The first qualifying one. Prevents the same patient landing in both train
    # and test, which is the quietest and most damaging leak of all.
    if inc["one_admission_per_patient"]:
        cohort = cohort.sort_values("admittime").drop_duplicates("subject_id", keep="first")
        att.record("first qualifying admission per patient", len(cohort))

    cohort = derive_labels(
        cohort,
        icustays=icustays,
        admissions=admissions,
        horizon_hours=config["outcome"]["horizon_hours"],
    )

    cohort = cohort.merge(patients[["subject_id", "gender", "anchor_year_group"]], on="subject_id")
    cohort = cohort.sort_values("admittime").reset_index(drop=True)
    return cohort, att.to_frame()


def _apply_cxr_criterion(cohort: pd.DataFrame, paths: DataPaths) -> pd.DataFrame:
    """Keep admissions with >= 1 chest radiograph in [ed_intime, admittime].

    Roadmap R1: MIMIC-CXR `StudyDate`/`StudyTime` are believed to carry the same
    per-patient date shift as MIMIC-IV `admittime` — that is what makes the
    linkage possible at all. This asserts it rather than assuming it: if the
    shifts disagreed, essentially no study would land in any admission window,
    and the assertion below fires instead of silently emptying the cohort.
    """
    meta = pd.read_csv(paths.cxr_metadata, low_memory=False)
    # StudyTime arrives as a float like 121500.0 and loses its leading zero for
    # any study before 10am, which parses as the wrong hour if left unpadded.
    study_time = meta["StudyTime"].astype(float).astype(int).astype(str).str.zfill(6)
    meta["study_datetime"] = pd.to_datetime(
        meta["StudyDate"].astype(str) + study_time,
        format="%Y%m%d%H%M%S",
        errors="coerce",
    )
    studies = meta.merge(cohort[["subject_id", "ed_intime", "admittime"]], on="subject_id")
    studies = clip_to_window(
        studies, "study_datetime", studies["ed_intime"], studies["admittime"]
    )
    matched = studies["subject_id"].nunique()
    if matched == 0 and len(cohort):
        raise AssertionError(
            "No CXR study fell inside any [ED arrival, admission] window. Either the "
            "MIMIC-CXR date shift does not match MIMIC-IV (roadmap R1), or the "
            "timestamp parse is wrong. Verify before proceeding — do not widen the "
            "window to make this pass."
        )
    counts = studies.groupby("subject_id").size().rename("n_cxr")
    cohort = cohort.merge(counts, on="subject_id", how="left")
    cohort["n_cxr"] = cohort["n_cxr"].fillna(0).astype(int)
    cohort["has_cxr"] = cohort["n_cxr"] > 0
    return cohort[cohort["has_cxr"]]


def save_cohort(cohort: pd.DataFrame, attrition: pd.DataFrame, out_dir: Path) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / "cohort.parquet"
    cohort.to_parquet(path, index=False)
    attrition.to_csv(out_dir / "attrition.csv", index=False)
    return path
