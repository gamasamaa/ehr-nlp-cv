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
