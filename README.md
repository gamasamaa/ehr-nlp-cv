# Phantom

**Does a chest radiograph add anything to a radiology report and structured
data, when predicting whether a patient admitted through the ED will
deteriorate within 48 hours?**

Deterioration is defined as ICU transfer or in-hospital death. The finding
this project exists to produce is a single number: the **ΔAUPRC of the
image-and-text arm over the text-only arm, with a 95% paired-bootstrap CI** —
including if that number turns out to be zero.

> **Status:** M1 complete, M2 complete on demo data. The pipeline runs
> end-to-end on open data with a null encoder. No modelling results yet, and
> none of the numbers below are study results.

---

## The result

_Not yet. This section stays empty until M6, and then it holds the ablation
table and nothing else._

---

## Why the design looks like this

**The `Encoder` protocol comes before any encoder.** `src/phantom/encoders/base.py`
defines what an encoder *is*, and `RandomEncoder` — content-hash-seeded noise —
is the first implementation. The entire pipeline is therefore buildable and
testable before a real model or credentialed data exists.

`RandomEncoder` is not scaffolding to delete later. It is the project's best
bug detector: under the null hypothesis, embeddings of noise add **nothing**
over structured features. If an arm built on random embeddings beats the
structured baseline, there is a leak. It stays in the ablation table
permanently.

**The cohort definition is frozen in `config/cohort.yaml`, not in code.**
Changing anything under `inclusion:` or `outcome:` requires a commit message
explaining why, and must happen before any model result is seen. Cohort churn
after seeing results is how these projects stop being defensible.

**The M2 GO/NO-GO rule was written down before any model was fit** — see
`decision_rule()` in `src/phantom/cohort/labels.py`, and its boundary tests.

---

## Cohort

| | |
|---|---|
| **Landmark** | Hospital admission time (ED disposition-to-admit) |
| **Population** | Adults (≥18) admitted to hospital via the ED, **not** admitted directly to ICU |
| **Requires** | ≥1 lab in the ED encounter; ≥1 chest radiograph in `[ED arrival, admission]` |
| **Unit** | One admission per patient — the first qualifying one |
| **Outcome** | ICU transfer **or** in-hospital death within 48h of admission |

The landmark is the strongest choice available and not the obvious one: the ED
chest radiograph is already taken at that moment, so no `±24h of an abstract
index time` window is needed, and it corresponds to a real clinical decision —
ward or ICU?

**Censoring:** a patient discharged alive before the 48-hour horizon closes
counts as a negative. This is the standard convention and it is not
observation-free — a patient discharged at hour 40 was observed for 40 hours,
not 48. Stated here rather than hidden.

**Window convention:** the outcome window is `(landmark, landmark + 48h]` —
open at the landmark because an ICU stay starting *at* admission is a direct
ICU admission (an excluded patient, not a deteriorating one), and closed at 48h
because MIMIC's minute-resolution timestamps land on that boundary constantly.

---

## Data

Everything up to and including a working end-to-end pipeline runs on **open,
non-credentialed data**:

| Need | Source | In `data/raw/` as |
|---|---|---|
| MIMIC-IV schema, cohort logic, labs | MIMIC-IV Clinical Database Demo v2.2 (100 patients) | `mimic-iv-demo/` |
| ED vitals, triage, disposition | MIMIC-IV-ED Demo v2.2 | `mimic-iv-ed-demo/` |
| Paired CXR + radiology report | Open-i / IU X-ray (~3.9k pairs, 7,470 images) | `openi/` |

The demo `subject_id`s were chosen to overlap MIMIC-CXR, so cohort code written
against the demo scales to the full release with `--source full` and nothing
else. `data/` is gitignored in full: the PhysioNet data use agreement forbids
redistribution, and the Open-i images are ~13 GB.

The demo release **excludes free-text notes**, so the text arm is developed
against Open-i reports and pointed at MIMIC-IV-Note `radiology.csv` once
credentialed. Both are normalised to the same three columns, so nothing
downstream learns which it is reading.

---

## Quickstart

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
pytest                                  # 129 tests, no data required

phantom check data                          # is everything where config says?
phantom cohort build --source demo          # cohort + attrition + M2 counts
phantom cohort split                        # frozen patient-level 60/20/20
phantom check leakage                       # assert no post-landmark events
phantom features build --source demo        # arm A structured matrix
phantom eval arm --arm a --model lightgbm   # fit on train, score on val
phantom embed reports --encoder random_text # null-encoder embeddings
```

`phantom eval arm` scores validation. Reaching the test split requires
`--allow-test`, and `prepare_arm_matrices` raises without it — the held-out
evaluation is spent once, on the full release, not during development.

The heavy deep-learning stack is a separate extra and is not needed until M5:
`pip install -e ".[encoders]"`.

### Demo-data run

```
all hospital admissions                     275
age >= 18                                   275
admitted via the ED (linkable ED stay_id)   171
not a direct ICU admission (<= 4h)          115
>= 1 lab result in the ED window            114
first qualifying admission per patient       34

34 admissions, 6 events (17.6%)
```

**These numbers size the code path, not the study.** The demo release is 100
patients deliberately enriched for ICU stays; its 17.6% event rate is an
artefact of that enrichment, against the 3–8% the full release is expected to
show. The GO/NO-GO decision is made once, on the full data.

---

## Leakage

Every one of these produces a beautiful AUROC that means nothing. They are
enforced in `src/phantom/features/guards.py`, which fails loudly rather than
filtering silently.

| Trap | Why it leaks | Handling |
|---|---|---|
| Discharge summaries | Written at discharge; contain the outcome verbatim | Refused by `assert_source_allowed` |
| `chartevents` vitals | ICU-only table — its presence *is* the outcome | Refused; ED vitals used instead |
| Current-admission ICD codes | Assigned at discharge for billing | Comorbidities from prior admissions only |
| Labs after the landmark | Trivially post-hoc | Filtered at source, then asserted |
| Late CXRs | A film at hour 30 exists *because* they got sick | Hard filter on study time ≤ admission |
| Multiple admissions per patient | Same patient in train and test | One admission per patient |

---

## Evaluation protocol

Decided before results exist, so it cannot be chosen to flatter them.

- **Split:** patient-level 60/20/20, frozen to disk. Temporal split on
  `anchor_year_group` once the full cohort spans enough years — a stronger
  claim at no cost.
- **The test set is touched once.** All development happens on validation.
- **Primary metric: AUPRC.** At a 3–8% event rate AUROC flatters everything.
  AUROC is reported too, because it is what everyone asks for.
- **Arm comparison: paired bootstrap** over test patients. Comparing two
  marginal CIs for overlap is a common and wrong analysis; pairing removes the
  variance the two arms share, and `tests/test_eval.py` asserts the interval is
  actually tighter.
- **Calibration:** reliability curve and Brier score per arm.

---

## Layout

```
config/          cohort.yaml (the frozen contract), encoders.yaml (the registry)
src/phantom/
  cohort/        build.py, labels.py, splits.py
  features/      guards.py (leakage), text.py, structured.py, image.py
  encoders/      base.py (protocol + RandomEncoder), raddino.py, clinical_text.py
  eval/          metrics.py, bootstrap.py
  cli.py         `phantom cohort build`, `phantom embed`, `phantom check`
tests/           label edge cases, encoder contract, leakage guards, bootstrap
notebooks/       exploration only — nothing important lives here
```

Notebooks call into `src/`, never the reverse.

> **On the name:** a *phantom* is a calibration object imaged to test whether a
> scanner sees what you think it sees. That is the project — testing whether the
> image carries signal the report does not already contain. `RandomEncoder` is
> the phantom in the literal sense too.

---

## Roadmap status

| | Milestone | State |
|---|---|---|
| M0 | Credentialing filed | ☐ |
| M1 | Repo + `Encoder` protocol + `RandomEncoder` | ☑ |
| M2 | Cohort code + the count (demo) | ☑ demo · ☐ full **GO/NO-GO** |
| M3 | Structured baseline — **arm A** | ☑ code · ☐ result (needs full release) |
| M4 | Text arm end-to-end on `RandomEncoder` | ☐ |
| M5 | Real encoders, cached embeddings | ☐ |
| M6 | The ablation | ☐ |
| M7 | Calibration, subgroups, failure-case review | ☐ |
| M8 | Artifacts and frozen tag | ☐ |

Open questions that could quietly cost a week each: whether MIMIC-CXR study
timestamps share the per-patient date shift with MIMIC-IV `admittime` (R1 —
`build.py` asserts it rather than assuming it), and whether MIMIC-CXR-JPG can
be streamed or subset via `RECORDS` rather than pulling ~570 GB (R3).

---

## Licence

MIT for the code. The data is **not** covered: MIMIC-IV and MIMIC-IV-ED are
distributed under the PhysioNet Credentialed Health Data Use Agreement and must
be obtained from PhysioNet directly.
