# CLAUDE.md

Project instructions for `phantom`.

---

## What this project is

A multimodal clinical ML pipeline predicting short-term deterioration (ICU transfer or
death within 48h of hospital admission) from three feature sets, measured as an ablation:

- **Arm A** — structured (ED triage vitals, ED-window labs, demographics, prior comorbidities)
- **Arm B** — A + radiology report text embedding
- **Arm C** — B + chest radiograph image embedding

The finding is ΔAUPRC of arm C over arm B with a 95% CI. **A null result is a valid
result** — the radiologist read the image and wrote it down, so the report may already
contain everything the image contributes. Do not treat "image adds nothing" as a bug.

This is a master's project built alongside a full teaching load. **Scope discipline
matters more than capability.** A finished small project beats an unfinished ambitious one.

**On the name:** a *phantom* is a calibration object imaged to test whether a scanner
sees what you think it sees. That is the project — testing whether the image carries
signal the report doesn't already contain. `RandomEncoder` is the phantom in the
literal sense too.

CLI verb is `phantom`: `phantom cohort build`, `phantom embed`, `phantom eval`.

---

## Non-negotiable constraints

These are decided. Do not propose alternatives unless explicitly asked.

1. **Frozen pretrained encoders only.** No fine-tuning, no end-to-end training of any
   large model. Embeddings are extracted once and cached to disk.
2. **One cohort, one outcome, one primary metric.** Primary metric is AUPRC (event rate
   is 3–8%; AUROC flatters everything). Report AUROC too, but lead with AUPRC.
3. **One admission per patient**, the first qualifying one.
4. **Landmark is hospital admission time.** Every feature must derive from data
   timestamped at or before that moment.
5. **`config/cohort.yaml` is the contract.** Changing it requires a commit message
   explaining why. If a change is proposed mid-work, stop and flag it rather than editing.
6. **Nothing important lives in a notebook.** Notebooks import from `src/`, never the
   reverse. No analysis logic in `.ipynb`.

---

## Leakage is the primary failure mode

A beautiful AUROC here almost certainly means a leak. Treat every one of these as a
hard rule, not a guideline:

| Never | Instead |
|---|---|
| `mimic-iv-note/discharge.csv` | `radiology.csv` only, `charttime <= admittime` |
| Current-admission ICD codes | Comorbidities from **prior** admissions only |
| `chartevents` (ICU-only table — its presence *is* the outcome) | MIMIC-IV-ED `vitalsign` / `triage` |
| Labs after the landmark | Hard filter `charttime <= admittime` |
| CXRs after the landmark | Hard filter `StudyDateTime <= admittime` |

**Every function in `src/phantom/features/` must assert that its source timestamps are
≤ landmark, and the assertion must fail loudly.** When adding a feature, add the
assertion in the same commit.

**`RandomEncoder` is the permanent leak detector.** Under the null, random embeddings
must add nothing over structured features. If arm B beats arm A using `RandomEncoder`,
there is a leak — stop and find it. Keep this as a regression test forever; do not
delete it once real encoders land.

---

## Test-set discipline

- Patient-level split, 60/20/20, **frozen on disk** before any modeling.
- Prefer a temporal test split on `anchor_year_group` if the cohort supports it.
- **The test set is touched once.** All development, tuning, and iteration on validation.
- If you find yourself about to evaluate on test to check something, don't — flag it.
- Fit PCA on train only. Fit any scaler on train only.

---

## Build order

Phase 0 (current), in this sequence:

1. `src/phantom/cohort/labels.py` + `tests/test_labels.py` — outcome derivation and its
   edge cases. Smallest piece, highest bug density. Hand-built fixtures: death before
   ICU transfer, transfer at exactly 48h, discharge alive at 40h, transfer at 49h.
2. Repo scaffold + `pyproject.toml` + CI running `pytest`.
3. `src/phantom/encoders/base.py` — `Encoder` protocol and `RandomEncoder(dim=768)`,
   seeded by content hash so it is deterministic across runs.
4. `config/cohort.yaml` — inclusion criteria, committed.
5. `src/phantom/cohort/build.py` against MIMIC-IV Demo + MIMIC-IV-ED Demo.

Then **M2 is a go/no-go**: report N admissions and k events. The decision rule for
small k is already written in the roadmap — apply it once, before seeing any model
results, and record the decision with a date in `cohort.yaml`.

---

## Working style

- **Write the test first for anything involving time windows or outcome logic.**
  Everywhere else, tests can follow.
- **Small commits with real messages.** This repo is a hiring artifact; the git log
  is part of it.
- **Prefer boring, inspectable code** over clever code. pandas over custom classes.
  Explicit column names over dynamic construction.
- **Don't add dependencies casually.** Current set: pandas, pyarrow, lightgbm,
  scikit-learn, torch, transformers, pytest.
- **When something is ambiguous, ask rather than assume** — especially anything
  touching cohort definition, outcome definition, or splits. Silent assumptions in
  those three places are expensive to unwind later.
- **Don't expand scope to be helpful.** If a suggestion would add a second prediction
  target, a second cohort, a generative component, or any fine-tuning, say so and stop.
- The README is written early and kept current, with the headline result at the top
  and reproduction instructions that work from the **demo data alone**.

---

## Data layout

```
data/                       # gitignored, never committed
├── raw/                    # mimic-iv-demo/, mimic-iv-ed-demo/, openi/
├── interim/                # cohort.parquet, features.parquet
└── embeddings/             # {encoder_name}_{split}.npy + index parquet
```

Demo data is real MIMIC schema with ~100 patients. Code written against it scales to
the full dataset with a path change and nothing else. The demo **excludes free-text
notes** — develop text-encoder code against Open-i reports until credentialing clears.

Never commit anything from `data/`. Never paste patient-level rows into a commit
message, an issue, or a README.

---

## Open questions that block work

| # | Question | Blocks |
|---|---|---|
| R1 | Do MIMIC-CXR `StudyDate`/`StudyTime` share the per-patient date shift with MIMIC-IV `admittime`? Verify on the demo overlap. | Cohort assembly |
| R2 | GPU access — determines RAD-DINO vs. TorchXRayVision | Real encoders |
| R3 | Storage for MIMIC-CXR-JPG (~570 GB) — can it be subset via `RECORDS`? | Real encoders |
| R4 | Cohort size and event count | Everything after M2 |

R1 and R3 can each quietly cost a week. If work approaches either, stop and resolve first.
