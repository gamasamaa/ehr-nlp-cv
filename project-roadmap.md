# Project Roadmap — Multimodal Clinical Deterioration Prediction

*Engineering companion to `masters-project-reference.md`*
*Drafted August 2026*

> **What this is:** the path from zero code to a finished, defensible v1. Milestone-based, not date-based, because the teaching load will make dates lie. Each milestone has a *definition of done* — a thing that either exists or doesn't.

---

## 0. The unblocking result

The reference doc treats PhysioNet credentialing as the gate. **It isn't.** Everything up to and including a working end-to-end pipeline can be built on open data:

| Need | Open substitute | Access |
|---|---|---|
| MIMIC-IV schema, cohort logic, labs | **MIMIC-IV Clinical Database Demo v2.2** (100 patients, ~15 MB) | No credentialing |
| ED vitals, triage, disposition | **MIMIC-IV-ED Demo v2.2** (100 patients) | No credentialing |
| Paired CXR + radiology report | **Open-i / IU X-ray** (~3.9k image-report pairs) | No credentialing |

The demo subject_ids were deliberately chosen to overlap with MIMIC-CXR, so cohort code written against the demo scales to the full dataset with a path change and nothing else.

**Consequence:** file the credentialing application on day one, then ignore it. It arrives when it arrives, and by then the pipeline is waiting for it.

> The demo **excludes free-text notes**. Text-encoder code is developed against Open-i reports, then pointed at MIMIC-IV-Note `radiology.csv` once credentialed.

---

## 1. The design decision that makes everything else easy

**Define an `Encoder` protocol before writing any encoder.**

```python
# src/phantom/encoders/base.py
from typing import Protocol
import numpy as np

class Encoder(Protocol):
    name: str
    dim: int
    def encode(self, batch: list) -> np.ndarray:  # -> (len(batch), dim)
        ...
```

Then write `RandomEncoder(dim=768)` as the first implementation. It returns noise seeded by content hash.

This is not a toy. It means:

- The **entire pipeline** — cohort → features → embeddings → fusion → evaluation → ablation table — can be built, tested, and debugged before any real model or real data exists.
- Swapping RAD-DINO for BiomedCLIP later is a one-line config change, not a refactor.
- Under the null hypothesis, `RandomEncoder` embeddings should add *nothing* over structured features. **If your pipeline shows an improvement from random embeddings, you have a leak.** This is the single best bug detector in the project — keep it as a permanent regression test.

Ship `RandomEncoder` first. Everything else is downstream.

---

## 2. Repo scaffold

```
phantom/
├── README.md                  # the hiring artifact — write it early, keep it current
├── pyproject.toml
├── config/
│   ├── cohort.yaml            # FROZEN inclusion criteria, version-controlled
│   └── encoders.yaml          # model IDs, dims, batch sizes
├── data/                      # gitignored, never committed
│   ├── raw/                   # mimic-iv-demo/, mimic-iv-ed-demo/, openi/
│   ├── interim/               # cohort.parquet, features.parquet
│   └── embeddings/            # {encoder_name}_{split}.npy + index parquet
├── src/phantom/
│   ├── cohort/
│   │   ├── build.py           # admissions -> cohort rows
│   │   └── labels.py          # outcome derivation, isolated and testable
│   ├── features/
│   │   ├── structured.py      # labs + ED vitals + demographics
│   │   ├── text.py            # note selection -> embedding
│   │   └── image.py           # CXR selection -> embedding
│   ├── encoders/
│   │   ├── base.py            # Encoder protocol + RandomEncoder
│   │   ├── raddino.py
│   │   └── clinical_text.py
│   ├── models/fusion.py
│   ├── eval/
│   │   ├── metrics.py         # AUROC, AUPRC, Brier, calibration
│   │   └── bootstrap.py       # paired bootstrap for arm comparison
│   └── cli.py                 # `phantom cohort build`, `phantom embed`, `phantom eval`
├── scripts/
│   └── extract_embeddings.py  # the HPC-course artifact
├── tests/
│   └── fixtures/              # tiny synthetic MIMIC-shaped CSVs, committed
└── notebooks/                 # exploration only; nothing important lives here
```

Two rules that keep this a portfolio piece rather than a notebook graveyard:

1. **Nothing important lives in a notebook.** Notebooks call into `src/`, never the reverse.
2. **`config/cohort.yaml` is the contract.** Changing it requires a commit message explaining why. This is how you enforce §7 of the reference doc against yourself.

---

## 3. Cohort specification — a strawman ready to freeze

The reference doc is right that cohort churn is where these projects die. So here is a complete, defensible definition. **Adopt it, or change it once and then stop.**

### Landmark: hospital admission time (ED disposition)

This is the strongest choice available, and it's not the obvious one. Rationale:

- MIMIC-CXR is drawn from **BIDMC emergency department** patients (2011–2016). The natural cohort is therefore *adults admitted to hospital through the ED* — the modalities line up with the population for free.
- The ED CXR is already taken at this moment. No awkward "CXR within ±24h of some abstract index time" window.
- It corresponds to a **real clinical decision**: ward or ICU? That makes the outcome clinically meaningful, which is where the MD becomes load-bearing.
- It avoids the mess of a 24h observation window, where you must exclude patients who already deteriorated inside the window.

### Inclusion

- Age ≥ 18 at admission
- Hospital admission originating from the ED (linkable to a MIMIC-IV-ED `stay_id`)
- **Not** admitted directly to an ICU (they cannot "transfer to ICU")
- ≥ 1 chest radiograph with `StudyDateTime` in `[ED arrival, admission time]`
- ≥ 1 lab result in the ED encounter
- **One admission per patient** — take the first qualifying one. Prevents within-patient leakage across splits.

### Outcome

Binary. Positive if **either** occurs within 48 hours of admission time:
- Transfer to an ICU (`icustays.intime` within window), or
- In-hospital death (`admissions.deathtime` within window)

Censoring: discharge alive before 48h counts as negative. Note this in the README; it is the standard convention and defensible, but state it rather than hide it.

### Expected scale — measure this before building anything else

MIMIC-CXR covers 2011–2016; MIMIC-IV covers 2008–2019. The intersection is partial. Realistic guess for the linked, ED-admitted, non-direct-ICU cohort: **tens of thousands of admissions, event rate roughly 3–8%.**

**This number is project-defining and it is cheap to compute.** See M2.

---

## 4. Milestones

### M0 — Credentialing filed *(day one, 2 hours)*
Start CITI human-subjects training and the PhysioNet application. An MD clears easily; the clock starts at application.
**Done when:** application submitted, CITI in progress.

### M1 — Repo + protocol + random encoder *(one weekend)*
Scaffold above. `Encoder` protocol. `RandomEncoder`. CI running `pytest` on synthetic fixtures. README stub stating the research question in one sentence.
**Done when:** `pytest` is green and `phantom --help` prints.

### M2 — Cohort code on demo data, and the count 🔴 **GO / NO-GO**
Implement `cohort/build.py` and `cohort/labels.py` against the MIMIC-IV + MIMIC-IV-ED demos. Unit-test label derivation against hand-constructed edge cases (death before ICU transfer; ICU transfer at exactly 48h; discharge at 40h).

Then, once credentialed, run it on the full data and report **N and event count**.

**Done when:** you can state "N admissions, k events (x%)" out loud.

**Decision rule:**
- **k ≥ 1000 events** — proceed as designed, ablation is adequately powered.
- **300 ≤ k < 1000** — proceed, but pre-commit to reporting the ablation with paired bootstrap CIs and interpreting small differences as null. This is still an honest, publishable-shaped result.
- **k < 300** — loosen the CXR window to ±24h of admission, or broaden the outcome (add vasopressor initiation or mechanical ventilation). Do this **once**, before seeing any model results.

> Deciding this *before* modeling is what separates an honest ablation from a fishing expedition. Write the decision into `config/cohort.yaml` with the date.

### M3 — Structured baseline
Feature block: demographics; ED triage vitals (MIMIC-IV-ED `vitalsign` / `triage`); ED-window labs aggregated as first/last/min/max/count per analyte over ~20 common analytes; prior-admission comorbidity flags.

Model: LightGBM plus a regularized logistic regression as a sanity floor.

**Done when:** patient-level train/val/test split is frozen on disk, and you have a test AUROC with a bootstrap CI. **This is arm A. Everything after is measured against it.**

### M4 — Text arm, end to end with RandomEncoder
Wire `features/text.py` → `RandomEncoder` → fusion → eval. Produce the three-row ablation table with fake embeddings.

**Done when:** arm B ≈ arm A within noise. If it isn't, find the leak before continuing.

### M5 — Real encoders
Swap in real models (§6). Recompute embeddings once, cache to `data/embeddings/`.

**Done when:** embeddings are on disk and every downstream experiment runs in **under two minutes on a laptop**. This is the property that makes the project survive a teaching load — protect it.

### M6 — The ablation
Arms A / A+text / A+text+image. Paired bootstrap over test-set patients for each pairwise difference. Report ΔAUROC and ΔAUPRC with CIs.

**Done when:** the table exists with CIs, and you can say in one sentence what it shows — including if that sentence is "the image adds nothing beyond the report."

### M7 — Evaluation depth
Calibration curves + Brier score per arm. Subgroup breakdown by sex, age band, race/ethnicity, insurance. Failure-case review: pull 20 high-confidence errors and read the notes and images yourself.

**The failure-case section is the part of this project a CS student cannot write.** Give it real space in the writeup — it is the strongest single piece of evidence that your MD is doing technical work.

### M8 — Artifacts
README with the result up top. Reproduction instructions that work from the demo data alone. A short writeup. Frozen tag.

---

## 5. Leakage traps — read before writing `features/`

Every one of these is a way to get a beautiful AUROC that means nothing.

| Trap | Why it leaks | Fix |
|---|---|---|
| **Discharge summaries** (`mimic-iv-note/discharge.csv`) | Written at discharge. Contains the outcome verbatim. | Use **only** `radiology.csv`, timestamped ≤ admission time. |
| **Current-admission ICD codes** | Assigned at discharge for billing. | Comorbidities from **prior** admissions only. |
| **`chartevents` vitals** | ICU-only table in MIMIC-IV. Its presence *is* the outcome. | ED vitals from MIMIC-IV-ED. Never touch `chartevents`. |
| **Labs after the landmark** | Trivially post-hoc. | Hard filter `charttime <= admittime`, asserted in a test. |
| **Multiple admissions per patient** | Same patient in train and test. | One admission per patient (§3). |
| **Late CXRs** | A repeat film at hour 30 exists *because* they got sick. | Hard filter on `StudyDateTime <= admittime`. |
| **Prior-report references** | Reports say "compared to prior study..." — not leakage per se, but induces patient-level correlation. | Fine given one-admission-per-patient; note it as a limitation. |

Add an assertion in `features/` that every feature's source timestamp is ≤ landmark. Make it fail loudly.

---

## 6. Encoder choices

Pick after resolving compute access (§8 of the reference doc), but these are the defaults.

### Vision — CXR

**Default: `microsoft/rad-dino`** — ViT-B/14, 87M params, 768-d CLS embedding, DINOv2-style, pretrained on ~880k chest radiographs. Loads via HuggingFace `transformers`, runs frozen. Strong linear-probe performance on CXR benchmarks.

Alternatives if compute is thin or you want a second arm:
- **`torchxrayvision`** DenseNet-121 — 1024-d, pip-installable, CPU-tolerable. Good fallback and a good sanity comparator.
- **BiomedCLIP** — weaker than RAD-DINO on pure CXR linear probing, but gives you a text tower from the same embedding space if you ever want image-report retrieval.

> **Known limitation worth stating in the writeup:** recent work finds that CLS-token pooling in frozen CXR foundation models discards small-lesion signal. That's a real cost of the frozen-encoder decision — but it's a *stated, defensible* cost, and it cuts in a specific direction: it makes arm C look worse, which means a null result on the image arm is partly attributable to pooling rather than to the report already containing everything. Say so explicitly. Anticipating your own confound is exactly the sophistication that makes this project read as research rather than a tutorial.

### Text — radiology reports

**Default: `emilyalsentzer/Bio_ClinicalBERT`**, mean-pooled over the Findings + Impression sections. Pretrained on MIMIC notes, 768-d, well-understood, fast.

Radiology reports are short — usually well under 512 tokens — so the long-context problem that motivates Clinical-Longformer mostly doesn't bite here. Don't reach for it unless you measure truncation and find it matters.

Worth adding as a **second text encoder** rather than a replacement: a general-purpose sentence embedding model (`all-mpnet-base-v2` or a GTE/MedEmbed variant). "Does clinical-domain pretraining actually beat a generic sentence encoder on this task?" is a cheap extra row in the ablation table and a question interviewers find interesting. Both fit the same protocol, so it costs one config line.

### Fusion head

Concatenate: `[structured_features, PCA₆₄(text_emb), PCA₆₄(image_emb)]` → **LightGBM**.

PCA-reducing the embeddings before fusion does two things: it keeps the model class *identical* across all three arms (so the ablation isolates the feature set, not the architecture), and it prevents 768 dense dimensions from swamping ~150 structured features. Fit PCA on train only.

Report a small MLP as a secondary head if time allows, but the single-model-class ablation is the cleaner scientific claim.

---

## 7. Evaluation protocol — decide now, not after seeing results

- **Split:** patient-level, 60/20/20. Prefer a temporal test split using `anchor_year_group` if the cohort supports it — temporal generalization is a stronger claim and costs nothing.
- **Touch the test set once.** All development on validation.
- **Primary metric:** AUPRC. At a 3–8% event rate, AUROC flatters everything. Report AUROC too, because it's what everyone asks for, but lead with AUPRC.
- **The one number for interviews:** ΔAUPRC of arm C over arm B, with its 95% CI. That is the project's actual finding.
- **Arm comparison:** paired bootstrap over test patients (resample patients, recompute both arms' metrics on the same resample, take the difference). Paired CIs are far tighter than comparing two marginal CIs, and comparing overlapping marginal CIs is a common and wrong analysis.
- **Calibration:** reliability curve + Brier per arm. Cheap, and it's the section that signals clinical seriousness.

---

## 8. Course alignment

**HPC course → `scripts/extract_embeddings.py`.** This is a genuinely good HPC project, not a retrofit:

- Embarrassingly parallel over ~10⁴–10⁵ DICOM/JPG files
- Real bottleneck analysis: JPEG decode is often CPU-bound while the GPU starves — measurable, fixable, and a great profiling narrative
- Concrete deliverables: throughput scaling curve vs. DataLoader workers; multi-GPU `DistributedDataParallel` or multi-process sharding; `torch.profiler` traces; mixed-precision comparison; a before/after wall-clock number

Frame the deliverable as *"reduced full-cohort embedding extraction from X hours to Y minutes,"* which is both an HPC result and a line in your project README.

**Social impact course →** framing document: the clinical problem, the PR health-system stakes, the Spanish/code-switched gap that phase two targets. Mostly writing, and it doubles as your independent-study proposal draft.

**Disclose both.** Reference doc §5 is right and this is worth restating: scope expands, everyone knows, get it in writing.

---

## 9. What to write this week

In order. None of it requires credentialing.

1. `git init`, scaffold from §2, `pyproject.toml` with pandas / pyarrow / lightgbm / scikit-learn / torch / transformers.
2. Download MIMIC-IV Demo v2.2 and MIMIC-IV-ED Demo v2.2 into `data/raw/`.
3. `config/cohort.yaml` — paste §3 into it. Commit. This is the scope contract made executable.
4. `src/phantom/encoders/base.py` — the `Encoder` protocol and `RandomEncoder`.
5. `src/phantom/cohort/labels.py` + `tests/test_labels.py` — outcome derivation and its edge cases, tested against hand-built fixtures. Start with labels rather than cohort assembly: it's the smallest piece with the highest bug density, and getting it right early prevents silently re-running everything later.
6. File the PhysioNet application.

Then M2, and the count decides the rest.

---

## 10. Roadmap-specific open questions

Supplements §8 of the reference doc; these block specific milestones rather than the proposal.

| # | Question | Blocks |
|---|---|---|
| R1 | Do MIMIC-CXR `StudyDate`/`StudyTime` share the per-patient date shift with MIMIC-IV `admittime`? *(Believed yes — this is what makes linkage possible — but verify on the demo overlap before building on it.)* | M2 |
| R2 | GPU access — determines RAD-DINO vs. TorchXRayVision | M5 |
| R3 | Storage for MIMIC-CXR-JPG (~570 GB). Can you stream/subset via the `RECORDS` file rather than pulling everything? | M5 |
| R4 | Cohort size and event count | Everything downstream of M2 |

R1 and R3 are the two that could quietly cost a week each. Check them early.
