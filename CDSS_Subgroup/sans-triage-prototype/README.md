# SANS triage prototype (v0.1)

Synthetic astronaut cohort + rule-based SANS triage for the OSDR AI/ML AWG CDSS subgroup.
Synthetic data only. Not clinical guidance.

**What it does**
1. Makes 2,000 synthetic astronauts calibrated to published ISS SANS cohorts.
2. Simulates in-flight eye exams (FD10–R−30) with OCT and refraction noise.
3. Triages each exam into Tier 0–3 using NASA's SANS categories, with the reason for each tier.
4. Checks realism against the literature, tests noise and threshold sensitivity.
5. Exports blinded vignettes for clinician grading (Cohen's kappa).

**Run**
```bash
pip install -r requirements.txt
jupyter notebook notebooks/01_sans_triage_demo.ipynb
```
Or Colab: upload `notebooks/SANS_triage_prototype_colab.ipynb` → Run all.

**Files**
```
sans_cdss/parameters.py   every number + source + kind (reported / derived / assumption)
sans_cdss/generator.py    synthetic astronauts and exams
sans_cdss/triage.py       tier rules
sans_cdss/evaluate.py     checks
sans_cdss/vignettes.py    clinician packet
docs/                     variables, pipeline + tier diagram, limitations, references
outputs/                  data, figures, provenance table
```

**Results (n = 2,000, seed 0)**
* Tiers: 18% / 43% / 36% / 3% (Tier 0 / 1 / 2 / 3).
* Prevalences within ~1 point of published (tuned).
* FD30 vs FD150 ΔTRT correlation 0.90 vs 0.89 published (Carter 2026, not tuned).
* ~15% of exams change tier on re-measurement, mostly near 20 µm.

**Sources and assumptions**
* 55 parameters: 21 taken directly from papers, 11 calculated from them, 23 assumptions.
* Every value, its source and kind: `sans_cdss/parameters.py` (also `outputs/parameter_provenance.csv`).
* Full citations + DOIs (12 papers): `docs/REFERENCES.md`.
* Least-supported assumptions (no published value; placeholders for clinician review):
  share of moderate globe flattening (0.30), distorted vision given macular folds (0.15),
  visual field loss once dTRT >= 100 um (0.25), "beyond correction" refraction limit (+1.75 D),
  risk-allele frequencies (verify in gnomAD).
* Dependencies: optic cup volume and risk alleles feed one disc-edema susceptibility score
  through a Gaussian copula (`generator.make_astronauts`); other signs depend on edema status
  through conditional probabilities.

**Main limitations:** small source cohorts, in-flight only, one eye, assumed swelling trajectory
(exponential rise). See `docs/PIPELINE.md`.

**Coding conventions**
* Python 3, PEP 8 style, checked with flake8 (79-character lines; config in `setup.cfg`).
  Run `flake8 sans_cdss` before committing.
* Google-style docstrings (Args / Returns) on every module, class and function.
* Descriptive variable names (3+ characters); imports at the top of each file.
* Literature-based numbers live in `parameters.py`. A few modelling constants (clipping ranges,
  onset windows, small noise terms) are still inline in `generator.py`; moving them to
  `parameters.py` is a to-do.
* Units in names: `_um` (micrometres), `_D` (diopters), `_mmhg`, `_days`.
* Seeded random generators: same seed gives identical output.
* Truth vs measured kept separate (`dtrt_true` vs `dtrt_obs`).

**Contact**
Vishnu Avanthsa, Vishnu.avanthsa@rockets.utoledo.edu (or the CDSS subgroup forum).
Author: Vishnu Avanthsa. AI-assisted review/readability edits; logic is the author's, parameters cited where applicable