# SSVR BrainBot

A local EEG and behavioral feature-analysis and classification workbench
on recorded or synthetic data. One workbench runs regression and
classification in parallel on the same EEG and behavioral features, so a
single dataset yields both a continuous value (the level) and a discrete
state (the category) at once, with envelope-based and phase-based features
compared side by side instead of in separate tools or sequential passes.

This is Aries Hilton's personal project, built from his June 15, 2023
article "Human Consciousness: A Classification and Regression, Problem
and Solution" (Astral Gateway edition 181). The article's licensing line
reads, verbatim: "The Software Code (Licensing Available through Aries
Hilton) Reach Him at SunSiteVR.com". SunSiteVR.com is the contact channel
named in the article. SunSiteVR LLC is not the owner, publisher, or
operator of this build. The "SSVR" in the name is the name as published
in the article, not a claim that this build is a company product.

## This is NOT a medical device

SSVR BrainBot is a research workbench for studying how EEG and behavioral
features relate to labeled states and values in recorded data. It never
loads live EEG hardware, never scores a person, and never outputs a
clinical scale value. It does not diagnose, treat, detect, measure, or
prove consciousness. It does not heal anyone.

Background the article reviewed: the Glasgow Coma Scale (GCS, 3 to 15;
below 8 indicates coma, above 13 indicates mild brain injury), the Coma
Recovery Scale-Revised (CRS-R, 0 to 23; below 9 indicates a vegetative
state, above 14 indicates a minimally conscious state), and the
Perturbational Complexity Index (PCI, 0 to 1; below 0.31 indicates
unconsciousness, above 0.44 indicates consciousness). These are clinical
scales the article reviewed. This tool does not compute them, and it
never presents its outputs as clinical scores or diagnoses.

## What it does

- Loads one CSV file: EEG channels as numeric columns over time, grouped
  into epochs, plus behavioral columns (eye opening, verbal response,
  motor response) and a discrete label column plus a numeric target column.
- Extracts four feature families per epoch: power spectrum (Welch method,
  relative band powers for delta, theta, alpha, beta, gamma, plus peak
  frequency), entropy (normalized spectral entropy), complexity (Hjorth
  mobility and complexity, Lempel-Ziv complexity), and connectivity
  (Pearson correlation and phase-locking value between channel pairs).
- Runs regression and classification in parallel on the same feature
  frame and the same train/test split. Regression defaults to linear
  regression, with MLP regressor and SVR available. Classification
  defaults to logistic regression, with MLP classifier and SVC available.
- Reports mean squared error and R-squared for regression, and accuracy,
  precision, recall, and F1-score for classification.
- Saves and reloads trained models with pickle, with a round-trip check
  that predictions are identical before and after reload. Pickle load is
  local-files-only: never load a model file from an untrusted source.
- Ships a tkinter GUI (File, Select, and Run menus, feature checkbuttons,
  model radiobuttons, status bar, matplotlib windows for EEG signals,
  features, and model evaluations) and a command-line interface over the
  same pipeline, so tests and recorded demo runs work headless.
- Stops cooperatively: Stop sets a flag the worker checks between stages.
  Python threads cannot be terminated from outside, so no terminate call
  exists anywhere in this code.

## Quick start

```sh
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# Generate the seeded synthetic demo CSV (no real EEG data needed)
python -m brainbot.cli --generate-demo demo/demo.csv

# Run the defaults: linear regression plus logistic regression, seed 42
python -m brainbot.cli --csv demo/demo.csv

# Try the other models and feature families
python -m brainbot.cli --csv demo/demo.csv --regression svm --classification svm
python -m brainbot.cli --csv demo/demo.csv --features power
python -m brainbot.cli --csv demo/demo.csv --features connectivity

# Negative controls: shuffled labels, permuted features
python -m brainbot.cli --csv demo/demo.csv --negative-control
python -m brainbot.cli --csv demo/demo.csv --permute-features

# Save models, reload them, verify identical predictions
python -m brainbot.cli --csv demo/demo.csv --save-models demo/models.pkl --load-models demo/models.pkl

# Launch the GUI
python -m brainbot.gui
```

## Recorded demo results (seed 42, 120 epochs, 55 features)

| Run | Regression | Classification |
| --- | --- | --- |
| Defaults (linear + logistic) | MSE 0.0053, R2 0.9807 | accuracy 1.0000, precision 1.0000, recall 1.0000, F1 1.0000 |
| MLP + MLP | MSE 0.1450, R2 0.4732 | accuracy 1.0000, F1 1.0000 |
| SVM + SVM | MSE 0.0292, R2 0.8939 | accuracy 1.0000, F1 1.0000 |
| Power spectrum only (27 features) | MSE 0.0036, R2 0.9871 | accuracy 1.0000, F1 1.0000 |
| Connectivity only (15 features) | MSE 0.2326, R2 0.1548 | accuracy 0.5333, F1 0.5052 |
| Shuffled labels (negative control) | MSE 0.3409, R2 -0.3205 | accuracy 0.4333, F1 0.4292 |
| Permuted features (negative control) | MSE 0.7600, R2 -1.7624 | accuracy 0.3667, F1 0.3747 |

The negative controls collapse as they must: shuffled labels fall to near
chance accuracy (chance is 0.333 for three classes) with R-squared near
zero, and permuted features do the same. If a shuffled run still scored
well, the pipeline would be leaking, and the proof would fail. The
feature-family comparison is also informative: envelope features carry
nearly all the signal in the synthetic demo, phase-only features carry
little, and the MLP regressor is genuinely weaker than linear regression
on this small dataset. The comparison across models is the point of the
workbench. Full logs: `demo/demo-default.log`, `demo/demo-all-models.log`,
`demo/gui-smoke/gui-smoke.log`.

## Model defaults

The article does not specify hyperparameters, so v1 records them here and
in every run log:

- MLP regressor and classifier: one hidden layer of 100 units, ReLU, Adam,
  max 1000 iterations, random state from the run seed.
- SVR: RBF kernel, C 1.0, epsilon 0.1.
- SVC: RBF kernel, C 1.0.
- Logistic regression: max 1000 iterations.
- All models train on features standardized with StandardScaler, fitted on
  the training split only. Split: 25 percent test, seed 42, stratified on
  the label, shared by regression and classification.

## Tests

```sh
pip install pytest
python -m pytest tests/ -q
```

25 tests: feature unit tests against synthetic signals with known answers
(a pure sine shows its power-spectrum peak at the known frequency; two
identical channels show connectivity near 1; two independent noise
channels show connectivity near 0), metric tests on a fixed tiny dataset
with hand-checked expected values, pipeline tests (defaults, feature
families, MLP and SVM, both negative controls, model save/load round
trip, CLI parity with the pipeline, stop flag), and the GUI smoke test
run under Xvfb with screenshots in `demo/gui-smoke/`.

## Claims, implications, methods, proofs

Patent-office form, per the name sheet. A claim without a proof is
labeled unproven, never quietly dropped or quietly asserted.

### Claims

- C1. A single workbench runs regression and classification in parallel
  on the same EEG and behavioral features, returning both a continuous
  value and a discrete state from one dataset. PROVEN by P1.
- C2. Envelope-based features (power spectrum) and phase-based features
  (connectivity) are extracted from the same EEG record and can be used
  separately or combined for both model types. PROVEN by P2.
- C3. A user can load CSV EEG and behavioral data, select features and
  models, train and test, save and reload models, and view the signals,
  the features, the predictions, and the evaluations in one GUI.
  PROVEN by P3.
- C4. Results are comparable across models and against reference measures
  through reported metrics: mean squared error and R-squared for
  regression; accuracy, precision, recall, and F1-score for
  classification. PROVEN by P4.
- C5. 3D overlays of acquired data can be combined with an LLM trained on
  the patterns identified in them. UNPROVEN. Stated direction in the
  article with no code, library, or data format behind it. Out of v1
  scope; no proof exists and none is specified for v1.
- C6. The article's investor section claims the software can "read and
  write human consciousness" and help "heal people who are in a coma
  or have mental problems". UNPROVEN and excluded from v1 by design.
  The build does not carry these claims. The strongest true version is
  the research workbench described above.

### Implications

- If C1 holds, one dataset answers two questions at once (what state,
  and how much), and disagreements between the regression and
  classification outputs become informative instead of invisible.
- If C2 holds, the workbench can show which feature family carries the
  signal for a given dataset, by comparing envelope-only, phase-only,
  and combined runs.
- If C3 holds, the full loop from raw CSV to evaluated models is operable
  by a researcher without writing code, while the same pipeline stays
  callable from a command line for recorded runs.
- If C4 holds, model choice stops being a matter of taste: every model
  reports the same metrics on the same split, so choices are comparable.
- C6 has no implication for the build because the build does not carry
  it. Its only implication is a boundary: the README and the GUI both
  state plainly that the tool does not detect, measure, or prove
  consciousness and does not diagnose or treat anyone.

### Methods

Python with numpy, pandas, scipy, scikit-learn, matplotlib, tkinter,
pickle, os, and threading, as stated in the article, with real submodule
imports and matplotlib.backends.backend_tkagg for the embedded plots.
The printed code in the article is not runnable as printed (typo in an
import, missing imports, comment-only stub bodies, a thread terminate
call that cannot work, inconsistent indentation), so v1 is a clean
reimplementation from the stated design, not a quote of the printed code.
Those are defects of the copy as received, never the author's errors,
and never a cap on the build's scope.

### Proofs

- P1 (for C1): recorded demo run on the seeded synthetic CSV. Both
  models train on the same feature frame and the same split; the run
  log records both metric sets. Negative controls recorded alongside.
  See `demo/demo-default.log` and `demo/demo-all-models.log`.
- P2 (for C2): unit tests with known synthetic signals, plus
  envelope-only, phase-only, and combined runs on the synthetic CSV,
  each with a recorded metric set. See `tests/test_features.py` and
  `demo/demo-all-models.log`.
- P3 (for C3): GUI smoke test, recorded as a run log with screenshots:
  launch, load the synthetic CSV, select features and models, run to
  completion, save models, reload models, stop cleanly. See
  `demo/gui-smoke/gui-smoke.log` and `demo/gui-smoke/*.png`. CLI parity
  test: the same pipeline from the command line on the same CSV and
  seed produces identical metrics. See `tests/test_pipeline.py`.
- P4 (for C4): metric test on a fixed tiny dataset with hand-checked
  expected values for MSE, R-squared, accuracy, precision, recall, and
  F1. See `tests/test_metrics.py`.
- P5 (for C5): no proof exists and none is specified for v1. C5 stays
  UNPROVEN.
- P6 (for the C6 boundary): negative control by inspection. The recorded
  demo run logs contain no diagnosis, GCS, CRS-R, PCI, or coma output,
  and the GUI code contains no clinical-scale output. The single
  "consciousness" match in the run logs is the GUI window title itself,
  which is the article's own window title as prescribed by the design,
  not a measurement output. See `docs/BUILD_REPORT.md`.

## Open questions carried from the name sheet

1. Repo home: Frozen-In-Flames/ssvr-brainbot. Shipped as v1.0.0.
2. Build order: CLI core first, tkinter GUI on top of the same pipeline.
3. Synthetic-data demo: a seeded in-repo generator, so the demo is
   reproducible without any real EEG data.
4. Model defaults: recorded above and in every run log.
5. Colab proof of concept: the article names a Google Colab
   proof-of-concept link ("View The Google Code Collab for Proof Of
   Concept"), but the link target is not recoverable from the fetched
   page text, and the page text contains no Colab URL. The notebook is
   therefore not verifiably reachable, and the clean reimplementation
   stands on the article text alone. Not a blocker.
6. License: Apache-2.0, the program default.
7. LLM on 3D overlays: a v2 direction at most, only with its own proof
   spec. Never claimed in v1 copy.
8. SSVR prefix: kept as published in the article.
9. Investor-section language: appears nowhere in v1 public copy.
10. Clinical-scale numbers: recorded in this README only as article
    review content. The build does not compute or display them.

## License

Apache-2.0. See LICENSE.
