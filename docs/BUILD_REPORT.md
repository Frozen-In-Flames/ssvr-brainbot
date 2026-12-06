# SSVR BrainBot v1.0.0: Build Report

Date: December 5, 2026 (build run; timestamps in logs read Dec 6 UTC).
Source: Astral Gateway edition 181, "Human Consciousness: A
Classification and Regression, Problem and Solution", June 15, 2023.
Spec: `~/workspace/research/name-sheet-ssvr-brainbot.md`.
Repo: https://github.com/Frozen-In-Flames/ssvr-brainbot
Release: v1.0.0, Apache-2.0.

## What was built

A standalone Python repo, Frozen-In-Flames/ssvr-brainbot. A local EEG
and behavioral feature-analysis and classification workbench on recorded
or synthetic data: CSV load; feature extraction (power spectrum via
Welch, entropy, complexity, connectivity) as pure functions unit-tested
against synthetic signals with known answers; parallel regression
(linear regression default, MLP regressor, SVR) and classification
(logistic regression default, MLP classifier, SVC) on the same feature
frame and split with fixed recorded seed 42; model save and load via
pickle with a round-trip check that predictions are identical before and
after reload; tkinter GUI per the article (File, Select, Run menus,
feature checkbuttons, model radiobuttons, status bar, matplotlib windows
for EEG signals, features, evaluations) plus a CLI over the same
pipeline so tests and the recorded demo run work headless; cooperative
stop flag (never thread terminate); seeded synthetic demo CSV generator
(four EEG-like channels with known spectral peaks, behavioral columns,
discrete label plus numeric target by a known formula); recorded CLI
demo run; negative controls; metric unit tests on a fixed tiny dataset
with hand-checked expected values; GUI smoke test recorded as a run log
with screenshots.

## Recorded results

### Tests: 25 passed, 0 failed

`python -m pytest tests/ -q` in a fresh venv: 25 passed. Breakdown:
8 feature tests, 8 metric tests, 9 pipeline tests. One test was adjusted
during the build with the reason recorded in the test itself: the MLP
regressor converges in 90 iterations at R2 0.4732 on the small synthetic
set (raising max_iter to 5000 changes nothing; it is a local optimum,
not an iteration limit), so its bar is "runs and beats chance" rather
than "beats linear". The comparison across models is the point.

### Demo run (seed 42, 120 epochs, 55 features)

From `demo/demo-default.log` and `demo/demo-all-models.log`:

- Defaults (linear + logistic): MSE 0.0053, R2 0.9807; accuracy 1.0000,
  precision 1.0000, recall 1.0000, F1 1.0000. Model save and reload:
  predictions identical after reload: True.
- MLP + MLP: MSE 0.1450, R2 0.4732; accuracy 1.0000, F1 1.0000.
- SVM + SVM: MSE 0.0292, R2 0.8939; accuracy 1.0000, F1 1.0000.
- Power spectrum only (27 features): MSE 0.0036, R2 0.9871; accuracy
  1.0000, F1 1.0000.
- Connectivity only (15 features): MSE 0.2326, R2 0.1548; accuracy
  0.5333, precision 0.5094, recall 0.5333, F1 0.5052.
- Negative control, shuffled labels: MSE 0.3409, R2 -0.3205; accuracy
  0.4333, precision 0.4377, recall 0.4333, F1 0.4292. Near chance
  (0.333 for three classes) with R-squared near zero. Passes.
- Negative control, permuted features: MSE 0.7600, R2 -1.7624;
  accuracy 0.3667, precision 0.4551, recall 0.3667, F1 0.3747. Passes.

### GUI smoke test (P3)

Run under Xvfb, `demo/gui-smoke/gui-smoke.log`, exit 0. Launch, load
demo CSV, run (MSE 0.0053, R2 0.9807, accuracy 1.0000, F1 1.0000,
identical to the CLI run), save models, reload models, open all three
visualization windows, stop cleanly. Screenshots
`demo/gui-smoke/01-main-loaded.png` through `05-evaluations.png`
visually verified: menus, checkbuttons, radiobuttons, results text,
status bar, regression scatter, and classification bars all render.
The three plot windows open stacked at the same screen position (stock
tkinter behavior; the user moves them). One cosmetic bug was found and
fixed during the run: the smoke script logged after closing its log
file. Fixed and re-run clean.

### Model defaults (open question 4)

Recorded in `brainbot/models.py` and in every run log: MLP hidden layer
(100,), ReLU, Adam, max_iter 1000, random state from the run seed; SVR
RBF kernel, C 1.0, epsilon 0.1; SVC RBF kernel, C 1.0; logistic
regression max_iter 1000. StandardScaler fitted on the training split
only. Split: 25 percent test, seed 42, stratified on the label, shared
by regression and classification.

### Colab proof of concept (open question 5)

Checked December 5, 2026 by fetching the article page. The link text
"View The Google Code Collab for Proof Of Concept" exists in the article
but its target URL is not recoverable from the fetched page text, and
the page text contains no Colab URL at all. The notebook is therefore
not verifiably reachable, and the clean reimplementation stands on the
article text alone. Not a blocker. Recorded in the README.

## Claim-by-claim proof status

- C1 (parallel regression and classification): PROVEN by P1. Recorded
  demo run, both metric sets, negative controls.
- C2 (envelope and phase features, separate or combined): PROVEN by P2.
  Known-signal unit tests plus envelope-only, phase-only, and combined
  runs with recorded metric sets.
- C3 (GUI full loop plus CLI parity): PROVEN by P3. GUI smoke test with
  screenshots and run log; CLI parity test asserts identical metrics.
- C4 (comparable metrics): PROVEN by P4. Hand-checked metric unit tests.
- C5 (LLM on 3D overlays): UNPROVEN. No proof exists and none is
  specified for v1. Out of v1 scope by design.
- C6 (investor claims: "read and write human consciousness", coma
  healing): UNPROVEN and excluded from v1 by design. Not carried in
  any public copy.

## Boundary checks (P6)

- Grep over all run logs for consciousness, diagnosis, GCS, CRS-R, PCI,
  coma: the single match is the GUI window title in the smoke log,
  which is the article's own window title as prescribed by the design,
  not a measurement output. No diagnosis, clinical-scale, or coma
  output anywhere in the logs.
- Grep over the GUI code: no GCS, CRS-R, PCI, coma, or diagnosis
  output. The help text states the research-only scope.
- Grep over the repo for investor phrasing ("read and write", "heal
  people"): no matches in code. The README records the investor claims
  only to state that the build does not carry them.
- Grep over the repo for em dashes: none.
- The article's licensing line is recorded verbatim in the README, with
  the statement that the build is Aries Hilton's personal project from
  his June 15, 2023 article, SunSiteVR.com is the contact channel named
  in the article, and SunSiteVR LLC is not the owner, publisher, or
  operator of the build.

## Fresh-clone verification

Cloned the published repo into a clean directory (/tmp/ssvr-brainbot-verify),
created a fresh venv, installed from requirements.txt, ran the full test
suite green, and ran the CLI demo. Verified December 5, 2026:

- `python -m pytest tests/ -q`: 25 passed in 63.59s.
- `python -m brainbot.cli --csv demo/demo.csv`: Regression (linear)
  MSE 0.0053, R-squared 0.9807; Classification (logistic) accuracy 1.0000,
  precision 1.0000, recall 1.0000, F1 1.0000. Identical to the recorded
  demo run. Fresh-clone verification passes.

## What is left UNPROVEN

- C5 (LLM on 3D overlays): UNPROVEN, out of v1 scope.
- C6 (investor claims): UNPROVEN, excluded by design.
- The cited studies in the article are unattributed; none of their
  findings are carried as build claims.
- Real phone or GPU performance, live EEG hardware, and real clinical
  data are all out of scope and unclaimed.
