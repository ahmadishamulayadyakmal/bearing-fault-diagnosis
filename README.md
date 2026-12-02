# Bearing Fault Diagnosis from Vibration Signals

**Case:** a bearing that is about to fail vibrates differently from a healthy one —
and an inner-race fault vibrates differently from a ball or outer-race fault.
Can the fault type be read from a short vibration burst, before the bearing
destroys itself or the machine around it? This project answers that on the
classic CWRU bearing dataset: 4-way classification (healthy / inner race /
ball / outer race) from 2,048-sample (~0.17 s) windows of drive-end
accelerometer data.

## Results (headline)

The headline is the **leave-one-load-out (LOCO)** number: train on three motor
loads, test on the fourth, so the test load — its speed, its files — is
genuinely unseen. Windows from the same recording are near-duplicates, so a
random window split leaks and flatters (the CNN scores a perfect 1.0000 on it).
A new fault size is a much harder jump than a new load: leave-one-size-out
accuracy collapses to ~0.46–0.48 for both models.

**The headline depends on the environment — there is no single winner.**
Same code, same data, same seed (42):

| Environment | LOCO pooled accuracy (macro-F1) | Winner |
|---|---|---|
| Local CPU, 2026-11-30 | CNN **0.9558** (0.9552) vs HistGB 0.9429 (0.9435) | CNN |
| Kaggle T4, 2026-12-02 (NB04 v2) | HistGB **0.9871** (0.9871) vs CNN 0.9763 (0.9761) | HistGB |

Local: CNN wins 0.9558 vs 0.9429; Kaggle T4: HistGB wins 0.9871 vs 0.9763 —
**the winner order is not robust across environments.** The gap is small
(±0.01–0.02) and both models sit above 0.94 in both environments, so the
honest claim is "both models clear 0.94 LOCO; which one is ahead depends on
the run environment", not "CNN wins". The per-fold numbers move too: the
baseline's no-load fold is 0.7888 locally but 0.9612 on Kaggle, and the CNN's
load-3 fold (12 epochs) is 0.9064 locally but 0.9787 on Kaggle. See
[`outputs/kaggle/`](outputs/kaggle/) for the Kaggle session tables and
[`docs/model-card.md`](docs/model-card.md) for the full per-fold comparison.

**Robustness (Notebook 04 §3, Kaggle T4, NB04 v2):** the CNN LOCO re-run
with seeds 1 and 7 gives pooled 0.9741 and 0.9784 (seed 42: 0.9763) —
mean 0.9763 ± 0.0022. All three seeds sit below HistGB's 0.9871, so on
Kaggle the HistGB lead is seed-robust; the flip is across environments, not
across seeds. CNN LOSO (new, seed 42) collapses like the baseline: mean
accuracy 0.4775 / macro-F1 0.3940 vs HistGB 0.4571 / 0.3532 — the CNN is
better on the unseen 0.007" size (0.6923 vs 0.4060) but worse on 0.021"
(0.3810 vs 0.6320). One more caveat: the CNN number itself drifts a little
between identical T4 runs — NB04 v1 gave pooled 0.9752, v2 gave 0.9763
(same code, same seed 42); HistGB is bit-identical across runs.

### Local run (CPU, 2026-11-30, seed 42)

| Model | Protocol | Accuracy | Macro-F1 |
|---|---|---|---|
| 1D-CNN (raw windows) | **Leave-one-load-out, pooled 4 folds** | **0.9558** | **0.9552** |
| HistGradientBoosting + handcrafted features | Leave-one-load-out, pooled 4 folds | 0.9429 | 0.9435 |
| HistGradientBoosting + handcrafted features | Leave-one-fault-size-out (mean of 3 sizes) | 0.4814 | 0.3899 |
| HistGradientBoosting + handcrafted features | Random window split (inflated, comparison only) | 0.9785 | 0.9785 |
| 1D-CNN (raw windows) | Random window split (inflated, comparison only) | 1.0000 | 1.0000 |

### Kaggle run (T4, NB04 v2, 2026-12-02, seed 42)

| Model | Protocol | Accuracy | Macro-F1 |
|---|---|---|---|
| HistGradientBoosting + handcrafted features | **Leave-one-load-out, pooled 4 folds** | **0.9871** | **0.9871** |
| 1D-CNN (raw windows) | Leave-one-load-out, pooled 4 folds | 0.9763 | 0.9761 |
| HistGradientBoosting + handcrafted features | Leave-one-fault-size-out (mean of 3 sizes) | 0.4571 | 0.3532 |
| 1D-CNN (raw windows) | Leave-one-fault-size-out (mean of 3 sizes) | 0.4775 | 0.3940 |
| HistGradientBoosting + handcrafted features | Random window split (inflated, comparison only) | 0.9785 | 0.9785 |
| 1D-CNN (raw windows) | Random window split (inflated, comparison only) | 1.0000 | 1.0000 |

Kaggle kernels: NB03
<https://www.kaggle.com/code/ahmadishamul/bearing-fault-diagnosis-03-1d-cnn-t4>
(kernel 148583869, v1, COMPLETE 2026-12-01) and NB04
<https://www.kaggle.com/code/ahmadishamul/bearing-fault-diagnosis-04-honest-evaluation-t4>
(kernel 148590577, v2, COMPLETE 2026-12-02; v1 COMPLETE 2026-12-01 gave CNN
LOCO pooled 0.9752 — the v2 run of the identical code and seed gives
0.9763, i.e. the CNN number drifts slightly between T4 runs). The v1 Kaggle
comparison tables in `outputs/kaggle/` are the files downloaded from those
sessions (`list_notebook_session_output`), not the local tables. Note the v1
dataset `bearing-fault-outputs` mistakenly stored the local tables; it was
replaced by v2 (2026-12-02) with the Kaggle session files — see
[`outputs/kaggle/README.md`](outputs/kaggle/README.md).

**What separates the models (local run):** the no-load (0 HP) fold. The
baseline scores 0.7888 there — handcrafted features trained on loaded
bearings call unloaded faults Normal — while the CNN scores 0.9698. On loads
1–3 HP both models are 0.95+. The CNN's weak class is inner race (F1 0.9138;
24 IR windows read as Ball, 12 as OR). Only Normal is perfect (F1 1.0000):
Ball has perfect recall (232/232) but precision 0.892 — 24 IR and 4 OR
windows are read as Ball — so its F1 is 0.9431, not 1.0000. On Kaggle (NB04
v2) the CNN's per-class F1 is Normal 1.0000, IR 0.9505, Ball 0.9647,
OR 0.9893.

Full evaluation, confusion matrices, and per-class/per-size/per-load cuts:
[`notebooks/04_honest_evaluation.ipynb`](notebooks/04_honest_evaluation.ipynb)
and [`docs/model-card.md`](docs/model-card.md).

## Data

**Source:** Case Western Reserve University Bearing Data Center,
<https://engineering.case.edu/bearingdatacenter> — 2 hp Reliance Electric
motor, SKF 6205-2RS JEM (drive end) / 6203-2RS JEM (fan end) bearings, faults
seeded by electro-discharge machining (EDM), motor loads 0–3 HP
(1797/1772/1750/1730 RPM). 161 `.mat` files in total.

**Subset used (fixed, reproducible):** the 12 kHz drive-end recordings only —
40 files, ~134 MB:

| Class | Files | Fault sizes |
|---|---|---|
| Normal | 97–100 (loads 0–3 HP) | — |
| Inner race (IR) | 105–108, 169–172, 209–212 | 0.007" / 0.014" / 0.021" |
| Ball (B) | 118–121, 185–188, 222–225 | 0.007" / 0.014" / 0.021" |
| Outer race @6:00 (OR) | 130–133, 197–200, 234–237 | 0.007" / 0.014" / 0.021" |

Excluded on purpose: 48 kHz files (different sampling rate), fan-end files
(different bearing), 0.028" faults (only IR/B exist), OR @3:00/@12:00 (keeps
the task a clean 4-class problem). Each recording is cut into 58 evenly
spaced, non-overlapping windows of 2,048 samples, then balanced to 232 windows
per class (928 total) — Normal has only 4 files against 12 per fault class.

**License — read first:** CWRU states **no license, terms of use, or citation
request anywhere** on its site. Absent an explicit grant, default copyright
applies, so this project **does not redistribute or re-host the `.mat`
files**: the notebooks download them from CWRU directly and `data/` is
git-ignored. Do not trust the CC BY 4.0 label on the Zenodo mirror — the
rightsholder never granted it. Data is used for research/education; code and
results are published under MIT. Please cite the Case Western Reserve
University Bearing Data Center if you use the data.

**Quirks found in the data:** 98.mat and 99.mat carry no RPM variable (RPM
filled from the CWRU load table); 99.mat also contains the X098_* variables,
so the loader matches the drive-end trace by file number. Normal recordings
are longer (97: ~20 s; 98–100: ~40 s) than fault recordings (~10 s).

## Notebooks

| Notebook | What it does |
|---|---|
| `notebooks/01_eda.ipynb` | File inventory, waveforms/spectra per class, window balance |
| `notebooks/02_baseline.ipynb` | 20 handcrafted features (time-domain + FFT bands) + HistGradientBoosting, LOCO |
| `notebooks/03_cnn.ipynb` | 1D-CNN on raw windows (executed locally on CPU; Kaggle T4 run COMPLETE 2026-12-01, kernel 148583869), headline load-3 fold + random-split comparison |
| `notebooks/04_honest_evaluation.ipynb` | Full LOCO (both models) + LOSO (baseline, and CNN since the 2026-12-02 robustness section) + multi-seed CNN LOCO (seeds 1, 7, 42), headline table, failure analysis |

Kaggle (private notebooks, same code, internet enabled):
01 EDA <https://www.kaggle.com/code/ahmadishamul/bearing-fault-diagnosis-01-eda>
(kernel 148580229),
02 Baseline <https://www.kaggle.com/code/ahmadishamul/bearing-fault-diagnosis-02-baseline>
(kernel 148580240),
03 CNN <https://www.kaggle.com/code/ahmadishamul/bearing-fault-diagnosis-03-1d-cnn-t4>
(kernel 148583869, v1, COMPLETE 2026-12-01),
04 Honest Evaluation <https://www.kaggle.com/code/ahmadishamul/bearing-fault-diagnosis-04-honest-evaluation-t4>
(kernel 148590577, v2, COMPLETE 2026-12-02; v1 COMPLETE 2026-12-01).
NB04 attaches the dataset
<https://www.kaggle.com/datasets/ahmadishamul/bearing-fault-outputs>
(`bearing-fault-outputs` v2, 2026-12-02 — the Kaggle session outputs of NB02
v1 and NB03 v1; v1 mistakenly held the local tables). See
[`docs/model-card.md`](docs/model-card.md) §Verification for the per-environment numbers.

## Run it locally

```bash
pip install -r requirements.txt
python -m jupyter nbconvert --to notebook --execute --inplace notebooks/01_eda.ipynb
# … repeat for 02/03/04 (03/04 run on CPU too, just slower)
```

The notebooks download the 40 `.mat` files from CWRU into `data/` on first
run (~134 MB). Set `BEARING_DATA=/path/to/mats` to reuse an existing download.
`src/cwru.py` holds the shared loader/windowing/features/CNN for local reuse;
the notebooks are self-contained (same code inline) so they also run on Kaggle.

## Limits (stated honestly)

- Seeded EDM faults on one rig, one bearing type, short bursts — not natural
  degradation, not run-to-failure. The case is fault **classification**, not
  remaining useful life.
- A model trained here will not transfer as-is to another machine. What
  transfers is the method (windowing + condition-based split + per-class
  reporting), not the weights.
- The CNN's single-fold numbers vary between runs (local load-3 fold: 0.9064
  at 12 epochs vs 0.9872 at 20 epochs) and between environments (load-3 fold
  at 12 epochs: 0.9064 local CPU vs 0.9787 Kaggle T4) — and even between
  identical T4 runs (0.9745 in NB04 v1 vs 0.9787 in v2); judge it on the
  pooled 4-fold result, and see the multi-seed check in Notebook 04 §3.
- The headline winner flips with the environment (local: CNN 0.9558 vs
  HistGB 0.9429; Kaggle T4: HistGB 0.9871 vs CNN 0.9763), so no
  environment-free "CNN wins" claim is made.
- A fault size the model never saw is largely unrecognised (LOSO ~0.46–0.48
  for both models) — deployment must cover the fault sizes it will meet.
