# Bearing Fault Diagnosis from Vibration Signals

**Case:** a bearing that is about to fail vibrates differently from a healthy one —
and an inner-race fault vibrates differently from a ball or outer-race fault.
Can the fault type be read from a short vibration burst, before the bearing
destroys itself or the machine around it? This project answers that on the
classic CWRU bearing dataset: 4-way classification (healthy / inner race /
ball / outer race) from 2,048-sample (~0.17 s) windows of drive-end
accelerometer data.

## Results (headline)

| Model | Protocol | Accuracy | Macro-F1 |
|---|---|---|---|
| 1D-CNN (raw windows) | **Leave-one-load-out, pooled 4 folds** | **0.9558** | **0.9552** |
| HistGradientBoosting + handcrafted features | Leave-one-load-out, pooled 4 folds | 0.9429 | 0.9435 |
| HistGradientBoosting + handcrafted features | Leave-one-fault-size-out (mean of 3 sizes) | 0.4814 | 0.3899 |
| HistGradientBoosting + handcrafted features | Random window split (inflated, comparison only) | 0.9785 | 0.9785 |
| 1D-CNN (raw windows) | Random window split (inflated, comparison only) | 1.0000 | 1.0000 |

The headline is the **leave-one-load-out (LOCO)** number: train on three motor
loads, test on the fourth, so the test load — its speed, its files — is
genuinely unseen. Windows from the same recording are near-duplicates, so a
random window split leaks and flatters (the CNN scores a perfect 1.0000 on it).
A new fault size is a much harder jump than a new load: leave-one-size-out
accuracy collapses to 0.48 for the baseline.

**What separates the models:** the no-load (0 HP) fold. The baseline scores
0.7888 there — handcrafted features trained on loaded bearings call unloaded
faults Normal — while the CNN scores 0.9698. On loads 1–3 HP both models are
0.95+. The CNN's weak class is inner race (F1 0.9138; 24 IR windows read as
Ball, 12 as OR); Ball and Normal are perfect.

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
| `notebooks/03_cnn.ipynb` | 1D-CNN on raw windows (Kaggle T4 GPU), headline load-3 fold + random-split comparison |
| `notebooks/04_honest_evaluation.ipynb` | Full LOCO (both models) + LOSO (baseline), headline table, failure analysis |

Kaggle (private notebooks, same code, internet enabled, no dataset attached):
01 EDA <https://www.kaggle.com/code/ahmadishamul/bearing-fault-diagnosis-01-eda>,
02 Baseline <https://www.kaggle.com/code/ahmadishamul/bearing-fault-diagnosis-02-baseline>.
Notebooks 03/04 were verified end-to-end locally on CPU; their Kaggle T4 runs
were pending a free GPU session at push time (see `docs/model-card.md`).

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
- The CNN's single-fold numbers vary between runs (load-3 fold: 0.9064 at
  12 epochs vs 0.9872 at 20 epochs); judge it on the pooled 4-fold result.
- A fault size the model never saw is largely unrecognised (LOSO 0.48) —
  deployment must cover the fault sizes it will meet.
