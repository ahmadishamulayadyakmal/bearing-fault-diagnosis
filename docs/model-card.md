# Model Card — Bearing Fault Diagnosis (CWRU)

## Intended use

Four-way classification of bearing condition from a short drive-end
vibration window: Normal / inner-race fault / ball fault / outer-race fault
(@6:00). Research/education use on the CWRU rig. Not a deployment model for
other machines: seeded faults, one rig, one bearing type.

## Data

- **Source:** Case Western Reserve University Bearing Data Center
  (<https://engineering.case.edu/bearingdatacenter>). 2 hp motor, SKF
  6205-2RS JEM drive-end bearing, EDM-seeded faults, loads 0–3 HP.
- **Subset:** 12 kHz drive-end only, 40 files (~134 MB). Normal 97–100;
  IR 105–108 / 169–172 / 209–212; Ball 118–121 / 185–188 / 222–225;
  OR@6 130–133 / 197–200 / 234–237. Fault sizes 0.007"/0.014"/0.021".
- **Windows:** 58 evenly spaced non-overlapping windows of 2,048 samples
  per file, balanced to 232 per class (928 total).
- **License:** none stated by CWRU — default copyright applies. Data is
  **not** redistributed or re-hosted: notebooks download from CWRU directly,
  `data/` is git-ignored. Do not rely on the Zenodo mirror's CC BY 4.0 label.
  Cite the CWRU Bearing Data Center.
- **Quirks:** 98.mat/99.mat have no RPM variable (filled from the load
  table); 99.mat also contains X098_* variables (loader matches by file
  number); normal recordings are 20–40 s vs ~10 s for faults.

## Models

- **Baseline:** 20 handcrafted features per window (mean, std, min, max, RMS,
  peak-to-peak, skewness, kurtosis, crest factor, zero-crossing rate,
  median |x|; FFT band-energy shares 0–500 / 500–1000 / 1000–2000 / 2000–3000 /
  3000–4000 / 4000–6000 Hz; spectral centroid; dominant frequency) +
  HistGradientBoostingClassifier (300 iterations, lr 0.06, 31 leaves).
  Top features by permutation importance: 0–500 Hz band share, 2–3 kHz band
  share, spectral centroid.
- **1D-CNN:** input 2048×1, per-window z-normalisation; Conv(1→32, k16, s4) /
  Conv(32→64, k8, s2) / Conv(64→128, k5), batch-norm, ReLU, max-pool,
  adaptive avg-pool, FC 512→128→4, dropout 0.3; Adam lr 1e-3, batch 64,
  cross-entropy. Notebook 03: 20 epochs (headline fold). Notebook 04:
  12 epochs per LOCO fold.

## Evaluation — headline protocol: leave-one-load-out (LOCO)

Train on three motor loads, test on the fourth; four folds, pooled. Windows
from the same recording are near-duplicates, so random window splits leak and
are reported only as an inflated comparison.

### Headline table

| Model | Protocol | Accuracy | Macro-F1 |
|---|---|---|---|
| 1D-CNN | LOCO pooled | **0.9558** | **0.9552** |
| HistGB + features | LOCO pooled | 0.9429 | 0.9435 |
| HistGB + features | LOSO, mean of 3 sizes (fault classes only) | 0.4814 | 0.3899 |
| HistGB + features | Random split (inflated) | 0.9785 | 0.9785 |
| 1D-CNN | Random split (inflated) | 1.0000 | 1.0000 |

### LOCO per fold

| Held-out load | HistGB acc | CNN acc |
|---|---|---|
| 0 HP | 0.7888 | 0.9698 |
| 1 HP | 0.9956 | 0.9956 |
| 2 HP | 0.9957 | 0.9526 |
| 3 HP | 0.9915 | 0.9064 |

CNN load-3 fold at 20 epochs (Notebook 03): 0.9872 — single-fold CNN numbers
vary with epochs/seed; judge on the pooled result.

### LOSO (baseline, fault windows only; Normal has no fault size)

| Held-out size | Accuracy | Macro-F1 (fault classes) |
|---|---|---|
| 0.007" | 0.4573 | 0.3837 |
| 0.014" | 0.3333 | 0.1908 |
| 0.021" | 0.6537 | 0.5952 |

### Per-class F1, LOCO pooled

| Class | HistGB | 1D-CNN |
|---|---|---|
| Normal | 0.9152 | 1.0000 |
| IR | 0.9310 | 0.9138 |
| Ball | 0.9848 | 0.9431 |
| OR | 0.9431 | 0.9639 |

### Confusion matrices, LOCO pooled (rows = true)

CNN — Normal 232/232, IR 196/232 (24→Ball, 12→OR), Ball 232/232,
OR 227/232 (1→IR, 4→Ball).

HistGB — Normal 232/232, IR 209/232 (21→Normal, 2→Ball), Ball 227/232
(4→Normal, 1→IR), OR 207/232 (18→Normal, 7→IR).

### CNN accuracy cuts (LOCO pooled)

- By fault size: 0.007" 1.0000, 0.014" 0.8528, 0.021" 0.9697.
- By held-out load: 0 HP 0.9698, 1 HP 0.9956, 2 HP 0.9526, 3 HP 0.9064.
- By true class: Normal 1.0000, Ball 1.0000, OR 0.9784, IR 0.8448.

## Failure modes

- **No-load regime:** the baseline collapses at 0 HP (faults read as Normal);
  the CNN does not. Unloaded fault impacts are weaker and the handcrafted
  features do not transfer across that regime change.
- **Inner race:** the CNN's weak class — confused with Ball (24) and OR (12).
  IR impacts are less regular than OR's, and at some sizes resemble Ball's.
- **New fault size:** both models fail to generalise across sizes (LOSO
  0.48); size changes impact energy itself.
- **Random splits lie:** the CNN scores a perfect 1.0000 on a random window
  split by recognising near-duplicate windows.

## Verification

- All four notebooks executed end-to-end locally on the real CWRU data
  (CPU, 2026-11-30), 0 errors; results above are from those runs
  (`outputs/04_honest_evaluation.csv`, `outputs/04_headline_table.csv`).
- Kaggle: notebooks 01/02 pushed 2026-11-30 (private, CPU, SaveAndRunAll;
  kernels 148580229 / 148580240). Notebooks 03/04 (GPU) could not be pushed
  at that time — both batch GPU sessions were in use by other work
  (steel-energy notebooks 03/04, same account); their Kaggle T4 runs are
  pending a free GPU session. The 1D-CNN was verified on CPU locally with
  identical code and data.
- Kaggle GPU quota at push time: 1,595.7 s used of 108,000 s (refresh
  2026-12-05); the local CPU verification used no Kaggle GPU time.

## Limitations

Seeded faults, one rig, one bearing type, short bursts; classification, not
RUL. No claim is made about other machines, natural degradation, or fault
sizes outside 0.007"–0.021".
