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

**Per-environment headline (same code, data, seed 42): the winner flips.**
Local CPU (2026-11-30): CNN 0.9558 vs HistGB 0.9429. Kaggle T4 (NB04 v2,
2026-12-02): HistGB 0.9871 vs CNN 0.9763. The honest claim is "both models
clear 0.94 LOCO; which one is ahead depends on the run environment" — not
"CNN wins". Kaggle session tables: [`outputs/kaggle/`](outputs/kaggle/).

### Headline table — local run (CPU, 2026-11-30, seed 42)

| Model | Protocol | Accuracy | Macro-F1 |
|---|---|---|---|
| 1D-CNN | LOCO pooled | **0.9558** | **0.9552** |
| HistGB + features | LOCO pooled | 0.9429 | 0.9435 |
| HistGB + features | LOSO, mean of 3 sizes (fault classes only) | 0.4814 | 0.3899 |
| HistGB + features | Random split (inflated) | 0.9785 | 0.9785 |
| 1D-CNN | Random split (inflated) | 1.0000 | 1.0000 |

### Headline table — Kaggle run (T4, NB04 v2, 2026-12-02, seed 42)

| Model | Protocol | Accuracy | Macro-F1 |
|---|---|---|---|
| HistGB + features | LOCO pooled | **0.9871** | **0.9871** |
| 1D-CNN | LOCO pooled | 0.9763 | 0.9761 |
| HistGB + features | LOSO, mean of 3 sizes (fault classes only) | 0.4571 | 0.3532 |
| 1D-CNN | LOSO, mean of 3 sizes (fault classes only) | 0.4775 | 0.3940 |
| HistGB + features | Random split (inflated) | 0.9785 | 0.9785 |
| 1D-CNN | Random split (inflated) | 1.0000 | 1.0000 |

### LOCO per fold — local (CPU, 2026-11-30)

| Held-out load | HistGB acc | CNN acc |
|---|---|---|
| 0 HP | 0.7888 | 0.9698 |
| 1 HP | 0.9956 | 0.9956 |
| 2 HP | 0.9957 | 0.9526 |
| 3 HP | 0.9915 | 0.9064 |

### LOCO per fold — Kaggle (T4, NB04 v2, 2026-12-02)

| Held-out load | HistGB acc | CNN acc |
|---|---|---|
| 0 HP | 0.9612 | 0.9440 |
| 1 HP | 1.0000 | 0.9825 |
| 2 HP | 0.9957 | 1.0000 |
| 3 HP | 0.9915 | 0.9787 |

The baseline's no-load fold moves 0.7888 → 0.9612 between environments and
the CNN's load-3 fold (12 epochs) moves 0.9064 → 0.9787 — single-fold numbers
are environment-sensitive, which is why the headline is the pooled 4-fold
result (and why Notebook 04 §3 re-runs the CNN LOCO with two more seeds).
The CNN number also drifts between identical T4 runs: NB04 v1 gave load-3
0.9745 / pooled 0.9752, v2 gave 0.9787 / 0.9763 (same code, same seed 42);
HistGB is bit-identical across runs.

CNN load-3 fold at 20 epochs (Notebook 03): 0.9872 local / 0.9830 Kaggle —
single-fold CNN numbers vary with epochs/seed; judge on the pooled result.

### LOSO (fault windows only; Normal has no fault size)

| Held-out size | HistGB acc (local) | HistGB acc (Kaggle) | HistGB macro-F1 (local) | HistGB macro-F1 (Kaggle) | CNN acc (Kaggle) | CNN macro-F1 (Kaggle) |
|---|---|---|---|---|---|---|
| 0.007" | 0.4573 | 0.4060 | 0.3837 | 0.2949 | 0.6923 | 0.6090 |
| 0.014" | 0.3333 | 0.3333 | 0.1908 | 0.1887 | 0.3593 | 0.2951 |
| 0.021" | 0.6537 | 0.6320 | 0.5952 | 0.5760 | 0.3810 | 0.2778 |
| **Mean** | **0.4814** | **0.4571** | **0.3899** | **0.3532** | **0.4775** | **0.3940** |

CNN LOSO is from Notebook 04 §3 (NB04 v2, Kaggle T4, seed 42; previously
baseline-only). Both models collapse on an unseen fault size; the CNN is
better on the unseen 0.007" size (0.6923 vs 0.4060) but worse on 0.021"
(0.3810 vs 0.6320).

### Per-class F1, LOCO pooled

| Class | HistGB (local) | 1D-CNN (local) | HistGB (Kaggle) | 1D-CNN (Kaggle) |
|---|---|---|---|---|
| Normal | 0.9152 | 1.0000 | 1.0000 | 1.0000 |
| IR | 0.9310 | 0.9138 | 0.9788 | 0.9505 |
| Ball | 0.9848 | 0.9431 | 0.9892 | 0.9647 |
| OR | 0.9431 | 0.9639 | 0.9802 | 0.9893 |

Only Normal is perfect in either environment. Locally the CNN's Ball F1 is
0.9431 (perfect recall, precision 0.892 — 24 IR + 4 OR windows read as
Ball); on Kaggle it is 0.9647.

### Confusion matrices, LOCO pooled (rows = true)

CNN, local — Normal 232/232, IR 196/232 (24→Ball, 12→OR), Ball 232/232,
OR 227/232 (1→IR, 4→Ball).

CNN, Kaggle — Normal 232/232, IR 211/232 (17→Ball, 4→OR), Ball 232/232,
OR 231/232 (1→IR).

HistGB, local — Normal 232/232, IR 209/232 (21→Normal, 2→Ball), Ball 227/232
(4→Normal, 1→IR), OR 207/232 (18→Normal, 7→IR).

HistGB, Kaggle — Normal 232/232, IR 231/232 (1→Ball), Ball 230/232
(2→IR), OR 223/232 (7→IR, 2→Ball).

### CNN accuracy cuts (LOCO pooled)

Local — By fault size: 0.007" 1.0000, 0.014" 0.8528, 0.021" 0.9697.
By held-out load: 0 HP 0.9698, 1 HP 0.9956, 2 HP 0.9526, 3 HP 0.9064.
By true class: Normal 1.0000, Ball 1.0000, OR 0.9784, IR 0.8448.

Kaggle — By fault size: 0.007" 1.0000, 0.014" 0.9610, 0.021" 0.9437.
By held-out load: 0 HP 0.9440, 1 HP 0.9825, 2 HP 1.0000, 3 HP 0.9787.
By true class: Normal 1.0000, Ball 1.0000, OR 0.9957, IR 0.9095.

## Robustness (Notebook 04 §3, added 2026-12-02; Kaggle T4, NB04 v2)

- **Multi-seed CNN LOCO:** the full CNN LOCO (4 folds, 12 epochs) re-run
  with seeds 1 and 7 in addition to seed 42. Pooled accuracy: seed 42
  0.9763, seed 1 0.9741, seed 7 0.9784 — mean 0.9763 ± 0.0022, range
  0.9741–0.9784. All three seeds sit below HistGB's 0.9871, so on Kaggle
  the HistGB lead is seed-robust; the winner flip is across environments,
  not across seeds. Full per-fold table in
  `outputs/kaggle/04_robustness_cnn.csv` (NB04 v2 session); the local
  `outputs/04_robustness_cnn.csv` will be added when the local CPU re-run
  of §3 finishes.
- **CNN LOSO:** leave-one-fault-size-out for the CNN (seed 42), previously
  baseline-only. Mean accuracy 0.4775 / macro-F1 0.3940 vs HistGB 0.4571 /
  0.3532 — both collapse; per-size numbers in the LOSO table above and in
  `outputs/kaggle/04_cnn_loso_predictions.csv` (NB04 v2 session).
- **Run-to-run drift:** the identical code and seed 42 gave CNN LOCO pooled
  0.9752 in NB04 v1 and 0.9763 in v2; HistGB is bit-identical across runs.

## Failure modes

- **No-load regime (local run):** the baseline collapses at 0 HP (faults
  read as Normal); the CNN does not. Unloaded fault impacts are weaker and
  the handcrafted features do not transfer across that regime change. Note
  this is environment-sensitive: on Kaggle the baseline's 0 HP fold is
  0.9612, not 0.7888.
- **Inner race:** the CNN's weak class — confused with Ball (24 local /
  17 Kaggle) and OR (12 local / 4 Kaggle). IR impacts are less regular than
  OR's, and at some sizes resemble Ball's.
- **New fault size:** both models fail to generalise across sizes (LOSO
  ~0.46–0.48); size changes impact energy itself.
- **Random splits lie:** the CNN scores a perfect 1.0000 on a random window
  split by recognising near-duplicate windows.

## Verification

- All four notebooks executed end-to-end locally on the real CWRU data
  (CPU, 2026-11-30), 0 errors; local results above are from those runs
  (`outputs/04_honest_evaluation.csv`, `outputs/04_headline_table.csv`).
- Kaggle: notebooks 01/02 pushed 2026-11-30 (private, CPU, SaveAndRunAll;
  kernels 148580229 / 148580240). Notebooks 03/04 ran on Kaggle T4 and
  finished COMPLETE: NB03 v1 (kernel 148583869, 2026-12-01, CNN load-3 fold
  0.9830) and NB04 v1 (kernel 148590577, 2026-12-01; HistGB LOCO pooled
  0.9871 vs CNN 0.9752) and **NB04 v2 (kernel 148590577, 2026-12-02;
  HistGB 0.9871 vs CNN 0.9763, multi-seed CNN LOCO, CNN LOSO)**. Session
  outputs downloaded with `list_notebook_session_output` are stored in
  `outputs/kaggle/`.
- Dataset `ahmadishamul/bearing-fault-outputs` v1 (2026-12-01) mistakenly
  stored the local-CPU comparison tables; **v2 (2026-12-02)** replaces both
  files with the Kaggle session outputs of NB02 v1 and NB03 v1. NB04 v2
  re-runs against the v2 dataset (its session `02/03_baseline_results.csv`
  copies are byte-identical to the NB02/NB03 session files).
- Kaggle GPU quota: 4,809 s used of 108,000 s after the NB04 v2 run
  (refresh 2026-12-05; the v2 run itself used ~193 s); the local CPU
  verification used no Kaggle GPU time.

## Limitations

Seeded faults, one rig, one bearing type, short bursts; classification, not
RUL. No claim is made about other machines, natural degradation, or fault
sizes outside 0.007"–0.021".
