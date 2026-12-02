# Kaggle session outputs

These CSVs are the files downloaded from the Kaggle sessions with
`list_notebook_session_output` — they are the **Kaggle** numbers, not the
local-CPU tables in `outputs/`:

- `02_baseline_results.csv` — NB02 v1 (kernel 148580240, 2026-12-01): HistGB
  LOCO pooled 0.9871/0.9871; load-0 fold 0.9612 (local: 0.7888).
- `03_cnn_results.csv`, `03_cnn_load3_predictions.csv` — NB03 v1 (kernel
  148583869, 2026-12-01): CNN load-3 fold 0.9830/0.9830 (local: 0.9872/0.9873).
- `04_headline_table.csv`, `04_honest_evaluation.csv`,
  `04_cnn_loco_predictions.csv`, `04_robustness_cnn.csv`,
  `04_cnn_loso_predictions.csv` — NB04 **v2** (kernel 148590577, 2026-12-02):
  HistGB LOCO pooled 0.9871/0.9871 vs CNN 0.9763/0.9761; LOSO mean HistGB
  0.4571/0.3532 vs CNN 0.4775/0.3940; multi-seed CNN LOCO pooled 0.9763
  (seed 42) / 0.9741 (seed 1) / 0.9784 (seed 7), mean 0.9763 ± 0.0022.

History: dataset `bearing-fault-outputs` v1 (2026-12-01) mistakenly stored
the local-CPU `02_baseline_results.csv` / `03_cnn_results.csv`. v2
(2026-12-02) replaces both files with the session outputs above
(`02_baseline_results.csv`, `03_cnn_results.csv` from this folder).

Note on run-to-run drift: NB04 v1 (2026-12-01) gave CNN LOCO pooled
0.9752/0.9750; the identical code and seed 42 in v2 (2026-12-02) gave
0.9763/0.9761 (load-3 fold 0.9745 → 0.9787). The HistGB numbers are
bit-identical between v1 and v2 (deterministic); the CNN moves a little on
every T4 run. The v2 files in this folder are the current record.
