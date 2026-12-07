# deepLearningModels

One script per problem. Each one tunes a deep model (GRU / LSTM / 1-D CNN / Transformer over 12 rows, or a deep autoencoder), retrains
the best setting with 3 seeds (0, 1, 2), and writes its results to `results_large/` (when `LARGE=1`) or `results/` (otherwise).
The reported results are the `LARGE=1` ones. The top-level `README.md` has the full run order, the splits and the environment.

| File | Problem | Deep model | Main output files (in `results_large/`) |
|---|---|---|---|
| `problem1_deep.py` | 1 classification (sky + regime) | tuned sequence net over 12 rows | `problem1_sky_results.csv`, `problem1_regime_results.csv`, `*_confusion_matrix.csv` |
| `problem2_deep.py` | 2 regression (Davis; nowcast and forecast) | tuned sequence net over 12 rows | `problem2_nowcast_results.csv`, `problem2_forecast_results.csv`, `*_predictions.csv` |
| `problem3_deep.py` | 3 dimension reduction | deep denoising autoencoder, d = 2/5/10/15 | `problem3_results.csv` |
| `problem4_deep.py` | 4 semi-supervised (10/30/50% labels) | sequence net + consistency regularization (Pi-model) | `problem4_results.csv`, `problem4_best_setting.csv` |
| `problem5_deep.py` | 5 transfer (Davis -> Amherst) | pretrain on Davis; few-shot, fine-tune, recalibrate on Amherst | `problem5_results.csv` |
| `common.py` | shared | data, windows, models, training, tuning | (not run directly) |

Every run also saves `*_tuning_log.csv` (every setting tried) and `*_best_setting.csv` (the winner), and a log of what was printed.

## Run on your own computer (PowerShell)
```powershell
cd deepLearningModels
$env:LARGE = "1"
python problem1_deep.py        # likewise problem2_deep.py ... problem5_deep.py
```
- The Excel file is found automatically in this folder, or the one above it.
- The code uses the GPU automatically when PyTorch can see one; the first lines printed say `device: cuda` or `cpu`.
  For an NVIDIA GPU install the CUDA build of PyTorch (pytorch.org). Final local runs: torch 2.14.0+cu130, RTX 3050 Laptop (4 GB).
- Clear a setting with `Remove-Item Env:LARGE`.

## Run on Google Colab (Problems 1, 2 and 5 were run this way)
1. colab.research.google.com -> Runtime -> Change runtime type -> T4 GPU.
2. Upload `deepLearningModels` and `Further Consolidated Data, HnL.xlsx` side by side (or mount Google Drive).
3. In a cell:
   ```
   !pip install openpyxl scikit-learn pandas
   %cd /content/MachineLearning_FinalProject/deepLearningModels
   !LARGE=1 python problem2_deep.py
   ```
   (PyTorch is preinstalled on Colab with GPU support.)
4. Download `results_large/` when it finishes.

## Settings (environment variables, defaults in `common.py`)
| Variable | Effect |
|---|---|
| `LARGE=1` | Search only big models (2-4 layers, 128-512 units, incl. Transformers; 3 to 22 million parameters), gradient clipping, 30 trials. Problem 3 uses a 3-5 layer autoencoder up to 2048 wide. Output goes to `results_large/`. |
| `QUICK=1` | Tiny run (a few seconds, 2 seeds) that only checks the code works. The numbers are meaningless. |
| `N_TRIALS` | Settings tried per problem (default 12, or 30 with `LARGE=1`). |
| `MAX_EPOCHS` | Most epochs per run (default 60); early stopping usually stops sooner. |
| `REUSE_ARCH=1` | Problem 4 only: reuse the saved architecture search in `results_large/problem4_architecture_tuning_log.csv` instead of searching again. The final Problem 4 run used it. |
| `P4_STEPS=3000` | Problem 4 only: train for a fixed 3,000 steps (the first version). Without it, the steps = best epoch x steps per epoch of the search (549 in the final run). |

Examples: `$env:LARGE="1"; $env:QUICK="1"; python problem2_deep.py` (check first), `$env:LARGE="1"; $env:N_TRIALS="15"; python problem2_deep.py` (shorter).

## How the tuning stays honest
- Settings are chosen on a validation slice = the LAST 20% of the TRAIN rows (in time order). The test rows are never used. Each trial is scored with seed 0.
- The best setting is retrained on all train rows (for the best epoch, at least 3) and scored on the test rows once per seed.
- Scalers are fit on train rows only; a test window can include earlier rows as context, never later ones. A window is train only if its label row is in the train period.
- Classification settings are chosen by validation macro-F1 (the metric reported); regression and the autoencoder by validation MSE.
- Sky inputs drop GHI, Clearsky GHI, DHI, DNI and k (the label is built from them).
- Problem 4 picks its architecture once with all train labels; the 10/30/50% label runs do not use extra labels. The supervised-only twin and the
  consistency-regularization model use the SAME training routine (same noise, steps, class weights, gradient clipping); the only difference is the
  agreement loss on unlabeled windows, so the "gain" measures the unlabeled data only. Mean Teacher was tried and dropped (its teacher stayed flat).
- Problem 4 backups: `problem4_*_549steps_noclip.*` (an earlier run that ignored the tuned gradient clipping) and `problem4_*_3000steps.*` (the first version).

## Rough run time (final runs)
Problem 3: about 18 minutes and Problem 4: about 9 minutes on the local RTX 3050 Laptop GPU. Problems 1, 2 and 5 were run on a Colab T4; their times were not recorded.
