# ECE 571 Final Project: machine learning for solar PV data

Five problems on the NSRDB/PV spreadsheet `Further Consolidated Data, HnL.xlsx`. Every problem has classical models
(scikit-learn) and a deep model (PyTorch, in `deepLearningModels/`). The report is the PDF/DOCX in the submission bundle.

| # | Problem | Classical script (run from this folder) | Deep script (in `deepLearningModels/`) |
|---|---|---|---|
| 1 | Supervised classification (sky class, power regime) | `problem1_supervisedClassification.py` | `problem1_deep.py` |
| 2 | Supervised regression (nowcast, forecast, cross-city, 3-year vs 6-year ablation) | `problem2_supervisedRegression.py`, `problem2_ablation_years.py` | `problem2_deep.py` |
| 3 | Dimension reduction (PCA, autoencoder, t-SNE) | `problem3_dimensionReduction.py` | `problem3_deep.py` |
| 4 | Semi-supervised learning (10/30/50% labels) | `problem4_semisupervisedLearning.py`, `problem4_deepSelfTraining.py`, `problem4_plotFigure.py` | `problem4_deep.py` |
| 5 | Transfer learning (Davis -> Amherst) | `problem5_TransferLearning.py` | `problem5_deep.py` |

## Quick start for reviewers

```
pip install -r requirements.txt
python problem1_supervisedClassification.py      # about a minute on a CPU; repeat for problem2 ... problem5
python build_results.py                          # collects every metric into results.csv / results.json
```

Run the scripts from this folder with `Further Consolidated Data, HnL.xlsx` beside them. Results are written to the `problemN_results/`
folders and compared with the saved copies. `problem2_ablation_years.py` takes about 6 minutes on a CPU. The deep models
(`deepLearningModels/`, GPU recommended) are optional; their saved results are already in `deepLearningModels/results_large/`.
Details are below.

## 1. Environment

- Python 3.14 (local runs). Versions used, pinned in `requirements.txt`:
  torch 2.14.0, scikit-learn 1.9.1, numpy 2.5.3, pandas 3.0.5, matplotlib 3.11.2, openpyxl 3.1.5.
- Install: `pip install -r requirements.txt`. For an NVIDIA GPU, install the CUDA build of PyTorch from pytorch.org
  (the local runs used torch 2.14.0+cu130 on an RTX 3050 Laptop GPU, 4 GB).
- Deep Problems 1, 2 and 5 were run on a Google Colab T4 GPU (the run logs show `Tesla T4`). Colab's preinstalled packages, read from a
  T4 session on 2026-12-07: Python 3.13.16, PyTorch 2.14.1+cu130, scikit-learn 1.6.1, numpy 2.4.6, pandas 2.2.3. The versions were not
  saved when the Problem 1, 2 and 5 runs were made, so Colab's packages on those days may have differed slightly. Those scripts use
  scikit-learn only for scaling and scoring. Deep Problems 3 and 4 were run on the local GPU with the pinned versions above. The classical
  scripts run on a CPU.
- The classical scripts draw figures, so they need matplotlib. If you use a GPU-only virtual environment that lacks it, run
  `pip install matplotlib==3.11.2` there (the deep scripts do not need it). `pip install -r requirements.txt` installs everything.
- Put `Further Consolidated Data, HnL.xlsx` in this folder (the deep scripts also find it here, one level above their own folder).

## 2. How to run each problem

Run the classical scripts **from this folder**, because they write to `problem*_results/` using relative paths.

```powershell
cd "<path to>\MachineLearning_FinalProject"

# Classical models
python problem1_supervisedClassification.py      # -> problem1_results/
python problem2_supervisedRegression.py          # -> problem2_results/
python problem2_ablation_years.py                # -> problem2_results/ablation_years_davis.csv (3-year vs 6-year training, about 6 min on a CPU)
python problem3_dimensionReduction.py            # -> problem3_results/
python problem4_semisupervisedLearning.py        # -> problem4_results/  (logistic, KNN, self-training, label spreading)
python problem4_deepSelfTraining.py              # -> problem4_results/results_problem4_deep.csv (small PyTorch network, self-training)
python problem4_plotFigure.py                    # -> problem4_results/ figures (reads the two CSVs above, no retraining)
python problem5_TransferLearning.py              # -> problem5_results/

# Deep models: final reported runs used LARGE=1 (30-trial search over big GRU/LSTM/CNN/Transformer models)
cd deepLearningModels
$env:LARGE = "1"
python problem1_deep.py                          # -> results_large/problem1_*.csv
python problem2_deep.py                          # -> results_large/problem2_*.csv  (nowcast and forecast)
python problem3_deep.py                          # -> results_large/problem3_results.csv (about 18 min on the local GPU)
$env:REUSE_ARCH = "1"                            # Problem 4 final run: reuse the saved architecture search (see section 5)
python problem4_deep.py                          # -> results_large/problem4_results.csv (about 9 min on the local GPU)
python problem5_deep.py                          # -> results_large/problem5_results.csv
cd ..

# Collect everything into one file, and save the exact splits
python build_results.py                          # -> results.csv, results.json
python save_splits.py                            # -> split_indices/
```

Colab or Linux/macOS: replace `$env:LARGE = "1"` with `LARGE=1 python problemN_deep.py`. Full options and the Colab
steps are in `deepLearningModels/README.md`.

Quick check that the deep code runs (seconds, meaningless numbers): `$env:QUICK = "1"; python problem1_deep.py`.

## 3. Saved results

| File | What it holds |
|---|---|
| `results.csv`, `results.json` | **Every final metric** (mean and std over seeds), one number per row: problem, family (classical / deep), task, method, setting, metric, mean, std, source file. Built by `build_results.py` from the files below. |
| `problem1_results/` ... `problem5_results/` | Classical results: per-problem CSV tables and figures (confusion matrices, d-sweeps, label-efficiency curve, transfer curve). |
| `deepLearningModels/results_large/` | Deep results: `problemN_*_results.csv`, `*_best_setting.csv` (the tuned winner), `*_tuning_log.csv` (every setting tried), confusion matrices, predictions, run logs. |
| `split_indices/` | The exact train/test splits and random picks (section 4). |

Problem 4 deep backups in `results_large/`: `*_549steps_noclip.*` and `*_3000steps.*` are earlier versions of the same experiment
(section 5); the files without a suffix are the final ones.

## 4. Reproducibility

- **Seeds.** Final models and random label picks use seeds 0, 1, 2; reported numbers are mean +/- std over the three. The hyperparameter
  search of the deep models scores each trial with seed 0 only. Deterministic models (linear regression, logistic regression, KNN,
  PCA) have no spread, so their std is empty or 0.
- **Split.** Chronological, never shuffled: after dropping rows with no `Output Power`, the first `int(0.8 * n)` rows are train and the
  rest are test (Davis 3-year: n = 12,056, 9,644 train / 2,412 test; Davis 6-year: n = 24,112, 19,289 train; Amherst: n = 12,052, 9,641 pool).
  The exact indices are in `split_indices/`:
  - `split_rows_*.csv`: train/test label of every row for Davis 3-year, Davis 6-year, Amherst (with the date and time of each row).
  - `split_windows_nowcast_*.csv`, `split_windows_forecast_*.csv`: the same for the 12-row windows the sequence models read. A window is
    train only if its label row is in the train period.
  - `problem4_labeled_rows.csv`: which train rows keep their label at 10/30/50% for each seed (classical and deep versions).
  - `problem5_few_shot_rows.csv`: which Amherst pool rows are the k = 10/50/100 few-shot examples for each seed.
  - `problem1_results/split_indices_Davis_3yr.csv` and `problem3_results/split_indices_Davis_3yr.csv` are the files the scripts wrote
    themselves; `save_splits.py` reproduces them exactly.
- **No leakage.** Scalers are fit on train rows only. The power-regime cutoffs (Problem 1) come from train rows only. Hyperparameters of the
  deep models are chosen on the last 20% of the train rows, and the test rows are scored once, after training. For the sky task the
  inputs drop GHI, Clearsky GHI, DHI, DNI and k (the label is built from them), leaving 28 columns; regression keeps 33 features.
- **Problem 4 deep.** The architecture is chosen once with all train labels (stated in the script); the 10/30/50% runs do not use extra labels.

## 5. Notes a reader should know

- **Problem 4 deep final run.** The final `results_large/problem4_results.csv` uses `REUSE_ARCH=1` (the saved architecture search) with
  549 training steps and gradient clipping 1.0 as tuned (no class weights). An earlier run ignored the tuned clipping; it is kept as
  `*_549steps_noclip.*`, and the first 3,000-step version as `*_3000steps.*`. `$env:P4_STEPS = "3000"` reproduces the 3,000-step version.
  The conclusion (no reliable gain from unlabeled data) holds in all three.
- **Problem 5 zero-shot error.** The zero-shot Davis models have a very large error on Amherst (RMSE 104 kW for the deep GRU, 131 kW for the
  small network). The few-shot and recalibration rows show how much of it a handful of Amherst labels removes. See the report for the discussion.
- **3-year vs 6-year ablation.** `problem2_ablation_years.py` trains the classical regression models on the Davis 3-year training rows
  or on all 6-year rows before the test period (21,700 rows), and scores both on the same 2,412 Davis test rows (the last 20% of the 3-year
  sheet). It checks that the last 12,056 rows of the 6-year sheet equal the 3-year sheet. Output: `problem2_results/ablation_years_davis.csv`
  (also in `results.csv`, task "ablation: 3yr vs 6yr training"). Only the classical models were run for this ablation.

## 6. AI assistance disclosure

An AI coding assistant (Claude Code) was used to help write and revise code and text. All reported numbers come from runs executed by the
author. See the AI disclosure paragraph in the report for details.
