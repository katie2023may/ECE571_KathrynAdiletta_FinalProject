# Saves the EXACT train/test split and the random label/row choices every script uses, into the folder split_indices/.
# Every script splits chronologically: after dropping rows with no Output Power, the first int(0.8 * n) rows are train, the rest test.
# The only randomness is which rows keep a label (Problem 4) or are given as few-shot examples (Problem 5), picked with
# np.random.default_rng(seed).choice(...). This file repeats those same calls, so the saved indices match the runs.
# Run:   python save_splits.py        (needs pandas, numpy, openpyxl; no GPU)

from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
OUT = HERE / "split_indices"
OUT.mkdir(exist_ok=True)
DATA = HERE / "Further Consolidated Data, HnL.xlsx"
K = 12                                                     # window length of the sequence models
SEEDS = (0, 1, 2)
SHEETS = {"Davis_3yr": "Davis 5hr-daily '14-'16", "Davis_6yr": "Davis 5hr-daily '11-'16", "Amherst_3yr": "Amhst 5hr-daily '18-'20"}


def load_rows(sheet):
    """Same row filter every script uses: keep rows that have an Output Power value (row numbers start at 0 after this)."""
    df = pd.read_excel(DATA, sheet_name=sheet)
    return df.dropna(subset=["Output Power"]).reset_index(drop=True)


frames = {name: load_rows(sheet) for name, sheet in SHEETS.items()}
n = {name: len(df) for name, df in frames.items()}
cut = {name: int(0.8 * n[name]) for name in n}

# ---- 1. Row split: which rows are train and which are test (Problems 1-5, all classical and tabular models) ----
for name, df in frames.items():
    table = df[["Year", "Month", "Day", "Hour", "Minute"]].copy()
    table.insert(0, "row", np.arange(n[name]))
    table["set"] = np.where(table["row"] < cut[name], "train", "test")
    table.to_csv(OUT / f"split_rows_{name}.csv", index=False)

# ---- 2. Window split: the deep models and the Problem 2 sequence models read K=12 rows at a time ----
# nowcast window ends on row i (i = 11 ... n-1), train if i < cut. forecast window is rows i-12 ... i-1 and predicts row i
# (i = 12 ... n-1), train if the LABEL row i < cut. So no test row is ever used as a train label.
for name in ("Davis_3yr", "Amherst_3yr"):
    ends = np.arange(K - 1, n[name])
    nowcast = pd.DataFrame({"window_id": np.arange(len(ends)), "last_row_of_window": ends,
                            "set": np.where(ends < cut[name], "train", "test")})
    nowcast.to_csv(OUT / f"split_windows_nowcast_{name}.csv", index=False)
    labels = np.arange(K, n[name])
    forecast = pd.DataFrame({"window_id": np.arange(len(labels)), "label_row": labels,
                             "set": np.where(labels < cut[name], "train", "test")})
    forecast.to_csv(OUT / f"split_windows_forecast_{name}.csv", index=False)
n_train_windows = int((np.arange(K - 1, n["Davis_3yr"]) < cut["Davis_3yr"]).sum())
n_pool_windows = int((np.arange(K - 1, n["Amherst_3yr"]) < cut["Amherst_3yr"]).sum())

# ---- 3. Problem 4: which TRAIN rows keep their label (10%, 30%, 50%), for each seed ----
# classical script: choose from the train rows (row numbers). deep script: choose from the train windows (window_id).
records = []
for version, pool in (("classical (problem4_semisupervisedLearning.py)", cut["Davis_3yr"]),
                      ("deep (deepLearningModels/problem4_deep.py)", n_train_windows)):
    for p in (0.1, 0.3, 0.5):
        for seed in SEEDS:
            chosen = np.random.default_rng(seed).choice(pool, size=int(p * pool), replace=False)
            records += [{"script": version, "labeled_fraction": p, "seed": seed, "train_index": int(i)} for i in sorted(chosen)]
pd.DataFrame(records).to_csv(OUT / "problem4_labeled_rows.csv", index=False)

# ---- 4. Problem 5: which Amherst train-pool rows are the k few-shot examples, for each seed ----
records = []
for version, pool in (("classical (problem5_TransferLearning.py)", cut["Amherst_3yr"]),
                      ("deep (deepLearningModels/problem5_deep.py)", n_pool_windows)):
    for k in (10, 50, 100):
        for seed in SEEDS:
            chosen = np.random.default_rng(seed).choice(pool, size=k, replace=False)
            records += [{"script": version, "k": k, "seed": seed, "pool_index": int(i)} for i in sorted(chosen)]
pd.DataFrame(records).to_csv(OUT / "problem5_few_shot_rows.csv", index=False)

print("rows after dropping missing Output Power:", n)
print("train rows (first 80%):", cut)
print("train windows (Davis, nowcast):", n_train_windows, "| Amherst pool windows:", n_pool_windows)
print("wrote", len(list(OUT.glob("*.csv"))), "files to", OUT)
