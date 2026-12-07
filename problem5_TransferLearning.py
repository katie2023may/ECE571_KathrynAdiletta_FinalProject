# Problem 5 — Transfer Learning
# Objective: exploit a DATA-RICH source city to help a DATA-POOR target city — the cross-city challenge.
# Setup:
# SOURCE = Davis (6yr, rich). TARGET = Amherst (3yr, scarce) or any 3yr-only city.
# Baselines to beat: (a) Zero-shot = source model applied directly to target; (b) Few-shot = model trained ONLY on target's small labeled set.
# Your job: a transfer method that beats both baselines on the target domain.
# Deliverable:
# Target-domain RMSE/accuracy for Zero-shot, Few-shot, and your transfer method, in one table; discuss what transferred and what did not.

import copy
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
from sklearn.preprocessing import StandardScaler
from pathlib import Path

OUT = Path("problem5_results")   # every file this script saves goes in this folder
OUT.mkdir(exist_ok=True)


# ---- Step 1: load the SOURCE city (Davis, 6 years) and the TARGET city (Amherst, 3 years) ----
# These two functions are copied from Problem 2 (see problem2_supervisedRegression.py for the explanation)
def load_city(sheet):
    df = pd.read_excel("Further Consolidated Data, HnL.xlsx", sheet_name=sheet)
    df = df.dropna(subset=["Output Power"]).reset_index(drop=True)   # drop rows with no target value
    return df

def build_features(sheet):
    """Load one city; return the features X and the target y for ALL its rows (no split, no scaling yet)."""
    df = load_city(sheet)
    date = pd.to_datetime(df[["Year", "Month", "Day"]])
    hour = df["Hour"] + df["Minute"] / 60
    doy_angle = 2 * np.pi * date.dt.dayofyear / 365
    df["hour_sin"], df["hour_cos"] = np.sin(2 * np.pi * hour / 24), np.cos(2 * np.pi * hour / 24)
    df["doy_sin"], df["doy_cos"] = np.sin(doy_angle), np.cos(doy_angle)
    df["k"] = df["GHI"] / df["Clearsky GHI"]
    df["Cloud Type"] = pd.Categorical(df["Cloud Type"], categories=range(13))
    y = df["Output Power"]
    X = pd.get_dummies(df.drop(columns=["Output Power", "Year", "Month", "Day", "Hour", "Minute"]),
                       columns=["Cloud Type"]).astype(float)
    return X, y

X_src, y_src = build_features("Davis 5hr-daily '11-'16")     # source: Davis, 6 years
X_tgt, y_tgt = build_features("Amhst 5hr-daily '18-'20")     # target: Amherst, 3 years (the sheet name is spelled "Amhst" in the file)

print("source (Davis) rows, features:", X_src.shape, "| target (Amherst) rows, features:", X_tgt.shape)
print("same feature columns in both cities:", list(X_src.columns) == list(X_tgt.columns))
print("peak power (kW): Davis %.1f, Amherst %.1f" % (y_src.max(), y_tgt.max()))


# ---- Step 2: split the target chronologically, and put both cities' features on a comparable scale ----
cut = int(0.8 * len(X_tgt))                                        # Amherst: first 80% = "train pool" (few-shot rows come from here), last 20% = test
Xt_pool, Xt_test = X_tgt.iloc[:cut], X_tgt.iloc[cut:]
yt_pool, yt_test = y_tgt.iloc[:cut], y_tgt.iloc[cut:]

scaler_src = StandardScaler().fit(X_src)                           # Davis features, scaled with Davis's own mean and spread
scaler_tgt = StandardScaler().fit(Xt_pool)                         # Amherst features, scaled with Amherst's own (features only, no power values used)
Xs = scaler_src.transform(X_src)
Xt_pool_s, Xt_test_s = scaler_tgt.transform(Xt_pool), scaler_tgt.transform(Xt_test)

power_unit = y_src.max()                                           # one "power unit" = Davis's peak (262.8 kW), used for ALL cities
ys = y_src.to_numpy() / power_unit                                 # Davis power in power units (0 to about 1)
yt_pool_n = yt_pool.to_numpy() / power_unit                        # Amherst power in the same units (it will only reach about 0.5)

print("Davis (all rows):", Xs.shape, "| Amherst pool:", Xt_pool_s.shape, "| Amherst test:", Xt_test_s.shape)
print("mean power (kW): Davis %.1f, Amherst pool %.1f, Amherst test %.1f" % (y_src.mean(), yt_pool.mean(), yt_test.mean()))


# ---- Step 3: the SOURCE model (a small neural network trained on Davis) and the ZERO-SHOT baseline ----
class PowerMLP(nn.Module):
    def __init__(self, n_features):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(n_features, 64), nn.ReLU(),
                                 nn.Linear(64, 32), nn.ReLU(),
                                 nn.Linear(32, 1))                 # 33 features -> 64 -> 32 -> 1 power value

    def forward(self, x):
        return self.net(x).squeeze(1)                              # one predicted power value per row


def train(model, X, y, epochs=30, batch_size=64, lr=0.001):
    """Train a network on the rows X (numpy table) with power values y (numpy array). We reuse this for every model in this problem."""
    X, y = torch.tensor(X, dtype=torch.float32), torch.tensor(y, dtype=torch.float32)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.MSELoss()
    for epoch in range(epochs):
        order = torch.randperm(len(X))                             # shuffle the training rows each epoch
        for start in range(0, len(X), batch_size):
            batch = order[start:start + batch_size]
            loss = loss_fn(model(X[batch]), y[batch])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
    return model


def predict_kw(model, X):
    with torch.no_grad():                                          # just predicting, no learning
        return model(torch.tensor(X, dtype=torch.float32)).numpy() * power_unit    # power units back to kW


y_range = yt_pool.max() - yt_pool.min()                            # Amherst power range (kW), used for nRMSE

def score_target(model):
    """RMSE (kW) and nRMSE of a model on the Amherst TEST rows."""
    rmse = np.sqrt(np.mean((predict_kw(model, Xt_test_s) - yt_test.to_numpy()) ** 2))
    return rmse, rmse / y_range


source_models, zero_shot = {}, []
for seed in (0, 1, 2):
    torch.manual_seed(seed)                                        # fixes the starting weights and the shuffling
    source_models[seed] = train(PowerMLP(Xs.shape[1]), Xs, ys)     # train on ALL Davis rows
    zero_shot.append(score_target(source_models[seed]))            # then apply to Amherst with no Amherst training at all
zero_shot = np.array(zero_shot)
print("zero-shot on Amherst: RMSE %.1f +/- %.1f kW, nRMSE %.3f +/- %.3f" % (
    zero_shot[:, 0].mean(), zero_shot[:, 0].std(), zero_shot[:, 1].mean(), zero_shot[:, 1].std()))

# Two sanity checks (seed 0): does the source model work on Davis itself, and does it overpredict Amherst?
davis_rmse = np.sqrt(np.mean((predict_kw(source_models[0], Xs) - y_src.to_numpy()) ** 2))
print("check 1, Davis rows (training data): RMSE %.1f kW" % davis_rmse)
print("check 2, Amherst test: mean predicted %.1f kW vs mean true %.1f kW" % (
    predict_kw(source_models[0], Xt_test_s).mean(), yt_test.mean()))


# ---- Step 4: the FEW-SHOT baseline (a fresh network trained ONLY on k labeled Amherst rows, with no Davis knowledge) ----
def pick_rows(k, seed):
    """Pick k random rows of the Amherst train pool: the only labeled Amherst rows we are allowed to use."""
    return np.random.default_rng(seed).choice(len(Xt_pool_s), size=k, replace=False)

ks = (10, 50, 100)
few_shot, mean_guess = {}, {}
for k in ks:
    scores, guesses = [], []
    for seed in (0, 1, 2):
        picked = pick_rows(k, seed)                                    # a different random set of k rows for each seed
        torch.manual_seed(seed)
        model = train(PowerMLP(Xt_pool_s.shape[1]), Xt_pool_s[picked], yt_pool_n[picked], epochs=300, batch_size=16)   # starts from random weights
        scores.append(score_target(model))
        guesses.append(np.sqrt(np.mean((yt_pool.iloc[picked].mean() - yt_test.to_numpy()) ** 2)))    # reference: always guess the average of the k labels
    few_shot[k], mean_guess[k] = np.array(scores), np.array(guesses)
    print("k = %3d | few-shot RMSE %.1f +/- %.1f kW (nRMSE %.3f) | reference, guess the average: %.1f +/- %.1f kW" % (
        k, few_shot[k][:, 0].mean(), few_shot[k][:, 0].std(), few_shot[k][:, 1].mean(), mean_guess[k].mean(), mean_guess[k].std()))


# ---- Step 5: FINE-TUNING (start from the Davis-trained network, then keep training on the SAME k Amherst rows) ----
def fine_tune(source_model, picked, lr, epochs=300):
    model = copy.deepcopy(source_model)                                # a separate copy, so the Davis model (and the zero-shot result) stays unchanged
    return train(model, Xt_pool_s[picked], yt_pool_n[picked], epochs=epochs, batch_size=16, lr=lr)

fine_tuned = {}
for lr in (0.0001, 0.001):                                             # two learning rates, both reported (nothing is picked on the test set)
    for k in ks:
        scores = []
        for seed in (0, 1, 2):
            torch.manual_seed(seed)
            model = fine_tune(source_models[seed], pick_rows(k, seed), lr)   # same k rows as the few-shot baseline used for this seed
            scores.append(score_target(model))
        fine_tuned[lr, k] = np.array(scores)
        print("lr = %.4f, k = %3d | fine-tuned RMSE %.1f +/- %.1f kW (nRMSE %.3f) | few-shot %.1f kW | gain over few-shot %+.1f kW" % (
            lr, k, fine_tuned[lr, k][:, 0].mean(), fine_tuned[lr, k][:, 0].std(), fine_tuned[lr, k][:, 1].mean(),
            few_shot[k][:, 0].mean(), few_shot[k][:, 0].mean() - fine_tuned[lr, k][:, 0].mean()))


# ---- Step 6: RECALIBRATION (keep the Davis network exactly as it is; learn only a scale and an offset from the k Amherst rows) ----
def recalibrate(source_model, picked):
    """Learn  Amherst power = a * (Davis network's prediction) + b  from the k labeled Amherst rows, then apply it to the test rows."""
    a, b = np.polyfit(predict_kw(source_model, Xt_pool_s[picked]), yt_pool.to_numpy()[picked], 1)    # best straight line through k points
    pred = a * predict_kw(source_model, Xt_test_s) + b
    rmse = np.sqrt(np.mean((pred - yt_test.to_numpy()) ** 2))
    return rmse, rmse / y_range, a, b

recalibrated = {}
for k in ks:
    recalibrated[k] = np.array([recalibrate(source_models[seed], pick_rows(k, seed)) for seed in (0, 1, 2)])   # one result row per seed
    r = recalibrated[k]
    print("k = %3d | recalibrated RMSE %.1f +/- %.1f kW (nRMSE %.3f) | learned a = %.2f, b = %.1f kW | few-shot %.1f kW | gain over few-shot %+.1f kW" % (
        k, r[:, 0].mean(), r[:, 0].std(), r[:, 1].mean(), r[:, 2].mean(), r[:, 3].mean(),
        few_shot[k][:, 0].mean(), few_shot[k][:, 0].mean() - r[:, 0].mean()))


# ---- Step 7: one results table (the spec's deliverable) and a figure of RMSE against the number of labeled Amherst rows ----
table_rows = []

def add_row(method, k, scores):
    """scores: one row per seed; column 0 = RMSE (kW), column 1 = nRMSE."""
    table_rows.append({"method": method, "k labeled Amherst rows": k,
                       "RMSE (kW)": scores[:, 0].mean(), "RMSE std": scores[:, 0].std(), "nRMSE": scores[:, 1].mean(),
                       "gain over few-shot (kW)": few_shot[k][:, 0].mean() - scores[:, 0].mean()})    # positive = lower error than few-shot

for k in ks:
    add_row("zero-shot (Davis model, no Amherst rows)", k, zero_shot)
    add_row("few-shot (Amherst rows only)", k, few_shot[k])
    add_row("fine-tuning, lr 0.0001", k, fine_tuned[0.0001, k])
    add_row("fine-tuning, lr 0.001", k, fine_tuned[0.001, k])
    add_row("recalibration (scale + offset)", k, recalibrated[k][:, :2])
results = pd.DataFrame(table_rows)
results.to_csv(OUT / "results_problem5.csv", index=False)
print(results.round(3).to_string(index=False))

plt.figure(figsize=(7, 5))
for method in results["method"].unique():
    if method.startswith("zero-shot"):
        continue                                                       # 131 kW would squash the other lines, so it is written in the title instead
    part = results[results["method"] == method]
    plt.errorbar(part["k labeled Amherst rows"], part["RMSE (kW)"], yerr=part["RMSE std"], marker="o", capsize=3, label=method)
plt.xscale("log")
plt.xticks(ks, [str(k) for k in ks])
plt.xlabel("k = number of labeled Amherst rows")
plt.ylabel("test RMSE on Amherst (kW, lower is better)")
plt.title("Transfer Davis -> Amherst (zero-shot is %.0f kW, off the chart)" % zero_shot[:, 0].mean())
plt.legend()
plt.savefig(OUT / "transfer_rmse_vs_k.png", dpi=150)
plt.show()
