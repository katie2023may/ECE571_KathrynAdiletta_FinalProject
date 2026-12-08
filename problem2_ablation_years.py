# Problem 2 - 3-year vs 6-year ablation (Davis)
# Question: does training on more history (6 years) help, compared with 3 years?
# Fair design: BOTH models are scored on the SAME test rows (the last 20% of the Davis 3-year sheet).
#   Train A (3-year): the first 80% of the 3-year sheet                       (2014 - ~mid 2016)
#   Train B (6-year): every 6-year row that comes BEFORE the test rows        (2011 - ~mid 2016)
# Train B contains all of Train A plus the extra 2011-2013 history, so the only difference is the amount of history.
# Same features, same train-only scaling, same seeds as problem2_supervisedRegression.py.

import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error
from sklearn.linear_model import LinearRegression
from sklearn.neighbors import KNeighborsRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.neural_network import MLPRegressor
from pathlib import Path

OUT = Path("problem2_results")   # same results folder as the other Problem 2 outputs
OUT.mkdir(exist_ok=True)
SEEDS = [0, 1, 2]                # models with randomness are run once per seed; we report mean +/- std


# ---- Step 1: load a sheet and build the features (same recipe as problem2_supervisedRegression.py) ----
def build_features(sheet):
    """Load one sheet; return the features X and the target y for ALL its rows (no split, no scaling yet)."""
    df = pd.read_excel("Further Consolidated Data, HnL.xlsx", sheet_name=sheet)
    df = df.dropna(subset=["Output Power"]).reset_index(drop=True)      # drop rows with no target value
    date = pd.to_datetime(df[["Year", "Month", "Day"]])
    hour = df["Hour"] + df["Minute"] / 60
    doy_angle = 2 * np.pi * date.dt.dayofyear / 365
    df["hour_sin"], df["hour_cos"] = np.sin(2 * np.pi * hour / 24), np.cos(2 * np.pi * hour / 24)
    df["doy_sin"], df["doy_cos"] = np.sin(doy_angle), np.cos(doy_angle)
    df["k"] = df["GHI"] / df["Clearsky GHI"]                            # clear-sky index
    df["Cloud Type"] = pd.Categorical(df["Cloud Type"], categories=range(13))   # same 13 columns in every sheet
    y = df["Output Power"]
    X = pd.get_dummies(df.drop(columns=["Output Power", "Year", "Month", "Day", "Hour", "Minute"]),
                       columns=["Cloud Type"]).astype(float)
    return X, y


# ---- Step 2: build the two training sets and the one shared test set ----
def make_splits():
    """Return the shared test set plus the 3-year and 6-year training sets (unscaled)."""
    X3, y3 = build_features("Davis 5hr-daily '14-'16")      # 12,056 rows
    X6, y6 = build_features("Davis 5hr-daily '11-'16")      # 24,112 rows
    n3 = len(X3)

    # Safety check: the LAST n3 rows of the 6-year sheet must be exactly the 3-year sheet,
    # otherwise "same test rows" would not be true.
    tail = X6.iloc[-n3:].reset_index(drop=True)
    assert np.allclose(tail.values, X3.values) and np.allclose(y6.iloc[-n3:].values, y3.values), \
        "The 6-year sheet's last rows do not match the 3-year sheet"

    cut = int(0.8 * n3)                                     # same cut as the main Problem 2 script (9,644)
    X_test, y_test = X3.iloc[cut:], y3.iloc[cut:]           # shared test set = last 20% of the 3-year sheet
    train3 = (X3.iloc[:cut], y3.iloc[:cut])                 # Train A: 3-year training rows
    end6 = len(X6) - (n3 - cut)                             # Train B stops right where the test rows begin
    train6 = (X6.iloc[:end6], y6.iloc[:end6])               # Train B: all 6-year rows before the test rows
    return X_test, y_test, train3, train6


# ---- Step 3: train every model on one training set, score on the shared test set ----
def evaluate(X_train, y_train, X_test, y_test, y_range):
    """Return a dict {model name: {RMSE, nRMSE, MAE, and their std over seeds}} for one training set.
    y_range is the power range used for nRMSE. The same value is used for both training sets, so nRMSE is comparable."""
    scaler = StandardScaler().fit(X_train)                  # learn mean/std from THIS training set only
    Xtr, Xte = scaler.transform(X_train), scaler.transform(X_test)

    def score(pred):
        rmse = np.sqrt(mean_squared_error(y_test, pred))
        return {"RMSE": rmse, "nRMSE": rmse / y_range, "MAE": mean_absolute_error(y_test, pred)}

    models = {   # name -> (how to build it from a seed, seeds to run)
        "Linear regression": (lambda s: LinearRegression(), [0]),                       # no randomness -> 1 run
        "KNN k=5": (lambda s: KNeighborsRegressor(n_neighbors=5), [0]),                 # no randomness -> 1 run
        "Random forest": (lambda s: RandomForestRegressor(n_estimators=200, random_state=s), SEEDS),
        "MLP (64,32)": (lambda s: MLPRegressor(hidden_layer_sizes=(64, 32), max_iter=500, random_state=s), SEEDS),
    }
    out = {}
    baseline = score(np.full(len(y_test), y_train.mean()))  # guess the training average
    out["Baseline (guess the average)"] = {**baseline, **{k + "_std": np.nan for k in baseline}}
    for name, (make, seeds) in models.items():
        runs = pd.DataFrame([score(make(s).fit(Xtr, y_train).predict(Xte)) for s in seeds])
        out[name] = {**runs.mean().to_dict(), **{k + "_std": v for k, v in runs.std().items()}}
        print(f"  {name}: RMSE {runs['RMSE'].mean():.3f}")
    return out


# ---- Step 4: run both training sets and put the results side by side ----
X_test, y_test, (X_a, y_a), (X_b, y_b) = make_splits()
print(f"Shared test rows: {len(X_test)} | 3-year train rows: {len(X_a)} | 6-year train rows: {len(X_b)}")

y_range = y_a.max() - y_a.min()   # the 3-year training power range (same as the main Problem 2 table), used for both runs

print("Training on 3 years:")
res3 = evaluate(X_a, y_a, X_test, y_test, y_range)
print("Training on 6 years:")
res6 = evaluate(X_b, y_b, X_test, y_test, y_range)

rows = []
for name in res3:
    r3, r6 = res3[name], res6[name]
    rows.append({"Model": name,
                 "RMSE_3yr": r3["RMSE"], "RMSE_3yr_std": r3["RMSE_std"],
                 "RMSE_6yr": r6["RMSE"], "RMSE_6yr_std": r6["RMSE_std"],
                 "RMSE_change": r6["RMSE"] - r3["RMSE"],                     # negative = 6 years is better
                 "MAE_3yr": r3["MAE"], "MAE_6yr": r6["MAE"],
                 "MAE_change": r6["MAE"] - r3["MAE"],
                 "nRMSE_3yr": r3["nRMSE"], "nRMSE_6yr": r6["nRMSE"]})
table = pd.DataFrame(rows)
print(table.round(3).to_string(index=False))
table.to_csv(OUT / "ablation_years_davis.csv", index=False)
print("Saved", OUT / "ablation_years_davis.csv")
