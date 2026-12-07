# Setup:
# Sky-condition class from the Clear-Sky Index k = GHI / Clearsky GHI: Clear (k≈0.85–1.0), Partly cloudy (0.4–0.85), Overcast (<0.4). Multi-class (3). WARNING: do not use GHI or Clearsky GHI verbatim as features — that would leak the label; use the other weather variables.
# Generation-regime class: bin Output Power into Low / Medium / High (terciles) per city. Multi-class (3).
# Deliverable:
# A classification pipeline + a confusion matrix and per-class metrics; discuss which sky/regime classes are hardest and why.
# Problem 2 — Supervised Regression (core task)
# Objective: predict the continuous Output Power from the 21 input features.

# Setup:
# Reduce the raw feature vector (DHI, DNI, GHI, temperatures, wind, clear-sky index, time encodings, lag features …) to d = 2 / 5 / 10 components and feed the reduced features to (a) the Problem-1 sky-condition classifier and (b) the Problem-2 Output-Power regressor.
# Compare “reduce-then-predict” against “predict on raw features” — the whole point is to see whether compression hurts or helps.
# Choose d via the explained-variance curve / elbow; justify it.
# Deliverable:
# Intrinsic quality: reconstruction error (MSE of AE/VAE) and the explained-variance ratio of PCA/KPCA (how much variance the d components retain).
# Downstream quality: report Accuracy (classification) and RMSE / MAE (regression) of the model trained on reduced features, and compare to the same model on raw features.
# Visualization: a 2-D t-SNE / UMAP scatter colored by sky-condition label or Output-Power bin.


import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, recall_score, precision_score
import matplotlib.pyplot as plt
from sklearn.metrics import ConfusionMatrixDisplay
from pathlib import Path

OUT = Path("problem1_results")   # every file this script saves goes in this folder
OUT.mkdir(exist_ok=True)         # create the folder if it doesn't exist yet


# ---- Step 1: load one city's sheet (Davis, 3 years) into a table (DataFrame) ----
df = pd.read_excel("Further Consolidated Data, HnL.xlsx", sheet_name="Davis 5hr-daily '14-'16")
print("Shape:", df.shape, "| missing values:", df.isna().sum().sum())

# ---- Step 2: sky-condition label from the clear-sky index k = GHI / Clearsky GHI ----
# pd.cut sorts k into bins: [-inf, 0.40) Overcast, [0.40, 0.85) Partly cloudy, [0.85, inf) Clear
df["k"] = df["GHI"] / df["Clearsky GHI"]
df["sky"] = pd.cut(df["k"], bins=[-float("inf"), 0.40, 0.85, float("inf")], right=False,
                   labels=["Overcast", "Partly cloudy", "Clear"])
print(df["sky"].value_counts(normalize=True).round(3))


# ---- Step 3: features, chronological 80/20 split, scaling ----
# Time features: hour of day and day of year are cyclic (23:00 is close to 0:00), so use sin/cos
date = pd.to_datetime(df[["Year", "Month", "Day"]]) # combines three columns into real dates
hour = df["Hour"] + df["Minute"] / 60
df["hour_sin"], df["hour_cos"] = np.sin(2 * np.pi * hour / 24), np.cos(2 * np.pi * hour / 24)
doy_angle = 2 * np.pi * date.dt.dayofyear / 365
df["doy_sin"], df["doy_cos"] = np.sin(doy_angle), np.cos(doy_angle)

# Leakage guard: GHI = DHI + DNI*cos(zenith), so the actual DHI/DNI/GHI would reveal k. Output Power is
# also a direct result of sunlight, and the raw time columns are replaced by sin/cos above.
leaky = ["GHI", "Clearsky GHI", "DHI", "DNI", "Output Power", "k", "sky"] # columns planned on removing
raw_time = ["Year", "Month", "Day", "Hour", "Minute"]
X = pd.get_dummies(df.drop(columns=leaky + raw_time), columns=["Cloud Type"]).astype(float)  # Cloud Type = category
y = df["sky"]

# Chronological split: first 80% of rows = train, last 20% = test (no shuffling)
cut = int(0.8 * len(df))
X_train, X_test, y_train, y_test = X.iloc[:cut], X.iloc[cut:], y.iloc[:cut], y.iloc[cut:]

# Scale: learn mean/std from TRAIN only, then apply the same numbers to train and test
scaler = StandardScaler().fit(X_train)
X_train_s, X_test_s = scaler.transform(X_train), scaler.transform(X_test)

print("Time sorted:", date.is_monotonic_increasing, "| train:", date.iloc[0].date(), "to", date.iloc[cut - 1].date(),
      "| test:", date.iloc[cut].date(), "to", date.iloc[-1].date())
print("Features used:", list(X.columns))
print("Train/test shapes:", X_train_s.shape, X_test_s.shape)
print(pd.DataFrame({"train": y_train.value_counts(normalize=True), "test": y_test.value_counts(normalize=True)}).round(3))

# Save which rows are train/test so the exact split can be reproduced and reused by every method
pd.DataFrame({"row": X.index, "set": ["train"] * cut + ["test"] * (len(df) - cut)}).to_csv(OUT / "split_indices_Davis_3yr.csv", index=False)



# ---- Step 4: one function that trains ANY model (once per seed) and scores it the same way ----
TASK = "sky"                                    # used in file names and figure titles
labels = ["Overcast", "Partly cloudy", "Clear"]
SEEDS = [0, 1, 2]       # models with randomness are run once per seed; we report mean +/- std
results = {}

def score(pred):
    """Score one set of test predictions (these functions come from sklearn.metrics)."""
    # average=None gives one number per class (3 numbers, in the order of `labels`)
    recalls = recall_score(y_test, pred, labels=labels, average=None)
    precisions = precision_score(y_test, pred, labels=labels, average=None, zero_division=0)  # 0 if a class is never predicted
    f1s = f1_score(y_test, pred, labels=labels, average=None)
    scores = {
        "accuracy": accuracy_score(y_test, pred),
        "balanced_acc": balanced_accuracy_score(y_test, pred),
        "macro_F1": f1_score(y_test, pred, average="macro"),
    }
    for i, label in enumerate(labels):           # per-class metrics, e.g. "precision_Low"
        scores["precision_" + label] = precisions[i]
        scores["recall_" + label] = recalls[i]
        scores["f1_" + label] = f1s[i]
    return scores

def run_model(name, make_model, seeds=[0]):
    """make_model(seed) builds a fresh, untrained model. Train/test split and scaling are the same for every run."""
    rows = []
    for seed in seeds:
        model = make_model(seed)
        model.fit(X_train_s, y_train)            # LEARN from the training clues and answers
        pred = model.predict(X_test_s)           # GUESS the test labels (it never sees y_test)
        rows.append(score(pred))
        if seed == seeds[0]:
            plot_confusion_matrix(name, pred)    # draw the figure for the first seed only
    table = pd.DataFrame(rows)                   # one row per seed, one column per metric
    results[name] = table.mean()
    if len(seeds) > 1:
        results[name + " (std)"] = table.std()

def plot_confusion_matrix(name, pred):
    # Counts on the left, share of each TRUE class on the right
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    ConfusionMatrixDisplay.from_predictions(y_test, pred, labels=labels, ax=axes[0], cmap="Blues", colorbar=False)
    ConfusionMatrixDisplay.from_predictions(y_test, pred, labels=labels, ax=axes[1], cmap="Blues", colorbar=False,
                                            normalize="true", values_format=".2f")
    axes[0].set_title("Counts")
    axes[1].set_title("Share of each true class (diagonal = recall)")
    fig.suptitle(f"Davis 3-yr, {TASK}: {name} (test set)")
    plt.tight_layout()
    plt.savefig(OUT / f"confusion_matrix_{TASK}_{name.replace(' ', '_')}.png", dpi=150)
    plt.close(fig)

# ---- Step 5: try several models (lambda seed: ... just means "given a seed, build this model") ----
def run_all_models():
    results.clear()
    run_model("logistic regression", lambda seed: LogisticRegression(max_iter=1000))      # no randomness -> 1 run
    run_model("KNN k=5", lambda seed: KNeighborsClassifier(n_neighbors=5))                # no randomness -> 1 run
    run_model("decision tree full", lambda seed: DecisionTreeClassifier(random_state=seed), SEEDS)
    run_model("decision tree depth5", lambda seed: DecisionTreeClassifier(max_depth=5, random_state=seed), SEEDS)
    run_model("random forest", lambda seed: RandomForestClassifier(n_estimators=200, random_state=seed), SEEDS)  # 200 trees that vote
    run_model("MLP (64,32)", lambda seed: MLPClassifier(hidden_layer_sizes=(64, 32), max_iter=500, random_state=seed), SEEDS)  # small neural net
    summary = pd.DataFrame(results).T
    print(summary.round(3).to_string())
    summary.to_csv(OUT / f"results_problem1_{TASK}.csv")

run_all_models()


# ================= TASK 2: GENERATION-REGIME CLASSIFICATION (Low / Medium / High) =================
# ---- Step 6: make the regime label from Output Power ----
# Cutoffs come from the TRAINING rows only (first `cut` rows), so nothing from the test period leaks in
train_power = df["Output Power"].iloc[:cut]
low_cut, high_cut = train_power.quantile([1 / 3, 2 / 3])    # the 33rd and 67th percentiles, in kW
print(f"\nRegime cutoffs from training rows: Low <= {low_cut:.1f} kW < Medium <= {high_cut:.1f} kW < High")

# pd.cut sorts each Output Power value into a bin: (-inf, low_cut] Low, (low_cut, high_cut] Medium, (high_cut, inf) High
df["regime"] = pd.cut(df["Output Power"], bins=[-float("inf"), low_cut, high_cut, float("inf")],
                      labels=["Low", "Medium", "High"])
print(pd.DataFrame({"train": df["regime"].iloc[:cut].value_counts(normalize=True),
                    "test": df["regime"].iloc[cut:].value_counts(normalize=True)}).round(3))


# ---- Step 7: features for the regime task (same time split as before) ----
# GHI, DHI, DNI, Clearsky GHI and k are now allowed: the label comes from Output Power, not from sunlight.
# Output Power is the label's source, and `sky` / `regime` are labels, so those three are dropped.
X_regime = pd.get_dummies(df.drop(columns=["Output Power", "sky", "regime"] + raw_time), columns=["Cloud Type"]).astype(float)

# The helper functions above read these variable names, so we point them at the regime task
# (this overwrites the sky versions, which is fine because the sky results are already saved)
TASK = "regime"
labels = ["Low", "Medium", "High"]
y_train, y_test = df["regime"].iloc[:cut], df["regime"].iloc[cut:]
scaler = StandardScaler().fit(X_regime.iloc[:cut])                       # fit on TRAIN rows only
X_train_s, X_test_s = scaler.transform(X_regime.iloc[:cut]), scaler.transform(X_regime.iloc[cut:])
print("Regime features:", list(X_regime.columns))
print("Train/test shapes:", X_train_s.shape, X_test_s.shape)


# ---- Step 8: train and score all six models on the regime task ----
run_all_models()
