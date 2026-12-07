# Setup:
# Pick a base task (regression of Output Power, or the Problem-1 classification).
# Randomly withhold labels so only p ∈ {10%, 30%, 50%} of training samples are labeled; the rest are unlabeled. Test on the FULL held-out test set.
# Deliverable:
# Plot a LABEL-EFFICIENCY CURVE: task metric vs % labels used, comparing your SSL model to a supervised-only model trained on the same p% (the gap = value of unlabeled data).
# Evaluate if at 10% labels your SSL method can beat the 10%-supervised baseline.


import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.semi_supervised import SelfTrainingClassifier, LabelSpreading
from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score
from pathlib import Path

OUT = Path("problem4_results")   # every file this script saves goes in this folder
OUT.mkdir(exist_ok=True)


# ---- Step 1: data setup (base task = the Problem-1 sky classification; same split and features as Problem 3) ----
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

X, y = build_features("Davis 5hr-daily '14-'16")

# The sky label from the clear-sky index k, as a number: 0 = Overcast, 1 = Partly cloudy, 2 = Clear
class_names = ["Overcast", "Partly cloudy", "Clear"]
sky = pd.cut(X["k"], bins=[-np.inf, 0.40, 0.85, np.inf], right=False, labels=[0, 1, 2]).astype(int)
X_sky = X.drop(columns=["GHI", "Clearsky GHI", "DHI", "DNI", "k"])      # drop the columns the label is built from (leakage)

# Chronological split, then scale using the TRAIN rows only
cut = int(0.8 * len(X))
scaler = StandardScaler().fit(X_sky.iloc[:cut])
X_train, X_test = scaler.transform(X_sky.iloc[:cut]), scaler.transform(X_sky.iloc[cut:])
s_train, s_test = sky.iloc[:cut].to_numpy(), sky.iloc[cut:].to_numpy()
print("train rows:", X_train.shape, "test rows:", X_test.shape)


# ---- Step 2: hide labels, so only a fraction p of the TRAIN rows keep their label ----
def labeled_mask(p, seed):
    rng = np.random.default_rng(seed)                                    # the seed decides which rows keep their label
    chosen = rng.choice(len(s_train), size=int(p * len(s_train)), replace=False)
    mask = np.zeros(len(s_train), dtype=bool)                            # start with every row "unlabeled" (False)
    mask[chosen] = True                                                  # the chosen rows keep their label (True)
    return mask

for p in (0.1, 0.3, 0.5):
    mask = labeled_mask(p, seed=0)
    counts = np.bincount(s_train[mask], minlength=3)                     # how many labeled rows of each class
    print("p = %.1f: %d labeled rows, %d unlabeled | labeled per class:" % (p, mask.sum(), (~mask).sum()),
          dict(zip(class_names, counts)))


# ---- Step 3: the supervised-only baseline (trains on the labeled rows ONLY, ignores the unlabeled rows) ----
def macro_f1(model):
    return f1_score(s_test, model.predict(X_test), average="macro")      # F1 per class, then the plain average of the 3 classes

seeds = (0, 1, 2)                                                        # each seed hides a different random set of labels
baseline = {}
for p in (0.1, 0.3, 0.5):
    scores = []
    for seed in seeds:
        mask = labeled_mask(p, seed)
        model = LogisticRegression(max_iter=1000).fit(X_train[mask], s_train[mask])   # only the labeled rows go in
        scores.append(macro_f1(model))
    baseline[p] = scores
    print("p = %.1f supervised-only macro-F1: %.3f +/- %.3f (mean +/- std over %d seeds)" % (p, np.mean(scores), np.std(scores), len(seeds)))

all_labels = LogisticRegression(max_iter=1000).fit(X_train, s_train)     # reference: what we would get if NO labels were hidden
print("reference, 100%% of labels: macro-F1 %.3f" % macro_f1(all_labels))


# ---- Step 4: semi-supervised model 1 = self-training (labeled rows + the FEATURES of the unlabeled rows) ----
self_training = {}
for p in (0.1, 0.3, 0.5):
    scores, added = [], []
    for seed in seeds:
        mask = labeled_mask(p, seed)
        s_partial = np.where(mask, s_train, -1)                          # keep the label where mask is True, otherwise write -1 ("unlabeled")
        model = SelfTrainingClassifier(LogisticRegression(max_iter=1000), threshold=0.9)
        model.fit(X_train, s_partial)                                    # ALL train rows go in, but the hidden labels do not
        scores.append(macro_f1(model))
        added.append((model.labeled_iter_ > 0).sum())                    # how many unlabeled rows received a pseudo-label
    self_training[p] = scores
    print("p = %.1f self-training macro-F1: %.3f +/- %.3f | gain over supervised-only: %+.3f | pseudo-labeled rows (avg): %d" % (
        p, np.mean(scores), np.std(scores), np.mean(scores) - np.mean(baseline[p]), np.mean(added)))


# ---- Step 5: semi-supervised model 2 = label spreading (graph-based), with its own same-kind supervised baseline (KNN) ----
knn_baseline, label_spreading = {}, {}
for p in (0.1, 0.3, 0.5):
    knn_scores, ls_scores = [], []
    for seed in seeds:
        mask = labeled_mask(p, seed)
        knn = KNeighborsClassifier(n_neighbors=7).fit(X_train[mask], s_train[mask])           # supervised-only: labeled rows only
        knn_scores.append(macro_f1(knn))
        spread = LabelSpreading(kernel="knn", n_neighbors=7, alpha=0.2, max_iter=100)
        spread.fit(X_train, np.where(mask, s_train, -1))                                      # all rows; hidden labels written as -1
        ls_scores.append(macro_f1(spread))
    knn_baseline[p], label_spreading[p] = knn_scores, ls_scores
    print("p = %.1f KNN supervised-only %.3f +/- %.3f | label spreading %.3f +/- %.3f | gain over KNN %+.3f | gain over logistic baseline %+.3f" % (
        p, np.mean(knn_scores), np.std(knn_scores), np.mean(ls_scores), np.std(ls_scores),
        np.mean(ls_scores) - np.mean(knn_scores), np.mean(ls_scores) - np.mean(baseline[p])))


# ---- Step 6: tune label spreading (and, to be fair, the KNN baseline) using ONLY the labeled rows; the test set is never touched ----
def validation_split(mask, seed):
    """Split the labeled rows: 80% stay as 'fit' rows, 20% are held back as a validation set (their labels are legitimately known)."""
    rng = np.random.default_rng(seed + 100)
    val = rng.choice(np.where(mask)[0], size=mask.sum() // 5, replace=False)
    fit_mask = mask.copy()
    fit_mask[val] = False                                                # the validation rows are hidden during tuning
    return fit_mask, val

alphas, spread_ks, knn_ks = (0.2, 0.5, 0.8, 0.95, 0.99), (7, 15, 30), (3, 7, 15, 30)
tuned_knn, tuned_spread = {}, {}
for p in (0.1, 0.3, 0.5):
    knn_scores, ls_scores, chosen = [], [], []
    for seed in seeds:
        mask = labeled_mask(p, seed)
        fit_mask, val = validation_split(mask, seed)

        # KNN: pick k by macro-F1 on the validation rows, then retrain on ALL labeled rows
        knn_val = {k: f1_score(s_train[val], KNeighborsClassifier(n_neighbors=k).fit(X_train[fit_mask], s_train[fit_mask]).predict(X_train[val]), average="macro")
                   for k in knn_ks}
        best_k = max(knn_val, key=knn_val.get)
        knn_scores.append(macro_f1(KNeighborsClassifier(n_neighbors=best_k).fit(X_train[mask], s_train[mask])))

        # Label spreading: pick (alpha, k) by macro-F1 on the validation rows (labels hidden during tuning), then rerun with ALL labeled rows
        ls_val = {}
        for alpha in alphas:
            for k in spread_ks:
                spread = LabelSpreading(kernel="knn", n_neighbors=k, alpha=alpha, max_iter=1000)
                spread.fit(X_train, np.where(fit_mask, s_train, -1))
                ls_val[alpha, k] = f1_score(s_train[val], spread.transduction_[val], average="macro")
        best_alpha, best_nn = max(ls_val, key=ls_val.get)
        final = LabelSpreading(kernel="knn", n_neighbors=best_nn, alpha=best_alpha, max_iter=1000)
        final.fit(X_train, np.where(mask, s_train, -1))
        ls_scores.append(macro_f1(final))
        chosen.append((best_alpha, best_nn, best_k))
    tuned_knn[p], tuned_spread[p] = knn_scores, ls_scores
    print("p = %.1f tuned KNN %.3f +/- %.3f | tuned label spreading %.3f +/- %.3f | gain over tuned KNN %+.3f | gain over logistic baseline %+.3f" % (
        p, np.mean(knn_scores), np.std(knn_scores), np.mean(ls_scores), np.std(ls_scores),
        np.mean(ls_scores) - np.mean(knn_scores), np.mean(ls_scores) - np.mean(baseline[p])))
    print("   chosen per seed (alpha, spreading k, KNN k):", chosen)


# ---- Step 7: results table, gain over supervised-only, AUC of the label-efficiency curve, and the figure ----
ps = (0.1, 0.3, 0.5)
curves = {"logistic, supervised-only": baseline,                         # name -> {p: the 3 seed scores}
          "logistic, self-training": self_training,
          "KNN (k=7), supervised-only": knn_baseline,
          "KNN, label spreading (default)": label_spreading,
          "KNN (tuned k), supervised-only": tuned_knn,
          "KNN, label spreading (tuned)": tuned_spread}
pairs = {"logistic, self-training": "logistic, supervised-only",         # each SSL method is compared with its own supervised-only twin
         "KNN, label spreading (default)": "KNN (k=7), supervised-only",
         "KNN, label spreading (tuned)": "KNN (tuned k), supervised-only"}

rows = []
for name, curve in curves.items():
    for p in ps:
        row = {"method": name, "labeled fraction": p, "macro-F1": np.mean(curve[p]), "std": np.std(curve[p])}
        if name in pairs:
            row["gain"] = np.mean(curve[p]) - np.mean(curves[pairs[name]][p])     # SSL score minus its supervised-only twin
        rows.append(row)
results = pd.DataFrame(rows)
results.to_csv(OUT / "results_problem4.csv", index=False)
print(results.round(3).to_string(index=False))

# AUC = area under the curve (macro-F1 against labeled fraction), divided by the width of the range, so it reads as "average macro-F1 over 10%..50% labels"
auc = {name: np.trapezoid([np.mean(curve[p]) for p in ps], ps) / (ps[-1] - ps[0]) for name, curve in curves.items()}
print(pd.Series(auc, name="AUC (average macro-F1 over 10%-50% labels)").round(3))

full_f1 = macro_f1(all_labels)                                           # reference: macro-F1 with all labels
fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
panels = [(axes[0], "Logistic regression as the base model", ["logistic, supervised-only", "logistic, self-training"]),
          (axes[1], "KNN as the base model", ["KNN (k=7), supervised-only", "KNN, label spreading (default)",
                                              "KNN (tuned k), supervised-only", "KNN, label spreading (tuned)"])]
for ax, title, names in panels:
    for name in names:
        ax.errorbar([100 * p for p in ps], [np.mean(curves[name][p]) for p in ps], yerr=[np.std(curves[name][p]) for p in ps],
                    marker="o", capsize=3, label=name)
    ax.axhline(full_f1, color="k", linestyle=":", label="logistic, all labels (100%)")
    ax.set_xlabel("% of training labels kept")
    ax.set_ylabel("test macro-F1 (higher is better)")
    ax.set_title(title)
    ax.set_xticks([10, 30, 50])
    ax.legend(fontsize=8)
plt.tight_layout()
plt.savefig(OUT / "label_efficiency_curve.png", dpi=150)
plt.show()


# ---- Step 8: more self-training attempts: two base models x four confidence thresholds (the whole grid is reported, nothing is picked on the test set) ----
thresholds = (0.7, 0.8, 0.9, 0.95)
bases = {"logistic": lambda seed: LogisticRegression(max_iter=1000),
         "random forest": lambda seed: RandomForestClassifier(n_estimators=100, random_state=seed, n_jobs=-1)}

grid_rows = []
for base_name, make_base in bases.items():
    for p in ps:
        sup_scores, ssl_scores = [], {t: [] for t in thresholds}
        for seed in seeds:
            mask = labeled_mask(p, seed)
            sup_scores.append(macro_f1(make_base(seed).fit(X_train[mask], s_train[mask])))     # the supervised-only twin
            for t in thresholds:
                model = SelfTrainingClassifier(make_base(seed), threshold=t).fit(X_train, np.where(mask, s_train, -1))
                ssl_scores[t].append(macro_f1(model))
        grid_rows.append({"base model": base_name, "labeled fraction": p, "threshold": "supervised-only",
                          "macro-F1": np.mean(sup_scores), "std": np.std(sup_scores), "gain": np.nan})
        for t in thresholds:
            grid_rows.append({"base model": base_name, "labeled fraction": p, "threshold": t,
                              "macro-F1": np.mean(ssl_scores[t]), "std": np.std(ssl_scores[t]),
                              "gain": np.mean(ssl_scores[t]) - np.mean(sup_scores)})
grid = pd.DataFrame(grid_rows)
grid.to_csv(OUT / "self_training_grid.csv", index=False)
print(grid.round(3).to_string(index=False))
