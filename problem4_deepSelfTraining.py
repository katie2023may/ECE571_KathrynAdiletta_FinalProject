# Problem 4 (extra) - a DEEP base model for self-training: a small PyTorch network instead of logistic regression.
# Same data, split, features and test set as problem4_semisupervisedLearning.py.

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import f1_score
from pathlib import Path

OUT = Path("problem4_results")   # every file this script saves goes in this folder
OUT.mkdir(exist_ok=True)


# ---- Step 1: data setup (COPIED from problem4_semisupervisedLearning.py, Step 1) ----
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
sky = pd.cut(X["k"], bins=[-np.inf, 0.40, 0.85, np.inf], right=False, labels=[0, 1, 2]).astype(int)   # 0 = Overcast, 1 = Partly cloudy, 2 = Clear
X_sky = X.drop(columns=["GHI", "Clearsky GHI", "DHI", "DNI", "k"])      # drop the columns the label is built from (leakage)

cut = int(0.8 * len(X))                                                 # chronological split, scaler learned from the TRAIN rows only
scaler = StandardScaler().fit(X_sky.iloc[:cut])
X_train, X_test = scaler.transform(X_sky.iloc[:cut]), scaler.transform(X_sky.iloc[cut:])
s_train, s_test = sky.iloc[:cut].to_numpy(), sky.iloc[cut:].to_numpy()
print("train rows:", X_train.shape, "test rows:", X_test.shape)


# ---- Step 2: the network, how to train it, and how to score it (NEW) ----
class SkyMLP(nn.Module):
    def __init__(self, n_features):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(n_features, 64), nn.ReLU(),
                                 nn.Linear(64, 32), nn.ReLU(),
                                 nn.Linear(32, 3))                      # 28 features -> 64 -> 32 -> 3 scores (one per sky class)

    def forward(self, x):
        return self.net(x)                                              # 3 raw scores per row (softmax is applied later, when we need probabilities)


def train_mlp(X, labels, seed, steps=3000, batch_size=64, lr=0.001):
    """Train a fresh SkyMLP on the rows X (numpy table) with class numbers `labels` (0, 1, 2). Returns the trained network.
    It trains for a FIXED number of steps, so a bigger training set does not automatically get more training than a smaller one."""
    torch.manual_seed(seed)                                             # same seed -> same starting weights and same batch order
    X = torch.tensor(X, dtype=torch.float32)                            # numpy table -> PyTorch tensor
    labels = torch.tensor(labels, dtype=torch.long)                     # class numbers must be whole numbers (long)
    model = SkyMLP(X.shape[1])
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)             # the rule that nudges the weights
    loss_fn = nn.CrossEntropyLoss()                                     # the error for picking among classes (it takes the raw scores)
    for step in range(steps):                                           # one step = one small batch of rows
        batch = torch.randint(0, len(X), (batch_size,))                 # pick 64 random row numbers
        loss = loss_fn(model(X[batch]), labels[batch])                  # predict this batch and measure the error
        optimizer.zero_grad()                                           # clear the old nudge directions
        loss.backward()                                                 # work out which way to nudge each weight
        optimizer.step()                                                # nudge the weights
    return model


def predict_proba_mlp(model, X):
    """Probability of each of the 3 sky classes, for every row of X (shape: rows x 3; each row adds up to 1)."""
    with torch.no_grad():                                               # just predicting, no learning
        return torch.softmax(model(torch.tensor(X, dtype=torch.float32)), dim=1).numpy()


def macro_f1_mlp(model):
    pred = predict_proba_mlp(model, X_test).argmax(axis=1)              # the class with the highest probability
    return f1_score(s_test, pred, average="macro")                      # F1 per class, then the plain average of the 3 classes


# ---- Step 3: sanity check = train on ALL train labels (no hiding) and score on the test rows ----
full_scores = [macro_f1_mlp(train_mlp(X_train, s_train, seed)) for seed in (0, 1, 2)]
print("network, 100%% of labels: macro-F1 %.3f +/- %.3f (mean +/- std over 3 seeds)" % (np.mean(full_scores), np.std(full_scores)))


# ---- Step 4: hide labels, so only a fraction p of the TRAIN rows keep their label (COPIED from problem4_semisupervisedLearning.py, Step 2) ----
def labeled_mask(p, seed):
    rng = np.random.default_rng(seed)                                    # the seed decides which rows keep their label
    chosen = rng.choice(len(s_train), size=int(p * len(s_train)), replace=False)
    mask = np.zeros(len(s_train), dtype=bool)                            # start with every row "unlabeled" (False)
    mask[chosen] = True                                                  # the chosen rows keep their label (True)
    return mask


# ---- Step 5: the supervised-only twin (the network trained on the labeled rows ONLY, ignoring the unlabeled rows) ----
ps = (0.1, 0.3, 0.5)                                                     # fractions of labels kept
seeds = (0, 1, 2)                                                        # each seed hides a different random set of labels
twin = {}                                                                # p -> the 3 seed scores
for p in ps:
    scores = []
    for seed in seeds:
        mask = labeled_mask(p, seed)
        model = train_mlp(X_train[mask], s_train[mask], seed)            # only the labeled rows go in
        scores.append(macro_f1_mlp(model))
    twin[p] = scores
    print("p = %.1f network supervised-only macro-F1: %.3f +/- %.3f (mean +/- std over %d seeds)" % (p, np.mean(scores), np.std(scores), len(seeds)))


# ---- Step 6: self-training with the network (labeled rows + the FEATURES of the unlabeled rows; the test rows are never used) ----
def self_train_mlp(mask, seed, threshold=0.9, max_rounds=5):
    """Train, give pseudo-labels to the unlabeled rows the network is confident about, and repeat. Returns the final network and how many pseudo-labels were added."""
    labels = np.where(mask, s_train, -1)                                 # keep the label where mask is True, otherwise -1 ("unlabeled")
    for round_number in range(max_rounds):
        known = labels >= 0                                              # rows that have a real label or a pseudo-label
        model = train_mlp(X_train[known], labels[known], seed)           # train a fresh network on every known row
        unknown = np.where(~known)[0]                                    # the row numbers that are still unlabeled
        proba = predict_proba_mlp(model, X_train[unknown])               # 3 probabilities for each unlabeled row
        sure = proba.max(axis=1) >= threshold                            # True where the network is confident enough
        if not sure.any():                                               # nobody is confident enough, so stop early
            break
        labels[unknown[sure]] = proba[sure].argmax(axis=1)               # pseudo-label the confident rows with their most likely class
    known = labels >= 0
    model = train_mlp(X_train[known], labels[known], seed)               # one last training that includes the newest pseudo-labels
    return model, known.sum() - mask.sum()                               # the network, and the number of pseudo-labels added


# ---- Step 7: self-training results, and the gain over the supervised-only twin ----
ssl = {}                                                                 # p -> the 3 seed scores
for p in ps:
    scores, added = [], []
    for seed in seeds:
        model, n_added = self_train_mlp(labeled_mask(p, seed), seed)
        scores.append(macro_f1_mlp(model))
        added.append(n_added)
    ssl[p] = scores
    print("p = %.1f network self-training macro-F1: %.3f +/- %.3f | gain over supervised-only: %+.3f | pseudo-labeled rows (avg): %d" % (
        p, np.mean(scores), np.std(scores), np.mean(scores) - np.mean(twin[p]), np.mean(added)))


# ---- Step 8: save the results table (same layout as results_problem4.csv) and the AUC ----
curves = {"network, supervised-only": twin, "network, self-training": ssl}      # name -> {p: the 3 seed scores}
rows = []
for name, curve in curves.items():
    for p in ps:
        row = {"method": name, "labeled fraction": p, "macro-F1": np.mean(curve[p]), "std": np.std(curve[p])}
        if name == "network, self-training":
            row["gain"] = np.mean(curve[p]) - np.mean(twin[p])                  # self-training score minus its supervised-only twin
        rows.append(row)
results = pd.DataFrame(rows)
results.to_csv(OUT / "results_problem4_deep.csv", index=False)                  # a NEW file, so the earlier results_problem4.csv is not overwritten
print(results.round(3).to_string(index=False))

# AUC = average macro-F1 over 10%..50% labels (same formula as problem4_semisupervisedLearning.py)
auc = {name: np.trapezoid([np.mean(curve[p]) for p in ps], ps) / (ps[-1] - ps[0]) for name, curve in curves.items()}
print(pd.Series(auc, name="AUC (average macro-F1 over 10%-50% labels)").round(3))
