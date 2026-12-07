# Objective: compress the high-dimensional irradiance + weather feature space into a 
# lower-dimensional representation, then USE that representation as input to a 
# classifier or regressor (Problems 1 and 2). Dimension reduction is unsupervised — 
# it ignores the Output Power / sky-condition labels while learning — but its 
# payoff is measured by how much it helps a downstream supervised model.

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, mean_squared_error, mean_absolute_error
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
from pathlib import Path

OUT = Path("problem3_results")   # every file this script saves goes in this folder
OUT.mkdir(exist_ok=True)
ds_down = (2, 5, 10, 15, 20)              # d values for the downstream tests (the spec's 2/5/10, plus 15 and 20 near the elbow)
ds_all = (1, 2, 3, 5, 7, 10, 15, 20)      # d values for the reconstruction-error curve (a denser grid)
CHOSEN_D = 15                             # the d chosen from the explained-variance curve (smallest d keeping at least 90% of the variance)


# ---- Step 1: data setup (Davis 3-year, same chronological 80/20 split as Problems 1 and 2) ----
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
    df["k"] = df["GHI"] / df["Clearsky GHI"] # k = clear-sky index, how much sunlight is actually reaching the panel vs. how much would reach it if the sky were clear
    df["Cloud Type"] = pd.Categorical(df["Cloud Type"], categories=range(13))
    y = df["Output Power"]
    X = pd.get_dummies(df.drop(columns=["Output Power", "Year", "Month", "Day", "Hour", "Minute"]),
                       columns=["Cloud Type"]).astype(float)
    return X, y

X, y = build_features("Davis 5hr-daily '14-'16") # gets Davis features and output power for all rows (no split, no scaling yet)

# The sky-condition label (from Problem 1), made from the clear-sky index k
sky = pd.cut(X["k"], bins=[-np.inf, 0.40, 0.85, np.inf], right=False, labels=["Overcast", "Partly cloudy", "Clear"])

# Two feature sets: the regression one keeps everything; the classification one drops the columns the sky label is built from
X_reg = X # regression set, all 33 features
X_sky = X.drop(columns=["GHI", "Clearsky GHI", "DHI", "DNI", "k"]) # PCA mixes columns, so any column the label is built from would leak the label into the components.

# Chronological split, then scale each feature set using the TRAIN rows only
cut = int(0.8 * len(X))
pd.DataFrame({"row": X.index, "split": ["train"] * cut + ["test"] * (len(X) - cut)}).to_csv(OUT / "split_indices_Davis_3yr.csv", index=False)   # save which rows are train / test
def split_and_scale(features): # Features are a table of inputs
    train, test = features.iloc[:cut], features.iloc[cut:]
    scaler = StandardScaler().fit(train)
    return scaler.transform(train), scaler.transform(test)

Xr_train, Xr_test = split_and_scale(X_reg)          # for the regressor (Problem 2 features) -- 33 column regression inputs
Xs_train, Xs_test = split_and_scale(X_sky)          # for the sky classifier (Problem 1 features) -- 28 column classifier inputs
y_train, y_test = y.iloc[:cut], y.iloc[cut:]        # Output Power (kW)
s_train, s_test = sky.iloc[:cut], sky.iloc[cut:]    # sky class

print("Regression features:", Xr_train.shape, Xr_test.shape)
print("Sky-classifier features:", Xs_train.shape, Xs_test.shape)
print("Sky classes in train:", s_train.value_counts(normalize=True).round(3).to_dict())


# ---- Step 2: PCA, fit on the TRAIN rows only, and how much variance each component keeps ----
pca_reg = PCA().fit(Xr_train)        # no n_components given -> keeps every component (33 of them)
pca_sky = PCA().fit(Xs_train)        # same for the sky-classifier features (28 components)

# Save the running totals (cumulative explained variance) for every d, so the numbers are in a results file
pd.DataFrame({"regression (33 features)": pd.Series(np.cumsum(pca_reg.explained_variance_ratio_), index=range(1, 34)),
              "sky (28 features)": pd.Series(np.cumsum(pca_sky.explained_variance_ratio_), index=range(1, 29))}
             ).rename_axis("d").to_csv(OUT / "pca_cumulative_explained_variance.csv")

for d in ds_down:
    print("d = %2d keeps %.1f%% of the variance (regression features) and %.1f%% (sky features)" % (
        d, 100 * pca_reg.explained_variance_ratio_[:d].sum(), 100 * pca_sky.explained_variance_ratio_[:d].sum()))

fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
for ax, pca, title in [(axes[0], pca_reg, "Regression features (33)"), (axes[1], pca_sky, "Sky-classifier features (28)")]:
    ratio = pca.explained_variance_ratio_                       # fraction of the total spread held by each component
    ax.bar(range(1, len(ratio) + 1), ratio, label="each component")
    ax.plot(range(1, len(ratio) + 1), np.cumsum(ratio), "r-o", markersize=3, label="running total")
    for d in ds_down:
        ax.axvline(d, color="gray", linestyle="--", linewidth=0.8)    # mark the d values we will try
    ax.axvline(CHOSEN_D, color="green", linewidth=2, label="chosen d = %d" % CHOSEN_D)    # solid green line = the d we chose
    ax.set_xlabel("number of components kept")
    ax.set_ylabel("fraction of variance")
    ax.set_title(title)
    ax.legend()
plt.tight_layout()
plt.savefig(OUT / "pca_explained_variance.png", dpi=150)
plt.show()

# ---- Step 2b: the same figure, stacked vertically to fit one IEEE column (3.5 inches wide) ----
plt.rcParams.update({"font.size": 8})                                           # smaller text so it stays readable at 3.5 inches
fig, axes = plt.subplots(2, 1, figsize=(3.5, 5.2))                              # 2 rows x 1 column
for ax, letter, pca, title in [(axes[0], "(a)", pca_reg, "Regression features (33)"), (axes[1], "(b)", pca_sky, "Sky-classifier features (28)")]:
    ratio = pca.explained_variance_ratio_
    ax.bar(range(1, len(ratio) + 1), ratio, label="each component")
    ax.plot(range(1, len(ratio) + 1), np.cumsum(ratio), "r-o", markersize=2.5, label="running total")
    for d in ds_down:
        ax.axvline(d, color="gray", linestyle="--", linewidth=0.8)
    ax.axvline(CHOSEN_D, color="green", linewidth=1.5, label="chosen d = %d" % CHOSEN_D)
    ax.set_ylabel("fraction of variance")
    ax.set_title(letter + " " + title, fontsize=8)
    ax.legend(fontsize=6, loc="center right")                                   # legend in the empty middle-right area of each panel
axes[1].set_xlabel("number of components kept")                                 # x label only on the bottom row
plt.tight_layout()
plt.savefig(OUT / "pca_explained_variance_stacked.png", dpi=300)                # NEW file name; 300 dpi for print
plt.show()
plt.rcParams.update(plt.rcParamsDefault)                                        # put the font size back to normal


# ---- Step 3: reduce-then-predict for the SKY classifier (raw features vs PCA features) ----
def score_sky(train_features, test_features):
    model = LogisticRegression(max_iter=1000).fit(train_features, s_train)       # learn from the training rows
    pred = model.predict(test_features)                                          # predict the test rows
    return balanced_accuracy_score(s_test, pred), accuracy_score(s_test, pred)   # both scores on the test rows

sky_results = {"raw (28 features)": score_sky(Xs_train, Xs_test)}
for d in ds_down:
    pca = PCA(n_components=d).fit(Xs_train)                                      # learn d new axes from the TRAIN rows, no labels
    sky_results["PCA d=%d" % d] = score_sky(pca.transform(Xs_train), pca.transform(Xs_test))
score_names = ["balanced accuracy", "accuracy"]
print(pd.DataFrame(sky_results, index=score_names).T.round(3))


# ---- Step 4: reduce-then-predict for the POWER regressor (raw features vs PCA features) ----
y_range = y_train.max() - y_train.min()                                          # training power range (kW), used for nRMSE

def score_power(make_model, train_features, test_features, seeds):
    rmses, maes = [], []
    for seed in seeds:                                                           # models with randomness run once per seed
        pred = make_model(seed).fit(train_features, y_train).predict(test_features)
        rmses.append(np.sqrt(mean_squared_error(y_test, pred)))
        maes.append(mean_absolute_error(y_test, pred))
    return rmses, maes                                                           # one RMSE and one MAE per seed

def result_row(inputs_name, model_name, rmses, maes):
    return {"inputs": inputs_name, "model": model_name,
            "RMSE (kW)": np.mean(rmses), "RMSE std": np.std(rmses), "nRMSE": np.mean(rmses) / y_range,
            "MAE (kW)": np.mean(maes), "MAE std": np.std(maes)}                  # mean and std over the seeds

models = {"linear regression": (lambda seed: LinearRegression(), (0,)),          # no randomness -> 1 run
          "random forest": (lambda seed: RandomForestRegressor(n_estimators=200, random_state=seed), (0, 1, 2))}

inputs = {"raw (33 features)": (Xr_train, Xr_test)}
for d in ds_down:
    pca = PCA(n_components=d).fit(Xr_train)                                      # learn d new axes from the TRAIN rows
    inputs["PCA d=%d" % d] = (pca.transform(Xr_train), pca.transform(Xr_test))

rows = []
for input_name, (train_features, test_features) in inputs.items():
    for model_name, (make_model, seeds) in models.items():
        rmses, maes = score_power(make_model, train_features, test_features, seeds)
        rows.append(result_row(input_name, model_name, rmses, maes))
print(pd.DataFrame(rows).round(3).to_string(index=False))


# ---- Step 5: autoencoder = a network that squeezes each row to d numbers, then rebuilds the row ----
class Autoencoder(nn.Module):
    def __init__(self, n_features, d):
        super().__init__()
        self.encoder = nn.Sequential(nn.Linear(n_features, 32), nn.ReLU(), nn.Linear(32, d))    # n_features numbers -> d numbers
        self.decoder = nn.Sequential(nn.Linear(d, 32), nn.ReLU(), nn.Linear(32, n_features))    # d numbers -> n_features numbers

    def forward(self, x):
        return self.decoder(self.encoder(x))                                                     # squeeze, then rebuild


def train_autoencoder(train_features, d, seed=0, epochs=50, batch_size=64, lr=0.001):
    torch.manual_seed(seed)                                          # same seed -> same starting weights and same batch order
    x_train = torch.tensor(train_features, dtype=torch.float32)      # numpy table -> PyTorch tensor
    model = Autoencoder(x_train.shape[1], d)                         # create the network (33 numbers in, d numbers in the code)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)          # the rule that nudges the weights
    loss_fn = nn.MSELoss()                                           # reconstruction error = mean squared difference
    for epoch in range(epochs):                                      # one epoch = one pass over all the training rows
        order = torch.randperm(len(x_train))                         # shuffle the row order (only inside training, not the split)
        for start in range(0, len(x_train), batch_size):             # walk through the rows in small batches
            batch = x_train[order[start:start + batch_size]]
            loss = loss_fn(model(batch), batch)                      # rebuild the batch, compare with the original batch
            optimizer.zero_grad()                                    # clear the old nudge directions
            loss.backward()                                          # work out which way to nudge each weight
            optimizer.step()                                         # nudge the weights
    return model

def reconstruction_mse(model, features):
    x = torch.tensor(features, dtype=torch.float32)
    with torch.no_grad():                                            # just measuring, no learning
        return nn.MSELoss()(model(x), x).item()                      # .item() turns a 1-number tensor into a plain number

ae_seeds = (0, 1, 2)                                                 # train every autoencoder 3 times, once per seed
ae_models = {}                                                       # (d, seed) -> trained network
for d in ds_all:
    for seed in ae_seeds:
        ae_models[d, seed] = train_autoencoder(Xr_train, d, seed)
    test_mses = [reconstruction_mse(ae_models[d, seed], Xr_test) for seed in ae_seeds]
    print("autoencoder d = %2d: test reconstruction MSE %.3f +/- %.3f (mean +/- std over %d seeds)" % (
        d, np.mean(test_mses), np.std(test_mses), len(ae_seeds)))


# ---- Step 6: reconstruction error, PCA vs autoencoder (both learn from the TRAIN rows, both measured on the TEST rows) ----
def pca_reconstruction_mse(d, train_features, test_features):
    pca = PCA(n_components=d).fit(train_features)                    # learn d axes from the train rows (no y)
    rebuilt = pca.inverse_transform(pca.transform(test_features))    # squeeze test rows to d numbers, then rebuild all 33 columns
    return np.mean((rebuilt - test_features) ** 2)                   # average squared difference over every row and column

recon_rows = []
for d in ds_all:
    ae_mses = [reconstruction_mse(ae_models[d, seed], Xr_test) for seed in ae_seeds]    # one error per seed
    recon_rows.append({"d": d,
                       "PCA test MSE": pca_reconstruction_mse(d, Xr_train, Xr_test),
                       "autoencoder test MSE": np.mean(ae_mses),
                       "autoencoder std": np.std(ae_mses)})
recon = pd.DataFrame(recon_rows)
print(recon.round(3).to_string(index=False))
recon.to_csv(OUT / "reconstruction_error.csv", index=False)

plt.figure(figsize=(7, 5))                                           # a fresh figure, so nothing from Step 2 is drawn on top
pca_ds = range(1, 21)                                                # PCA is cheap, so draw its whole curve
plt.plot(pca_ds, [pca_reconstruction_mse(d, Xr_train, Xr_test) for d in pca_ds], "b-o", markersize=3, label="PCA")
plt.errorbar(recon["d"], recon["autoencoder test MSE"], yerr=recon["autoencoder std"], fmt="r-s", capsize=4, label="autoencoder (mean +/- std)")
plt.xlabel("d (numbers kept per row)")
plt.ylabel("reconstruction MSE on test rows")
plt.title("Reconstruction error vs d (regression features)")
plt.axvline(CHOSEN_D, color="green", linestyle="--", label="chosen d = %d" % CHOSEN_D)    # the d we chose
plt.legend()
plt.savefig(OUT / "reconstruction_error_vs_d.png", dpi=150)
plt.show()


# ---- Step 7: reduce-then-predict with the AUTOENCODER codes (same models and scores as Steps 3 and 4) ----
def encode(model, features):
    with torch.no_grad():                                                    # just using the network, no learning
        return model.encoder(torch.tensor(features, dtype=torch.float32)).numpy()    # rows -> d numbers per row, back to numpy

# Power regressor: add the autoencoder rows to the `rows` list from Step 4, so one table holds raw, PCA and autoencoder
for d in ds_down:
    for model_name, (make_model, seeds) in models.items():
        rmses, maes = [], []
        for ae_seed in ae_seeds:                                             # one set of codes per trained autoencoder
            ae_train, ae_test = encode(ae_models[d, ae_seed], Xr_train), encode(ae_models[d, ae_seed], Xr_test)
            r, m = score_power(make_model, ae_train, ae_test, seeds)         # this autoencoder's score(s), one per model seed
            rmses, maes = rmses + r, maes + m                                # pool every run (autoencoder seed x model seed)
        rows.append(result_row("autoencoder d=%d" % d, model_name, rmses, maes))
power_table = pd.DataFrame(rows)
print(power_table.round(3).to_string(index=False))
power_table.to_csv(OUT / "power_results.csv", index=False)

# Sky classifier: the sky features (28 columns) need their own autoencoder, trained on the sky train rows
sky_std = {}                                                                 # std over the autoencoder seeds (only the autoencoder rows have one)
for d in ds_down:
    accs = []
    for ae_seed in ae_seeds:
        sky_ae = train_autoencoder(Xs_train, d, ae_seed)
        accs.append(score_sky(encode(sky_ae, Xs_train), encode(sky_ae, Xs_test)))    # (balanced, plain) for this autoencoder
    sky_results["autoencoder d=%d" % d] = np.mean(accs, axis=0)              # average each score over the 3 seeds
    sky_std["autoencoder d=%d" % d] = np.std(accs, axis=0)[0]                # std of the balanced accuracy
sky_table = pd.DataFrame(sky_results, index=score_names).T
sky_table["balanced accuracy std"] = pd.Series(sky_std)                      # raw and PCA rows have no std (no randomness)
print(sky_table.round(3))
sky_table.to_csv(OUT / "sky_results.csv")


# ---- Step 8: t-SNE picture of the sky features, colored by sky class (a picture for looking, not a model input) ----
rng = np.random.default_rng(0)                                               # fixed seed -> the same random rows every run
pick = np.sort(rng.choice(len(Xs_train), size=3000, replace=False))          # 3000 random train rows (t-SNE is slow on all of them)
points = TSNE(n_components=2, perplexity=30, random_state=0).fit_transform(Xs_train[pick])   # 28 numbers per row -> 2 numbers per row

plt.figure(figsize=(7, 6))
for name, color in [("Overcast", "gray"), ("Partly cloudy", "orange"), ("Clear", "blue")]:
    mask = (s_train.iloc[pick] == name).to_numpy()                           # True for the picked rows with this sky class
    plt.scatter(points[mask, 0], points[mask, 1], s=5, color=color, label=name)
plt.xlabel("t-SNE axis 1")
plt.ylabel("t-SNE axis 2")
plt.title("t-SNE of the sky features (3000 train rows, perplexity 30)")
plt.legend(markerscale=3)
plt.savefig(OUT / "tsne_sky.png", dpi=150)
plt.show()


# ---- Step 9: does compression hurt or help? Downstream score vs d for raw, PCA and autoencoder inputs ----
fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
for ax, model_name in zip(axes[:2], models):                                 # panels 1 and 2: power RMSE for each regressor
    sub = power_table[power_table["model"] == model_name]
    ax.axhline(sub[sub["inputs"].str.startswith("raw")]["RMSE (kW)"].iloc[0], color="k", linestyle="--", label="raw features")
    for prefix, style in [("PCA", "b-o"), ("autoencoder", "r-s")]:
        part = sub[sub["inputs"].str.startswith(prefix)]                     # this method's rows, in the order of ds_down
        ax.errorbar(ds_down, part["RMSE (kW)"], yerr=part["RMSE std"], fmt=style, capsize=3, label=prefix)
    ax.set_xlabel("d (numbers kept per row)")
    ax.set_ylabel("test RMSE (kW), lower is better")
    ax.set_title("Power: " + model_name)
    ax.legend()
ax = axes[2]                                                                 # panel 3: sky balanced accuracy
ax.axhline(sky_table.loc["raw (28 features)", "balanced accuracy"], color="k", linestyle="--", label="raw features")
for prefix, style in [("PCA", "b-o"), ("autoencoder", "r-s")]:
    part = sky_table[sky_table.index.str.startswith(prefix)]
    ax.errorbar(ds_down, part["balanced accuracy"], yerr=part["balanced accuracy std"].fillna(0), fmt=style, capsize=3, label=prefix)
ax.set_xlabel("d (numbers kept per row)")
ax.set_ylabel("test balanced accuracy, higher is better")
ax.set_title("Sky class: logistic regression")
ax.legend()
plt.tight_layout()
plt.savefig(OUT / "downstream_vs_d.png", dpi=150)
plt.show()


# ---- Step 9b: the same figure, stacked vertically to fit one IEEE column (3.5 inches wide) ----
plt.rcParams.update({"font.size": 8})                                        # smaller text, so it stays readable at 3.5 inches
fig, axes = plt.subplots(3, 1, figsize=(3.5, 6.6), sharex=True)              # 3 rows x 1 column; all rows share the d axis
for ax, model_name in zip(axes[:2], models):                                 # rows 1 and 2: power RMSE for each regressor
    sub = power_table[power_table["model"] == model_name]
    ax.axhline(sub[sub["inputs"].str.startswith("raw")]["RMSE (kW)"].iloc[0], color="k", linestyle="--", label="raw features")
    for prefix, style in [("PCA", "b-o"), ("autoencoder", "r-s")]:
        part = sub[sub["inputs"].str.startswith(prefix)]
        ax.errorbar(ds_down, part["RMSE (kW)"], yerr=part["RMSE std"], fmt=style, capsize=2, markersize=4, label=prefix)
    ax.set_ylabel("test RMSE (kW)\nlower is better")
    ax.set_title("(" + "ab"[list(models).index(model_name)] + ") Power: " + model_name, fontsize=8)
ax = axes[2]                                                                 # row 3: sky balanced accuracy
ax.axhline(sky_table.loc["raw (28 features)", "balanced accuracy"], color="k", linestyle="--", label="raw features")
for prefix, style in [("PCA", "b-o"), ("autoencoder", "r-s")]:
    part = sky_table[sky_table.index.str.startswith(prefix)]
    ax.errorbar(ds_down, part["balanced accuracy"], yerr=part["balanced accuracy std"].fillna(0), fmt=style, capsize=2, markersize=4, label=prefix)
ax.set_ylabel("test balanced accuracy\nhigher is better")
ax.set_title("(c) Sky class: logistic regression", fontsize=8)
ax.set_xlabel("d (numbers kept per row)")                                    # x label only on the bottom row (the rows share the axis)
axes[0].legend(fontsize=7)                                                   # one legend is enough: the lines mean the same in every row
plt.tight_layout()
plt.savefig(OUT / "downstream_vs_d_stacked.png", dpi=300)                    # NEW file name; 300 dpi so it is sharp in print
plt.show()
plt.rcParams.update(plt.rcParamsDefault)                                     # put the font size back to normal
