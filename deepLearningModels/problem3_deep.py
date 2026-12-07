# Problem 3 (deep) - a deeper, denoising autoencoder for dimension reduction.
# Squeeze the features to d numbers, then feed the d numbers to (a) a sky classifier and (b) power regressors,
# and compare with using the raw features. Same idea as problem3_dimensionReduction.py, with a bigger tuned autoencoder.
# Run:  python problem3_deep.py        (QUICK=1 for a fast test; the GPU is used automatically)

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression, LogisticRegression

from common import *

CHOSEN_D = 15                      # the d chosen from the PCA explained-variance curve
D_LIST = [2, 5, 10, 15]            # the sizes to compare
AE_SPACE = {"hidden": [64, 128, 256, 512], "depth": [1, 2, 3], "noise": [0.0, 0.05, 0.1, 0.2],
            "lr": [3e-4, 1e-3, 3e-3], "weight_decay": [0.0, 1e-4, 1e-3], "batch_size": [64, 128, 256]}
if LARGE:                                                                    # LARGE=1: only deep, wide autoencoders
    AE_SPACE = {"hidden": [512, 1024, 2048], "depth": [3, 4, 5], "noise": [0.05, 0.1, 0.2],
                "lr": [3e-4, 1e-3], "weight_decay": [1e-4, 1e-3], "batch_size": [64, 128, 256]}

print_header("Problem 3 (deep): denoising autoencoder")


class DeepAE(nn.Module):
    """features -> several shrinking layers -> d numbers -> mirror image back to the features.
    noise > 0 makes it a DENOISING autoencoder: it sees a noisy input but must rebuild the clean one."""

    def __init__(self, n_features, d, hidden=128, depth=3, noise=0.0):
        super().__init__()
        widths = [max(2 * d, hidden // 2 ** i) for i in range(depth)]       # e.g. 256, 128, 64
        enc, c = [], n_features
        for w in widths:
            enc += [nn.Linear(c, w), nn.ReLU()]
            c = w
        dec, c2 = [], d
        for w in reversed(widths):
            dec += [nn.Linear(c2, w), nn.ReLU()]
            c2 = w
        self.encoder = nn.Sequential(*enc, nn.Linear(c, d))
        self.decoder = nn.Sequential(*dec, nn.Linear(c2, n_features))
        self.noise = noise

    def forward(self, x):
        if self.training and self.noise > 0:
            x = x + self.noise * torch.randn_like(x)                        # corrupt the input while training only
        return self.decoder(self.encoder(x))


def encode(model, X):
    model.eval()
    with torch.no_grad():
        return model.encoder(to_tensor(X)).cpu().numpy()


def recon_mse(model, X):
    model.eval()
    with torch.no_grad():
        Xt = to_tensor(X)
        return float(((model(Xt) - Xt) ** 2).mean().item())


X, power = build_features(DAVIS_3YR)
cut = train_cut(len(X))
sky = sky_labels(X)
feature_sets = {"sky": sky_features(X), "power": X}                         # 28 columns for sky, 33 for power

rows = []
for set_name, features in feature_sets.items():
    print("\n--- feature set:", set_name, "---")
    F = scale_with_train(features, cut)
    F_train, F_test = F[:cut], F[cut:]
    make_ae = lambda cfg, d=CHOSEN_D: DeepAE(F.shape[1], d, cfg["hidden"], cfg["depth"], cfg["noise"])
    cfg, epochs, _ = tune(f"problem3_{set_name}", make_ae, F_train, None, "autoencoder", AE_SPACE)

    # Downstream models, trained on the (encoded or raw) TRAIN rows and scored on the TEST rows
    def downstream(train_in, test_in):
        if set_name == "sky":
            pred = LogisticRegression(max_iter=2000).fit(train_in, sky[:cut]).predict(test_in)
            return classification_scores(sky[cut:], pred)
        y_range = power.iloc[:cut].max() - power.iloc[:cut].min()
        out = {}
        for name, model in (("linear", LinearRegression()),
                            ("forest", RandomForestRegressor(100, random_state=0, n_jobs=-1))):
            pred = model.fit(train_in, power.iloc[:cut]).predict(test_in)
            out.update({f"{name}_{k}": v for k, v in regression_scores(power.iloc[cut:], pred, y_range).items()})
        return out

    rows.append({"features": set_name, "inputs": "raw", "d": F.shape[1], **downstream(F_train, F_test)})
    for d in D_LIST:
        per_seed = []
        for seed in SEEDS:
            torch.manual_seed(seed)
            model = make_ae(cfg, d)
            model, _, _ = fit(model, F_train, None, "autoencoder", max(epochs, 3), cfg["batch_size"], cfg["lr"],
                              cfg["weight_decay"], seed=seed)
            per_seed.append({"recon_MSE_test": recon_mse(model, F_test),
                             **downstream(encode(model, F_train), encode(model, F_test))})
        mean, _ = summarize(per_seed)
        rows.append({"features": set_name, "inputs": "autoencoder", "d": d, **mean.to_dict()})
        print("d =", d, mean.round(4).to_dict())

results = pd.DataFrame(rows)
results.to_csv(OUT / "problem3_results.csv", index=False)
print(results.round(4).to_string(index=False))
