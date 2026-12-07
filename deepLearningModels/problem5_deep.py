# Problem 5 (deep) - transfer learning Davis (6 years) -> Amherst (3 years) with a GRU / LSTM / CNN that reads K=12 rows.
#   zero-shot      : the Davis network applied to Amherst, no Amherst labels
#   few-shot       : a fresh network trained on k labeled Amherst windows only
#   fine-tuning    : start from the Davis network, keep training on the same k windows (all layers, or the head only)
#   recalibration  : keep the Davis network frozen, learn only  power = a * prediction + b  from the k windows
# Run:  python problem5_deep.py        (QUICK=1 for a fast test; the GPU is used automatically)

import copy

import numpy as np
import pandas as pd
import torch

from common import *

KS = (10, 50, 100)                          # number of labeled Amherst windows
FEW_EPOCHS = 3 if QUICK else 200            # epochs for the few-shot / fine-tuning runs on the tiny labeled set

print_header("Problem 5 (deep): transfer Davis -> Amherst")

# ---- data: each city scaled with its OWN statistics; Amherst's scaler uses the train-period features only (no power values) ----
Xs, ys = build_features(DAVIS_6YR)
Xt, yt = build_features(AMHERST_3YR)
cut = train_cut(len(Xt))
Fs = scale_with_train(Xs, len(Xs))                                        # Davis: its own mean/std
Ft = scale_with_train(Xt, cut)                                            # Amherst: mean/std from its first 80% of rows
Ws, ends_s = nowcast_windows(Fs)
Wt, ends_t = nowcast_windows(Ft)
ys_w, yt_w = ys.to_numpy()[ends_s], yt.to_numpy()[ends_t]
pool, test = ends_t < cut, ends_t >= cut                                  # Amherst: train pool (labels may be used) / test
Wt_pool, yt_pool, Wt_test, yt_test = Wt[pool], yt_w[pool], Wt[test], yt_w[test]
print("Davis windows", Ws.shape, "| Amherst pool", Wt_pool.shape, "| Amherst test", Wt_test.shape)

mu, sd = ys_w.mean(), ys_w.std()                                          # every network works in Davis-standardized power
y_range = yt_pool.max() - yt_pool.min()                                   # for nRMSE
to_kw = lambda z: z * sd + mu


def score(pred_kw):
    rmse = float(np.sqrt(np.mean((pred_kw - yt_test) ** 2)))
    return rmse, rmse / y_range


# ---- source model: architecture tuned on Davis only (validation = the last 20% of Davis), then trained on all Davis ----
make = lambda cfg: make_seq_model(cfg, Ws.shape[2], 1)
cfg, epochs, _ = tune("problem5_source", make, Ws, (ys_w - mu) / sd, "regression", seq_space())
source = {seed: train_final(make, cfg, epochs, Ws, (ys_w - mu) / sd, "regression", seed) for seed in SEEDS}

zero_shot = np.array([score(to_kw(predict(source[s], Wt_test, "regression"))) for s in SEEDS])
print("zero-shot: RMSE %.1f +/- %.1f kW" % (zero_shot[:, 0].mean(), zero_shot[:, 0].std()))


# ---- the methods that use k labeled Amherst windows ----
def pick(k, seed):
    return np.random.default_rng(seed).choice(len(Wt_pool), size=k, replace=False)


def small_fit(model, rows, lr, seed, freeze_body=False):
    model, _, _ = fit(model, Wt_pool[rows], (yt_pool[rows] - mu) / sd, "regression", FEW_EPOCHS,
                      batch_size=16, lr=lr, seed=seed, freeze_body=freeze_body)
    return model


def recalibrate(model, rows):
    """Learn  Amherst power = a * (Davis network's prediction) + b  from the k labeled windows."""
    a, b = np.polyfit(to_kw(predict(model, Wt_pool[rows], "regression")), yt_pool[rows], 1)
    return a * to_kw(predict(model, Wt_test, "regression")) + b


results = {}                                                               # (method, k) -> one (RMSE, nRMSE) per seed
for k in KS:
    for seed in SEEDS:
        rows = pick(k, seed)
        torch.manual_seed(seed)
        fresh = make(cfg)
        results.setdefault(("few-shot (Amherst windows only)", k), []).append(
            score(to_kw(predict(small_fit(fresh, rows, 1e-3, seed), Wt_test, "regression"))))
        for lr in (1e-4, 1e-3):
            for freeze in (False, True):
                label = "fine-tuning, %s, lr %g" % ("head only" if freeze else "all layers", lr)
                tuned = small_fit(copy.deepcopy(source[seed]), rows, lr, seed, freeze_body=freeze)
                results.setdefault((label, k), []).append(score(to_kw(predict(tuned, Wt_test, "regression"))))
        results.setdefault(("recalibration (scale + offset)", k), []).append(score(recalibrate(source[seed], rows)))

table = []
for k in KS:
    table.append({"method": "zero-shot (Davis network, no Amherst labels)", "k": k, "RMSE (kW)": zero_shot[:, 0].mean(),
                  "RMSE std": zero_shot[:, 0].std(), "nRMSE": zero_shot[:, 1].mean()})
for (label, k), scores in results.items():
    s = np.array(scores)
    table.append({"method": label, "k": k, "RMSE (kW)": s[:, 0].mean(), "RMSE std": s[:, 0].std(), "nRMSE": s[:, 1].mean()})
table = pd.DataFrame(table).sort_values(["k", "method"]).reset_index(drop=True)
few = table[table["method"].str.startswith("few-shot")].set_index("k")["RMSE (kW)"]
table["gain over few-shot (kW)"] = table["k"].map(few) - table["RMSE (kW)"]   # positive = lower error than few-shot
table.to_csv(OUT / "problem5_results.csv", index=False)
pd.Series({**cfg, "source_epochs": epochs}).to_csv(OUT / "problem5_best_setting.csv", header=["value"])
print(table.round(3).to_string(index=False))
