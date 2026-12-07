# Problem 2 (deep) - predict Output Power with a GRU / LSTM / 1-D CNN that reads K=12 consecutive rows.
# Two modes:
#   "forecast" = predict the NEXT row's power from the last 12 rows (their power is an input too)  -> like the earlier LSTM
#   "nowcast"  = predict the CURRENT row's power from the last 12 rows of weather (no power input) -> like the 2023 paper
# Run:  python problem2_deep.py        (QUICK=1 for a fast test; the GPU is used automatically)

import numpy as np
import pandas as pd

from common import *

SHEET = DAVIS_3YR            # change to AMHERST_3YR to run the same thing on Amherst
MODES = ["forecast", "nowcast"]

print_header("Problem 2 (deep): power regression, " + SHEET)

X, y = build_features(SHEET)
cut = train_cut(len(X))

for mode in MODES:
    print("\n--- mode:", mode, "---")
    table = X.copy()
    if mode == "forecast":
        table["past power"] = y                                          # each row's own power is known once the row has passed
    F = scale_with_train(table, cut)                                     # mean/std from the TRAIN rows only
    W, label_row = (forecast_windows(F) if mode == "forecast" else nowcast_windows(F))
    labels = y.to_numpy()[label_row]
    is_train = label_row < cut
    W_train, W_test, y_train, y_test = W[is_train], W[~is_train], labels[is_train], labels[~is_train]
    print("windows: train", W_train.shape, "| test", W_test.shape)

    mu, sd = y_train.mean(), y_train.std()                               # the network learns (power - mu) / sd
    y_range = y_train.max() - y_train.min()                              # to turn RMSE into nRMSE
    make = lambda cfg: make_seq_model(cfg, W_train.shape[2], 1)
    cfg, epochs, _ = tune(f"problem2_{mode}", make, W_train, (y_train - mu) / sd, "regression", seq_space())

    rows = []
    for seed in SEEDS:
        model = train_final(make, cfg, epochs, W_train, (y_train - mu) / sd, "regression", seed)
        pred = predict(model, W_test, "regression") * sd + mu            # back to kW
        rows.append(regression_scores(y_test, pred, y_range))
        if seed == SEEDS[0]:
            pd.DataFrame({"true_kW": y_test, "pred_kW": pred}).to_csv(OUT / f"problem2_{mode}_predictions.csv", index=False)
    mean, std = summarize(rows)
    save_summary(f"problem2_{mode}", mean, std, cfg, {"epochs": epochs})
