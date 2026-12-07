# Problem 1 (deep) - classification with a GRU / LSTM / 1-D CNN that reads the last K=12 rows.
# Two tasks, like problem1_supervisedClassification.py: the sky condition and the generation regime.
# Run:  python problem1_deep.py        (add QUICK=1 first to test fast; the GPU is used automatically)

import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix

from common import *

print_header("Problem 1 (deep): sky and regime classification")

X, power = build_features(DAVIS_3YR)
cut = train_cut(len(X))

# Sky task = features without the columns the label is built from; regime task = all features, label from Output Power.
low_cut, high_cut = power.iloc[:cut].quantile([1 / 3, 2 / 3])          # regime cutoffs from the TRAIN rows only
tasks = {
    "sky": (sky_features(X), sky_labels(X)),
    "regime": (X, pd.cut(power, bins=[-np.inf, low_cut, high_cut, np.inf], labels=[0, 1, 2]).astype(int).to_numpy()),
}

for task_name, (features, labels) in tasks.items():
    print("\n--- task:", task_name, "---")
    F = scale_with_train(features, cut)                                 # scaler learned from the train rows only
    W, ends = nowcast_windows(F)                                        # one window per row; the window ends on that row
    is_train = ends < cut
    W_train, W_test = W[is_train], W[~is_train]
    y_train, y_test = labels[ends[is_train]], labels[ends[~is_train]]
    print("windows: train", W_train.shape, "| test", W_test.shape)

    make = lambda cfg: make_seq_model(cfg, W_train.shape[2], 3)
    cfg, epochs, _ = tune(f"problem1_{task_name}", make, W_train, y_train, "classification", seq_space(classification=True))

    rows, first_pred = [], None
    for seed in SEEDS:
        model = train_final(make, cfg, epochs, W_train, y_train, "classification", seed)
        pred = predict(model, W_test, "classification").argmax(axis=1)
        rows.append(classification_scores(y_test, pred))
        first_pred = pred if first_pred is None else first_pred
    mean, std = summarize(rows)
    save_summary(f"problem1_{task_name}", mean, std, cfg, {"epochs": epochs})
    pd.DataFrame(confusion_matrix(y_test, first_pred)).to_csv(OUT / f"problem1_{task_name}_confusion_matrix.csv")
