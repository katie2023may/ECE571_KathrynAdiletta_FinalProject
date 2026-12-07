# Problem 4 (deep) - semi-supervised learning with a GRU / LSTM / CNN and CONSISTENCY REGULARIZATION (a "Pi-model").
# Same task as problem4_semisupervisedLearning.py: classify the sky condition when only 10% / 30% / 50% of the TRAIN labels are known.
#   supervised-only twin : the network trained on the labeled windows only
#   consistency          : also uses the unlabeled windows. The network sees two differently-noisy copies of the same unlabeled
#                          window and is penalized when its two predictions disagree.
# Both use exactly the same training routine (same noise, same steps); the only difference is that agreement penalty,
# so the "gain" measures what the unlabeled windows add.
# Run:  python problem4_deep.py        (QUICK=1 for a fast test; the GPU is used automatically)

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import f1_score

from common import *

import os

# Training steps per run, the same for every labeled fraction. By default it is set AFTER the architecture search from the
# epoch count that search found (see below). P4_STEPS=3000 reproduces the first version, which used a fixed 3000 steps.
STEPS_OVERRIDE = int(os.environ["P4_STEPS"]) if "P4_STEPS" in os.environ else None
LABEL_FRACTIONS = (0.1, 0.3, 0.5)
NOISE, CONSISTENCY_WEIGHT = 0.1, 1.0             # size of the input noise, weight of the agreement penalty

print_header("Problem 4 (deep): semi-supervised sky classification")

X, power = build_features(DAVIS_3YR)
cut = train_cut(len(X))
F = scale_with_train(sky_features(X), cut)
sky = sky_labels(X)
W, ends = nowcast_windows(F)
is_train = ends < cut
W_train, W_test = W[is_train], W[~is_train]
s_train, s_test = sky[ends[is_train]], sky[ends[~is_train]]
print("windows: train", W_train.shape, "| test", W_test.shape)

# One architecture for BOTH methods (chosen once with the plain supervised loss), so the comparison stays fair.
# Note: this one search uses the labels of the whole train period to pick the architecture; the label-fraction runs below do not.
make = lambda cfg: make_seq_model(cfg, W_train.shape[2], 3)
arch_log = OUT / "problem4_architecture_tuning_log.csv"
if os.environ.get("REUSE_ARCH") == "1" and arch_log.exists():          # reuse the earlier search so only the step count changes
    row = pd.read_csv(arch_log).sort_values("val_loss").iloc[0]
    cfg = {k: row[k].item() if hasattr(row[k], "item") else row[k] for k in seq_space(classification=True)}
    best_epoch = int(row["best_epoch"])
    print("reusing the saved architecture search:", cfg, "| best epoch", best_epoch)
else:
    cfg, best_epoch, _ = tune("problem4_architecture", make, W_train, s_train, "classification", seq_space(classification=True))

# Steps = (best epoch from the search, at least 3 as in train_final) x (steps per epoch of the search's training slice).
steps_per_epoch = int(np.ceil(train_cut(len(W_train)) / cfg["batch_size"]))
STEPS = 30 if QUICK else (STEPS_OVERRIDE or max(best_epoch, 3) * steps_per_epoch)
print("training steps per run:", STEPS, "(best epoch %d x %d steps per epoch)" % (best_epoch, steps_per_epoch))


def macro_f1(model):
    return f1_score(s_test, predict(model, W_test, "classification").argmax(axis=1), average="macro")


def labeled_mask(p, seed):
    chosen = np.random.default_rng(seed).choice(len(s_train), size=int(p * len(s_train)), replace=False)
    mask = np.zeros(len(s_train), dtype=bool)
    mask[chosen] = True
    return mask


def train_net(Xl, yl, Xu, seed, use_unlabeled):
    """Train one network for STEPS steps. use_unlabeled=False is the supervised-only twin (labeled windows only)."""
    torch.manual_seed(seed)
    model = make(cfg).to(DEVICE)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    Xl_t, yl_t = to_tensor(Xl), to_tensor(yl, torch.long)
    Xu_t = to_tensor(Xu) if use_unlabeled else None
    weights = None
    if cfg.get("balanced"):                                                                        # same class weighting the search used
        counts = np.bincount(yl, minlength=3)
        weights = to_tensor(len(yl) / (3 * np.maximum(counts, 1)))
    loss_fn = nn.CrossEntropyLoss(weight=weights)
    for step in range(STEPS):
        model.train()
        bl = torch.randint(0, len(Xl_t), (cfg["batch_size"],), device=DEVICE)
        loss = loss_fn(model(Xl_t[bl] + NOISE * torch.randn_like(Xl_t[bl])), yl_t[bl])             # learn the known labels
        if use_unlabeled:
            bu = torch.randint(0, len(Xu_t), (cfg["batch_size"],), device=DEVICE)
            xu = Xu_t[bu]
            prob_a = torch.softmax(model(xu + NOISE * torch.randn_like(xu)), dim=1)               # prediction on noisy copy A
            with torch.no_grad():                                                                  # copy B is only a target (no gradient)
                prob_b = torch.softmax(model(xu + NOISE * torch.randn_like(xu)), dim=1)
            agreement = ((prob_a - prob_b) ** 2).mean()                                            # the two copies should get the same answer
            ramp = min(1.0, step / (0.3 * STEPS))                                                  # the penalty fades in slowly
            loss = loss + CONSISTENCY_WEIGHT * ramp * agreement
        optimizer.zero_grad()
        loss.backward()
        if cfg.get("clip"):                                                                        # same gradient clipping the search used
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg["clip"])
        optimizer.step()
    return model


full = [macro_f1(train_net(W_train, s_train, None, seed, False)) for seed in SEEDS]
print("100%% of labels: macro-F1 %.3f +/- %.3f" % (np.mean(full), np.std(full)))

rows = []
for p in LABEL_FRACTIONS:
    twin, cons = [], []
    for seed in SEEDS:
        mask = labeled_mask(p, seed)
        twin.append(macro_f1(train_net(W_train[mask], s_train[mask], None, seed, False)))
        cons.append(macro_f1(train_net(W_train[mask], s_train[mask], W_train[~mask], seed, True)))
    print("p = %.1f | supervised-only %.3f +/- %.3f | consistency %.3f +/- %.3f | gain %+.3f" % (
        p, np.mean(twin), np.std(twin), np.mean(cons), np.std(cons), np.mean(cons) - np.mean(twin)))
    rows.append({"method": "deep network, supervised-only", "labeled fraction": p, "macro-F1": np.mean(twin), "std": np.std(twin)})
    rows.append({"method": "deep network, consistency regularization", "labeled fraction": p, "macro-F1": np.mean(cons),
                 "std": np.std(cons), "gain": np.mean(cons) - np.mean(twin)})

results = pd.DataFrame(rows)
results.to_csv(OUT / "problem4_results.csv", index=False)
pd.Series({**cfg, "all_labels_macro_F1": np.mean(full)}).to_csv(OUT / "problem4_best_setting.csv", header=["value"])
print(results.round(3).to_string(index=False))
