# Shared helpers for the five deep-learning scripts (problem1_deep.py ... problem5_deep.py).
# Nothing here needs editing to run on a GPU: the code uses the GPU automatically when PyTorch can see one.

import copy
import os
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, f1_score,
                             mean_absolute_error, mean_squared_error)
from sklearn.preprocessing import StandardScaler

# ---------------------------------------------------------------- settings you may change
QUICK = os.environ.get("QUICK") == "1"        # QUICK=1 runs a tiny version (a few seconds) just to check the code works
LARGE = os.environ.get("LARGE") == "1"        # LARGE=1 searches only BIG models (2-4 layers, 128-512 units, incl. Transformers), 30 trials
N_TRIALS = int(os.environ.get("N_TRIALS", 2 if QUICK else (30 if LARGE else 12)))   # random hyperparameter settings tried per problem
MAX_EPOCHS = int(os.environ.get("MAX_EPOCHS", 2 if QUICK else 60))  # most epochs one run may use (early stopping often stops sooner)
SEEDS = (0, 1)  if QUICK else (0, 1, 2)       # final models are trained once per seed; we report mean +/- std
K = 12                                        # window length: how many consecutive rows a sequence model sees

DAVIS_3YR = "Davis 5hr-daily '14-'16"
DAVIS_6YR = "Davis 5hr-daily '11-'16"
AMHERST_3YR = "Amhst 5hr-daily '18-'20"       # the sheet name really is spelled "Amhst"

# ---------------------------------------------------------------- files and device
HERE = Path(__file__).resolve().parent
OUT = HERE / ("results_large" if LARGE else "results")   # every result file goes here (large runs have their own folder)
OUT.mkdir(exist_ok=True)


def find_data_file():
    """Look for the Excel file in the current folder, this folder, and the folder above this one."""
    for folder in (Path.cwd(), HERE, HERE.parent):
        candidate = folder / "Further Consolidated Data, HnL.xlsx"
        if candidate.exists():
            return candidate
    raise FileNotFoundError("Put 'Further Consolidated Data, HnL.xlsx' next to the deepLearningModels folder.")


DATA_FILE = find_data_file()
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")   # the GPU if there is one, otherwise the CPU


def print_header(title):
    gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "none (running on CPU)"
    print("=" * 70)
    print(title)
    print("device:", DEVICE, "| GPU:", gpu, "| QUICK mode:", QUICK)
    print("=" * 70)


# ---------------------------------------------------------------- data (same features as the other problem scripts)
def build_features(sheet):
    """Load one city; return all the features X (33 columns) and the Output Power y for ALL rows (no split, no scaling)."""
    df = pd.read_excel(DATA_FILE, sheet_name=sheet)
    df = df.dropna(subset=["Output Power"]).reset_index(drop=True)
    date = pd.to_datetime(df[["Year", "Month", "Day"]])
    hour = df["Hour"] + df["Minute"] / 60
    doy_angle = 2 * np.pi * date.dt.dayofyear / 365
    df["hour_sin"], df["hour_cos"] = np.sin(2 * np.pi * hour / 24), np.cos(2 * np.pi * hour / 24)
    df["doy_sin"], df["doy_cos"] = np.sin(doy_angle), np.cos(doy_angle)
    df["k"] = df["GHI"] / df["Clearsky GHI"]                      # clear-sky index
    df["Cloud Type"] = pd.Categorical(df["Cloud Type"], categories=range(13))
    y = df["Output Power"]
    X = pd.get_dummies(df.drop(columns=["Output Power", "Year", "Month", "Day", "Hour", "Minute"]),
                       columns=["Cloud Type"]).astype(float)
    return X, y


def sky_labels(X):
    """0 = Overcast, 1 = Partly cloudy, 2 = Clear, from the clear-sky index k."""
    return pd.cut(X["k"], bins=[-np.inf, 0.40, 0.85, np.inf], right=False, labels=[0, 1, 2]).astype(int).to_numpy()


def sky_features(X):
    """Leakage guard: the sky label is built from k = GHI / Clearsky GHI, so these columns must not be inputs."""
    return X.drop(columns=["GHI", "Clearsky GHI", "DHI", "DNI", "k"])


def train_cut(n_rows):
    return int(0.8 * n_rows)                                      # first 80% of rows = train, last 20% = test (chronological)


def scale_with_train(table, cut):
    """Standardize every column. The mean and spread come from the first `cut` (train) rows ONLY."""
    scaler = StandardScaler().fit(table.iloc[:cut])
    return scaler.transform(table).astype(np.float32)


def nowcast_windows(F, k=K):
    """Window i = rows i-k+1 ... i (the current row is the last one). Returns windows and the row each one ends on."""
    ends = np.arange(k - 1, len(F))
    idx = ends[:, None] + np.arange(-(k - 1), 1)[None, :]
    return F[idx], ends


def forecast_windows(F, k=K):
    """Window i = rows i ... i+k-1 and the label is the NEXT row (i+k). Returns windows and the label row of each one."""
    labels_at = np.arange(k, len(F))
    idx = (labels_at - k)[:, None] + np.arange(k)[None, :]
    return F[idx], labels_at


# ---------------------------------------------------------------- models
class TransformerBody(nn.Module):
    """Transformer encoder over the K rows: each row is projected to `hidden` numbers, given a learned position tag, passed through
    `layers` attention blocks, and the K outputs are averaged into one vector."""

    def __init__(self, n_features, hidden, layers, dropout, max_len=64, heads=8):
        super().__init__()
        self.proj = nn.Linear(n_features, hidden)
        self.pos = nn.Parameter(torch.zeros(1, max_len, hidden))        # which of the K positions a row sits at
        block = nn.TransformerEncoderLayer(hidden, heads, dim_feedforward=4 * hidden, dropout=dropout,
                                           batch_first=True, norm_first=True)
        self.enc = nn.TransformerEncoder(block, layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(hidden)

    def forward(self, x):                                                # x: (batch, K, features)
        z = self.proj(x) + self.pos[:, :x.shape[1]]
        return self.norm(self.enc(z)).mean(dim=1)                        # (batch, hidden)


class SeqNet(nn.Module):
    """A sequence network: a GRU, LSTM, 1-D CNN or Transformer 'body' reads the K rows, a small 'head' makes the prediction.
    The body/head split lets the transfer-learning script freeze the body and train only the head."""

    def __init__(self, n_features, n_out, kind="gru", hidden=128, layers=2, dropout=0.2, bidirectional=False):
        super().__init__()
        self.kind = kind
        self.dirs = 2 if (bidirectional and kind not in ("cnn", "transformer")) else 1
        if kind == "transformer":
            self.body = TransformerBody(n_features, hidden, layers, dropout)
            out_dim = hidden
        elif kind == "cnn":
            blocks, c_in = [], n_features
            for _ in range(layers):
                blocks += [nn.Conv1d(c_in, hidden, kernel_size=3, padding=1), nn.ReLU(), nn.Dropout(dropout)]
                c_in = hidden
            self.body = nn.Sequential(*blocks)
            out_dim = hidden * 2                                   # average-pool and max-pool over the K rows are joined
        else:
            rnn = nn.GRU if kind == "gru" else nn.LSTM
            self.body = rnn(n_features, hidden, num_layers=layers, batch_first=True,
                            dropout=dropout if layers > 1 else 0.0, bidirectional=bidirectional)
            out_dim = hidden * self.dirs
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(out_dim, hidden), nn.ReLU(), nn.Linear(hidden, n_out))

    def embed(self, x):                                            # x: (batch, K, features) -> (batch, out_dim)
        if self.kind == "transformer":
            return self.body(x)
        if self.kind == "cnn":
            z = self.body(x.transpose(1, 2))                       # Conv1d wants (batch, features, K)
            return torch.cat([z.mean(dim=2), z.amax(dim=2)], dim=1)
        _, h = self.body(x)                                        # h = the memory after the last row
        h = h[0] if self.kind == "lstm" else h                     # an LSTM returns (h, c); keep h
        return h[-self.dirs:].transpose(0, 1).reshape(x.shape[0], -1)

    def forward(self, x):
        return self.head(self.embed(x))


def make_seq_model(cfg, n_features, n_out):
    return SeqNet(n_features, n_out, kind=cfg["kind"], hidden=cfg["hidden"], layers=cfg["layers"],
                  dropout=cfg["dropout"], bidirectional=cfg.get("bidirectional", False))


# The settings the random search chooses from (bigger models are included on purpose)
SEQ_SPACE = {"kind": ["gru", "lstm", "cnn"], "hidden": [64, 128, 256], "layers": [1, 2, 3],
             "dropout": [0.0, 0.1, 0.3], "bidirectional": [False, True],
             "lr": [3e-4, 1e-3, 3e-3], "weight_decay": [0.0, 1e-4, 1e-3], "batch_size": [64, 128, 256]}
SEQ_SPACE_CLASSIFICATION = {**SEQ_SPACE, "balanced": [False, True]}    # also try weighting rare classes more

# LARGE=1: only big models. 2-4 layers, 128-512 units, Transformers included, gradient clipping for stability.
LARGE_SPACE = {"kind": ["gru", "lstm", "cnn", "transformer"], "hidden": [128, 256, 512], "layers": [2, 3, 4],
               "dropout": [0.1, 0.2, 0.3], "bidirectional": [False, True],
               "lr": [1e-4, 3e-4, 1e-3], "weight_decay": [1e-4, 1e-3, 1e-2], "batch_size": [64, 128, 256], "clip": [1.0]}
LARGE_SPACE_CLASSIFICATION = {**LARGE_SPACE, "balanced": [False, True]}


def seq_space(classification=False):
    """The menu the random search picks from: the normal one, or the large-model one when LARGE=1."""
    if LARGE:
        return LARGE_SPACE_CLASSIFICATION if classification else LARGE_SPACE
    return SEQ_SPACE_CLASSIFICATION if classification else SEQ_SPACE


# ---------------------------------------------------------------- training
def to_tensor(a, dtype=torch.float32):
    return torch.as_tensor(np.asarray(a), dtype=dtype, device=DEVICE)


def predict(model, X, task, batch_size=2048):
    """Regression: one number per row. Classification: 3 class probabilities per row. (numpy in, numpy out)"""
    model.eval()
    outs = []
    with torch.no_grad():
        for s in range(0, len(X), batch_size):
            out = model(to_tensor(X[s:s + batch_size]))
            outs.append(out.squeeze(1) if task == "regression" else torch.softmax(out, dim=1))
    return torch.cat(outs).cpu().numpy()


def fit(model, X, y, task, epochs, batch_size, lr, weight_decay=0.0, seed=0,
        X_val=None, y_val=None, patience=8, balanced=False, freeze_body=False, clip=None):
    """Train `model`. task = "regression" (y already standardized), "classification" (y = 0,1,2...) or "autoencoder" (y ignored).
    With a validation set it stops early and keeps the best epoch. Returns (model, best_epoch, best_validation_loss)."""
    torch.manual_seed(seed)
    model.to(DEVICE)
    Xt = to_tensor(X)
    if task == "autoencoder":
        yt, loss_fn = Xt, nn.MSELoss()                             # the target is the input itself
    elif task == "regression":
        yt, loss_fn = to_tensor(y), nn.MSELoss()
    else:
        yt = to_tensor(y, torch.long)
        weights = None
        if balanced:
            counts = np.bincount(np.asarray(y), minlength=int(np.max(y)) + 1)
            weights = to_tensor(len(y) / (len(counts) * np.maximum(counts, 1)))
        loss_fn = nn.CrossEntropyLoss(weight=weights)
    if X_val is not None:
        Xv = to_tensor(X_val)
        yv = Xv if task == "autoencoder" else to_tensor(y_val, torch.float32 if task == "regression" else torch.long)
        val_loss_fn = nn.MSELoss()                                  # regression / autoencoder: validation error = MSE
        y_val_np = np.asarray(y_val) if task == "classification" else None   # classification: validation error = 1 - macro-F1

    params = [p for p in model.parameters() if p.requires_grad]
    if freeze_body:
        for p in model.body.parameters():
            p.requires_grad = False
        params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=lr, weight_decay=weight_decay)

    best, best_state, best_epoch, bad = float("inf"), None, epochs, 0
    for epoch in range(1, epochs + 1):
        model.train()
        order = torch.randperm(len(Xt), device=DEVICE)             # shuffle the rows every epoch
        for s in range(0, len(Xt), batch_size):
            b = order[s:s + batch_size]
            out = model(Xt[b])
            out = out.squeeze(1) if task == "regression" else out
            loss = loss_fn(out, yt[b])
            optimizer.zero_grad()
            loss.backward()
            if clip:                                               # stops one bad batch from blowing the weights up (big models)
                torch.nn.utils.clip_grad_norm_(params, clip)
            optimizer.step()
        if X_val is not None:
            model.eval()
            with torch.no_grad():
                out = model(Xv)
                if task == "classification":                       # the metric we are judged on, so tune on it (1 - macro-F1, lower is better)
                    v = 1.0 - f1_score(y_val_np, out.argmax(dim=1).cpu().numpy(), average="macro")
                else:
                    out = out.squeeze(1) if task == "regression" else out
                    v = val_loss_fn(out, yv).item()
            if v < best - 1e-6:
                best, best_epoch, bad = v, epoch, 0
                best_state = copy.deepcopy(model.state_dict())
            else:
                bad += 1
                if bad >= patience:                                # no improvement for `patience` epochs: stop
                    break
    if best_state is not None:
        model.load_state_dict(best_state)
    return model, best_epoch, best


# ---------------------------------------------------------------- hyperparameter search (validation = last 20% of the TRAIN rows)
def sample_configs(space, n, seed=0):
    rng = random.Random(seed)
    return [{key: rng.choice(values) for key, values in space.items()} for _ in range(n)]


def tune(name, make_model, X, y, task, space, n_trials=N_TRIALS, max_epochs=MAX_EPOCHS):
    """Random search. X, y are TRAIN data only, in time order. The first 80% is used to fit, the last 20% to score each setting.
    The test rows are never touched. Returns (best setting, its best epoch, a table of every trial)."""
    cut = train_cut(len(X))
    log, cfgs = [], sample_configs(space, n_trials)
    for i, cfg in enumerate(cfgs):
        start = time.time()
        torch.manual_seed(0)
        try:
            model = make_model(cfg)
            model, epoch, val = fit(model, X[:cut], y[:cut] if y is not None else None, task, max_epochs, cfg["batch_size"],
                                    cfg["lr"], cfg["weight_decay"], seed=0, X_val=X[cut:],
                                    y_val=y[cut:] if y is not None else None, balanced=cfg.get("balanced", False),
                                    clip=cfg.get("clip"))
        except torch.cuda.OutOfMemoryError:                  # a small GPU can run out of memory on the biggest settings
            model = None
            torch.cuda.empty_cache()
            epoch, val = 0, float("inf")                      # this setting is skipped (it can never be the best)
            print("trial %2d/%d  OUT OF GPU MEMORY, skipped  %s" % (i + 1, n_trials, cfg))
        log.append({**cfg, "val_loss": val, "best_epoch": epoch, "seconds": round(time.time() - start, 1)})
        print("trial %2d/%d  val loss %.4f  epochs %2d  %s" % (i + 1, n_trials, val, epoch, cfg))
    table = pd.DataFrame(log)
    table.to_csv(OUT / f"{name}_tuning_log.csv", index=False)
    best = int(table["val_loss"].idxmin())
    print("best setting:", cfgs[best], "| val loss %.4f" % table.loc[best, "val_loss"])
    return cfgs[best], int(table.loc[best, "best_epoch"]), table


def train_final(make_model, cfg, epochs, X, y, task, seed):
    """Train one model on ALL the train rows for the epoch count the search found (no validation, no early stopping)."""
    torch.manual_seed(seed)
    model = make_model(cfg)
    model, _, _ = fit(model, X, y, task, max(epochs, 3), cfg["batch_size"], cfg["lr"], cfg["weight_decay"],
                      seed=seed, balanced=cfg.get("balanced", False), clip=cfg.get("clip"))
    return model


# ---------------------------------------------------------------- scoring and saving
def regression_scores(y_true, pred, y_range):
    rmse = float(np.sqrt(mean_squared_error(y_true, pred)))
    return {"RMSE": rmse, "nRMSE": rmse / y_range, "MAE": float(mean_absolute_error(y_true, pred))}


def classification_scores(y_true, pred_class):
    return {"accuracy": accuracy_score(y_true, pred_class),
            "balanced_acc": balanced_accuracy_score(y_true, pred_class),
            "macro_F1": f1_score(y_true, pred_class, average="macro")}


def summarize(rows):
    """rows = one dict of scores per seed. Returns mean and std over the seeds."""
    table = pd.DataFrame(rows)
    return table.mean(), table.std()


def save_summary(name, mean, std, cfg=None, extra=None):
    out = pd.DataFrame({"mean": mean, "std": std})
    out.to_csv(OUT / f"{name}_results.csv")
    print(out.round(4).to_string())
    if cfg is not None:
        pd.Series({**cfg, **(extra or {})}).to_csv(OUT / f"{name}_best_setting.csv", header=["value"])
