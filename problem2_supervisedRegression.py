# Problem 2 - Supervised Regression (core task)
# Objective: predict the continuous Output Power (kW) from the input features.
# Setup:
#   Same-city: chronological 80/20 split on one city (Davis and Amherst).
#   Cross-city (zero-shot): train on Davis (6yr), test on Huron / Santa Barbara / La Jolla. Normalize per city.
#   Sequence variant: feed the last K=12 steps, predict the next step's Output Power.
# Deliverable: RMSE / MAE for every method and setup; learning-curve or prediction-vs-truth plot.

import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error
from sklearn.linear_model import LinearRegression
from sklearn.neighbors import KNeighborsRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.neural_network import MLPRegressor
from pathlib import Path
import matplotlib.pyplot as plt
import torch
import torch.nn as nn

OUT = Path("problem2_results")   # every file this script saves goes in this folder
OUT.mkdir(exist_ok=True)

# ---- Step 1: load one city, build features, chronological 80/20 split, scale ----
def load_city(sheet):
    df = pd.read_excel("Further Consolidated Data, HnL.xlsx", sheet_name=sheet)
    df = df.dropna(subset=["Output Power"]).reset_index(drop=True)   # drop rows with no target value
    return df

def build_features(sheet):
    """Load one city; return the features X and the target y for ALL its rows (no split, no scaling yet)."""
    df = load_city(sheet)

    # Time features (sin/cos) replace the raw Year/Month/Day/Hour/Minute columns
    date = pd.to_datetime(df[["Year", "Month", "Day"]])
    hour = df["Hour"] + df["Minute"] / 60
    doy_angle = 2 * np.pi * date.dt.dayofyear / 365
    df["hour_sin"], df["hour_cos"] = np.sin(2 * np.pi * hour / 24), np.cos(2 * np.pi * hour / 24)
    df["doy_sin"], df["doy_cos"] = np.sin(doy_angle), np.cos(doy_angle)
    df["k"] = df["GHI"] / df["Clearsky GHI"]       # clear-sky index (an engineered feature the spec recommends)

    # Always make one column for each Cloud Type code 0-12 (even codes a city never has), so every city has the same columns
    df["Cloud Type"] = pd.Categorical(df["Cloud Type"], categories=range(13))

    # Target = Output Power. Everything else is a feature (GHI/DHI/DNI are allowed here, they are not the target)
    y = df["Output Power"]
    X = pd.get_dummies(df.drop(columns=["Output Power", "Year", "Month", "Day", "Hour", "Minute"]),
                       columns=["Cloud Type"]).astype(float)
    return X, y

def prepare_city(sheet):
    """Same-city setup: chronological 80/20 split, then scale. Returns scaled train/test features and train/test targets."""
    X, y = build_features(sheet)

    # Chronological split: first 80% of rows = train, last 20% = test (no shuffling)
    cut = int(0.8 * len(X))
    X_train, X_test, y_train, y_test = X.iloc[:cut], X.iloc[cut:], y.iloc[:cut], y.iloc[cut:]

    # Scale the features: learn mean/std from TRAIN only, apply to both
    scaler = StandardScaler().fit(X_train)
    return scaler.transform(X_train), scaler.transform(X_test), y_train, y_test

X_train_s, X_test_s, y_train, y_test = prepare_city("Davis 5hr-daily '14-'16")
print("Number of features:", X_train_s.shape[1], "| train:", X_train_s.shape, "| test:", X_test_s.shape)
print("Output Power (kW), train: mean %.1f, std %.1f, max %.1f" % (y_train.mean(), y_train.std(), y_train.max()))
print("Output Power (kW), test:  mean %.1f, std %.1f, max %.1f" % (y_test.mean(), y_test.std(), y_test.max()))


# ---- Step 2: one function that trains ANY model and scores it the same way ----
results = {}         # will hold one set of scores per model
SEEDS = [0, 1, 2]    # models with randomness are run once per seed; we report mean +/- std

def run_model(name, make_model, seeds=[0]):
    y_range = y_train.max() - y_train.min()  # the power range of the training rows, used to normalize RMSE
    rows = []                                # one set of scores per seed
    for seed in seeds:
        model = make_model(seed)             # build a fresh, untrained model for this seed
        model.fit(X_train_s, y_train)        # LEARN from the training clues and answers
        pred = model.predict(X_test_s)       # PREDICT the power for the test rows
        rmse = np.sqrt(mean_squared_error(y_test, pred))
        rows.append({"RMSE": rmse,
                     "nRMSE": rmse / y_range,              # RMSE as a fraction of the power range
                     "MAE": mean_absolute_error(y_test, pred)})
    table = pd.DataFrame(rows)               # one row per seed, one column per score
    results[name] = table.mean()             # average over the seeds
    if len(seeds) > 1:
        results[name + " (std)"] = table.std()   # spread over the seeds
    return pred                              # predictions from the last seed, so we can plot them


# ---- Step 3: the baseline and all the models, for whichever city's data is currently loaded ----
def run_all_models(city):
    results.clear()                          # start with an empty table
    # Baseline: always guess the training average
    baseline_pred = np.full(len(y_test), y_train.mean())        # one guess for every test row
    baseline_rmse = np.sqrt(mean_squared_error(y_test, baseline_pred))
    results["baseline (guess the average)"] = {"RMSE": baseline_rmse,
                                               "nRMSE": baseline_rmse / (y_train.max() - y_train.min()),
                                               "MAE": mean_absolute_error(y_test, baseline_pred)}
    # The real models
    pred = run_model("linear regression", lambda seed: LinearRegression())                      # no randomness -> 1 run
    run_model("KNN k=5", lambda seed: KNeighborsRegressor(n_neighbors=5))                      # no randomness -> 1 run
    run_model("random forest", lambda seed: RandomForestRegressor(n_estimators=200, random_state=seed), SEEDS)
    run_model("MLP (64,32)", lambda seed: MLPRegressor(hidden_layer_sizes=(64, 32), max_iter=500, random_state=seed), SEEDS)  # small neural net
    table = pd.DataFrame(results).T
    print(city)
    print(table.round(3))
    table.to_csv(OUT / f"results_{city}.csv")
    return pred                              # linear regression predictions, for the plot

pred = run_all_models("Davis_3yr")


# ---- Step 4: plot 1 = predicted vs true power (each dot is one test row) ----
plt.figure(figsize=(6, 6))
plt.scatter(y_test, pred, s=5, alpha=0.4)                          # x = true power, y = our prediction
plt.plot([0, 260], [0, 260], "r--", label="perfect prediction")    # the diagonal: prediction = truth
plt.xlabel("True Output Power (kW)")
plt.ylabel("Predicted Output Power (kW)")
plt.title("Davis 3-yr, linear regression (test set)")
plt.legend()
plt.tight_layout()
plt.savefig(OUT / "pred_vs_true_linear_regression.png", dpi=150)
plt.show()


# ---- Step 5: the same models on Amherst (this replaces the Davis data in the four variables) ----
X_train_s, X_test_s, y_train, y_test = prepare_city("Amhst 5hr-daily '18-'20")
print("Amherst: train", X_train_s.shape, "| test", X_test_s.shape, "| power range %.1f to %.1f kW" % (y_train.min(), y_train.max()))
run_all_models("Amherst_3yr")


# ---- Step 6: cross-city zero-shot (train on Davis 6-year, test on other cities) ----
def prepare_all_rows(sheet):
    """All rows of one city. Features are scaled with THIS city's own mean/std, and power is divided by THIS city's peak."""
    X, y = build_features(sheet)
    X_scaled = StandardScaler().fit_transform(X)     # this city's own mean/std, learned and applied in one step
    return X_scaled, y / y.max()                     # power as a fraction of the city's peak (0 to 1)

X_source, y_source = prepare_all_rows("Davis 5hr-daily '11-'16")
target_sheets = {"Huron": "Huron 5hr-daily '11-'16",
                 "Santa Barbara": "Snt.Barb 5hr-daily '11-'16",
                 "La Jolla": "LaJolla 5hr-daily '11-'16"}
print("Source Davis 6yr:", X_source.shape, "| normalized power mean %.2f, max %.2f" % (y_source.mean(), y_source.max()))

# Train on ALL of Davis 6-year, test on ALL rows of each target city (no target labels are used for training).
# We reuse run_all_models: it trains on X_train_s/y_train and scores on X_test_s/y_test, so we just point those at the right cities.
for city, sheet in target_sheets.items():
    X_train_s, y_train = X_source, y_source          # source = Davis 6yr
    X_test_s, y_test = prepare_all_rows(sheet)       # target = this city, scaled and normalized with its own statistics
    run_all_models("Davis_to_" + city.replace(" ", "_"))


# ---- Step 7: sequence variant (use the last K=12 rows to predict the power of the NEXT row) ----
K = 12    # window length: how many consecutive past rows the model gets to see

def prepare_sequences(sheet, K=12):
    """Sliding windows of K rows. Returns train/test windows (shape: windows x K x features) and the next-row power (kW)."""
    X, y = build_features(sheet)
    features = X.copy()
    features["past power"] = y                    # each row's own power is known once that row has passed

    cut = int(0.8 * len(features))                # chronological split point (in rows)
    scaler = StandardScaler().fit(features.iloc[:cut])   # learn mean/std from the TRAIN rows only
    F = scaler.transform(features)                # scaled table, one row per time step

    # Window i = rows i ... i+K-1, and its label = the power of row i+K (the row right after the window)
    windows = np.stack([F[i:i + K] for i in range(len(F) - K)])
    labels = y.values[K:]                         # labels[i] = power of row i+K
    label_row = np.arange(K, len(F))              # the row each label comes from
    train = label_row < cut                       # windows whose label is in the first 80% -> train
    return windows[train], windows[~train], labels[train], labels[~train]

W_train, W_test, w_train, w_test = prepare_sequences("Davis 5hr-daily '14-'16", K)
print("Windows: train", W_train.shape, "| test", W_test.shape, "| labels:", w_train.shape, w_test.shape)


# ---- Step 8: baselines for the forecast ----
seq_results = {}                                   # one set of scores per forecasting method
seq_range = w_train.max() - w_train.min()          # power range of the training labels, to normalize RMSE

def score_forecast(name, pred):
    rmse = np.sqrt(mean_squared_error(w_test, pred))
    seq_results[name] = {"RMSE": rmse, "nRMSE": rmse / seq_range, "MAE": mean_absolute_error(w_test, pred)}

score_forecast("guess the average", np.full(len(w_test), w_train.mean()))

# Persistence: predict that the next power equals the power of the row just before it.
# The row just before a window's label row is the previous window's label, so we shift the labels by one.
persistence = np.concatenate([[w_train[-1]], w_test[:-1]])
score_forecast("persistence (next = current)", persistence)
print(pd.DataFrame(seq_results).T.round(3))


# ---- Step 9: classical models on the flattened windows ----
# Flatten each window (12 rows x 34 numbers) into one long row of 408 numbers, so the earlier models can use it.
# run_model reads X_train_s / y_train / X_test_s / y_test, so we point those four variables at the windows.
X_train_s, X_test_s = W_train.reshape(len(W_train), -1), W_test.reshape(len(W_test), -1)
y_train, y_test = w_train, w_test

results.clear()                                    # start a fresh table
run_model("linear regression", lambda seed: LinearRegression())
run_model("random forest", lambda seed: RandomForestRegressor(n_estimators=200, random_state=seed), SEEDS)
print(pd.concat([pd.DataFrame(seq_results).T, pd.DataFrame(results).T]).round(3))


# ---- Step 10: the deep model = an LSTM that reads the 12 rows one at a time ----
class LSTMForecaster(nn.Module):
    def __init__(self, n_features, hidden_size=64):
        super().__init__()
        self.lstm = nn.LSTM(input_size=n_features, hidden_size=hidden_size, batch_first=True)  # reads the rows, keeps a memory
        self.out = nn.Linear(hidden_size, 1)                                                   # memory -> one predicted power

    def forward(self, x):                        # x has shape (batch, 12, n_features)
        _, (h_last, _) = self.lstm(x)            # h_last = the memory after the LAST row, shape (1, batch, hidden_size)
        return self.out(h_last[-1]).squeeze(1)   # one predicted power per window, shape (batch,)


# ---- Step 11: train the LSTM (repeat: predict, measure the error, nudge the weights) ----
def train_lstm(seed, epochs=30, batch_size=64, lr=0.001):
    torch.manual_seed(seed)                                    # fixes the random starting weights and the shuffling

    # Neural networks learn better when the answers are scaled too, so train on (power - mean) / std
    y_mean, y_std = w_train.mean(), w_train.std()
    X_tr = torch.tensor(W_train, dtype=torch.float32)          # tensors = PyTorch's version of numpy arrays
    y_tr = torch.tensor((w_train - y_mean) / y_std, dtype=torch.float32)
    X_te = torch.tensor(W_test, dtype=torch.float32)

    model = LSTMForecaster(n_features=W_train.shape[2])        # a new network with random starting weights
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)    # the rule for nudging the weights (lr = step size)
    loss_fn = nn.MSELoss()                                     # the error to shrink: mean squared error

    for epoch in range(epochs):                                # one epoch = one pass over all the training windows
        order = torch.randperm(len(X_tr))                      # shuffle the order of the training windows
        total_loss = 0
        for start in range(0, len(X_tr), batch_size):          # go through the windows in small batches
            idx = order[start:start + batch_size]
            optimizer.zero_grad()                              # clear the nudges left over from the last batch
            loss = loss_fn(model(X_tr[idx]), y_tr[idx])        # predict this batch and measure the error
            loss.backward()                                    # work out which way to nudge each weight
            optimizer.step()                                   # nudge the weights
            total_loss += loss.item() * len(idx)
        if epoch == 0 or epoch % 10 == 9:
            print("  seed %d, epoch %2d: training loss %.4f" % (seed, epoch + 1, total_loss / len(X_tr)))

    model.eval()                                               # switch from training mode to prediction mode
    with torch.no_grad():                                      # we are only predicting, so no need to track nudges
        pred = model(X_te).numpy() * y_std + y_mean            # predict the test windows, then convert back to kW
    return pred

rows = []
for seed in SEEDS:
    pred = train_lstm(seed)
    rmse = np.sqrt(mean_squared_error(w_test, pred))
    rows.append({"RMSE": rmse, "nRMSE": rmse / seq_range, "MAE": mean_absolute_error(w_test, pred)})
lstm_table = pd.DataFrame(rows)                    # one row per seed
seq_results["LSTM (64 memory units)"] = lstm_table.mean()
seq_results["LSTM (64 memory units) (std)"] = lstm_table.std()
sequence_table = pd.concat([pd.DataFrame(seq_results).T, pd.DataFrame(results).T])   # baselines + LSTM + classical models
print(sequence_table.round(3))
sequence_table.to_csv(OUT / "results_Davis_3yr_sequence.csv")
