# Collects every final metric from the per-problem result files into ONE file: results.csv (and results.json).
# It only READS the files the problem scripts already wrote and copies the numbers; it does not retrain or recompute anything.
# Run it after the problem scripts:   python build_results.py
#
# Every row of results.csv is one number:
#   problem, family (classical / deep), task, method, setting, metric, mean, std, source_file
# "std" is the standard deviation over seeds 0, 1, 2 (empty when the model is deterministic or only run once).

import json
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
DEEP = HERE / "deepLearningModels" / "results_large"     # the deep models' final (LARGE=1) results
rows = []                                                 # every number collected so far


def add(problem, family, task, method, setting, metric, mean, std, source):
    rows.append({"problem": problem, "family": family, "task": task, "method": method, "setting": setting,
                 "metric": metric, "mean": mean, "std": std, "source_file": source})


def read_wide(path):
    """Read a table whose first column is a method name and whose other columns are metrics.
    The classical scripts store a method's std on its own row named '<method> (std)'; pair those up.
    Returns {method: {metric: (mean, std or None)}}."""
    table = pd.read_csv(path, index_col=0)
    out = {}
    for name in table.index:
        if name.endswith(" (std)"):
            continue
        out[name] = {}
        for metric in table.columns:
            if metric.endswith("std"):
                continue
            std_name = name + " (std)"
            std = table.loc[std_name, metric] if std_name in table.index else None
            out[name][metric] = (table.loc[name, metric], std)
    return out


def add_wide(problem, family, task, setting, path, metrics=None):
    for method, values in read_wide(path).items():
        for metric, (mean, std) in values.items():
            if metrics is None or metric in metrics:
                add(problem, family, task, method, setting, metric, mean, std, path.relative_to(HERE).as_posix())


def deep_name(stem):
    """Describe the winning deep model from its best_setting file, e.g. 'tuned 4-layer 256-unit CNN over 12 rows'."""
    cfg = pd.read_csv(DEEP / f"{stem}_best_setting.csv", index_col=0)["value"]
    return "tuned %s-layer %s-unit %s over 12 rows" % (cfg["layers"], cfg["hidden"], str(cfg["kind"]).upper())


def add_mean_std(problem, family, task, method, setting, path):
    """Deep scripts write 'metric, mean, std' tables."""
    table = pd.read_csv(path, index_col=0)
    for metric in table.index:
        add(problem, family, task, method, setting, metric, table.loc[metric, "mean"], table.loc[metric, "std"],
            path.relative_to(HERE).as_posix())


# ------------------------------------------------------------------ Problem 1: classification (Davis 3 years)
for task in ("sky", "regime"):
    add_wide(1, "classical", task, "Davis 3yr", HERE / "problem1_results" / f"results_problem1_{task}.csv",
             metrics=("accuracy", "balanced_acc", "macro_F1"))
    add_mean_std(1, "deep", task, deep_name(f"problem1_{task}"), "Davis 3yr", DEEP / f"problem1_{task}_results.csv")

# ------------------------------------------------------------------ Problem 2: regression
add_wide(2, "classical", "nowcast", "Davis 3yr", HERE / "problem2_results" / "results_Davis_3yr.csv")
add_wide(2, "classical", "forecast", "Davis 3yr", HERE / "problem2_results" / "results_Davis_3yr_sequence.csv")
add_wide(2, "classical", "nowcast", "Amherst 3yr", HERE / "problem2_results" / "results_Amherst_3yr.csv")
for city in ("Huron", "La_Jolla", "Santa_Barbara"):
    add_wide(2, "classical", "cross-city zero-shot", "Davis -> " + city.replace("_", " "),
             HERE / "problem2_results" / f"results_Davis_to_{city}.csv")
for task in ("nowcast", "forecast"):
    add_mean_std(2, "deep", task, deep_name(f"problem2_{task}"), "Davis 3yr", DEEP / f"problem2_{task}_results.csv")
# 3-year vs 6-year ablation: the same Davis test rows, scored after training on 3 years or on 6 years of history.
abl_path = HERE / "problem2_results" / "ablation_years_davis.csv"
for _, r in pd.read_csv(abl_path).iterrows():
    for years in ("3yr", "6yr"):
        for metric, std_col in (("RMSE", "RMSE_%s_std" % years), ("nRMSE", None), ("MAE", None)):
            std = r[std_col] if std_col and pd.notna(r[std_col]) else None
            add(2, "classical", "ablation: 3yr vs 6yr training", r["Model"], "Davis, trained on " + years.replace("yr", " years"),
                metric, r["%s_%s" % (metric, years)], std, abl_path.relative_to(HERE).as_posix())

# ------------------------------------------------------------------ Problem 3: dimension reduction
p3 = HERE / "problem3_results"
sky3 = pd.read_csv(p3 / "sky_results.csv", index_col=0)
for name in sky3.index:
    for metric in ("balanced accuracy", "accuracy"):
        std = sky3.loc[name, "balanced accuracy std"] if metric == "balanced accuracy" else None
        add(3, "classical", "sky (logistic regression on the compressed inputs)", name, "Davis 3yr", metric,
            sky3.loc[name, metric], std if pd.notna(std) else None, "problem3_results/sky_results.csv")
power3 = pd.read_csv(p3 / "power_results.csv")
for _, r in power3.iterrows():
    for metric, std_col in (("RMSE (kW)", "RMSE std"), ("nRMSE", None), ("MAE (kW)", "MAE std")):
        add(3, "classical", "power (" + r["model"] + " on the compressed inputs)", r["inputs"], "Davis 3yr", metric,
            r[metric], r[std_col] if std_col else None, "problem3_results/power_results.csv")
recon = pd.read_csv(p3 / "reconstruction_error.csv")
for _, r in recon.iterrows():
    add(3, "classical", "reconstruction", "PCA d=%d" % r["d"], "Davis 3yr", "test MSE", r["PCA test MSE"], None,
        "problem3_results/reconstruction_error.csv")
    add(3, "classical", "reconstruction", "autoencoder d=%d" % r["d"], "Davis 3yr", "test MSE", r["autoencoder test MSE"],
        r["autoencoder std"], "problem3_results/reconstruction_error.csv")
deep3 = pd.read_csv(DEEP / "problem3_results.csv")
for _, r in deep3.iterrows():
    name = "%s (%s d=%d)" % (r["inputs"], "deep autoencoder" if r["inputs"] == "autoencoder" else "no compression", r["d"])
    for metric in deep3.columns[3:]:
        if pd.notna(r[metric]):                       # each row only fills the columns that apply to it (sky or power)
            add(3, "deep", r["features"], name, "Davis 3yr", metric, r[metric], None,
                "deepLearningModels/results_large/problem3_results.csv")

# ------------------------------------------------------------------ Problem 4: semi-supervised sky classification
for fname, family in (("results_problem4.csv", "classical"), ("results_problem4_deep.csv", "classical (small network)")):
    table = pd.read_csv(HERE / "problem4_results" / fname)
    for _, r in table.iterrows():
        setting = "%d%% labels" % round(100 * r["labeled fraction"])
        add(4, family, "sky", r["method"], setting, "macro-F1", r["macro-F1"], r["std"], "problem4_results/" + fname)
        if pd.notna(r["gain"]):
            add(4, family, "sky", r["method"], setting, "gain over supervised-only", r["gain"], None, "problem4_results/" + fname)
table = pd.read_csv(DEEP / "problem4_results.csv")
for _, r in table.iterrows():
    setting = "%d%% labels" % round(100 * r["labeled fraction"])
    add(4, "deep", "sky", r["method"], setting, "macro-F1", r["macro-F1"], r["std"], "deepLearningModels/results_large/problem4_results.csv")
    if pd.notna(r["gain"]):
        add(4, "deep", "sky", r["method"], setting, "gain over supervised-only", r["gain"], None,
            "deepLearningModels/results_large/problem4_results.csv")
# Label-efficiency AUC = area under the macro-F1 vs label-fraction curve (trapezoid over 0.1, 0.3, 0.5, divided by 0.4).
for family, path in (("classical", HERE / "problem4_results" / "results_problem4.csv"),
                     ("classical (small network)", HERE / "problem4_results" / "results_problem4_deep.csv"),
                     ("deep", DEEP / "problem4_results.csv")):
    table = pd.read_csv(path)
    for method, group in table.groupby("method", sort=False):
        group = group.sort_values("labeled fraction")
        if len(group) == 3:
            a, b, c = group["macro-F1"].to_numpy()
            add(4, family, "sky", method, "10/30/50% labels", "label-efficiency AUC (normalized)", (a + 2 * b + c) / 4, None,
                path.relative_to(HERE).as_posix())

# ------------------------------------------------------------------ Problem 5: transfer (Davis -> Amherst)
for family, path in (("classical (small network)", HERE / "problem5_results" / "results_problem5.csv"),
                     ("deep", DEEP / "problem5_results.csv")):
    table = pd.read_csv(path)
    kcol = [c for c in table.columns if c == "k" or c.startswith("k ")][0]
    for _, r in table.iterrows():
        setting = "k=%d labeled Amherst rows" % r[kcol]
        for metric, std in (("RMSE (kW)", r["RMSE std"]), ("nRMSE", None), ("gain over few-shot (kW)", None)):
            add(5, family, "Davis -> Amherst", r["method"], setting, metric, r[metric], std, path.relative_to(HERE).as_posix())

# ------------------------------------------------------------------ write the files
out = pd.DataFrame(rows)
out.to_csv(HERE / "results.csv", index=False)
records = out.where(out.notna(), None).to_dict(orient="records")       # NaN -> null in the JSON
(HERE / "results.json").write_text(json.dumps(records, indent=1))
print("wrote results.csv and results.json:", len(out), "numbers")
print(out.groupby(["problem", "family"]).size().to_string())
