# Problem 4 - label-efficiency figure with the network added as a third panel.
# It only READS the two saved result files, so nothing is retrained (runs in seconds).

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

OUT = Path("problem4_results")


# ---- Step 1: read the two result files and put them together ----
classical = pd.read_csv(OUT / "results_problem4.csv")                    # logistic and KNN rows
deep = pd.read_csv(OUT / "results_problem4_deep.csv")                    # network rows
results = pd.concat([classical, deep], ignore_index=True)                # one table with every method
print(results["method"].unique())                                        # check that all the method names are there


# ---- Step 2: the figure (3 panels, one per base model) ----
LOGISTIC_ALL_LABELS = 0.813                                              # macro-F1 with 100% of the labels (from the earlier runs)
NETWORK_ALL_LABELS = 0.793

fig, axes = plt.subplots(1, 3, figsize=(18, 4.8))
panels = [(axes[0], "Logistic regression as the base model", ["logistic, supervised-only", "logistic, self-training"],
           LOGISTIC_ALL_LABELS, "logistic, all labels (100%)"),
          (axes[1], "KNN as the base model", ["KNN (k=7), supervised-only", "KNN, label spreading (default)",
                                              "KNN (tuned k), supervised-only", "KNN, label spreading (tuned)"],
           LOGISTIC_ALL_LABELS, "logistic, all labels (100%)"),
          (axes[2], "Network as the base model", ["network, supervised-only", "network, self-training"],
           NETWORK_ALL_LABELS, "network, all labels (100%)")]

for ax, title, names, reference, reference_label in panels:
    for name in names:
        rows = results[results["method"] == name].sort_values("labeled fraction")      # this method's 3 rows (10%, 30%, 50%)
        ax.errorbar(100 * rows["labeled fraction"], rows["macro-F1"], yerr=rows["std"],
                    marker="o", capsize=3, label=name)
    ax.axhline(reference, color="k", linestyle=":", label=reference_label)
    ax.set_xlabel("% of training labels kept")
    ax.set_ylabel("test macro-F1 (higher is better)")
    ax.set_title(title)
    ax.set_xticks([10, 30, 50])
    ax.legend(fontsize=8)

plt.tight_layout()
plt.savefig(OUT / "label_efficiency_curve_with_network.png", dpi=150)   # a NEW file name, so the old figure is not overwritten
plt.show()


# ---- Step 3: the same 3 panels stacked vertically, to fit one IEEE column (3.5 inches wide) ----
plt.rcParams.update({"font.size": 8})                                    # smaller text so it stays readable at 3.5 inches
fig, axes = plt.subplots(3, 1, figsize=(3.5, 8.0), sharex=True)          # 3 rows x 1 column; the rows share the x axis
letters = ["(a)", "(b)", "(c)"]                                          # panel letters so the caption can refer to each row
for ax, letter, (_, title, names, reference, reference_label) in zip(axes, letters, panels):
    for name in names:
        rows = results[results["method"] == name].sort_values("labeled fraction")
        ax.errorbar(100 * rows["labeled fraction"], rows["macro-F1"], yerr=rows["std"],
                    marker="o", markersize=4, capsize=2, label=name)
    ax.axhline(reference, color="k", linestyle=":", label=reference_label)
    ax.set_ylabel("test macro-F1\n(higher is better)")
    ax.set_title(letter + " " + title.replace(" as the base model", ""), fontsize=8)   # shorter title, e.g. "(a) Logistic regression"
    ax.set_xticks([10, 30, 50])
    ax.legend(fontsize=6)
axes[-1].set_xlabel("% of training labels kept")                         # x label only on the bottom row
plt.tight_layout()
plt.savefig(OUT / "label_efficiency_curve_stacked.png", dpi=300)         # NEW file name; 300 dpi for print
plt.show()
plt.rcParams.update(plt.rcParamsDefault)                                 # put the font size back to normal
