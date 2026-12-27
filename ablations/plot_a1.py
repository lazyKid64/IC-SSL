"""Plot the A1 curves. Usage: python ablations/plot_a1.py results/a1/cylinder_accuracy.csv"""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

STYLES = {
    "exact4_linear": ("Exact first 4 eigenvectors", "#898781", "D", "--"),
    "seed0": ("Trained model, seed 0", "#2a78d6", "o", "-"),
    "seed1": ("Trained model, seed 1", "#eb6834", "s", "-"),
    "seed2": ("Trained model, seed 2", "#1baf7a", "^", "-"),
}

path = Path(sys.argv[1])
curves = pd.read_csv(path).pivot(index="j", columns="classifier", values="accuracy")
figure, ax = plt.subplots(figsize=(7, 4.4))
for name, (label, color, marker, line) in STYLES.items():
    ax.plot(curves.index, 100 * curves[name], color=color, marker=marker, linestyle=line, label=label)
ax.set(xlabel="Pattern j used as the label (higher = changes faster)", ylabel="Accuracy (%)", ylim=(45, 100))
ax.set_title("A1: linear classifier on the features, 39 labelled points", loc="left")
ax.set_xticks(curves.index)
ax.grid(axis="y", color="#e5e4e0")
ax.set_axisbelow(True)
ax.spines[["top", "right"]].set_visible(False)
ax.legend(frameon=False)
figure.savefig(path.with_name("cylinder_accuracy.png"), dpi=200, bbox_inches="tight")
