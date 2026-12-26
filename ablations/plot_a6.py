"""Plot accuracy against the number of labelled points for the A6 methods on the coordinate graph.

Usage: python ablations/plot_a6.py results/a6/cylinder_accuracy.csv
"""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

STYLES = {
    "laplace": ("Laplace learning = label propagation", "#2a78d6", "o"),
    "spreading": ("Label spreading", "#eb6834", "s"),
    "poisson": ("Poisson learning", "#1baf7a", "^"),
    "majority": ("Most common label (no graph)", "#898781", "x"),
}

path = Path(sys.argv[1])
data = pd.read_csv(path).query("graph == 'coordinates' and draw == 'random' and graphs_used == 'all'")
figure, ax = plt.subplots(figsize=(7, 4.4))
for method, (name, color, marker) in STYLES.items():
    rows = data[data.method == method]
    ax.errorbar(
        rows.labelled_points, 100 * rows.accuracy, 100 * rows.ci95_half_width, color=color, marker=marker, label=name
    )
ax.set(xlabel="Labelled points (of 100)", ylabel="Accuracy on the unlabelled points (%)", ylim=(45, 100))
ax.set_title("Classical methods on 1,000 cylinder contexts", loc="left")
ax.grid(axis="y", color="#e5e4e0")
ax.set_axisbelow(True)
ax.spines[["top", "right"]].set_visible(False)
ax.legend(frameon=False, loc="lower right", bbox_to_anchor=(1, 0.27))
figure.savefig(path.with_name("cylinder_accuracy.png"), dpi=200, bbox_inches="tight")
