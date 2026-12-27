"""Plot the A2 trace. Usage: python ablations/plot_a2.py results/a2/cylinder_trace.csv"""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

STYLES = {
    "power_iteration_from_seed0": ("Real power iteration", "#898781", "D", "--"),
    "seed0": ("Trained model, seed 0", "#2a78d6", "o", "-"),
    "seed1": ("Trained model, seed 1", "#eb6834", "s", "-"),
    "seed2": ("Trained model, seed 2", "#1baf7a", "^", "-"),
}

path = Path(sys.argv[1])
trace = pd.read_csv(path).query("target == 'exact'")
figure, axes = plt.subplots(1, 2, figsize=(11, 4.4), sharey=True)
panels = (("largest", "Largest of the 4 angles (planned test)"), ("mean", "Mean of the 4 angles"))
for ax, (measure, title) in zip(axes, panels, strict=True):
    curves = trace[trace.measure == measure].pivot(index="pass", columns="model", values="median_angle")
    for name, (label, color, marker, line) in STYLES.items():
        ax.plot(curves.index, curves[name], color=color, marker=marker, markersize=5, linestyle=line, label=label)
    ax.set_title(title, loc="left")
    ax.set_xlabel("Pass through the eigenvector module")
    ax.grid(axis="y", color="#e5e4e0")
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
axes[0].set_ylabel("Angle to the exact eigenvectors (degrees)")
axes[0].set_ylim(0, 92)
figure.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=4, frameon=False)
figure.tight_layout(rect=(0, 0.07, 1, 1))
figure.savefig(path.with_name("cylinder_trace.png"), dpi=200)
