"""Fig. 4a (cylinder, trained and tested on the same shape): our curves next to the paper's.

Scores the two logistic-regression baselines on the test bank, joins them with the per-seed scores of
sanity/evaluate.py, checks the reproduction criterion of PREREGISTRATION.md and draws both sets of curves.
The paper gives no table for this figure, so its values were read off the plot (about +-0.003).

Usage: python reproduction/fig4a.py --code external/ICL_Semi --bank results/banks/cylinder.pt --out results/fig4a
"""

import sys
import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path += [str(Path(__file__).resolve().parents[1] / folder) for folder in ("sanity", "ablations")]
from a1_label_frequency import classify
from common import parse_args, unit_rows
from evaluate import LABEL_COUNTS, load_bank

SEEDS = (0, 1, 2)
TOLERANCE = 0.03
STYLES = {
    "e2e": ("Full model (E2E)", "#2a78d6", "o"),
    "eig": ("ICL head on exact eigenvectors", "#eb6834", "s"),
    "eig_lr": ("Logistic regression on exact eigenvectors", "#1baf7a", "^"),
    "rbf_lr": ("RBF logistic regression on raw points", "#898781", "D"),
}


def baseline(features, labels, order, kernel):
    """Mean accuracy for every label count."""
    accuracy = []
    for count in LABEL_COUNTS:
        known = np.zeros(labels.shape, dtype=bool)
        np.put_along_axis(known, order[:, :count], True, axis=1)
        accuracy.append(np.mean([classify(*context, kernel) for context in zip(features, labels, known, strict=True)]))
    return accuracy


def draw(paper, ours, spread, path):
    figure, axes = plt.subplots(1, 2, figsize=(11, 4.4), sharey=True)
    for ax, table, title in zip(axes, (paper, ours), ("Paper (read off its Fig. 4a)", "Ours"), strict=True):
        for name, (label, color, marker) in STYLES.items():
            ax.errorbar(
                table.index,
                100 * table[name],
                100 * spread[name] if table is ours and name in spread else None,
                color=color,
                marker=marker,
                capsize=3,
                label=label,
            )
        ax.set_title(title, loc="left")
        ax.set_xlabel("Labelled points (of 100)")
        ax.grid(axis="y", color="#e5e4e0")
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("Accuracy (%)")
    figure.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=2, frameon=False)
    figure.tight_layout(rect=(0, 0.13, 1, 1))
    figure.savefig(path, dpi=200)


def main():
    warnings.filterwarnings("ignore", module="sklearn")
    args = parse_args(__doc__, bank=None)
    bank = load_bank(Path(args.bank), "cylinder", 1000)
    labels, order = bank["labels"].numpy(), bank["order"].numpy()
    ours = pd.DataFrame(index=pd.Index(LABEL_COUNTS, name="labelled_points"))
    spread = {}
    for mode in ("e2e", "eig"):
        seeds = np.stack([pd.read_csv(args.out / f"seed{seed}/{mode}.csv").accuracy for seed in SEEDS])
        ours[mode], spread[mode] = seeds.mean(axis=0), seeds.std(axis=0, ddof=1)
    ours["eig_lr"] = baseline(unit_rows(bank["eigenvectors"]).numpy(), labels, order, kernel=False)
    ours["rbf_lr"] = baseline(bank["points"].numpy(), labels, order, kernel=True)
    paper = pd.read_csv(args.out / "paper_read_from_plot.csv", index_col=0)

    same_order = [list(ours.loc[m].sort_values().index) == list(paper.loc[m].sort_values().index) for m in ours.index]
    close = (ours - paper).abs() <= TOLERANCE
    print("same order at", sum(same_order), "of", len(ours), "label counts; within 3 points at:")
    print(close.sum().to_string())
    ours.assign(**{f"{name}_sd": values for name, values in spread.items()}).round(4).to_csv(args.out / "ours.csv")
    draw(paper, ours, spread, args.out / "fig4a.png")


if __name__ == "__main__":
    main()
