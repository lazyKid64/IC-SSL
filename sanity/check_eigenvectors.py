"""Sanity check: do the exact Laplacian eigenvectors vary smoothly along each manifold?

Uses the graph and eigenvectors returned by the authors' generator. For each manifold it saves a
plot of the bottom eigenvectors on one context and, over many contexts, measures
  - roughness: mean |difference| of an eigenvector across graph edges, divided by the mean
    |difference| over all pairs (0 = perfectly smooth, 1 = no smoother than random),
  - the number of connected components of the k-NN graph (if it is > 1, the bottom eigenvectors only
    say which component a point is in), and
  - the eigengap between the 4th and 5th eigenvalue (k = 4 features are kept).

Usage: python sanity/check_eigenvectors.py --code external/ICL_Semi --out results/sanity
"""
import argparse
import csv
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import numpy as np
import torch
from scipy.sparse.csgraph import connected_components

from check_labels import MANIFOLDS, SCRIPT_THRESHOLD, generate

DIVERGING = LinearSegmentedColormap.from_list("blue_red", ["#257de0", "#efefef", "#ec4647"])
TITLE = {"sphere": "Sphere", "cylinder": "Cylinder", "cone": "Cone", "torus": "Flat torus", "swiss_roll": "Swiss roll"}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--code", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--contexts", type=int, default=200)
    a = p.parse_args()
    sys.path.insert(0, os.path.abspath(a.code))
    torch.set_num_threads(1)
    os.makedirs(a.out, exist_ok=True)
    fig = plt.figure(figsize=(8.6, 9.6))
    rows = []
    for r, kind in enumerate(MANIFOLDS):
        raw, lap, _, adj, *_ = generate(a.code, kind, SCRIPT_THRESHOLD[kind], a.contexts)
        vals, vecs = torch.linalg.eigh(lap.double())
        edges = (adj - torch.diag_embed(adj.diagonal(dim1=1, dim2=2))) > 0
        n_comp = np.array([connected_components(e.numpy(), directed=False)[0] for e in edges])
        diff = (vecs[:, :, None, :8] - vecs[:, None, :, :8]).abs()
        rough = ((diff * edges[..., None]).sum((1, 2)) / edges.sum((1, 2))[:, None]) / diff.mean((1, 2))
        gap = (vals[:, 4] - vals[:, 3]).numpy()
        rows.append([kind, a.contexts] + [round(x, 3) for x in rough[:, 1:4].mean(0).tolist()]
                    + [round(rough[:, 1:4].mean().item(), 3), round(float((n_comp > 1).mean()), 3),
                       int(np.median(n_comp)), int(n_comp.max()), round(float(np.median(gap)), 5),
                       round(float(np.quantile(gap, 0.1)), 5)])
        print(rows[-1])
        b = int(np.argmin(n_comp))  # a context with a graph in as few pieces as possible
        x = raw[b].numpy()
        for c in range(4):
            v = vecs[b, :, c].numpy()
            flat = kind in ("torus", "swiss_roll")  # third coordinate is constant
            ax = fig.add_subplot(5, 4, 4 * r + c + 1, projection=None if flat else "3d")
            lim = np.abs(v).max()
            pts = (x[:, 0], x[:, 1]) if flat else (x[:, 0], x[:, 1], x[:, 2])
            ax.scatter(*pts, c=v, cmap=DIVERGING, vmin=-lim, vmax=lim, s=16, edgecolors="#52514e", linewidths=0.25)
            ax.set_xticks([]); ax.set_yticks([])
            if flat:
                ax.set_aspect("equal")
                for s in ax.spines.values():
                    s.set_color("#c3c2b7")
            else:
                ax.set_zticks([])
            if r == 0:
                ax.set_title(f"eigenvector {c + 1}", fontsize=10)
            if c == 0:
                ax.text2D(-0.12, 0.5, TITLE[kind], transform=ax.transAxes, rotation=90, va="center", fontsize=10) if not flat \
                    else ax.set_ylabel(TITLE[kind], fontsize=10)
    fig.subplots_adjust(left=0.05, right=0.99, top=0.96, bottom=0.01, wspace=0.05, hspace=0.05)
    fig.savefig(os.path.join(a.out, "eigenvectors.png"), dpi=200)
    with open(os.path.join(a.out, "eigenvector_check.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["manifold", "contexts", "roughness_ev2", "roughness_ev3", "roughness_ev4", "roughness_mean_ev2_4",
                    "share_disconnected_graphs", "median_components", "max_components", "median_eigengap_4_5",
                    "p10_eigengap_4_5"])
        w.writerows(rows)


if __name__ == "__main__":
    main()
