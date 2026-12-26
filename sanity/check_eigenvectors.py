"""Check that the exact Laplacian eigenvectors vary smoothly along each manifold.

Plots the bottom four eigenvectors on one context per manifold and measures, over many contexts:
  roughness   mean change across a graph edge / mean change over all pairs (1 = not smooth at all)
  components  number of disconnected pieces of the k-NN graph
  eigengap    5th minus 4th eigenvalue (the model keeps 4 eigenvectors)

Usage: python sanity/check_eigenvectors.py --code external/ICL_Semi --out results/sanity
"""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from common import MANIFOLDS, SCRIPT_THRESHOLD, generate, parse_args, write_csv
from matplotlib.colors import LinearSegmentedColormap
from scipy.sparse.csgraph import connected_components

K = 4
FLAT = {"torus", "swiss_roll"}  # third coordinate is constant, so plot in 2D
TITLES = {"sphere": "Sphere", "cylinder": "Cylinder", "cone": "Cone", "torus": "Flat torus", "swiss_roll": "Swiss roll"}
DIVERGING = LinearSegmentedColormap.from_list("diverging", ["#257de0", "#efefef", "#ec4647"])


def graph_edges(adjacency):
    """Boolean edges without the tiny self-loops the authors add for numerical stability."""
    return (adjacency > 0) & ~torch.eye(adjacency.shape[-1], dtype=torch.bool)


def roughness(eigenvectors, edges):
    change = (eigenvectors[:, :, None] - eigenvectors[:, None]).abs()
    across_edges = (change * edges[..., None]).sum((1, 2)) / edges.sum((1, 2))[:, None]
    return across_edges / change.mean((1, 2))


def plot_eigenvector(fig, row, col, kind, points, values):
    flat = kind in FLAT
    ax = fig.add_subplot(len(MANIFOLDS), K, row * K + col + 1, projection=None if flat else "3d")
    limit = np.abs(values).max()
    coordinates = points[:, : 2 if flat else 3].T
    ax.scatter(
        *coordinates, c=values, cmap=DIVERGING, vmin=-limit, vmax=limit, s=16, edgecolors="#666666", linewidths=0.25
    )
    ax.set(xticks=[], yticks=[])
    if flat:
        ax.set_aspect("equal")
        ax.spines[:].set_color("#c2c2c2")
    else:
        ax.set_zticks([])
    if row == 0:
        ax.set_title(f"eigenvector {col + 1}", fontsize=10)
    if col == 0 and flat:
        ax.set_ylabel(TITLES[kind], fontsize=10)
    elif col == 0:
        ax.text2D(-0.12, 0.5, TITLES[kind], transform=ax.transAxes, rotation=90, va="center", fontsize=10)


def main():
    args = parse_args(__doc__, contexts=200)
    torch.set_num_threads(1)
    fig = plt.figure(figsize=(8.6, 9.6))
    rows = []
    for row, kind in enumerate(MANIFOLDS):
        points, laplacian, _, adjacency, _ = generate(kind, SCRIPT_THRESHOLD[kind], args.contexts)
        eigenvalues, eigenvectors = torch.linalg.eigh(laplacian.double())
        eigenvectors = eigenvectors[:, :, :K]
        edges = graph_edges(adjacency)

        rough = roughness(eigenvectors, edges)[:, 1:].mean(dim=0)  # the 1st eigenvector is trivial
        components = np.array([connected_components(e.numpy(), directed=False)[0] for e in edges])
        eigengap = (eigenvalues[:, K] - eigenvalues[:, K - 1]).numpy()
        rows.append(
            [
                kind,
                args.contexts,
                *(round(r, 3) for r in rough.tolist()),
                round(rough.mean().item(), 3),
                round((components > 1).mean().item(), 3),
                components.max().item(),
                round(np.median(eigengap).item(), 5),
            ]
        )
        print(*rows[-1], sep="  ")

        example = int(components.argmin())
        for col in range(K):
            plot_eigenvector(fig, row, col, kind, points[example].numpy(), eigenvectors[example, :, col].numpy())

    header = [
        "manifold",
        "contexts",
        "roughness_ev2",
        "roughness_ev3",
        "roughness_ev4",
        "roughness_mean",
        "share_disconnected",
        "max_components",
        "median_eigengap_4_5",
    ]
    write_csv(args.out / "eigenvector_check.csv", header, rows)
    fig.subplots_adjust(left=0.05, right=0.99, top=0.96, bottom=0.01, wspace=0.05, hspace=0.05)
    fig.savefig(args.out / "eigenvectors.png", dpi=200)


if __name__ == "__main__":
    main()
