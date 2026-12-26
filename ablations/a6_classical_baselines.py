"""A6: how far do classical graph methods get on the Transformer's test contexts?

Each method spreads the known labels over a graph that links every point to its 6 nearest neighbours.

  laplace    each point takes the weighted average of its neighbours (this is also label propagation)
  spreading  like laplace, but every step keeps a little of the starting labels (label spreading)
  poisson    labels act as sources of heat, positive for class 1 and negative for class 0
  majority   the most common label, without a graph

Usage: python ablations/a6_classical_baselines.py --code external/ICL_Semi \\
           --bank results/banks/cylinder.pt --out results/a6
"""

import sys
from pathlib import Path

import numpy as np
import torch
from scipy.sparse.csgraph import connected_components
from stats import holm, paired_bootstrap, verdict

sys.path.append(str(Path(__file__).resolve().parents[1] / "sanity"))
from common import SCRIPT_THRESHOLD, generate, parse_args, write_csv
from evaluate import BANK_EPOCH, LABEL_COUNTS, load_bank

RANDOM_COUNTS = sorted({1, 2, 3, 5, 10, *LABEL_COUNTS})  # labelled points drawn at random, as in the paper
FEW_COUNTS = (2, 3, 5)  # redrawn until both classes appear; used to compare poisson with laplace
NEIGHBOURS = 6
SCALE = 10.0  # edge weight = exp(-SCALE * distance^2), as in the authors' code
ALPHA = 0.99  # label spreading: share taken from the neighbours at each step (Zhou et al., 2004)


def coordinate_graph(points):
    """Link each point to its nearest neighbours in 3D, with the authors' edge weights."""
    distance = np.linalg.norm(points[:, None] - points[None], axis=2)
    np.fill_diagonal(distance, np.inf)
    nearest = np.argsort(distance, axis=1)[:, :NEIGHBOURS]
    linked = np.zeros(distance.shape, dtype=bool)
    np.put_along_axis(linked, nearest, True, axis=1)
    return np.where(linked | linked.T, np.exp(-SCALE * distance**2), 0.0)


def laplace(weights, labels, known):
    """Solve for the unlabelled points: each one equals the weighted average of its neighbours."""
    laplacian = np.diag(weights.sum(axis=1)) - weights
    score = labels.astype(float)
    score[~known] = np.linalg.solve(laplacian[np.ix_(~known, ~known)], weights[np.ix_(~known, known)] @ labels[known])
    return score > 0.5


def spreading(weights, labels, known):
    """Solve score = ALPHA * (neighbour average) + start, where start is +1 or -1 on the labelled points."""
    scale = 1 / np.sqrt(weights.sum(axis=1))
    neighbour_average = scale[:, None] * weights * scale
    start = np.where(known, 2.0 * labels - 1, 0.0)
    return np.linalg.solve(np.eye(len(labels)) - ALPHA * neighbour_average, start) > 0


def poisson(weights, labels, known):
    """Solve laplacian * score = source. The sources add up to zero, and so does the degree-weighted score."""
    degree = weights.sum(axis=1)
    laplacian = np.diag(degree) - weights
    source = np.where(known, labels - labels[known].mean(), 0.0)
    score = np.linalg.solve(laplacian + 1 / len(labels), source)  # the constant makes the matrix invertible
    return score > np.average(score, weights=degree)


METHODS = {"laplace": laplace, "spreading": spreading, "poisson": poisson}


def predict(method, weights, labels, known):
    """Predict 0 or 1 for every point, handling each connected piece of the graph on its own."""
    predicted = np.full(len(labels), labels[known].mean() > 0.5)
    pieces, piece_of = connected_components(weights > 0, directed=False)
    for piece in range(pieces):
        inside = piece_of == piece
        seen = labels[inside & known]
        if len(seen) == 0:
            continue  # no label reaches this piece: keep the most common label
        if seen.min() == seen.max() or known[inside].all():
            predicted[inside] = seen[0]  # only one class to spread; known points are not scored
        else:
            predicted[inside] = method(weights[np.ix_(inside, inside)], labels[inside], known[inside])
    return predicted


def accuracies(graphs, labels, draws):
    """Accuracy on the unlabelled points: {method: array of shape (contexts, label counts)}.

    `draws` maps a label count to the labelled points of every context.
    """
    result = {name: np.empty((len(labels), len(draws))) for name in [*METHODS, "majority"]}
    for i, (weights, truth) in enumerate(zip(graphs, labels, strict=True)):
        for j, chosen in enumerate(draws.values()):
            known = np.zeros(len(truth), dtype=bool)
            known[chosen[i]] = True
            for name, method in METHODS.items():
                result[name][i, j] = (predict(method, weights, truth, known) == truth)[~known].mean()
            result["majority"][i, j] = (truth[~known] == (truth[known].mean() > 0.5)).mean()
    return result


def draw_both_classes(labels, count, rng):
    """Draw labelled points for every context, again and again until both classes are among them."""
    chosen = np.empty((len(labels), count), dtype=int)
    for i, truth in enumerate(labels):
        while True:
            chosen[i] = rng.choice(len(truth), count, replace=False)
            if 0 < truth[chosen[i]].sum() < count:
                break
    return chosen


def compare(first, second):
    """Paired comparison: one row for the mean over label counts, then one row per count."""
    difference = first - second
    rows = [paired_bootstrap(difference.mean(axis=1))]
    per_count = [paired_bootstrap(column) for column in difference.T]
    adjusted = holm([row[3] for row in per_count])
    rows += [(*row[:3], p) for row, p in zip(per_count, adjusted, strict=True)]
    return [[*(round(float(x), 4) for x in row), verdict(row[1], row[2])] for row in rows]


def main():
    args = parse_args(__doc__, bank=None, manifold="cylinder", contexts=1000)
    bank = load_bank(Path(args.bank), args.manifold, args.contexts)
    points, _, _, adjacency, _ = generate(args.manifold, SCRIPT_THRESHOLD[args.manifold], args.contexts, BANK_EPOCH)
    if not torch.equal(points, bank["points"]):
        raise SystemExit("the regenerated contexts differ from the test bank")

    labels, order = bank["labels"].numpy(), bank["order"].numpy()
    geodesic = adjacency.double().numpy() * (1 - np.eye(labels.shape[1]))  # drop the self-links
    graphs = {
        "coordinates": np.stack([coordinate_graph(context) for context in points.double().numpy()]),
        "geodesic": geodesic,
    }
    rng = np.random.default_rng(1)
    settings = {
        "random": {count: order[:, :count] for count in RANDOM_COUNTS},
        "both_classes": {count: draw_both_classes(labels, count, rng) for count in FEW_COUNTS},
    }

    accuracy_rows, comparison_rows, saved = [], [], {}
    for graph, weights in graphs.items():
        connected = np.array([connected_components(w > 0, directed=False)[0] == 1 for w in weights])
        for draw, draws in settings.items():
            result = accuracies(weights, labels, draws)
            saved |= {f"{graph}/{draw}/{name}": values.astype(np.float32) for name, values in result.items()}
            for subset, keep in [("all", np.ones(len(labels), dtype=bool)), ("connected", connected)]:
                for name, values in result.items():
                    for count, column in zip(draws, values[keep].T, strict=True):
                        half_width = 1.96 * column.std(ddof=1) / len(column) ** 0.5
                        accuracy_rows.append(
                            [graph, draw, subset, keep.sum(), name, count, column.mean().round(4), half_width.round(4)]
                        )
                if draw == "both_classes":
                    rows = compare(result["poisson"][keep], result["laplace"][keep])
                    for count, row in zip(["mean", *draws], rows, strict=True):
                        comparison_rows.append([graph, subset, keep.sum(), count, *row])

    write_csv(
        args.out / f"{args.manifold}_accuracy.csv",
        ["graph", "draw", "graphs_used", "contexts", "method", "labelled_points", "accuracy", "ci95_half_width"],
        accuracy_rows,
    )
    write_csv(
        args.out / f"{args.manifold}_poisson_minus_laplace.csv",
        ["graph", "graphs_used", "contexts", "labelled_points", "difference", "ci_low", "ci_high", "p", "poisson_is"],
        comparison_rows,
    )
    np.savez_compressed(args.out / f"{args.manifold}_per_context.npz", **saved)  # for the paired test against E2E


if __name__ == "__main__":
    main()
