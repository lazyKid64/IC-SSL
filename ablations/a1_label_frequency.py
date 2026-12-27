"""A1: does the model keep only the bottom 4 Laplacian eigenvectors?

Every context is relabelled by the sign of its j-th exact eigenvector. Eigenvector 1 is trivial, and higher j means a
pattern that changes faster along the surface. If the features hold only the first 4 eigenvectors, a linear
classifier on them does well up to j = 4 and drops sharply at j = 5.

  <model>          linear classifier on the trained model's features (the test)
  <model>_head     the model's own RBF classification head on the same features
  exact4_linear    linear classifier on the exact 4 eigenvectors: a sharp drop by construction
  exact4_rbf       RBF classifier on the same: can build pattern 5 out of the first four
  exact16_linear   linear classifier on 16 eigenvectors: no drop by construction
  raw_rbf          RBF classifier on the raw coordinates

Usage: python ablations/a1_label_frequency.py --code external/ICL_Semi --bank results/banks/cylinder.pt \\
           --out results/a1 --prefixes "<prefix of seed 0>,<prefix of seed 1>,<prefix of seed 2>"
"""

import sys
import warnings
from pathlib import Path

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from stats import paired_bootstrap, verdict

sys.path.append(str(Path(__file__).resolve().parents[1] / "sanity"))
from common import SCRIPT_THRESHOLD, generate, parse_args, unit_rows, write_csv
from evaluate import BANK_EPOCH, load_bank, load_model

PATTERNS = range(2, 16)  # j
LABELLED = 39
PENALTY = 10.0  # C of the logistic regression, the same for every curve
GAMMA = 1.0  # RBF width, the authors' default


def rbf(points, centres):
    return np.exp(-GAMMA * ((points[:, None] - centres[None]) ** 2).sum(axis=2))


def classify(features, labels, known, kernel=False):
    """Fit logistic regression on the labelled points of one context and return its accuracy on the others."""
    if labels[known].min() == labels[known].max():
        return (labels[~known] == labels[known][0]).mean()
    if kernel:
        features = rbf(features, features[known])
    model = LogisticRegression(C=PENALTY, max_iter=1000).fit(features[known], labels[known])
    return model.score(features[~known], labels[~known])


def curve(features, patterns, known, kernel=False):
    """Accuracy for every context (rows) and pattern (columns)."""
    return np.array(
        [
            [classify(x, labels, chosen, kernel) for labels in per_context.T]
            for x, per_context, chosen in zip(features, patterns, known, strict=True)
        ]
    )


@torch.no_grad()
def head_curve(model, features, patterns, order):
    """Accuracy of the model's own classification head."""
    position = torch.arange(order.shape[1]).expand_as(order)
    columns = []
    for labels in torch.from_numpy(patterns).long().unbind(dim=2):
        predicted = model.icl_tf.train_step(features, labels, order, position[:, :LABELLED], position[:, LABELLED:])[4]
        columns.append((predicted == labels.gather(1, order[:, LABELLED:])).double().mean(dim=1).numpy())
    return np.stack(columns, axis=1)


def drop_rows(curves):
    """The fall from j = 4 to j = 5, on its own and minus the same fall for exact4_linear."""
    first, second = PATTERNS.index(4), PATTERNS.index(5)
    drops = {name: values[:, first] - values[:, second] for name, values in curves.items()}
    rows = []
    for name, drop in drops.items():
        for label, difference in (("drop", drop), ("drop minus exact4_linear", drop - drops["exact4_linear"])):
            mean, low, high, p = paired_bootstrap(difference)
            rows.append([name, label, *(round(float(x), 4) for x in (mean, low, high, p)), verdict(low, high)])
    return rows


def main():
    args = parse_args(__doc__, bank=None, prefixes=None, manifold="cylinder", contexts=1000)
    bank = load_bank(Path(args.bank), args.manifold, args.contexts)
    points, laplacian, *_ = generate(args.manifold, SCRIPT_THRESHOLD[args.manifold], args.contexts, BANK_EPOCH)
    if not torch.equal(points, bank["points"]):
        raise SystemExit("the regenerated contexts differ from the test bank")

    order = bank["order"]
    known = np.zeros(order.shape, dtype=bool)
    np.put_along_axis(known, order[:, :LABELLED].numpy(), True, axis=1)
    eigenvectors = torch.linalg.eigh(laplacian.double()).eigenvectors
    patterns = (eigenvectors[:, :, [j - 1 for j in PATTERNS]] > 0).numpy().astype(int)

    warnings.filterwarnings("ignore", module="sklearn")
    exact4, exact16 = (unit_rows(eigenvectors[:, :, :k]).numpy() for k in (4, 16))
    curves = {
        "exact4_linear": curve(exact4, patterns, known),
        "exact4_rbf": curve(exact4, patterns, known, kernel=True),
        "exact16_linear": curve(exact16, patterns, known),
        "raw_rbf": curve(points.double().numpy(), patterns, known, kernel=True),
    }
    for seed, prefix in enumerate(args.prefixes.split(",")):
        model = load_model(prefix)
        with torch.no_grad():
            features = unit_rows(torch.cat([model(batch)[1][:, :, -4:] for batch in points.split(100)]))
        curves[f"seed{seed}"] = curve(features.double().numpy(), patterns, known)
        curves[f"seed{seed}_head"] = head_curve(model, features, patterns, order)

    rows = [
        [name, j, round(column.mean(), 4), round(1.96 * column.std(ddof=1) / len(column) ** 0.5, 4)]
        for name, values in curves.items()
        for j, column in zip(PATTERNS, values.T, strict=True)
    ]
    write_csv(args.out / f"{args.manifold}_accuracy.csv", ["classifier", "j", "accuracy", "ci95_half_width"], rows)
    header = ["classifier", "quantity", "mean", "ci_low", "ci_high", "p", "compared_with_zero"]
    write_csv(args.out / f"{args.manifold}_drop.csv", header, drop_rows(curves))


if __name__ == "__main__":
    main()
