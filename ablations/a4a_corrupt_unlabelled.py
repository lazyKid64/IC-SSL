"""A4(a): does the trained model use the unlabelled points of a test context?

A share of the unlabelled points is replaced, and accuracy is measured on the unlabelled points that stay.

  noise   uniform points in the box around the shape: the surface is blurred, and the input looks unfamiliar
  fresh   other points from the same surface: the surface stays visible (control)

If only noise hurts, the model relies on the surface that the unlabelled points show. Label propagation uses them by
construction and RBF logistic regression never sees them, so these two show what "a lot" and "nothing" look like.

Usage: python ablations/a4a_corrupt_unlabelled.py --code external/ICL_Semi --bank results/banks/cylinder.pt \\
           --out results/a4a --prefixes "<prefix of seed 0>,<prefix of seed 1>,<prefix of seed 2>"
"""

import sys
import warnings
from pathlib import Path

import numpy as np
import torch
from a1_label_frequency import classify
from a6_classical_baselines import coordinate_graph, laplace, predict
from stats import holm, paired_bootstrap, verdict

sys.path.append(str(Path(__file__).resolve().parents[1] / "sanity"))
from common import parse_args, unit_rows, write_csv
from evaluate import load_bank, load_model

LABEL_COUNTS = (3, 15, 39)
SHARES = (0.25, 0.5, 0.75)


def replacements(points, rng):
    """Substitute points for every context: uniform noise, and points of another context (all cylinders are equal)."""
    low, high = points.amin(dim=(0, 1)), points.amax(dim=(0, 1))
    noise = low + (high - low) * torch.rand(points.shape, generator=rng)
    return {"noise": noise, "fresh": points.roll(1, dims=0)}


def corrupt(points, order, substitute, count, share):
    """Replace the last `share` of the unlabelled points. Larger shares include the smaller ones."""
    unlabelled = order.shape[1] - count
    chosen = order[:, order.shape[1] - round(share * unlabelled) :]
    index = chosen[:, :, None].expand(-1, -1, points.shape[2])
    return points.scatter(1, index, substitute.gather(1, index))


def scored_positions(count, n_points):
    """Positions in `order` of the unlabelled points that no share replaces, so every share has the same test points."""
    return slice(count, n_points - round(max(SHARES) * (n_points - count)))


@torch.no_grad()
def model_accuracy(model, points, labels, order, count):
    features = unit_rows(torch.cat([model(batch)[1][:, :, -4:] for batch in points.split(100)]))
    position = torch.arange(order.shape[1]).expand_as(order)
    scored = scored_positions(count, order.shape[1])
    predicted = model.icl_tf.train_step(features, labels, order, position[:, :count], position[:, count:])[4]
    truth = labels.gather(1, order[:, scored])
    return (predicted[:, : truth.shape[1]] == truth).double().mean(dim=1).numpy()


def classical_accuracy(name, points, labels, order, count):
    """Accuracy of label propagation or RBF logistic regression on the same test points."""
    scored = scored_positions(count, order.shape[1])
    result = []
    for x, y, chosen in zip(points.double().numpy(), labels.numpy(), order.numpy(), strict=True):
        known = np.zeros(len(y), dtype=bool)
        known[chosen[:count]] = True
        if name == "label_propagation":
            result.append((predict(laplace, coordinate_graph(x), y, known) == y)[chosen[scored]].mean())
        else:
            keep = np.concatenate([chosen[:count], chosen[scored]])
            result.append(classify(x[keep], y[keep], known[keep], kernel=True))
    return np.array(result)


def main():
    warnings.filterwarnings("ignore", module="sklearn")
    args = parse_args(__doc__, bank=None, prefixes=None, contexts=1000)
    bank = load_bank(Path(args.bank), "cylinder", args.contexts)
    points, labels, order = bank["points"], bank["labels"], bank["order"]
    substitutes = replacements(points, torch.Generator().manual_seed(4))
    models = {f"seed{seed}": load_model(prefix) for seed, prefix in enumerate(args.prefixes.split(","))}

    accuracy = {}  # (method, kind, share, count) -> one value per context
    clean = {}
    for name in [*models, "label_propagation", "rbf_lr"]:
        for count in LABEL_COUNTS:

            def score(inputs, name=name, count=count):
                if name in models:
                    return model_accuracy(models[name], inputs, labels, order, count)
                return classical_accuracy(name, inputs, labels, order, count)

            clean[name, count] = score(points)
            for kind, substitute in substitutes.items():
                for share in SHARES:
                    accuracy[name, kind, share, count] = score(corrupt(points, order, substitute, count, share))
        print(name, "done", flush=True)

    rows = [[name, "none", 0, count, values.mean().round(4)] for (name, count), values in clean.items()]
    rows += [[*key, values.mean().round(4)] for key, values in accuracy.items()]
    write_csv(
        args.out / "cylinder_accuracy.csv", ["method", "replaced_by", "share", "labelled_points", "accuracy"], rows
    )

    rows = []
    for name in [*models, "label_propagation", "rbf_lr"]:
        for label, first, second in (
            ("fresh minus noise", "fresh", "noise"),
            ("clean minus noise", None, "noise"),
            ("clean minus fresh", None, "fresh"),
        ):
            differences = np.stack(
                [
                    (accuracy[name, first, 0.75, count] if first else clean[name, count])
                    - accuracy[name, second, 0.75, count]
                    for count in LABEL_COUNTS
                ],
                axis=1,
            )
            results = [paired_bootstrap(differences.mean(axis=1)), *(paired_bootstrap(d) for d in differences.T)]
            p_values = [results[0][3], *holm([result[3] for result in results[1:]])]
            for count, (mean, low, high, _), p in zip(["mean", *LABEL_COUNTS], results, p_values, strict=True):
                rows.append(
                    [name, label, count, *(round(float(x), 4) for x in (mean, low, high, p)), verdict(low, high)]
                )
    header = ["method", "difference_at_share_0.75", "labelled_points", "mean", "ci_low", "ci_high", "p", "verdict"]
    write_csv(args.out / "cylinder_differences.csv", header, rows)


if __name__ == "__main__":
    main()
