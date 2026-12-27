"""A6, second half: is the trained Transformer better than label propagation on the same contexts?

Reads the per-context accuracies written by a6_classical_baselines.py and by sanity/evaluate.py (one .npy per seed).
Both use the same contexts and the same labelled points, so accuracies are compared context by context.

Usage: python ablations/a6_against_transformer.py results/a6/cylinder_per_context.npz <out.csv> <e2e.npy> [...]
"""

import sys
from pathlib import Path

import numpy as np
from a6_classical_baselines import LABEL_COUNTS, RANDOM_COUNTS, compare, write_csv

MARGIN = 0.03  # label propagation "matches" if the Transformer's lead is surely below this (PREREGISTRATION.md)


def main():
    classical, out, *transformers = map(Path, sys.argv[1:])
    label_propagation = np.load(classical)["coordinates/random/laplace"]
    label_propagation = label_propagation[:, [RANDOM_COUNTS.index(count) for count in LABEL_COUNTS]]
    rows = []
    for path in transformers:
        for count, row in zip(["mean", *LABEL_COUNTS], compare(np.load(path), label_propagation), strict=True):
            rows.append([path.parent.name, count, *row, row[2] < MARGIN])
    header = ["model", "labelled_points", "difference", "ci_low", "ci_high", "p", "transformer_is"]
    write_csv(out, [*header, "label_propagation_matches_or_beats"], rows)


if __name__ == "__main__":
    main()
