"""Follow-up to A1 (exploratory, not pre-registered): which positions on the cylinder can be read off the features?

For every context, fits a linear map from the 4 features to the coordinates and reports R^2 (1 = fully readable;
4 random features give about 0.04 on 100 points).

Usage: python ablations/a1_what_features_hold.py --code external/ICL_Semi --bank results/banks/cylinder.pt \\
           --out results/a1/cylinder_readable_position.csv --prefixes "<prefix of seed 0>,..."
"""

import sys
from pathlib import Path

import numpy as np
import torch

sys.path.append(str(Path(__file__).resolve().parents[1] / "sanity"))
from common import parse_args, unit_rows, write_csv
from evaluate import load_bank, load_model

AROUND, HEIGHT = [0, 1], [2]  # columns of the raw coordinates


def r_squared(features, target):
    """Average R^2 of a linear fit, over contexts and target columns."""
    scores = []
    for x, y in zip(features, target, strict=True):
        x = np.column_stack([x, np.ones(len(x))])
        residual = y - x @ np.linalg.lstsq(x, y, rcond=None)[0]
        scores.append(1 - (residual**2).sum() / ((y - y.mean(axis=0)) ** 2).sum())
    return float(np.mean(scores))


@torch.no_grad()
def main():
    args = parse_args(__doc__, bank=None, prefixes=None)
    bank = load_bank(Path(args.bank), "cylinder", 1000)
    features = {"exact4": bank["eigenvectors"]}
    for seed, prefix in enumerate(args.prefixes.split(",")):
        model = load_model(prefix)
        features[f"seed{seed}"] = torch.cat([model(batch)[1][:, :, -4:] for batch in bank["points"].split(100)])
    points = bank["points"].double().numpy()
    rows = []
    for name, values in features.items():
        values = unit_rows(values.double()).numpy()
        rows.append([name, *(round(r_squared(values, points[:, :, columns]), 3) for columns in (AROUND, HEIGHT))])
        print(*rows[-1])
    write_csv(args.out, ["features", "r2_around", "r2_height"], rows)


if __name__ == "__main__":
    main()
