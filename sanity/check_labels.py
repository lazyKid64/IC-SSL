"""Sanity check: do the labels belong to the points the graph is built from, and how balanced are they?

For every manifold and label threshold this script generates contexts through the authors' own
generator (the path used by script/run_image.sh), then
  1. recomputes the geodesic-ball labels independently from the returned points and counts how many
     contexts can be explained by a ball around one of their own points, and
  2. reports the share of points in class 1 and the accuracy of always predicting the majority class.

Usage: python sanity/check_labels.py --code external/ICL_Semi --out results/sanity
"""
import argparse
import contextlib
import csv
import io
import os
import sys
import tempfile
import types

import torch

MANIFOLDS = ["sphere", "cylinder", "cone", "torus", "swiss_roll"]
# threshold in the released run_image.sh; threshold in the paper (App. E.1, None = median split)
SCRIPT_THRESHOLD = {"sphere": 1.5, "cylinder": 1.5, "cone": 0.3, "torus": 2.5, "swiss_roll": 0.5}
PAPER_THRESHOLD = {"sphere": torch.pi / 3, "cylinder": 1.0, "cone": 0.5, "torus": 0.5, "swiss_roll": None}


def wrap(a):
    a = a.abs()
    return torch.minimum(a, 2 * torch.pi - a)


def pairwise_geodesic(x, kind):
    """n x n geodesic distances, written from the paper's formulas in the released parametrisation."""
    if kind == "sphere":
        return torch.acos((x @ x.T).clamp(-1, 1))
    if kind == "torus":
        return torch.sqrt(wrap(x[:, None, 0] - x[None, :, 0]) ** 2 + wrap(x[:, None, 1] - x[None, :, 1]) ** 2)
    if kind == "swiss_roll":
        t = x[:, :2].norm(dim=1).sqrt()
        return (t[:, None] - t[None]).abs()
    dtheta = wrap(torch.atan2(x[:, 1], x[:, 0])[:, None] - torch.atan2(x[:, 1], x[:, 0])[None])
    if kind == "cylinder":
        return torch.sqrt(dtheta ** 2 + (x[:, None, 2] - x[None, :, 2]) ** 2)
    s = x[:, :3].norm(dim=1)  # cone: distance from the apex, half-angle from s and z
    sin_a = (x[:, :2].norm(dim=1) / s)
    sq = s[:, None] ** 2 + s[None] ** 2 - 2 * s[:, None] * s[None] * torch.cos(sin_a[:, None] * dtheta)
    return sq.clamp(min=0).sqrt()


def generate(code, kind, threshold, n_contexts, epoch=99999):
    from data.product_manifold import get_or_generate_data_product
    args = types.SimpleNamespace(
        min_cylinder_radius=1.8, max_cylinder_radius=1.8, min_cylinder_height=-1.0, max_cylinder_height=1.0,
        min_cone_angle=0.01, max_cone_angle=0.098175, correct_adj=True, target_ratio=None, prod_threshold=threshold)
    with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()), \
            contextlib.redirect_stderr(io.StringIO()):
        out = get_or_generate_data_product([kind], epoch, n_contexts, 100, 10.0, 6, torch.device("cpu"),
                                           40, 20, 4, tmp, True, args=args)
    return out  # raw, laplacian, labels, adjacency, labeled, context, query, eigenvectors


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--code", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--contexts", type=int, default=200)
    a = p.parse_args()
    sys.path.insert(0, os.path.abspath(a.code))
    torch.set_num_threads(1)
    rows = []
    for kind in MANIFOLDS:
        settings = [("released code (0.5 default)", 0.5), ("run_image.sh value", SCRIPT_THRESHOLD[kind])]
        if PAPER_THRESHOLD[kind] is not None:
            settings.append(("paper App. E.1", PAPER_THRESHOLD[kind]))
        for name, thr in settings:
            raw, _, labels, *_ = generate(a.code, kind, thr, a.contexts)
            matched = 0
            for x, y in zip(raw, labels):
                balls = (pairwise_geodesic(x, kind) < thr).long()
                # allow 1 disagreement for float rounding exactly at the boundary
                matched += int((balls != y[None]).sum(1).min() <= 1)
            pos = labels.float().mean(1)
            majority = torch.maximum(pos, 1 - pos).mean().item()
            rows.append([kind, name, round(thr, 4), a.contexts, matched, round(pos.mean().item(), 4), round(majority, 4)])
            print(rows[-1])
    os.makedirs(a.out, exist_ok=True)
    with open(os.path.join(a.out, "label_check.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["manifold", "setting", "threshold", "contexts", "contexts_matching_a_geodesic_ball",
                    "positive_fraction", "majority_class_accuracy"])
        w.writerows(rows)


if __name__ == "__main__":
    main()
