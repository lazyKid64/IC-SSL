"""Check that labels belong to the points the graph is built from, and how balanced they are.

Recomputes the geodesic-ball labels from the returned points, and reports the share of class 1
and the accuracy of always predicting the larger class.

Usage: python sanity/check_labels.py --code external/ICL_Semi --out results/sanity
"""

import torch
from common import MANIFOLDS, SCRIPT_THRESHOLD, generate, parse_args, write_csv

# Paper, App. E.1. The Swiss roll uses a median split there, so it has no threshold.
PAPER_THRESHOLD = {"sphere": torch.pi / 3, "cylinder": 1.0, "cone": 0.5, "torus": 0.5}
CODE_DEFAULT = 0.5


def pairwise(values):
    return (values[:, None] - values[None]).abs()


def angle_gap(angles):
    gap = pairwise(angles)
    return torch.minimum(gap, 2 * torch.pi - gap)


def geodesic_distances(points, kind):
    """All pairwise geodesic distances within one context."""
    x, y, z = points[:, 0], points[:, 1], points[:, 2]
    if kind == "sphere":
        return torch.acos((points @ points.T).clamp(-1, 1))
    if kind == "torus":  # x and y are the two angles
        return torch.hypot(angle_gap(x), angle_gap(y))
    if kind == "swiss_roll":  # the code measures distance in t, where radius = t^2
        return pairwise(torch.hypot(x, y).sqrt())

    theta = angle_gap(torch.atan2(y, x))
    if kind == "cylinder":  # the code uses radius 1 here, although the points have radius 1.8
        return torch.hypot(theta, pairwise(z))

    s = points[:, :3].norm(dim=1)  # cone: distance from the apex
    sin_alpha = torch.hypot(x, y) / s
    squared = s[:, None] ** 2 + s[None] ** 2 - 2 * s[:, None] * s[None] * torch.cos(sin_alpha[:, None] * theta)
    return squared.clamp(min=0).sqrt()


def is_geodesic_ball(points, labels, kind, threshold):
    """True if a ball around one of the points gives these labels (one boundary rounding error allowed)."""
    balls = (geodesic_distances(points, kind) < threshold).long()
    return (balls != labels).sum(dim=1).min().item() <= 1


def main():
    args = parse_args(__doc__, contexts=200)
    torch.set_num_threads(1)
    rows = []
    for kind in MANIFOLDS:
        settings = {"released code (0.5 default)": CODE_DEFAULT, "run_image.sh value": SCRIPT_THRESHOLD[kind]}
        if kind in PAPER_THRESHOLD:
            settings["paper App. E.1"] = PAPER_THRESHOLD[kind]
        for name, threshold in settings.items():
            points, _, labels, _, _ = generate(kind, threshold, args.contexts)
            matching = sum(is_geodesic_ball(p, y, kind, threshold) for p, y in zip(points, labels, strict=True))
            positive = labels.float().mean(dim=1)
            majority = torch.maximum(positive, 1 - positive)
            rows.append(
                [
                    kind,
                    name,
                    round(threshold, 4),
                    args.contexts,
                    matching,
                    round(positive.mean().item(), 4),
                    round(majority.mean().item(), 4),
                ]
            )
            print(*rows[-1], sep="  ")
    header = [
        "manifold",
        "setting",
        "threshold",
        "contexts",
        "contexts_matching_a_geodesic_ball",
        "positive_fraction",
        "majority_class_accuracy",
    ]
    write_csv(args.out / "label_check.csv", header, rows)


if __name__ == "__main__":
    main()
