"""Score a checkpoint on a fixed bank of unseen contexts, for 3 to 39 labelled points out of 100.

Modes:
  e2e       raw coordinates through the whole Transformer
  eig       the ICL head on the exact bottom-4 Laplacian eigenvectors
  majority  predict the more common class among the labelled points (no checkpoint used)

Accuracies per context are saved next to --out as .npy, for paired comparisons.
With --transforms 1, every context is randomly scaled, rotated and shifted first (paper, App. D).
--prefix is the checkpoint path without the _lap.pth, _pe.pth and _icl.pth endings.

Usage: python sanity/evaluate.py --code external/ICL_Semi --bank results/banks/cylinder.pt \\
           --mode e2e --prefix <prefix> --out results/sanity/e2e.csv
"""

from pathlib import Path

import numpy as np
import torch
from common import SCRIPT_THRESHOLD, build_model, generate, parse_args, unit_rows, write_csv

LABEL_COUNTS = range(3, 40, 3)
BANK_EPOCH = 200_000  # training uses epochs below 5,000 and the authors' validation uses 99,999


def load_bank(path, kind, n_contexts):
    """Load the test contexts, or create them. The first m points of each `order` row are the labelled ones."""
    if path.exists():
        return torch.load(path, weights_only=True)
    points, _, labels, _, eigenvectors = generate(kind, SCRIPT_THRESHOLD[kind], n_contexts, BANK_EPOCH)
    rng = torch.Generator().manual_seed(0)
    order = torch.stack([torch.randperm(points.shape[1], generator=rng) for _ in range(n_contexts)])
    bank = {"points": points, "labels": labels, "eigenvectors": eigenvectors, "order": order}
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(bank, path)
    return bank


def load_model(prefix):
    """Load a checkpoint on the CPU, whichever device it was trained on."""
    model = build_model()
    for name, module in [("lap", model.lap_model), ("pe", model.pe_model), ("icl", model.icl_tf)]:
        saved = torch.load(f"{prefix}_{name}.pth", map_location="cpu", weights_only=False)
        module.load_state_dict(saved.state_dict())
    return model.eval()


def majority_predictions(labels, order, m):
    share = labels.gather(1, order[:, :m]).float().mean(dim=1, keepdim=True)
    return (share > 0.5).long()


@torch.no_grad()
def main():
    args = parse_args(__doc__, bank=None, mode=None, prefix="", manifold="cylinder", contexts=1000, transforms=0)
    if args.mode not in ("e2e", "eig", "majority"):
        raise SystemExit(f"unknown mode: {args.mode}")
    bank = load_bank(Path(args.bank), args.manifold, args.contexts)
    if args.transforms:
        from data.transforms import random_transforms

        bank["points"] = random_transforms(bank["points"], BANK_EPOCH)
    labels, order = bank["labels"], bank["order"]
    position = torch.arange(labels.shape[1]).expand_as(labels)

    if args.mode != "majority":
        model = load_model(args.prefix)
        if args.mode == "eig":
            features = bank["eigenvectors"]
        else:
            features = torch.cat([model(batch)[1][:, :, -4:] for batch in bank["points"].split(100)])
        features = unit_rows(features)

    rows, per_context = [], []
    for m in LABEL_COUNTS:
        truth = labels.gather(1, order[:, m:])
        if args.mode == "majority":
            predicted = majority_predictions(labels, order, m)
        else:
            predicted = model.icl_tf.train_step(features, labels, order, position[:, :m], position[:, m:])[4]
        accuracy = (predicted == truth).float().mean(dim=1)
        per_context.append(accuracy.numpy())
        half_width = 1.96 * accuracy.std().item() / len(accuracy) ** 0.5
        rows.append([args.mode, m, round(accuracy.mean().item(), 4), round(half_width, 4)])
        print(*rows[-1], sep="  ")
    write_csv(args.out, ["model", "labelled_points", "accuracy", "ci95_half_width"], rows)
    np.save(args.out.with_suffix(".npy"), np.stack(per_context, axis=1))


if __name__ == "__main__":
    main()
