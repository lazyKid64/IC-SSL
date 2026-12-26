"""Score saved checkpoints on one fixed bank of unseen contexts.

For each number of labelled points, the remaining points of every context are predicted.
  E2E      raw coordinates through the whole Transformer
  Eig+ICL  the ICL head on the exact bottom-4 Laplacian eigenvectors
  Majority always predict the more common class among the labelled points

Usage: python sanity/evaluate.py --code external/ICL_Semi --prefix <checkpoint prefix> --mode e2e \
           --bank results/banks/cylinder.pt --out results/sanity/e2e.csv
"""
import argparse
import csv
import os
import sys

import torch

from check_labels import SCRIPT_THRESHOLD, generate

LABEL_COUNTS = list(range(3, 40, 3))


def load_bank(path, code, kind, threshold, n_contexts):
    """Contexts plus one random point order each: the first m points of the order are the labelled ones."""
    if os.path.exists(path):
        return torch.load(path)
    # epoch 200000 is never used in training (epochs 0-5000) or in the authors' validation (99999)
    raw, _, y, *_, ev = generate(code, kind, threshold, n_contexts, epoch=200000)
    g = torch.Generator().manual_seed(0)
    order = torch.stack([torch.randperm(raw.shape[1], generator=g) for _ in range(n_contexts)])
    bank = {"raw": raw, "y": y, "ev": ev, "order": order, "kind": kind, "threshold": threshold}
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    torch.save(bank, path)
    return bank


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--code", required=True)
    p.add_argument("--prefix", help="checkpoint path without _lap.pth/_pe.pth/_icl.pth")
    p.add_argument("--mode", choices=["e2e", "eig", "majority"], required=True)
    p.add_argument("--manifold", default="cylinder")
    p.add_argument("--bank", required=True)
    p.add_argument("--contexts", type=int, default=1000)
    p.add_argument("--out", required=True)
    a = p.parse_args()
    sys.path.insert(0, os.path.abspath(a.code))
    bank = load_bank(a.bank, a.code, a.manifold, SCRIPT_THRESHOLD[a.manifold], a.contexts)
    raw, y, order = bank["raw"], bank["y"], bank["order"]
    B, n = y.shape

    if a.mode != "majority":
        from models.joint_model_image_modified import EndToEndLapPEICLTransformer
        net = EndToEndLapPEICLTransformer(raw_dim=raw.shape[-1], icl_type=2, use_ff=True, kernel="rbf")
        net.lap_model = torch.load(a.prefix + "_lap.pth", weights_only=False)
        net.pe_model = torch.load(a.prefix + "_pe.pth", weights_only=False)
        net.icl_tf = torch.load(a.prefix + "_icl.pth", weights_only=False)
        net.eval()
        with torch.no_grad():
            if a.mode == "eig":
                feats = bank["ev"]
            else:
                feats = torch.cat([net(x)[1][:, :, -4:] for x in raw.split(100)])
        feats = feats / (feats.norm(dim=2, keepdim=True) + 1e-8)

    rows = []
    for m in LABEL_COUNTS:
        truth = y.gather(1, order[:, m:])
        if a.mode == "majority":
            pred = (y.gather(1, order[:, :m]).float().mean(1, keepdim=True) > 0.5).long().expand_as(truth)
        else:
            ctx = torch.arange(m).expand(B, m)
            qry = torch.arange(m, n).expand(B, n - m)
            with torch.no_grad():
                pred = net.icl_tf.train_step(feats, y, order, ctx, qry)[4]
        acc = (pred == truth).float().mean(1)
        rows.append([a.mode, m, round(acc.mean().item(), 4), round(1.96 * acc.std().item() / B ** 0.5, 4)])
        print(rows[-1])
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    with open(a.out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["model", "labelled_points", "accuracy", "ci95_half_width"])
        w.writerows(rows)


if __name__ == "__main__":
    main()
