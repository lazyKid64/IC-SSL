"""Count registered parameters and those that receive a gradient from the classification loss.

Many gradients are zero at initialisation only because the value matrices start at zero, so all
parameters are first moved by small noise. Whatever still has a zero gradient is unused.

Usage: python sanity/count_params.py --code external/ICL_Semi --out results/sanity
"""

import torch
from common import build_model, parse_args, unit_rows, write_csv

PAPER_TABLE_7 = {"lap_model": 2592, "pe_model": 7684, "icl_tf": 576}
N_CONTEXTS, N_POINTS, N_LABELLED = 16, 100, 20


def main():
    args = parse_args(__doc__)
    torch.manual_seed(0)
    model = build_model()
    with torch.no_grad():
        for p in model.parameters():
            p.add_(0.01 * torch.randn_like(p))

    points = torch.randn(N_CONTEXTS, N_POINTS, 3)
    labels = torch.randint(0, 2, (N_CONTEXTS, N_POINTS))
    order = torch.stack([torch.randperm(N_POINTS) for _ in range(N_CONTEXTS)])
    position = torch.arange(N_POINTS).expand(N_CONTEXTS, -1)
    features = unit_rows(model(points)[1][:, :, -4:])
    query_loss = model.icl_tf.train_step(features, labels, order, position[:, :N_LABELLED], position[:, N_LABELLED:])[2]
    query_loss.backward()

    rows = []
    for name, reported in PAPER_TABLE_7.items():
        parameters = list(getattr(model, name).parameters())
        registered = sum(p.numel() for p in parameters)
        used = sum(p.grad.count_nonzero().item() for p in parameters if p.grad is not None)
        rows.append([name, reported, registered, used])
    rows.append(["total", *(sum(column) for column in list(zip(*rows, strict=True))[1:])])
    for row in rows:
        print(*row, sep="  ")
    write_csv(args.out / "param_count.csv", ["module", "paper_table_7", "registered", "receive_gradient"], rows)


if __name__ == "__main__":
    main()
