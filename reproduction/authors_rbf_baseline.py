"""Score the authors' own RBF classifier (utils/training.py, default settings) on raw cylinder points.

It is a check on fig4a.py: our RBF logistic regression scores far above the paper's Orig+RBF-LR curve.
The authors' function reports the better of its predictions and their inverse, judged on the test labels, which
flatters it when labels are few.

Usage: python reproduction/authors_rbf_baseline.py --code external/ICL_Semi --bank results/banks/cylinder.pt \\
           --out results/fig4a/authors_rbf_baseline.csv
"""

import sys
from pathlib import Path

import numpy as np
import torch

sys.path.append(str(Path(__file__).resolve().parents[1] / "sanity"))
from common import parse_args, write_csv
from evaluate import load_bank

LABEL_COUNTS = (3, 15, 39)


def main():
    args = parse_args(__doc__, bank=None, contexts=300)
    from utils.training import train_rkhs_classifier

    bank = load_bank(Path(args.bank), "cylinder", 1000)
    rows = []
    for count in LABEL_COUNTS:
        reported = []
        for points, labels, order in zip(bank["points"], bank["labels"].float(), bank["order"], strict=True):
            known, hidden = order[:count], order[count:]
            data = points[known].float(), labels[known], points[hidden].float(), labels[hidden]
            reported.append(train_rkhs_classifier(*data, device="cpu"))
            if len(reported) == args.contexts:
                break
        rows.append([count, len(reported), round(float(np.mean(reported)), 4)])
        print(*rows[-1])
    write_csv(args.out, ["labelled_points", "contexts", "accuracy_as_reported_by_authors_function"], rows)


if __name__ == "__main__":
    torch.set_num_threads(1)
    main()
