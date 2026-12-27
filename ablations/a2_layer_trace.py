"""A2: do the features approach the exact eigenvectors pass by pass, as power iteration would?

The eigenvector module applies its 6 layers in 24 passes. After every pass, this measures the angle between the plane
spanned by the 4 features and the one spanned by the exact bottom 4 eigenvectors (0 = same, 90 degrees = at least one
direction is missing entirely). Real power iteration from the same starting features is the reference.

  largest   the largest of the 4 principal angles, the usual distance between two planes (the pre-registered test)
  mean      the mean of the 4 angles, which also shows partial progress

The model scales the features of every point to length 1. The exact eigenvectors are therefore also used in that form
(target "unit_rows"), as a check that this scaling does not decide the result.

Usage: python ablations/a2_layer_trace.py --code external/ICL_Semi --bank results/banks/cylinder.pt \\
           --out results/a2 --prefixes "<prefix of seed 0>,<prefix of seed 1>,<prefix of seed 2>"
"""

import sys
from pathlib import Path
from unittest import mock

import numpy as np
import torch
from scipy.stats import spearmanr
from stats import RESAMPLES

sys.path.append(str(Path(__file__).resolve().parents[1] / "sanity"))
from common import SCRIPT_THRESHOLD, generate, parse_args, unit_rows, write_csv
from evaluate import BANK_EPOCH, load_bank, load_model

K = 4
PASSES = 24


@torch.no_grad()
def features_after_each_pass(model, points):
    """Run the model and return its features at the start and after each pass: PASSES + 1 tensors.

    Every pass calls the attention function once, so recording that function's input needs no change to the model.
    """
    from models import transformer_e

    attention, states = transformer_e.efficient_linear_attention, []

    def record(p, q, k_matrix, state, k):
        states.append(state[:, :, -K:].clone())
        return attention(p, q, k_matrix, state, k)

    with mock.patch.object(transformer_e, "efficient_linear_attention", record):
        final = model(points)[1][:, :, -K:]
    if len(states) != PASSES:
        raise RuntimeError(f"expected {PASSES} passes, saw {len(states)}")
    return [*states, final]


def power_iteration(laplacian, start):
    """Block power iteration on 2I - L, whose largest eigenvectors are the smallest ones of L."""
    matrix = 2 * torch.eye(laplacian.shape[1], dtype=laplacian.dtype) - laplacian
    states = [start]
    for _ in range(PASSES):
        states.append(torch.linalg.qr(matrix @ states[-1]).Q)
    return states


def principal_angles(first, second):
    """The K angles in degrees between the column spaces, smallest first, for every context."""
    first, second = (torch.linalg.qr(basis.double()).Q for basis in (first, second))
    cosines = torch.linalg.svdvals(first.transpose(1, 2) @ second).clamp(max=1)
    return torch.rad2deg(torch.arccos(cosines))


def correlation_with_ci(gap, angle, seed=0):
    """Spearman correlation and its bootstrap 95 % CI over contexts."""
    rng = np.random.default_rng(seed)
    draws = rng.integers(len(gap), size=(RESAMPLES // 5, len(gap)))
    resampled = [spearmanr(gap[draw], angle[draw])[0] for draw in draws]
    return [spearmanr(gap, angle)[0], *np.percentile(resampled, [2.5, 97.5])]


def rule(medians):
    """Share of passes in which the median angle falls, and the last pass's share of the total fall."""
    steps = -np.diff(medians)
    total = medians[0] - medians[-1]
    return (steps > 0).mean(), steps[-1] / total if total > 0 else float("nan")


def main():
    args = parse_args(__doc__, bank=None, prefixes=None, contexts=1000)
    bank = load_bank(Path(args.bank), "cylinder", args.contexts)
    points, laplacian, *_ = generate("cylinder", SCRIPT_THRESHOLD["cylinder"], args.contexts, BANK_EPOCH)
    if not torch.equal(points, bank["points"]):
        raise SystemExit("the regenerated contexts differ from the test bank")
    laplacian = laplacian.double()
    eigenvalues, eigenvectors = torch.linalg.eigh(laplacian)
    exact = eigenvectors[:, :, :K]
    targets = {"exact": exact, "unit_rows": unit_rows(exact)}
    gap = (eigenvalues[:, K] - eigenvalues[:, K - 1]).numpy()
    small_gap, large_gap = gap <= np.quantile(gap, 1 / 3), gap >= np.quantile(gap, 2 / 3)

    traces = {}
    for seed, prefix in enumerate(args.prefixes.split(",")):
        model = load_model(prefix)
        batches = [features_after_each_pass(model, batch) for batch in points.split(100)]
        states = [torch.cat(state) for state in zip(*batches, strict=True)]
        traces[f"seed{seed}"] = states
        traces[f"power_iteration_from_seed{seed}"] = power_iteration(laplacian, states[0].double())

    trace_rows, rule_rows = [], []
    for name, states in traces.items():
        for target, basis in targets.items():
            angles = torch.stack([principal_angles(state, basis) for state in states]).numpy()
            for measure, values in (("largest", angles[:, :, -1]), ("mean", angles.mean(axis=2))):
                for step, column in enumerate(values):
                    medians = [np.median(column[keep]) for keep in (slice(None), small_gap, large_gap)]
                    trace_rows.append([name, target, measure, step, *np.round(medians, 2)])
                falling, last = rule(np.median(values, axis=1))
                correlation = correlation_with_ci(gap, values[-1])
                rule_rows.append([name, target, measure, *np.round([falling, last, *correlation], 3)])
        print(name, "done", flush=True)

    header = ["model", "target", "measure", "pass", "median_angle", "median_small_gap", "median_large_gap"]
    write_csv(args.out / "cylinder_trace.csv", header, trace_rows)
    header = ["model", "target", "measure", "share_of_passes_falling", "last_pass_share_of_fall"]
    write_csv(args.out / "cylinder_rule.csv", [*header, "gap_correlation", "ci_low", "ci_high"], rule_rows)


if __name__ == "__main__":
    main()
