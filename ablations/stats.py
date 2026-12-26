"""Statistics shared by all ablations, as fixed in PREREGISTRATION.md."""

import numpy as np

RESAMPLES = 10_000


def paired_bootstrap(differences, seed=0):
    """Mean of per-context differences, its 95 % CI and a two-sided p-value against zero."""
    differences = np.asarray(differences)
    n = len(differences)
    rng = np.random.default_rng(seed)
    means = np.array([differences[rng.integers(n, size=n)].mean() for _ in range(RESAMPLES)])
    low, high = np.percentile(means, [2.5, 97.5])
    tail = min((means <= 0).mean(), (means >= 0).mean())
    return differences.mean(), low, high, min(1.0, max(2 * tail, 1 / RESAMPLES))


def holm(p_values):
    """Holm-adjusted p-values, in the original order."""
    p_values = np.asarray(p_values)
    order = np.argsort(p_values)
    steps = p_values[order] * np.arange(len(p_values), 0, -1)
    adjusted = np.empty(len(p_values))
    adjusted[order] = np.minimum(np.maximum.accumulate(steps), 1)
    return adjusted


def verdict(low, high, margin=0.03):
    """'same' if the CI lies within the margin, else the sign of the difference, else 'inconclusive'."""
    if -margin < low and high < margin:
        return "same"
    if low > 0:
        return "higher"
    if high < 0:
        return "lower"
    return "inconclusive"
