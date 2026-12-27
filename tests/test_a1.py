"""Check A1 on a ring, whose eigenvectors are known: 1, cos t, sin t, cos 2t, sin 2t, ..."""

import sys
from pathlib import Path

import numpy as np

sys.path.append(str(Path(__file__).resolve().parents[1] / "ablations"))
import a1_label_frequency as a1

ANGLE = np.sort(np.random.default_rng(0).uniform(0, 2 * np.pi, 100)) + 0.3
WAVES = np.stack([np.ones(100), np.cos(ANGLE), np.sin(ANGLE), np.cos(2 * ANGLE), np.sin(2 * ANGLE)], axis=1)
KNOWN = np.random.default_rng(1).permutation(100) < a1.LABELLED


def accuracy(j, kernel=False):
    return a1.classify(WAVES[:, :4], (WAVES[:, j - 1] > 0).astype(int), KNOWN, kernel)


def test_linear_classifier_drops_after_pattern_4():
    assert min(accuracy(2), accuracy(3), accuracy(4)) > 0.9
    assert accuracy(5) < 0.7


def test_rbf_classifier_hides_the_drop():
    assert accuracy(5, kernel=True) > 0.85


def test_one_class_among_the_labelled_points():
    labels = np.where(KNOWN, 1, 0)
    assert a1.classify(WAVES, labels, KNOWN) == 0


def test_drop_is_measured_from_4_to_5():
    values = np.zeros((50, len(a1.PATTERNS)))
    values[:, :3] = 0.9  # j = 2, 3, 4
    values[:, 3:] = 0.5
    rows = a1.drop_rows({"exact4_linear": values, "flat": np.full_like(values, 0.7)})
    assert [rows[0][2], rows[0][-1]] == [0.4, "higher"]
    assert [rows[2][2], rows[2][-1]] == [0.0, "same"]
    assert [rows[3][2], rows[3][-1]] == [-0.4, "lower"]
