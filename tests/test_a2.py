"""Check the A2 measurements on graphs where the answer is known."""

import sys
from pathlib import Path

import numpy as np
import torch

sys.path.append(str(Path(__file__).resolve().parents[1] / "ablations"))
import a2_layer_trace as a2


def test_principal_angles():
    identity = torch.eye(8, dtype=torch.double)[None]
    turned = identity[:, :, :4].clone()
    angle = np.radians(30)
    turned[0, 3, 3], turned[0, 4, 3] = np.cos(angle), np.sin(angle)
    assert np.allclose(a2.principal_angles(identity[:, :, :4], turned)[0], [0, 0, 0, 30], atol=1e-4)
    mixed = turned @ torch.randn(4, 4, dtype=torch.double)  # another basis of the same plane
    assert np.allclose(a2.principal_angles(identity[:, :, :4], mixed)[0], [0, 0, 0, 30], atol=1e-4)


def test_power_iteration_finds_the_smallest_eigenvectors():
    basis = torch.linalg.qr(torch.randn(1, 20, 20, dtype=torch.double)).Q
    values = torch.tensor([0.0, 0.1, 0.2, 0.3] + [1.5] * 16, dtype=torch.double)
    states = a2.power_iteration(basis @ torch.diag(values) @ basis.mT, torch.randn(1, 20, 4, dtype=torch.double))
    assert len(states) == a2.PASSES + 1
    assert a2.principal_angles(states[-1], basis[:, :, :4]).max() < 0.1


def test_rule():
    assert a2.rule(np.array([90, 60, 30, 0])) == (1.0, 1 / 3)
    falling, last = a2.rule(np.array([90, 90, 90, 0]))
    assert falling == 1 / 3 and last == 1.0
