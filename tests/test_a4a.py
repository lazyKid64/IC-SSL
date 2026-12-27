"""Check which points A4(a) replaces and which it scores."""

import sys
from pathlib import Path

import torch

sys.path.append(str(Path(__file__).resolve().parents[1] / "ablations"))
import a4a_corrupt_unlabelled as a4a


def test_only_unscored_unlabelled_points_are_replaced():
    points = torch.zeros(6, 100, 3)
    order = torch.stack([torch.randperm(100) for _ in range(6)])
    for count in a4a.LABEL_COUNTS:
        scored = order[:, a4a.scored_positions(count, 100)]
        previous = torch.zeros(6, 100, dtype=torch.bool)
        for share in a4a.SHARES:
            changed = a4a.corrupt(points, order, points + 1, count, share)[:, :, 0] == 1
            assert (changed.sum(dim=1) == round(share * (100 - count))).all()
            assert not changed.gather(1, order[:, :count]).any()
            assert not changed.gather(1, scored).any()
            assert (changed | previous).equal(changed)  # nested
            previous = changed


def test_replacements_lie_in_the_box_or_on_the_shape():
    points = torch.rand(5, 100, 3)
    made = a4a.replacements(points, torch.Generator().manual_seed(0))
    assert made["noise"].amin() >= points.amin() and made["noise"].amax() <= points.amax()
    assert torch.equal(made["fresh"][1], points[0])
