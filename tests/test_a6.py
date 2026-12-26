"""Check the classical methods on small toy graphs. Run with: python -m pytest tests"""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.append(str(Path(__file__).resolve().parents[1] / "ablations"))
import a6_classical_baselines as a6
from stats import holm, paired_bootstrap, verdict

SPREADERS = list(a6.METHODS.values())


def two_moons(n=60, seed=0):
    from sklearn.datasets import make_moons

    points, labels = make_moons(n, noise=0.05, random_state=seed)
    return a6.coordinate_graph(points), labels


def mark(n, chosen):
    known = np.zeros(n, dtype=bool)
    known[chosen] = True
    return known


@pytest.mark.parametrize("method", SPREADERS)
def test_chain_is_cut_in_the_middle(method):
    chain = np.eye(10, k=1) + np.eye(10, k=-1)
    labels = np.repeat([0, 1], 5)
    assert (a6.predict(method, chain, labels, mark(10, [0, 9])) == labels).all()


@pytest.mark.parametrize("method", SPREADERS)
def test_one_seen_class_and_unreached_pieces(method):
    pair = np.array([[0.0, 1.0], [1.0, 0.0]])
    weights = np.kron(np.eye(3), pair)  # three separate pairs
    labels = np.array([1, 1, 0, 0, 1, 1])
    assert a6.predict(method, weights, labels, mark(6, [0])).all()  # one label: everything gets that class
    predicted = a6.predict(method, weights, labels, mark(6, [0, 1, 2]))
    assert predicted.tolist() == [True, True, False, False, True, True]  # last pair: most common label


def test_laplace_is_the_limit_of_label_propagation():
    weights, labels = two_moons()
    known = mark(60, [0, 1, 2, 3, 4])
    score = np.where(known, labels, 0.5)
    for _ in range(20_000):
        score = np.where(known, labels, weights @ score / weights.sum(axis=1))
    assert (a6.laplace(weights, labels, known) == (score > 0.5))[~known].all()


def test_spreading_matches_scikit_learn():
    from sklearn.semi_supervised import LabelSpreading

    points = np.random.default_rng(0).normal(size=(40, 2))
    labels = (points[:, 0] > 0).astype(int)
    known = mark(40, range(6))
    weights = np.exp(-((points[:, None] - points[None]) ** 2).sum(axis=2))
    np.fill_diagonal(weights, 0)
    model = LabelSpreading(kernel=lambda a, b: weights, alpha=a6.ALPHA, max_iter=100_000, tol=1e-12)
    model.fit(points, np.where(known, labels, -1))
    assert (a6.spreading(weights, labels, known) == model.transduction_)[~known].all()


@pytest.mark.parametrize("seed", range(5))
def test_poisson_matches_graphlearning(seed):
    graphlearning = pytest.importorskip("graphlearning")
    weights, labels = two_moons(seed=seed)
    chosen = np.array([np.flatnonzero(labels == 0)[0], *np.flatnonzero(labels == 1)[:2]])
    reference = graphlearning.ssl.poisson(weights, solver="conjugate_gradient")
    expected = reference.fit_predict(chosen, labels[chosen])
    assert (a6.predict(a6.poisson, weights, labels, mark(60, chosen)) == expected).all()


def test_both_classes_are_drawn():
    labels = np.tile([1] + [0] * 19, (30, 1))
    chosen = a6.draw_both_classes(labels, 2, np.random.default_rng(0))
    assert (np.take_along_axis(labels, chosen, axis=1).sum(axis=1) == 1).all()


def test_statistics():
    assert holm([0.01, 0.04, 0.03]).round(3).tolist() == [0.03, 0.06, 0.06]
    mean, low, high, p = paired_bootstrap(np.random.default_rng(0).normal(0.1, 0.1, 400))
    assert low < 0.1 < high and low < mean < high and p < 0.01
    assert [verdict(-0.01, 0.02), verdict(0.01, 0.05), verdict(-0.05, -0.01), verdict(-0.05, 0.05)] == [
        "same",
        "higher",
        "lower",
        "inconclusive",
    ]


@pytest.mark.parametrize("method", SPREADERS)
def test_hidden_labels_are_never_used(method):
    weights, labels = two_moons()
    known = mark(60, range(8))
    other = np.where(known, labels, 1 - labels)
    assert (a6.predict(method, weights, labels, known) == a6.predict(method, weights, other, known)).all()
