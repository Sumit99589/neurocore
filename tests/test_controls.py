import json

import numpy as np
import pytest

from neurocore.evaluation.bigram import Bigram
from neurocore.evaluation.controls import ALPHAS, DISCOUNTS, fit_controls


def test_training_only_counts_and_frozen_selection():
    train = np.array([0, 1, 0, 2, 0, 1], dtype=np.uint16)
    validation = np.array([1, 0, 3, 2, 0, 1])
    controls = fit_controls(train, validation, 4)
    selection = controls.selection
    assert selection["training_targets"] == 5
    assert selection["validation_targets"] == 5
    assert selection["observed_pairs"] == 4
    assert json.loads(json.dumps(selection, allow_nan=False)) == selection
    for name, param, grid in (
        ("bigram", "alpha", (0.1,)),
        ("tuned_bigram", "alpha", ALPHAS),
        ("discount_bigram", "discount", DISCOUNTS),
    ):
        row = selection[name]
        assert [candidate[param] for candidate in row["grid"]] == list(grid)
        best = min(row["grid"], key=lambda r: (r["loss"], r[param]))
        assert row[param] == best[param]
        assert controls.nll(validation)[name].mean() == pytest.approx(best["loss"])
        if param == "alpha":
            for candidate in row["grid"]:
                model = Bigram(train, 4, candidate[param])
                true_loss = model.score(validation, 0)["loss"]
                assert candidate["loss"] == pytest.approx(true_loss)

    test = np.array([0, 1, 3, 3, 0, 1])
    original = controls.nll(test)
    selection["tuned_bigram"]["alpha"] = 5
    assert controls.selection != selection
    for name, losses in controls.nll(test).items():
        np.testing.assert_array_equal(losses, original[name])
        assert losses.shape == (5,) and losses.dtype == np.float64
        assert np.isfinite(losses).all()


def test_discounted_continuations_and_normalization():
    # 0 -> 1 twice, 0 -> 2 once. Token 0 follows two distinct histories.
    controls = fit_controls([0, 1, 0, 1, 0, 2, 0], [0, 1, 2, 3], 4)
    discount = controls.selection["discount_bigram"]["discount"]
    continuation = np.array([2.01, 1.01, 1.01, 0.01]) / 4.04
    for prev in range(4):
        scores = [controls.nll([prev, nxt]) for nxt in range(4)]
        for name in scores[0]:
            probs = np.exp([-s[name][0] for s in scores])
            assert (probs > 0).all() and probs.sum() == pytest.approx(1)
            if name == "discount_bigram":
                if prev == 3:
                    np.testing.assert_allclose(probs, continuation)
                if prev == 0:
                    direct = np.array([0, 2 - discount, 1 - discount, 0])
                    np.testing.assert_allclose(probs, (direct + 2 * discount * continuation) / 3)


def test_sparse_large_vocab_and_grid_ties():
    train = np.array([65535, 65534, 65535, 65535], dtype=np.uint16)
    validation = np.array([0, 0], dtype=np.uint16)
    controls = fit_controls(train, validation, 65536)
    assert controls.selection["tuned_bigram"]["alpha"] == min(ALPHAS)
    assert controls.selection["discount_bigram"]["discount"] == min(DISCOUNTS)
    reference = Bigram(train, 65536)
    assert controls.nll(train)["bigram"].mean() == pytest.approx(reference.score(train, 0)["loss"])


@pytest.mark.parametrize("invalid", ([0], [1, -1], [0, 2], [[0, 1]], [1.5, 0]))
def test_bad_streams(invalid):
    good = np.array([0, 1])
    with pytest.raises(ValueError):
        fit_controls(invalid, good, 2)
    with pytest.raises(ValueError):
        fit_controls(good, invalid, 2)
    with pytest.raises(ValueError):
        fit_controls(good, good, 2).nll(invalid)
