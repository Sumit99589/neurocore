"""Sparse full-stream bigram controls with validation-only smoothing selection."""

import math
from copy import deepcopy
from dataclasses import dataclass

import numpy as np

from .bigram import Bigram

FIXED_ALPHA = 0.1
ALPHAS = (0.001, 0.003, 0.01, 0.03, 0.1, 0.3)
DISCOUNTS = (0.1, 0.25, 0.4, 0.55, 0.7, 0.8, 0.9)
CONTINUATION_PSEUDOCOUNT = 0.01


def _stream(tokens, vocab_size):
    ids = np.asarray(tokens)
    if ids.ndim != 1 or len(ids) < 2 or not np.issubdtype(ids.dtype, np.integer):
        raise ValueError("expected a one-dimensional integer stream of at least two tokens")
    if ids.min() < 0 or ids.max() >= vocab_size:
        raise ValueError("token outside vocabulary")
    return ids.astype(np.int64, copy=False)


@dataclass(frozen=True)
class _Targets:
    """Training sufficient statistics gathered in the order of the scored pairs."""

    counts: np.ndarray
    totals: np.ndarray
    types: np.ndarray
    continuation: np.ndarray
    vocab_size: int

    def additive(self, alpha):
        return -np.log((self.counts + alpha) / (self.totals + alpha * self.vocab_size))

    def discounted(self, discount):
        mass = np.maximum(self.counts - discount, 0.0)
        mass += discount * self.types * self.continuation
        # Unseen histories use just the lower-order model.
        p = np.divide(mass, self.totals, out=self.continuation.copy(), where=self.totals > 0)
        return -np.log(p)


def _select(nll, parameter, grid):
    curve = []
    for value in grid:
        loss = float(nll(value).mean())
        curve.append({parameter: value, "loss": loss, "perplexity": math.exp(loss)})
    winner = min(curve, key=lambda row: (row["loss"], row[parameter]))
    return {**winner, "grid": curve}


class BigramControls:
    """Every control shares the same counts and scores each shifted target once."""

    def __init__(self, train: np.ndarray, validation: np.ndarray, vocab_size: int):
        if not isinstance(vocab_size, int) or not 1 <= vocab_size <= 65536:
            raise ValueError("expected vocabulary size between 1 and 65536")
        ids = _stream(train, vocab_size)
        model = Bigram(ids, vocab_size, FIXED_ALPHA)
        self._pairs = model.pairs
        self._vocab_size = vocab_size
        self._totals = np.bincount(ids[:-1], minlength=vocab_size)
        unique_pairs = np.fromiter(model.pairs, dtype=np.int64)
        self._types = np.bincount(unique_pairs // vocab_size, minlength=vocab_size)
        predecessors = np.bincount(unique_pairs % vocab_size, minlength=vocab_size)
        self._continuation = (predecessors + CONTINUATION_PSEUDOCOUNT) / (
            len(unique_pairs) + vocab_size * CONTINUATION_PSEUDOCOUNT
        )

        val = self._gather(validation)
        self._selection = {
            "training_targets": len(ids) - 1,
            "validation_targets": len(validation) - 1,
            "observed_pairs": len(unique_pairs),
            "vocab_size": vocab_size,
            "bigram": _select(val.additive, "alpha", (FIXED_ALPHA,)),
            "tuned_bigram": _select(val.additive, "alpha", ALPHAS),
            "discount_bigram": {
                **_select(val.discounted, "discount", DISCOUNTS),
                "continuation_pseudocount": CONTINUATION_PSEUDOCOUNT,
            },
        }

    @property
    def selection(self) -> dict:
        """Serializable validation losses, candidate settings and selected values."""
        return deepcopy(self._selection)

    def _gather(self, tokens):
        ids = _stream(tokens, self._vocab_size)
        x, y = ids[:-1], ids[1:]
        keys = x * self._vocab_size + y
        return _Targets(
            np.fromiter(map(self._pairs.__getitem__, keys), dtype=np.float64, count=len(x)),
            self._totals[x],
            self._types[x],
            self._continuation[y],
            self._vocab_size,
        )

    def nll(self, tokens: np.ndarray) -> dict[str, np.ndarray]:
        """One float64 negative log probability per target, in nats. No refitting."""
        targets = self._gather(tokens)
        return {
            "bigram": targets.additive(FIXED_ALPHA),
            "tuned_bigram": targets.additive(self._selection["tuned_bigram"]["alpha"]),
            "discount_bigram": targets.discounted(self._selection["discount_bigram"]["discount"]),
        }


def fit_controls(train: np.ndarray, validation: np.ndarray, vocab_size: int) -> BigramControls:
    """Count only training pairs. Select smoothing by full validation mean NLL."""
    return BigramControls(train, validation, vocab_size)
