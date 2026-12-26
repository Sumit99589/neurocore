"""An add-alpha count model with storage proportional to observed transitions."""

import math
from collections import Counter

import numpy as np


def _counts(tokens, vocab_size: int) -> Counter[int]:
    """Encode (a,b) as a * V + b without overflowing the cache's uint16 dtype."""
    pairs = Counter()
    for start in range(0, len(tokens) - 1, 1 << 16):
        chunk = np.asarray(tokens[start : start + (1 << 16) + 1], dtype=np.int64)
        if chunk.min() < 0 or chunk.max() >= vocab_size:
            raise ValueError("token outside vocabulary")
        unique, count = np.unique(chunk[:-1] * vocab_size + chunk[1:], return_counts=True)
        pairs.update(dict(zip(unique.tolist(), count.tolist(), strict=True)))
    return pairs


class Bigram:
    """Maximum likelihood on the full packed training stream, with fixed smoothing."""

    def __init__(self, train, vocab_size: int, alpha: float = 0.1):
        if len(train) < 2 or vocab_size < 1 or alpha <= 0 or not math.isfinite(alpha):
            raise ValueError("need training transitions, positive vocabulary and finite alpha > 0")
        self.vocab_size = vocab_size
        self.alpha = alpha
        self.pairs = _counts(train, vocab_size)
        self.outgoing = Counter()
        for pair, count in self.pairs.items():
            self.outgoing[pair // vocab_size] += count

    def probability(self, previous: int, target: int) -> float:
        if not (0 <= previous < self.vocab_size and 0 <= target < self.vocab_size):
            raise ValueError("token outside vocabulary")
        count = self.pairs[int(previous) * self.vocab_size + int(target)]
        return (count + self.alpha) / (self.outgoing[previous] + self.alpha * self.vocab_size)

    def score(self, held_out, byte_count: int) -> dict:
        n = len(held_out) - 1
        if n < 1 or byte_count < 0:
            raise ValueError("expected at least one target and nonnegative bytes")
        targets = _counts(held_out, self.vocab_size)
        nll = math.fsum(
            -count * math.log(self.probability(*divmod(pair, self.vocab_size)))
            for pair, count in targets.items()
        )
        return {
            "alpha": self.alpha,
            "observed_pairs": len(self.pairs),
            "loss": nll / n,
            "perplexity": math.exp(nll / n),
            "tokens": n,
            "bytes": byte_count,
            "bits_per_byte": nll / (math.log(2) * byte_count) if byte_count else None,
        }
