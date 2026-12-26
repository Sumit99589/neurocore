"""Reproducible window schedules over a packed stream, all with the same target budget."""

from hashlib import sha256
from math import ceil

import numpy as np
import torch


class WindowPlan:
    """Select full windows and mask the last window to fit the exact target budget.

    The seed and zero-based update index completely specify each batch. A checkpoint
    needs no mutable permutation cursor. Use a private generator, independent of dropout.
    """

    def __init__(self, data, context: int, batch_size: int, seed: int, mode: str):
        if min(len(data) - 1, context, batch_size) < 1:
            raise ValueError("need at least one transition, positive context and batch size")
        self.data = data
        self.context = context
        self.batch_size = batch_size
        self.targets = len(data) - 1
        n, tail = divmod(self.targets, context)
        rng = torch.Generator().manual_seed(seed)
        if mode == "offset_draws":
            if not n:
                raise ValueError("random offsets require a complete window")
            # Match Corpus.batch exactly. Shorten only the very last target sequence.
            self.starts = torch.randint(
                self.targets - context + 1, (n + int(bool(tail)),), generator=rng
            ).numpy()
        else:
            if mode == "single_pass":
                order = torch.randperm(n, generator=rng).numpy()
            elif mode == "aligned_draws":
                order = torch.randint(max(n, 1), (n,), generator=rng).numpy()
            else:
                raise ValueError("unknown window plan")
            # Both aligned methods finish with the same partial window.
            self.starts = np.append(order, n) * context if tail else order * context
        self.steps = ceil(len(self.starts) / batch_size)
        self.digest = sha256(self.starts.astype("<i8")).hexdigest()

    def batch(self, index: int):
        if not 0 <= index < self.steps:
            raise IndexError("update outside pass")
        offset = index * self.batch_size
        starts = self.starts[offset : offset + self.batch_size]
        pos = starts[:, None] + np.arange(self.context)
        x = torch.from_numpy(self.data[np.minimum(pos, self.targets)].astype(np.int64))
        y = torch.from_numpy(self.data[np.minimum(pos + 1, self.targets)].astype(np.int64))
        # Eligibility depends on the draw index, not its position in the corpus.
        invalid = torch.from_numpy(
            (offset + np.arange(len(starts)))[:, None] * self.context + np.arange(self.context)
            >= self.targets
        )
        x[invalid] = 0
        y[invalid] = -100
        return x, y


class ShuffledPass(WindowPlan):
    """Visit every packed transition once without replacement."""

    def __init__(self, data, context: int, batch_size: int, seed: int):
        super().__init__(data, context, batch_size, seed, "single_pass")
