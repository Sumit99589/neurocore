import numpy as np
import pytest
import torch

from neurocore.data.epoch import ShuffledPass


@pytest.mark.parametrize("length", [2, 7, 9, 17, 128, 136, 139, 1050321])
def test_epoch_coverage(length):
    context = 128 if length > 1000 else 8
    data = np.arange(length)
    epoch = ShuffledPass(data, context, 2, seed=42)
    assert epoch.digest == ShuffledPass(data, context, 2, seed=42).digest
    seen = []
    for i in range(epoch.steps):
        x, y = epoch.batch(i)
        mask = y != -100
        assert torch.equal(x[mask] + 1, y[mask])
        seen.append(y[mask].numpy())
    assert np.array_equal(np.sort(np.concatenate(seen)), data[1:])
    with pytest.raises(IndexError):
        epoch.batch(epoch.steps)
