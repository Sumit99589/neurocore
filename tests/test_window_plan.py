import numpy as np
import pytest
import torch

from neurocore.data.epoch import WindowPlan


@pytest.mark.parametrize("mode", ["single_pass", "offset_draws", "aligned_draws"])
@pytest.mark.parametrize("length", [129, 130, 258, 977, 2049])
def test_exact_draw_budget(mode, length):
    plan = WindowPlan(np.arange(length), 128, 2, 43, mode)
    assert plan.digest == WindowPlan(np.arange(length), 128, 2, 43, mode).digest
    counts = []
    for i in range(plan.steps):
        x, y = plan.batch(i)
        use = y != -100
        assert torch.equal(x[use] + 1, y[use])
        assert not x[~use].any()
        counts.append(int(use.sum()))
    assert counts == [256] * (plan.steps - 1) + [length - 1 - 256 * (plan.steps - 1)]
    if mode == "offset_draws":
        rng = torch.Generator().manual_seed(43)
        expected = torch.cat(
            [torch.randint(length - 128, (2,), generator=rng) for i in range(plan.steps)]
        )
        assert np.array_equal(plan.starts, expected[: len(plan.starts)].numpy())
    else:
        assert not np.any(plan.starts % 128)
        if (length - 1) % 128:
            assert plan.starts[-1] == (length - 1) // 128 * 128
