import math

import numpy as np
import pytest
import torch

from neurocore.config import ModelConfig
from neurocore.evaluation.paired import (
    across_seeds,
    bootstrap,
    decoder_nll,
    ensemble_nll,
    metrics,
    pair_analysis,
    paired_blocks,
)
from neurocore.models import Decoder


def test_tail_and_context_reset():
    model = Decoder(ModelConfig(dim=16, hidden=32, layers=1, context=8))
    ids = np.arange(20, dtype="<u2")
    with pytest.raises(ValueError):
        decoder_nll(model, ids, 8)
    model.eval()
    for context in (1, 4, 8):
        actual = decoder_nll(model, ids, context)
        expected = []
        with torch.inference_mode():
            for i in range(19):
                prefix = torch.arange(i - i % context, i + 1)[None, :]
                expected.append(-model(prefix)[0, -1].log_softmax(-1)[i + 1].item())
        np.testing.assert_allclose(actual, expected, atol=2e-6)
    stats = metrics(actual, 12)
    assert stats["perplexity"] == pytest.approx(np.exp(np.mean(expected)))
    assert stats["bits_per_byte"] == pytest.approx(sum(expected) / (12 * math.log(2)))
    assert across_seeds([stats, stats])["loss"]["sd"] == 0


def test_mixture_combines_probabilities():
    a = -np.log([0.1, 0.8])
    b = -np.log([0.9, 0.2])
    np.testing.assert_allclose(ensemble_nll([a, b]), math.log(2))


def test_paired_bootstrap_preserves_target_counts():
    groups = [3, 4, 2, 5]
    a = np.arange(sum(groups) - 1, dtype=float)
    b = a + 0.25
    blocks = paired_blocks({"ref": a, "control": b}, groups, 2)
    assert blocks["targets"] == [6, 7]
    assert blocks["nll"]["ref"] == [sum(a[:6]), sum(a[6:])]
    result = bootstrap(blocks, "ref", 42, 500)["control"]
    assert result == dict(delta=-0.25, ci95=[-0.25, -0.25], blocks_favoring_reference=2)
    with pytest.raises(ValueError):
        paired_blocks({"short": a[:-1]}, groups, 2)
    with pytest.raises(ValueError):
        paired_blocks({"ref": a}, groups, 3)


def test_seen_pairs_handle_cache_dtype():
    train = np.array([2, 3, 4, 1023], dtype="<u2")
    test = np.array([2, 3, 4, 1023, 35, 4], dtype="<u2")
    parts = pair_analysis(train, test, 2048, {"m": np.arange(5)})
    assert parts["seen"]["targets"] == 3
    assert parts["unseen"]["mean_nats"]["m"] == 3.5
