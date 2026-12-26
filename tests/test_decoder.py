import pytest
import torch
from torch.nn import functional as F

from neurocore.config import ModelConfig
from neurocore.models import Decoder, inspect_model
from neurocore.models.layers import LayerNorm


def test_norm():
    x = torch.randn(3, 5, 64)
    torch.testing.assert_close(LayerNorm(ModelConfig())(x), F.layer_norm(x, (64,)))


def test_causal():
    torch.manual_seed(9)
    model = Decoder(ModelConfig()).eval()
    ids = torch.randint(384, (2, 11))
    logits, attention = model(ids, 1)
    assert logits.shape == (2, 11, 384)
    assert attention.shape == (2, 4, 11, 11)
    assert not attention.triu(1).any()
    torch.testing.assert_close(attention.sum(-1), torch.ones(2, 4, 11))
    ids[:, 6:] = 0
    torch.testing.assert_close(logits[:, :6], model(ids)[:, :6])
    with pytest.raises(ValueError):
        model(torch.zeros(1, 65, dtype=torch.long))


@pytest.mark.parametrize("tie", [False, True])
def test_update(tie):
    cfg = ModelConfig(tie=tie)
    m = Decoder(cfg, activation_checkpoint=True)
    summary = inspect_model(cfg)
    assert sum(p.numel() for p in m.parameters()) == summary["trainable"]
    assert (m.token.weight is m.head.weight) == tie
    opt = torch.optim.AdamW(m.parameters(), lr=0.005)
    before = m.token.weight.detach().clone()
    x = torch.arange(8).repeat(2, 1)
    losses = []
    for _ in range(12):
        opt.zero_grad()
        loss = F.cross_entropy(m(x).flatten(0, 1), (x + 1).flatten())
        loss.backward()
        assert all(torch.isfinite(p.grad).all() for p in m.parameters())
        opt.step()
        losses.append(loss.item())
    assert not torch.equal(before, m.token.weight)
    assert losses[-1] < 0.5 * losses[0]
