import math

import pytest
import torch

from neurocore.config import ModelConfig, load_config
from neurocore.generation import generate
from neurocore.models import Decoder, inspect_model
from neurocore.models.layers import RMSNorm
from neurocore.models.rotary import Rotary, rotate
from neurocore.tokenizer import ByteBPE


def test_rotation():
    rope = Rotary(4, 6, 10000)
    x = torch.tensor([[[[1.0, 0.0, 1.0, 0.0]]]])
    y = rotate(x, rope(1, 1))
    target = torch.tensor([math.cos(1), math.sin(1), math.cos(0.01), math.sin(0.01)])
    torch.testing.assert_close(y[0, 0, 0], target)
    torch.testing.assert_close(x.norm(), y.norm())
    torch.testing.assert_close((x * y).sum(), (rotate(x, rope(2, 1)) * rotate(x, rope(3, 1))).sum())


def test_rms():
    x = torch.randn(3, 4, 64)
    torch.testing.assert_close(
        RMSNorm(ModelConfig())(x), torch.nn.functional.rms_norm(x, (64,), eps=1e-5)
    )


@pytest.mark.parametrize("kv", [1, 2, 4])
@pytest.mark.parametrize("position", ["learned", "rope"])
def test_sdpa_and_cache(kv, position):
    torch.manual_seed(1)
    cfg = ModelConfig(norm="rms", activation="swiglu", position=position, kv_heads=kv, dropout=0)
    ref = Decoder(cfg)
    fast = Decoder(cfg.model_copy(update={"backend": "sdpa"}), activation_checkpoint=True)
    fast.load_state_dict(ref.state_dict())
    ids = torch.randint(cfg.vocab_size, (2, 13))
    expected = ref(ids)
    got = fast(ids)
    torch.testing.assert_close(got, expected, atol=2e-6, rtol=2e-5)
    got.sum().backward()
    expected.sum().backward()
    for a, b in zip(ref.parameters(), fast.parameters(), strict=True):
        torch.testing.assert_close(a.grad, b.grad, atol=5e-5, rtol=1e-4)
    for model in (fast.eval(), ref.eval()):
        before, cache = model.cached(ids[:, :7])
        assert cache[0][0].shape == (2, kv, 7, cfg.dim // cfg.heads)
        after, _ = model.cached(ids[:, 7:], cache)
        torch.testing.assert_close(torch.cat([before, after], 1), expected)
        _, a = model(ids, capture_layer=1)
        assert not a.triu(1).any()


def test_cache_overflow():
    tok = ByteBPE()
    model = Decoder(ModelConfig(vocab_size=259, context=5, backend="sdpa")).eval()
    opts = dict(temperature=0, max_new_tokens=12)
    text = generate(model, tok, "a", **opts)
    assert generate(model, tok, "a", use_cache=True, **opts) == text


@pytest.mark.parametrize("name,low,high", [("micro", 1, 5), ("small", 10, 20), ("base", 30, 50)])
def test_sizes(name, low, high):
    n = inspect_model(load_config(f"configs/{name}.yaml").model)["parameters"]
    assert low * 1e6 <= n <= high * 1e6
