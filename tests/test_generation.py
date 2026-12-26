import math
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from neurocore.config import ModelConfig
from neurocore.generation import _distribution, generate, stream
from neurocore.models import Decoder
from neurocore.tokenizer import ByteBPE


class Scripted(nn.Module):
    """Strongly prefer one scripted token per call and record the model's input."""

    def __init__(self, sequence):
        super().__init__()
        self.config = SimpleNamespace(vocab_size=259, context=4)
        self.sequence = iter(sequence)
        self.windows = []
        self.placeholder = nn.Parameter(torch.zeros(1))
        self.eval()

    def forward(self, ids):
        assert torch.is_inference_mode_enabled()
        self.windows.append(ids[0].tolist())
        logits = torch.zeros(1, ids.size(1), 259)
        logits[0, -1, next(self.sequence)] = math.log(258)
        return logits


def test_seeded_generation_is_local_to_request():
    config = ModelConfig(vocab_size=259, dim=16, layers=1, context=8, hidden=24)
    model = Decoder(config).eval()
    tok = ByteBPE()
    state = torch.random.get_rng_state()
    rows = list(stream(model, tok, "ab", seed=27, max_new_tokens=16, top_k=7, top_p=0.96))
    assert rows == list(stream(model, tok, "ab", seed=27, max_new_tokens=16, top_k=7, top_p=0.96))
    assert torch.equal(state, torch.random.get_rng_state())
    assert 1 <= len(rows) <= 16
    assert not model.training and all(p.grad is None for p in model.parameters())
    assert all(row["id"] >= 2 for row in rows)
    assert "".join(row["text"] for row in rows) == tok.decode(row["id"] for row in rows)
    assert generate(model, tok, "x", max_new_tokens=0) == ""
    with pytest.raises(ValueError, match="eval"):
        generate(model.train(), tok, "x")


def test_context_bound_stop_and_raw_probability():
    tok = ByteBPE()
    model = Scripted(tok.encode("xy!z"))
    rows = list(stream(model, tok, "abc", stop_tokens=tok.encode("!"), temperature=0))
    assert model.windows == [[1, *tok.encode("abc")], tok.encode("abcx"), tok.encode("bcxy")]
    assert [row["text"] for row in rows] == ["x", "y", ""]
    assert rows[-1]["id"] == tok.encode("!")[0]
    assert rows[0]["probability"] == pytest.approx(0.5)
    assert rows[0]["sampling_probability"] == 1
    assert len(rows[0]["top"]) == 5
    assert rows[0]["top"][0] == {"piece": "x", "probability": rows[0]["probability"]}


def test_utf8_delta_eos_and_budget_flush():
    tok = ByteBPE()
    model = Scripted([*tok.encode("💡"), 2, 50])
    rows = list(stream(model, tok, "", temperature=0))
    assert [r["text"] for r in rows] == ["", "", "", "💡", ""]
    assert rows[-1]["id"] == 2
    assert model.windows[0] == [1]

    initial = tok.encode("é")[0]
    assert generate(Scripted([initial, 2]), tok, "", temperature=0) == "�"
    assert generate(Scripted([initial]), tok, "", top_k=1, max_new_tokens=1) == "�"


def test_sampler_nucleus_and_tie_boundaries():
    logits = torch.tensor([0.5, 0.3, 0.2], dtype=torch.double).log()
    p = _distribution(logits, set(), (), 1.0, 0, 0.6, 1)
    assert p.tolist() == pytest.approx([0.625, 0.375, 0])
    assert _distribution(logits, set(), (), 1, 200, 1e-9, 1).tolist() == [1, 0, 0]
    tie = torch.zeros_like(logits)
    assert _distribution(tie, set(), (), 1, 2, 1, 1).tolist() == [0.5, 0.5, 0]
    assert _distribution(tie, set(), (0,), 0, 0, 1, 1).tolist() == [0, 1, 0]
    # Top-k precedes nucleus truncation. After k=2 the first token has mass 0.625.
    assert _distribution(logits, set(), (), 1, 2, 0.6, 1).tolist() == [1, 0, 0]


def test_sign_aware_penalty_and_temperature():
    logits = torch.tensor([5, -1, 1, 20], dtype=torch.double)
    p = _distribution(logits, {0, 1}, (3,), 2.0, 0, 1, 2)
    expected = torch.tensor([1.25, -1, 0.5, -torch.inf], dtype=torch.double).softmax(0)
    torch.testing.assert_close(p, expected)
    assert logits.tolist() == [5, -1, 1, 20]
    logits[0] = torch.nan
    with pytest.raises(ValueError, match="nonfinite"):
        _distribution(logits, set(), (), 1, 0, 1, 1)


@pytest.mark.parametrize(
    "options",
    [
        {"temperature": -1},
        {"temperature": math.inf},
        {"top_p": 0},
        {"top_p": 2},
        {"top_k": -1},
        {"max_new_tokens": -1},
        {"repetition_penalty": 0},
        {"stop_tokens": [259]},
        {"seed": -1},
    ],
)
def test_invalid_sampling_parameters(options):
    with pytest.raises(ValueError):
        generate(Scripted([]), ByteBPE(), "", **options)
