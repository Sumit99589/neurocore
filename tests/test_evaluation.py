import json
import math
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from neurocore.config import Config
from neurocore.evaluation import Bigram, evaluate, ngram_metrics
from neurocore.training import score, train


def test_smoothed_bigram():
    model = Bigram([0, 1, 0, 1, 2], vocab_size=3, alpha=1)
    assert model.probability(0, 1) == pytest.approx(3 / 5)
    assert model.probability(2, 0) == pytest.approx(1 / 3)
    assert sum(model.probability(1, i) for i in range(3)) == pytest.approx(1)
    stats = model.score([2, 0, 1, 2], byte_count=2)
    likelihood = (1 / 3) * (3 / 5) * (2 / 5)
    assert stats["perplexity"] == pytest.approx(likelihood ** (-1 / 3))
    assert stats["bits_per_byte"] == pytest.approx(-math.log2(likelihood) / 2)
    assert model.probability(2, 0) == pytest.approx(1 / 3)
    with pytest.raises(ValueError):
        Bigram([0, 1], 2, alpha=0)


def test_sparse_max_vocab_chunk_boundary():
    data = np.full(65540, 65535, dtype="<u2")
    model = Bigram(data, 65536)
    assert model.pairs == {2**32 - 1: len(data) - 1}


def test_repetition_has_no_cross_prompt_grams():
    result = ngram_metrics([[1, 2, 1, 2], [1, 2]], 2)
    assert result == {
        "count": 4,
        "unique": 2,
        "repeats": 1,
        "distinct_ratio": 0.5,
        "repeat_rate": 0.25,
    }
    assert ngram_metrics([[1], []], 2)["repeat_rate"] is None


def test_unequal_batches_weight_each_target_once():
    class Predictor(torch.nn.Module):
        config = SimpleNamespace(context=2)

        def __init__(self):
            super().__init__()
            self.logits = torch.nn.Parameter(torch.tensor([0.0, math.log(3.0)]))

        def forward(self, tokens):
            return self.logits.expand(*tokens.shape, -1)

    corpus = SimpleNamespace(
        tokens=lambda _: np.array([0, 1, 1, 1, 1, 0]),
        tokenizer=SimpleNamespace(vocab_size=2, token_bytes=lambda idx: b"xy" if idx else b""),
    )
    model = Predictor()
    result = score(model, corpus, batch_size=2)
    assert model.training
    nll = -math.log(0.75**4 * 0.25)
    assert result["loss"] == pytest.approx(nll / 5)
    assert result["perplexity"] == pytest.approx(math.exp(nll / 5))
    assert result["tokens"] == 5
    assert result["bytes"] == 8
    assert result["bits_per_byte"] == pytest.approx(nll / math.log(2) / 8)


def test_checkpoint_evaluation(tmp_path):
    cfg = Config(
        data={"limit": 40, "cache_dir": str(tmp_path / "cache")},
        model={"vocab_size": 512},
        train={"steps": 2, "warmup": 1, "device": "cpu", "threads": 1},
    )
    run = train(cfg, tmp_path / "runs")
    stats = evaluate(run / "best", max_new_tokens=3)
    assert stats["split"] == "validation"
    assert stats["tokens"] == stats["bigram"]["tokens"]
    assert stats["bits_per_byte"] > 0
    assert stats["generation_tokens_per_sec"] > 0 and stats["training_tokens_per_sec"] > 0
    assert stats["memory"]["cpu_mb"] > 0
    assert stats["parameters"] > 0 and len(stats["samples"]) == 6
    assert evaluate(run / "best", max_new_tokens=3)["samples"] == stats["samples"]
    json.dumps(stats, allow_nan=False)
    with pytest.raises(ValueError, match="validation or test"):
        evaluate(run / "best", "train")
    manifest = run / "dataset.json"
    wrong = json.loads(manifest.read_text())
    wrong["version"] = "wrong"
    manifest.write_text(json.dumps(wrong))
    with pytest.raises(ValueError, match="manifest"):
        evaluate(run / "best")
