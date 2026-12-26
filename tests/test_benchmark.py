import json
from statistics import median

import pytest
import torch

from neurocore.config import Config
from neurocore.experiments.benchmark import run_benchmark
from neurocore.models import inspect_model


def test_benchmark_timing_and_parity():
    cfg = Config.model_validate(
        {
            "model": {
                "dim": 16,
                "hidden": 32,
                "layers": 1,
                "heads": 4,
                "kv_heads": 2,
                "context": 8,
                "position": "rope",
                "backend": "sdpa",
            },
            "train": {"batch_size": 2, "threads": 1, "device": "cpu"},
        }
    )
    rng = torch.get_rng_state()
    threads = torch.get_num_threads()
    report = run_benchmark(cfg, repeats=2)
    json.dumps(report, allow_nan=False)
    assert torch.equal(torch.get_rng_state(), rng)
    assert torch.get_num_threads() == threads
    assert report["hardware"]["device"] == "cpu"
    assert report["model"]["dropout"] == 0
    assert report["config"]["model"]["dropout"] == cfg.model.dropout
    assert report["parameters"] == inspect_model(cfg.model)["parameters"]
    assert max(report["errors"].values()) < 1e-5
    assert report["warmup"] > 0
    assert set(report["cases"]) == {
        "attention_reference",
        "attention_sdpa",
        "forward_backward",
        "decode_uncached",
        "decode_cached",
    }
    for name, result in report["cases"].items():
        tokens = report["decode_predictions"] if name.startswith("decode") else 16
        assert result["tokens_per_trial"] == tokens
        assert len(result["samples_ms"]) == 2
        assert min(result["samples_ms"]) > 0
        ms = median(result["samples_ms"])
        assert result["median_ms"] == ms
        assert result["tokens_per_sec"] == pytest.approx(tokens * 1000 / ms)


def test_benchmark_validation():
    with pytest.raises(ValueError, match="repeats"):
        run_benchmark(Config(), repeats=0)
    with pytest.raises(ValueError, match="fp32"):
        run_benchmark(Config.model_validate({"train": {"precision": "fp16"}}))
