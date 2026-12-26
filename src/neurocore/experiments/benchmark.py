"""Synchronized local FP32 microbenchmarks with controlled random inputs."""

from statistics import median
from time import perf_counter_ns

import torch
from torch.nn import functional as F

from neurocore.config import Config
from neurocore.models import Decoder
from neurocore.models.layers import CausalAttention
from neurocore.training.runtime import device_for, git_commit, hardware, sync

WARMUP = 3


def _measure(cases, device, repeats):
    """Reverse case order on alternate rounds to reduce systematic ordering bias."""
    names = list(cases)
    samples = {name: [] for name in names}
    for trial in range(WARMUP + repeats):
        for name in names if trial % 2 == 0 else reversed(names):
            operation, _ = cases[name]
            sync(device)
            t0 = perf_counter_ns()
            operation()
            sync(device)
            dt = (perf_counter_ns() - t0) / 1e6
            if trial >= WARMUP:
                samples[name].append(dt)
    results = {}
    for name, values in samples.items():
        _, count = cases[name]
        latency = median(values)
        results[name] = {
            "samples_ms": values,
            "median_ms": latency,
            "mad_ms": median(abs(ms - latency) for ms in values),
            "tokens_per_trial": count,
            "tokens_per_sec": 1000 * count / latency,
        }
    return results


def _max_error(first, second):
    """Verify matched outputs before reporting timings on the two code paths."""
    torch.testing.assert_close(first, second, rtol=1e-3, atol=1e-4)
    return (first - second).abs().max().item()


def run_benchmark(cfg: Config, repeats: int = 10) -> dict:
    if type(repeats) is not int or repeats <= 0:
        raise ValueError("repeats must be a positive integer")
    if cfg.train.precision != "fp32" or cfg.train.compile:
        raise ValueError("microbenchmarks require train.precision=fp32 and train.compile=false")
    device = device_for(cfg.train.device)
    prior_threads = torch.get_num_threads()
    try:
        torch.set_num_threads(cfg.train.threads)
        # All random initialization and inputs are drawn on CPU before device transfer.
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(cfg.seed)
            return _run(cfg, device, repeats)
    finally:
        torch.set_num_threads(prior_threads)


def _run(cfg, device, repeats):
    c = cfg.model.model_copy(update={"dropout": 0.0})
    batch, length = cfg.train.batch_size, c.context
    decoder = Decoder(c, activation_checkpoint=cfg.train.activation_checkpoint).to(device).eval()
    sequence = torch.randint(c.vocab_size, (batch, length + 1)).to(device)
    features = torch.randn(batch, length, c.dim).to(device)
    angles = decoder.rotary(0, length) if decoder.rotary is not None else None
    x, y = sequence[:, :-1].contiguous(), sequence[:, 1:].contiguous()

    def isolated(backend):
        layer = CausalAttention(c.model_copy(update={"backend": backend}))
        layer.load_state_dict(decoder.blocks[0].attn.state_dict())
        layer.to(device).eval()

        @torch.inference_mode()
        def attention():
            return layer(features, angles=angles)[0]

        return attention

    reference, optimized = isolated("reference"), isolated("sdpa")

    def forward_backward():
        decoder.train()
        decoder.zero_grad(set_to_none=True)
        logits = decoder(x)
        loss = F.cross_entropy(logits.flatten(0, 1), y.flatten())
        loss.backward()
        decoder.eval()
        return loss.detach()

    # The initial prefill predicts one token, subsequent steps use a fixed suffix.
    # Fixed inputs keep the two trajectories aligned even near a logit tie.
    prompt = min(32, length // 2)
    predictions = min(8, length - prompt + 1)

    @torch.inference_mode()
    def decode(cached):
        cache = None
        outputs = []
        for end in range(prompt, prompt + predictions):
            if cached:
                start = 0 if cache is None else end - 1
                logits, cache = decoder.cached(x[:1, start:end], cache)
            else:
                logits = decoder(x[:1, :end])
            outputs.append(logits[0, -1])
        return torch.stack(outputs)

    errors = {
        "attention_max_abs": _max_error(reference(), optimized()),
        "decode_max_abs": _max_error(decode(False), decode(True)),
    }
    tokens = batch * length
    cases = {
        "attention_reference": (reference, tokens),
        "attention_sdpa": (optimized, tokens),
        "forward_backward": (forward_backward, tokens),
        "decode_uncached": (lambda: decode(False), predictions),
        "decode_cached": (lambda: decode(True), predictions),
    }
    return {
        "hardware": hardware(device),
        "seed": cfg.seed,
        "git": git_commit(),
        "config": cfg.model_dump(),
        "model": c.model_dump(),
        "parameters": sum(p.numel() for p in decoder.parameters()),
        "warmup": WARMUP,
        "repeats": repeats,
        "errors": errors,
        "decode_prompt_tokens": prompt,
        "decode_predictions": predictions,
        "cases": _measure(cases, device, repeats),
    }
