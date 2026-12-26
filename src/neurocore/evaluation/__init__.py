"""Run held-out scoring and fixed-prompt evaluation against a frozen checkpoint."""

import json
from importlib.resources import files
from time import perf_counter

import torch

from neurocore.config import Config
from neurocore.data.pipeline import restore_corpus
from neurocore.generation import stream
from neurocore.training import load_checkpoint, score
from neurocore.training.checkpoint import resolve
from neurocore.training.runtime import device_for, hardware, memory, records, sync

from .bigram import Bigram

__all__ = ["Bigram", "evaluate", "ngram_metrics"]


def ngram_metrics(sequences: list[list[int]], n: int) -> dict:
    """Pool diversity across continuations, count repetition within each one."""
    if n < 1:
        raise ValueError("ngram order must be positive")
    seen = set()
    total = repeats = 0
    for sequence in sequences:
        local = set()
        for start in range(len(sequence) - n + 1):
            gram = tuple(sequence[start : start + n])
            total += 1
            repeats += int(gram in local)
            local.add(gram)
        seen.update(local)
    return {
        "count": total,
        "unique": len(seen),
        "repeats": repeats,
        "distinct_ratio": len(seen) / total if total else None,
        "repeat_rate": repeats / total if total else None,
    }


def _generate(model, tokenizer, device, max_new_tokens):
    prompts = json.loads(files(__package__).joinpath("prompts.json").read_text(encoding="utf-8"))
    sampling = dict(max_new_tokens=max_new_tokens, temperature=0.8, top_p=0.95, top_k=0)
    samples, sequences = [], []
    generated = 0
    sync(device)
    start = perf_counter()
    for i, prompt in enumerate(prompts):
        seed = 42 + i
        events = list(stream(model, tokenizer, prompt["prompt"], seed=seed, **sampling))
        generated += len(events)
        ids = [event["id"] for event in events]
        sequences.append([token for token in ids if token != tokenizer.eos_id])
        samples.append(
            {
                **prompt,
                "seed": seed,
                "ids": ids,
                "completion": "".join(event["text"] for event in events),
            }
        )
    sync(device)
    elapsed = perf_counter() - start
    return {
        "samples": samples,
        "sampling": sampling,
        "generation_tokens": generated,
        "generation_seconds": elapsed,
        "generation_tokens_per_sec": generated / elapsed if generated else None,
        "ngrams": {str(n): ngram_metrics(sequences, n) for n in (1, 2, 3, 4)},
    }


def _training_stats(run, step):
    history = [
        row
        for row in records(run / "metrics.jsonl")
        if 0 < row["step"] <= step and "step_seconds" in row
    ]
    elapsed = sum(row["step_seconds"] for row in history)
    complete = [r["step"] for r in history] == list(range(1, step + 1))
    throughput = history[-1]["tokens"] / elapsed if complete and elapsed else None
    return {
        "training_tokens_per_sec": throughput,
        "training_sampled_max_mb": {
            name: max(row[name] for row in history if name in row)
            for name in ("cpu_mb", "gpu_allocated_mb", "gpu_reserved_mb")
            if any(name in row for row in history)
        },
    }


def evaluate(checkpoint, split="validation", device="cpu", max_new_tokens=48) -> dict:
    """Evaluate a fixed checkpoint. Reserve test for the final, frozen comparison."""
    if split not in ("validation", "test"):
        raise ValueError("evaluation requires a validation or test split")
    if type(max_new_tokens) is not int or max_new_tokens < 0:
        raise ValueError("max_new_tokens must be a nonnegative integer")
    checkpoint = resolve(checkpoint)
    run = checkpoint.parent
    cfg = Config.model_validate_json((run / "config.json").read_text())
    torch.set_num_threads(cfg.train.threads)
    device = device_for(device)
    corpus = restore_corpus(run, cfg, split)
    model, tokenizer = load_checkpoint(checkpoint, device)
    parameters = sum(p.numel() for p in model.parameters())
    metrics = score(model, corpus, split=split, batch_size=cfg.train.batch_size)
    baseline = Bigram(corpus.tokens("train"), tokenizer.vocab_size)
    bigram = baseline.score(corpus.tokens(split), metrics["bytes"])
    del baseline
    generation = _generate(model, tokenizer, device, max_new_tokens)
    return {
        "checkpoint": str(checkpoint),
        "split": split,
        "dataset_version": corpus.metadata["version"],
        "documents_sha256": corpus.metadata["splits"][split]["documents_sha256"],
        "parameters": parameters,
        "nats_saved_vs_bigram_per_million_parameters": (bigram["loss"] - metrics["loss"])
        * 1_000_000
        / parameters,
        "hardware": hardware(device),
        "memory": memory(device),
        "bigram": bigram,
        **metrics,
        **_training_stats(run, int(checkpoint.name[5:])),
        **generation,
    }
