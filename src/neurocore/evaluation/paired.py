"""Ordered, token-level evaluation and paired uncertainty on a single fresh stream."""

import math
from statistics import mean, stdev

import numpy as np
import torch
from torch.nn import functional as F

from neurocore.training.validation import windows


@torch.inference_mode()
def decoder_nll(model, tokens, context):
    """Return CPU float64 losses for valid targets in original stream order."""
    if model.training or not 1 <= context <= model.config.context:
        raise ValueError("need an evaluation model and supported context")
    device = next(model.parameters()).device
    parts = []
    for x, y in windows(tokens, context, max(1, 1024 // context)):
        logits = model(x.to(device))
        labels = y.flatten().to(device)
        losses = F.cross_entropy(logits.flatten(0, 1), labels, reduction="none")
        parts.append(losses[labels != -100].double().cpu().numpy())
    result = np.concatenate(parts)
    if len(result) != len(tokens) - 1 or not np.all(np.isfinite(result)):
        raise ValueError("missing or nonfinite target losses")
    return result


def metrics(nll, byte_count):
    """Perplexity is exponentiated once, after pooling the entire stream."""
    total = float(np.sum(nll, dtype=np.float64))
    n = len(nll)
    return dict(
        tokens=n,
        bytes=byte_count,
        loss=total / n,
        perplexity=math.exp(total / n),
        bits_per_byte=total / (math.log(2) * byte_count),
    )


def across_seeds(scores):
    return {
        k: {"mean": mean(v[k] for v in scores), "sd": stdev(v[k] for v in scores)}
        for k in ("loss", "perplexity", "bits_per_byte")
    }


def ensemble_nll(nll):
    """Equal mixture of predictive probabilities, as distinct from averaging losses."""
    return math.log(len(nll)) - np.logaddexp.reduce(-np.stack(nll), axis=0)


def paired_blocks(losses, document_lengths, stories_per_block):
    """Group targets by the document containing the label. Only the first BOS is unscored."""
    sizes = np.array(document_lengths, dtype=np.int64)
    if sizes.size % stories_per_block or np.any(sizes < 2):
        raise ValueError("expected complete groups of packed documents")
    sizes[0] -= 1
    groups = sizes.reshape(-1, stories_per_block).sum(axis=1)
    offsets = np.cumsum(groups) - groups
    sums = {}
    for key, nll in losses.items():
        if len(nll) != int(sizes.sum()):
            raise ValueError("target count differs from the document manifest")
        sums[key] = np.add.reduceat(nll, offsets).tolist()
    return dict(targets=groups.tolist(), nll=sums)


def bootstrap(blocks, reference, seed, replicates):
    """Percentile interval for pooled nats/target difference, holding fitted models fixed."""
    count = np.asarray(blocks["targets"])
    n = len(count)
    draws = np.random.default_rng(seed).integers(0, n, size=(replicates, n))
    totals = count[draws].sum(axis=1)
    result = {}
    for name, values in blocks["nll"].items():
        if name == reference:
            continue
        delta = np.asarray(blocks["nll"][reference]) - np.asarray(values)
        samples = delta[draws].sum(axis=1) / totals
        result[name] = {
            "delta": float(delta.sum() / count.sum()),
            "ci95": np.quantile(samples, [0.025, 0.975]).tolist(),
            "blocks_favoring_reference": int((delta < 0).sum()),
        }
    return result


def pair_analysis(train, test, vocab_size, losses):
    """Decompose the total loss into adjacent pairs seen and unseen during training."""

    def keys(ids):
        ids = np.asarray(ids, dtype=np.int64)
        return ids[:-1] * vocab_size + ids[1:]

    seen = np.isin(keys(test), np.unique(keys(train)))
    return {
        name: dict(
            targets=int(mask.sum()),
            mean_nats={k: float(v[mask].mean()) for k, v in losses.items()},
        )
        for name, mask in (("seen", seen), ("unseen", ~seen))
        if mask.any()
    }
