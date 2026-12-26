"""Score each target once, including the final partial window, at a fixed context."""

import math

import numpy as np
import torch
from torch.nn import functional as F


def windows(tokens, context, batch_size, limit=None):
    n = min(len(tokens) - 1, limit) if limit else len(tokens) - 1
    if n < 1:
        raise ValueError("need at least two tokens")
    for start in range(0, n, batch_size * context):
        size = min(n - start, context * batch_size)
        z = torch.tensor(tokens[start : start + size + 1], dtype=torch.long)
        pad = (-size) % context
        x = F.pad(z[:-1], (0, pad)).view(-1, context)
        y = F.pad(z[1:], (0, pad), value=-100).view(-1, context)
        yield x, y


@torch.inference_mode()
def score(model, corpus, split="validation", batch_size=8, limit=None):
    device = next(model.parameters()).device
    data = corpus.tokens(split)
    was_training = model.training
    model.eval()
    total, count = 0.0, 0
    try:
        for x, y in windows(data, model.config.context, batch_size, limit):
            logits = model(x.to(device))
            loss = F.cross_entropy(logits.flatten(0, 1), y.to(device).flatten(), reduction="sum")
            total += loss.item()
            count += int((y != -100).sum())
    finally:
        model.train(was_training)
    if not math.isfinite(total):
        raise FloatingPointError("nonfinite held-out loss")
    tok = corpus.tokenizer
    lengths = np.array([len(tok.token_bytes(i)) for i in range(tok.vocab_size)])
    nbytes = int(lengths[data[1 : count + 1]].sum())
    return dict(
        loss=total / count,
        perplexity=math.exp(total / count),
        tokens=count,
        bytes=nbytes,
        bits_per_byte=total / (math.log(2) * nbytes) if nbytes else None,
    )
