import math
from collections import Counter

import torch
from torch import nn
from torch.utils.checkpoint import checkpoint

from neurocore.config import ModelConfig
from neurocore.models.layers import Block, norm

from .rotary import Rotary


class Decoder(nn.Module):
    """Decoder logits have shape [B,T,V]. Optional capture returns a single layer's weights."""

    def __init__(self, config: ModelConfig, activation_checkpoint=False):
        super().__init__()
        self.config = c = config
        self.activation_checkpoint = activation_checkpoint
        self.token = nn.Embedding(c.vocab_size, c.dim)
        self.position = nn.Embedding(c.context, c.dim) if c.position == "learned" else None
        self.rotary = (
            Rotary(c.dim // c.heads, c.context, c.rope_base) if c.position == "rope" else None
        )
        self.dropout = nn.Dropout(c.dropout)
        self.blocks = nn.ModuleList(Block(c) for _ in range(c.layers))
        self.final = norm(c)
        self.head = nn.Linear(c.dim, c.vocab_size, bias=False)
        if c.tie:
            self.head.weight = self.token.weight
        for name, param in self.named_parameters():
            if param.ndim == 2:
                residual = name.endswith(("out.weight", "down.weight"))
                std = c.init_std / math.sqrt(2 * c.layers) if residual else c.init_std
                nn.init.normal_(param, std=std)

    def forward(self, ids, capture_layer=None):
        logits, weights, _ = self._decode(ids, capture_layer, None, False)
        return logits if capture_layer is None else (logits, weights)

    @torch.inference_mode()
    def cached(self, ids, past=None):
        """Consume a prompt or an incremental suffix, returning compact K/V per layer."""
        if self.training:
            raise ValueError("inference mode required")
        if past is not None and len(past) != self.config.layers:
            raise ValueError("invalid number of cached layers")
        logits, _, present = self._decode(ids, None, past, True)
        return logits, present

    def _decode(self, ids, capture_layer, past, cache):
        _, t = ids.shape
        offset = 0 if past is None else past[0][0].size(2)
        if not 1 <= t <= self.config.context - offset:
            raise ValueError("input length outside context")
        if capture_layer is not None and not 0 <= capture_layer < len(self.blocks):
            raise ValueError("invalid layer")
        h = self.token(ids)
        if self.position is not None:
            h = h + self.position(torch.arange(offset, offset + t, device=ids.device))
        angles = self.rotary(offset, t) if self.rotary is not None else None
        h = self.dropout(h)
        captured = None
        present = []
        for i, block in enumerate(self.blocks):
            capture = i == capture_layer
            if self.activation_checkpoint and self.training:
                h, weights, kv = checkpoint(block, h, capture, angles, use_reentrant=False)
            else:
                h, weights, kv = block(
                    h, capture, angles, past[i] if past is not None else None, cache
                )
            if capture:
                captured = weights
            if cache:
                present.append(kv)
        return self.head(self.final(h)), captured, present


def inspect_model(c: ModelConfig) -> dict:
    """Instantiate on meta to count unique parameter objects without allocating weights."""
    with torch.device("meta"):
        model = Decoder(c)
    params = list(model.named_parameters())
    groups = Counter()
    for name, p in params:
        group = ".".join(name.split(".")[:2]) if name.startswith("blocks.") else name.split(".")[0]
        groups[group] += p.numel()
    return {
        "config": c.model_dump(),
        "parameters": sum(groups.values()),
        "trainable": sum(p.numel() for _, p in params if p.requires_grad),
        "bytes": sum(p.numel() * p.element_size() for _, p in params),
        "groups": dict(groups),
        "shapes": {name: list(p.shape) for name, p in params},
    }
