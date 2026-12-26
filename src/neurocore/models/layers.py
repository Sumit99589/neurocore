"""Pre-norm decoder components. Tensors use batch, time, feature order outside attention."""

import math

import torch
from torch import nn
from torch.nn import functional as F

from neurocore.config import ModelConfig

from .rotary import rotate


class LayerNorm(nn.Module):
    def __init__(self, c: ModelConfig):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(c.dim))
        self.bias = nn.Parameter(torch.zeros(c.dim))
        self.eps = c.eps

    def forward(self, x):
        h = x.float() if x.element_size() < 4 else x
        h = h - h.mean(dim=-1, keepdim=True)
        h = h * torch.rsqrt(h.square().mean(dim=-1, keepdim=True) + self.eps)
        return h.to(x.dtype) * self.weight + self.bias


class RMSNorm(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(c.dim))
        self.eps = c.eps

    def forward(self, x):
        h = x.float() if x.element_size() < 4 else x
        h = h * torch.rsqrt(h.square().mean(dim=-1, keepdim=True) + self.eps)
        return h.to(x.dtype) * self.weight


def norm(c):
    return LayerNorm(c) if c.norm == "layer" else RMSNorm(c)


class FeedForward(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.up = nn.Linear(c.dim, c.hidden, bias=False)
        self.down = nn.Linear(c.hidden, c.dim, bias=False)
        self.gate = nn.Linear(c.dim, c.hidden, bias=False) if c.activation == "swiglu" else None

    def forward(self, x):
        u = self.up(x)
        h = F.gelu(u) if self.gate is None else F.silu(self.gate(x)) * u
        return self.down(h)


def reference_attention(q, k, v, allowed, dropout=0.0):
    """True entries in allowed are visible. Always return pre-dropout probabilities."""
    scores = (q @ k.transpose(-1, -2)) / math.sqrt(q.size(-1))
    scores = scores.masked_fill(~allowed, float("-inf"))
    dtype = torch.float32 if scores.element_size() < 4 else scores.dtype
    weights = scores.softmax(-1, dtype=dtype).to(q.dtype)
    return F.dropout(weights, p=dropout) @ v, weights


class CausalAttention(nn.Module):
    def __init__(self, c: ModelConfig):
        super().__init__()
        self.c = c
        self.width = c.dim // c.heads
        self.q = nn.Linear(c.dim, c.dim, bias=False)
        self.k = nn.Linear(c.dim, c.kv_heads * self.width, bias=False)
        self.v = nn.Linear(c.dim, c.kv_heads * self.width, bias=False)
        self.out = nn.Linear(c.dim, c.dim, bias=False)

    def forward(self, x, capture=False, angles=None, past=None, cache=False):
        b, t, d = x.shape

        def split(z):
            return z.view(b, t, -1, self.width).transpose(1, 2)

        q, k, v = split(self.q(x)), split(self.k(x)), split(self.v(x))
        if angles is not None:
            q, k = rotate(q, angles), rotate(k, angles)
        if past is not None:
            k = torch.cat((past[0], k), dim=2)
            v = torch.cat((past[1], v), dim=2)
        present = (k, v) if cache else None
        groups = self.c.heads // self.c.kv_heads
        if groups > 1:
            k = k.repeat_interleave(groups, dim=1)
            v = v.repeat_interleave(groups, dim=1)
        p = self.c.dropout if self.training else 0.0
        length = k.size(2)
        # For a cached suffix, query row zero is at absolute position length - t.
        # SDPA is_causal=True would instead align that row to key zero.
        use_ref = self.c.backend == "reference" or capture
        mask = None
        if use_ref or past is not None:
            mask = torch.ones(t, length, device=x.device, dtype=torch.bool).tril(length - t)
        if use_ref:
            y, weights = reference_attention(q, k, v, mask, p)
        else:
            weights = None
            y = F.scaled_dot_product_attention(
                q, k, v, attn_mask=mask, is_causal=mask is None, dropout_p=p
            )
        return self.out(y.transpose(1, 2).reshape(b, t, d)), weights if capture else None, present


class Block(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.before_attn, self.before_ffn = norm(c), norm(c)
        self.attn = CausalAttention(c)
        self.ffn = FeedForward(c)
        self.dropout = nn.Dropout(c.dropout)

    def forward(self, x, capture=False, angles=None, past=None, cache=False):
        y, weights, present = self.attn(self.before_attn(x), capture, angles, past, cache)
        x = x + self.dropout(y)
        return x + self.dropout(self.ffn(self.before_ffn(x))), weights, present
