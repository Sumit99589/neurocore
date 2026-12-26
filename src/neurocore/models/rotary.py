"""RoPE on adjacent even/odd coordinates, with a shared table for all layers."""

import torch
from torch import nn


class Rotary(nn.Module):
    def __init__(self, width, context, base):
        super().__init__()
        freq = base ** (-torch.arange(0, width, 2, dtype=torch.float32) / width)
        theta = torch.outer(torch.arange(context), freq)
        self.register_buffer("cos", theta.cos(), persistent=False)
        self.register_buffer("sin", theta.sin(), persistent=False)

    def forward(self, offset, length):
        return self.cos[offset : offset + length], self.sin[offset : offset + length]


def rotate(x, angles):
    c, s = (z.to(dtype=x.dtype) for z in angles)
    even, odd = x[..., ::2], x[..., 1::2]
    return torch.stack((even * c - odd * s, even * s + odd * c), dim=-1).flatten(-2)
