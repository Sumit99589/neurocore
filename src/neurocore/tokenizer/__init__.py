"""Byte-level tokenizers. The reference backend has no external dependencies."""

from collections.abc import Iterable
from pathlib import Path

from .base import Tokenizer, read_artifact
from .bpe import ByteBPE
from .hf import FastBPE

__all__ = ["ByteBPE", "FastBPE", "Tokenizer", "load_tokenizer", "train_tokenizer"]


def train_tokenizer(texts: Iterable[str], vocab_size: int, backend: str = "reference") -> Tokenizer:
    if backend == "reference":
        return ByteBPE.train(texts, vocab_size)
    if backend == "hf":
        return FastBPE.train(texts, vocab_size)
    raise ValueError(f"Unknown tokenizer backend: {backend}")


def load_tokenizer(path: str | Path) -> Tokenizer:
    record = read_artifact(path)
    if record["backend"] == "reference":
        return ByteBPE(record["merges"])
    if record["backend"] == "hf":
        return FastBPE.from_json(record["native"])
    raise ValueError("Unknown tokenizer backend in saved artifact")
