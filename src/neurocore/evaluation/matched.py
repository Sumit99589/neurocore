"""A second bigram control fitted to the training windows of a selected checkpoint."""

import json
import re
from collections import Counter
from hashlib import sha256
from pathlib import Path

import torch

from neurocore.config import Config
from neurocore.data.pipeline import Corpus, restore_corpus
from neurocore.training.runtime import records

from .bigram import Bigram


class _SampledBigram(Bigram):
    """Reuse the full-stream baseline's scoring rule, changing only its training counts."""

    def __init__(self, corpus: Corpus, cfg: Config, steps: int):
        self.alpha = 0.1
        self.vocab_size = corpus.tokenizer.vocab_size
        self.pairs = Counter()
        self.outgoing = Counter()
        sampler = torch.Generator(device="cpu").manual_seed(cfg.seed)
        fingerprint = sha256()
        for _ in range(steps * cfg.train.accumulation):
            x, y = corpus.batch("train", cfg.train.batch_size, cfg.model.context, sampler)
            # Pair each position with its actual target before flattening the batch.
            # This preserves repetitions and excludes jumps between sampled windows.
            keys = (x * self.vocab_size + y).flatten()
            self.pairs.update(keys.tolist())
            # With V <= 65536, every encoded pair fits in an unsigned 32-bit integer.
            fingerprint.update(keys.numpy().astype("<u4"))
        for key, n in self.pairs.items():
            self.outgoing[key // self.vocab_size] += n
        self.sampled_pairs_sha256 = fingerprint.hexdigest()


def _selected_step(run: Path, cfg: Config) -> int:
    if cfg.train.sampling != "replacement":
        raise ValueError("matched draw replay requires sampling with replacement")
    system = json.loads((run / "system.json").read_text())
    if system.get("world_size") != 1:
        raise ValueError("matched replay requires single-process training")
    version = system["hardware"]["torch"]
    if version.partition("+")[0] != torch.__version__.partition("+")[0]:
        raise ValueError("CPU sampler replay requires the training PyTorch version")
    best = json.loads((run / "best.json").read_text())
    match = re.fullmatch(r"step-([0-9]+)", best["checkpoint"])
    if not match or not 1 <= (steps := int(match[1])) <= cfg.train.steps:
        raise ValueError("invalid best checkpoint step")
    per_step = cfg.train.accumulation * cfg.train.batch_size * cfg.model.context
    history = [r for r in records(run / "metrics.jsonl") if 0 < r["step"] <= steps]
    if len(history) != steps or any(
        row["step"] != i or row["tokens"] != i * per_step for i, row in enumerate(history, start=1)
    ):
        raise ValueError("training log does not match the replay token budget")
    if history[-1].get("val_loss") != best["loss"]:
        raise ValueError("best checkpoint disagrees with logged validation loss")
    return steps


def matched_score(run: Path, split: str = "test") -> dict:
    """Replay accepted updates through best.json without reading weights or optimizer state.

    The training loop restores the CPU sampler on FP16 overflow. A successful update
    therefore consumes exactly one draw per accumulation microbatch, even on retry.
    The digest records ordered replayed pairs, independent of their aggregated counts.
    """
    if split not in {"validation", "test"}:
        raise ValueError("matched scoring requires a validation or test split")
    run = Path(run)
    cfg = Config.model_validate_json((run / "config.json").read_text())
    steps = _selected_step(run, cfg)
    corpus = restore_corpus(run, cfg, split)
    if cfg.model.vocab_size != corpus.tokenizer.vocab_size:
        raise ValueError("model and replay vocabulary sizes differ")
    model = _SampledBigram(corpus, cfg, steps)
    # Packing starts with a zero-byte BOS. The scored suffix covers every text byte.
    stats = model.score(corpus.tokens(split), corpus.metadata["splits"][split]["bytes"])
    return {
        **stats,
        "split": split,
        "seed": cfg.seed,
        "steps": steps,
        "training_targets": model.pairs.total(),
        "sampled_pairs_sha256": model.sampled_pairs_sha256,
    }
