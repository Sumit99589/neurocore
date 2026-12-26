"""Document isolation, tokenizer fitting, immutable packed streams and sampling."""

import json
import tempfile
from hashlib import sha256
from itertools import combinations, product
from pathlib import Path

import numpy as np
import torch

from neurocore.config import DataConfig
from neurocore.tokenizer import load_tokenizer, train_tokenizer
from neurocore.tokenizer.base import Tokenizer

from .sources import digest, load_documents

SCHEMA = 1
DTYPE = "<u2"


def partition(
    pool: list[str], validation: list[str] | None, seed: int
) -> tuple[dict[str, list[str]], dict]:
    """Validation has precedence. Split unique remaining documents before fitting BPE."""
    official = set(validation or ())
    unique = set(pool)
    counts = {
        "within_source": len(pool) - len(unique),
        "within_official_validation": len(validation or ()) - len(official),
        "overlap_with_official_validation": len(unique & official),
    }
    ranked = sorted(unique - official, key=lambda doc: digest([seed, doc]))
    holdout = max(1, len(ranked) // 10)
    test, train = ranked[:holdout], ranked[holdout:]
    if validation is None:
        validation, train = train[:holdout], train[holdout:]
    if not train or not validation:
        raise ValueError("insufficient distinct documents for train, validation and test")
    return {"train": train, "validation": validation, "test": test}, counts


def _shingles(doc: str) -> set[tuple[str, ...]]:
    words = doc.casefold().split()
    return {tuple(words[i : i + 3]) for i in range(len(words) - 2)}


def near_duplicates(splits: dict[str, list[str]]) -> dict:
    """Bounded diagnostic only. It must never change split membership."""
    samples = {key: [_shingles(d) for d in docs[:100]] for key, docs in splits.items()}
    result = {}
    for a, b in combinations(splits, 2):
        scores = [len(x & y) / len(x | y) for x, y in product(samples[a], samples[b]) if x and y]
        result[f"{a}-{b}"] = {
            "pairs": len(scores),
            "jaccard_ge_0.8": sum(v >= 0.8 for v in scores),
            "max_jaccard": max(scores, default=None),
        }
    return result


def _pack(path: Path, docs: list[str], tokenizer: Tokenizer) -> dict:
    sizes = []
    byte_count = 0
    fingerprint = sha256()
    with path.open("wb") as stream:
        # Bound temporary ID storage independently of the corpus length.
        for start in range(0, len(docs), 128):
            chunk = docs[start : start + 128]
            for doc, ids in zip(chunk, tokenizer.encode_batch(chunk), strict=True):
                byte_count += len(doc.encode())
                packed = np.asarray([tokenizer.bos_id, *ids, tokenizer.eos_id], dtype=DTYPE)
                sizes.append(len(packed))
                fingerprint.update(packed)
                stream.write(packed)
    return {
        "documents": len(docs),
        "tokens": sum(sizes),
        "bytes": byte_count,
        "mean_tokens": sum(sizes) / len(sizes),
        "max_tokens": max(sizes),
        "min_tokens": min(sizes),
        "bytes_per_text_token": byte_count / (sum(sizes) - 2 * len(sizes)),
        "sha256": fingerprint.hexdigest(),
        "documents_sha256": digest(docs),
    }


class Corpus:
    """Read-only packed token streams. RNG state belongs to the caller."""

    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.metadata = json.loads((self.path / "metadata.json").read_text(encoding="utf-8"))
        if self.metadata["schema"] != SCHEMA:
            raise ValueError("unsupported cache schema")
        self.tokenizer = load_tokenizer(self.path / "tokenizer.json")
        self._tokens: dict[str, np.memmap] = {}

    def tokens(self, split: str) -> np.memmap:
        if split not in self.metadata["splits"]:
            raise ValueError(f"unknown split {split!r}")
        if split not in self._tokens:
            data = np.memmap(self.path / f"{split}.bin", dtype=DTYPE, mode="r")
            if len(data) != self.metadata["splits"][split]["tokens"]:
                raise ValueError(f"wrong length for {split} token file")
            self._tokens[split] = data
        return self._tokens[split]

    def batch(
        self, split: str, batch_size: int, context: int, generator: torch.Generator
    ) -> tuple[torch.Tensor, torch.Tensor]:
        data = self.tokens(split)
        if batch_size < 1 or context < 1 or context >= len(data):
            raise ValueError(
                f"need positive batch size and context below {len(data)} tokens for {split}"
            )
        starts = torch.randint(len(data) - context, (batch_size,), generator=generator)
        positions = starts.numpy()[:, None] + np.arange(context + 1)
        windows = torch.from_numpy(data[positions].astype(np.int64))
        return windows[:, :-1].contiguous(), windows[:, 1:].contiguous()


def prepare(config: DataConfig, vocab_size: int, seed: int) -> Corpus:
    split_seed = config.split_seed if config.split_seed is not None else seed
    pool, validation, provenance = load_documents(config)
    # Preserve existing fingerprints and replay checks for non-offset corpora.
    settings = config.model_dump(exclude={"cache_dir"})
    if not config.exclude_prefix:
        settings.pop("exclude_prefix")
    metadata = {
        **provenance,
        "schema": SCHEMA,
        "seed": split_seed,
        "requested_vocab_size": vocab_size,
        "dtype": DTYPE,
        "config": settings,
    }
    path = Path(config.cache_dir) / digest(metadata)
    if (path / "metadata.json").is_file():
        return Corpus(path)

    splits, duplicates = partition(pool, validation, split_seed)
    fit = splits["train"][: config.tokenizer_docs]
    tokenizer = train_tokenizer(fit, vocab_size, backend=config.backend)
    metadata.update(
        {
            "official_validation": validation is not None,
            "duplicates": duplicates,
            "tokenizer_documents": len(fit),
            "tokenizer_documents_sha256": digest(fit),
            "vocab_size": tokenizer.vocab_size,
        }
    )
    if config.approximate:
        metadata["near_duplicates"] = near_duplicates(splits)

    # Publish the completed artifact in one rename, including for concurrent workers.
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=path.parent) as staging:
        tmp = Path(staging)
        tokenizer.save(tmp / "tokenizer.json")
        metadata["splits"] = {
            split: _pack(tmp / f"{split}.bin", docs, tokenizer) for split, docs in splits.items()
        }
        (tmp / "metadata.json").write_text(
            json.dumps(metadata, sort_keys=True, indent=2), encoding="utf-8"
        )
        try:
            tmp.rename(path)
        except OSError:
            if not (path / "metadata.json").is_file():
                raise
    return Corpus(path)


def restore_corpus(run: Path, cfg, split: str):
    expected = json.loads((run / "dataset.json").read_text())
    corpus = prepare(cfg.data, expected["requested_vocab_size"], cfg.seed)
    if corpus.metadata != expected:
        raise ValueError("dataset differs from the saved training manifest")
    for name in ("train", split):
        if sha256(corpus.tokens(name)).hexdigest() != expected["splits"][name]["sha256"]:
            raise ValueError(f"cached {name} tokens differ from training manifest")
    if (run / "tokenizer.json").read_bytes() != (corpus.path / "tokenizer.json").read_bytes():
        raise ValueError("checkpoint and corpus tokenizers differ")
    return corpus
