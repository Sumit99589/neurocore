"""Bounded document ingestion. No dataset or network dependency for local training."""

import json
import random
import re
from hashlib import sha256
from itertools import islice, product
from pathlib import Path
from tempfile import NamedTemporaryFile

from neurocore.config import DataConfig

TINYSTORIES = "roneneldan/TinyStories"


def fixture() -> list[str]:
    """Synthetic, deliberately predictable templates for exercising training."""
    names = ["Mia", "Ben", "Lily", "Sam", "Max", "Tess"]
    colors = ["blue", "red", "green", "yellow", "pink"]
    objects = ["ball", "boat", "kite", "hat", "box", "book"]
    places = ["tree", "pond", "gate", "hill"]
    stories = [
        f"Once upon a time, {name} found a little {color} {item} by the {place}. "
        f'"Is this your {item}?" asked {name}. '
        f'"Yes!" said a small rabbit. "I lost it by the {place}." '
        f"{name} gave the {item} back. The rabbit smiled and they played all day."
        for name, color, item, place in product(names, colors, objects, places)
    ]
    random.Random(103).shuffle(stories)
    return stories


def _clean(value: object) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError("expected non-empty text")
    return value.strip()


def _local(path: Path):
    if path.suffix.lower() not in {".txt", ".jsonl"}:
        raise ValueError("source must be fixture, tinystories, .txt or .jsonl")
    with path.open(encoding="utf-8-sig") as stream:
        for number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                yield _clean(json.loads(line)["text"] if path.suffix.lower() == ".jsonl" else line)
            except (KeyError, TypeError, ValueError) as exc:
                raise ValueError(f"{path}:{number} requires non-empty text") from exc


def stream_splits(revision: str):
    """Open both official Parquet partitions lazily, without materializing the corpus."""
    from datasets import load_dataset
    from pyarrow.dataset import ParquetFragmentScanOptions

    return load_dataset(
        TINYSTORIES,
        streaming=True,
        # Disable background reads of unrelated groups when stopping a stream early.
        fragment_scan_options=ParquetFragmentScanOptions(pre_buffer=False),
        revision=revision,
        data_files={"train": "data/train-*.parquet", "validation": "data/validation-*.parquet"},
    )


def _stream(revision: str, limit: int) -> dict[str, list[str]]:
    splits = stream_splits(revision)
    rows = {}
    for name, count in (("train", limit), ("validation", max(1, limit // 10))):
        iterator = iter(splits[name])
        try:
            rows[name] = [_clean(row["text"]) for row in islice(iterator, count)]
        finally:
            # Bounded reads end before the Parquet stream is exhausted.
            if close := getattr(iterator, "close", None):
                close()
    return rows


def _stories(config: DataConfig) -> tuple[dict, str]:
    """Resolve branch names once per call. Reuse pinned downloads offline."""
    revision = config.revision
    if not re.fullmatch("[0-9a-f]{40}", revision):
        from huggingface_hub import HfApi

        revision = HfApi().dataset_info(TINYSTORIES, revision=revision).sha
    if not revision or not re.fullmatch("[0-9a-f]{40}", revision):
        raise ValueError("TinyStories requires a resolvable Hub revision")
    root = Path(config.cache_dir) / "sources"
    root.mkdir(parents=True, exist_ok=True)
    path = root / f"stories-{revision}-{config.limit}.json"
    if not path.exists():
        rows = _stream(revision, config.limit)
        with NamedTemporaryFile(mode="w", dir=root, delete=False, encoding="utf-8") as f:
            json.dump(rows, f, ensure_ascii=False)
        Path(f.name).replace(path)
    return json.loads(path.read_text(encoding="utf-8")), revision


def digest(values: object) -> str:
    raw = json.dumps(values, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return sha256(raw.encode("utf-8")).hexdigest()


def load_documents(config: DataConfig) -> tuple[list[str], list[str] | None, dict]:
    """Return the source pool, optional fixed validation partition and provenance."""
    source, license_name, revision = config.source, config.license, config.revision
    validation = None
    exclusion = {}
    if source == "fixture":
        train = fixture()[: config.limit]
        license_name, revision = "MIT", "fixture-v1"
    elif source == "tinystories":
        try:
            rows, revision = _stories(config)
        except ImportError as exc:
            raise ImportError("Install TinyStories dependencies with uv sync --extra hf") from exc
        source, license_name = TINYSTORIES, "cdla-sharing-1.0"
        train, validation = rows["train"], rows["validation"]
        if config.exclude_prefix:
            # Reserve the entire earlier probe, including duplicates that recur later.
            n = config.exclude_prefix
            m = max(1, n // 10)
            old = set(train[:n]) | set(validation[:m])
            train = [doc for doc in train[n:] if doc not in old]
            validation = [doc for doc in validation[m:] if doc not in old]
            exclusion = {
                "excluded_source_prefix": n,
                "excluded_validation_prefix": m,
                "excluded_texts_sha256": digest(sorted(old)),
                "excluded_recurrences": (
                    len(rows["train"])
                    - n
                    - len(train)
                    + len(rows["validation"])
                    - m
                    - len(validation)
                ),
            }
    else:
        train = list(islice(_local(Path(source)), config.limit))
        revision = "sha256:" + digest(train)
    return (
        train,
        validation,
        {
            **exclusion,
            "source": source,
            "license": license_name,
            "revision": revision,
            "version": digest([train, validation]),
        },
    )
