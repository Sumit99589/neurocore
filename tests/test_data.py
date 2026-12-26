"""Splits, cache provenance, sampler replay and opt-in dataset integration."""

import json
import os

import numpy as np
import pytest
import torch

from neurocore.config import DataConfig
from neurocore.data import Corpus, partition, pipeline, prepare, sources


@pytest.mark.network
@pytest.mark.skipif(os.environ.get("NEUROCORE_NETWORK") != "1", reason="opt-in download")
def test_tinystories_remote(tmp_path):
    cfg = DataConfig(
        source="tinystories",
        revision="f54c09fd23315a6f9c86f9dc80f725de7d8f9c64",
        limit=20,
        cache_dir=str(tmp_path),
    )
    data = prepare(cfg, 300, 42)
    assert data.metadata["official_validation"]
    assert data.metadata["splits"]["validation"]["documents"] == 2
    assert data.metadata["license"] == "cdla-sharing-1.0"
    assert data.metadata["revision"] == cfg.revision
    assert len(data.tokens("test")) > 0


def test_partitions_exact_isolation_and_official_precedence():
    docs = [f"doc {i}" for i in range(100)] + ["doc 5"]
    official = ["doc 5", "valid", "valid"]
    splits, duplicates = partition(docs, official, seed=9)
    assert splits["validation"] == official
    assert duplicates == {
        "within_source": 1,
        "overlap_with_official_validation": 1,
        "within_official_validation": 1,
    }
    assert splits == partition(docs[::-1], official, seed=9)[0]
    assert splits != partition(docs, official, seed=8)[0]
    assert set(splits["train"]).isdisjoint(splits["validation"] + splits["test"])
    assert set(splits["test"]).isdisjoint(splits["validation"])
    assert len(splits["train"]) + len(splits["test"]) == 99
    with pytest.raises(ValueError, match="insufficient"):
        partition(["one", "one", "two"], None, 9)


@pytest.mark.parametrize("extension", ["txt", "jsonl"])
def test_train_only_fitting_and_cache(tmp_path, monkeypatch, extension):
    source = tmp_path / f"stories.{extension}"
    docs = [f"小羊 and a fox in the forest {i}" for i in range(30)]
    source.write_text(
        "\n".join(json.dumps({"text": d}) if extension == "jsonl" else d for d in docs),
        encoding="utf-8",
    )
    cfg = DataConfig(
        source=str(source),
        limit=20,
        tokenizer_docs=5,
        approximate=True,
        cache_dir=str(tmp_path / "cache"),
        license="CC0-1.0",
        split_seed=None,
    )
    calls = []
    original = pipeline.train_tokenizer

    def spy(texts, *args, **kwargs):
        calls.append(list(texts))
        return original(texts, *args, **kwargs)

    monkeypatch.setattr(pipeline, "train_tokenizer", spy)
    data = prepare(cfg, 275, 3)
    splits, _ = partition(docs[:20], None, 3)
    assert calls == [splits["train"][:5]]
    assert data.metadata["license"] == cfg.license
    assert data.metadata["near_duplicates"]["train-test"]["pairs"] == 32
    for name, values in splits.items():
        expected = [token for doc in values for token in [1, *data.tokenizer.encode(doc), 2]]
        assert data.tokens(name).tolist() == expected
        assert data.metadata["splits"][name]["bytes"] == sum(len(v.encode()) for v in values)
    assert len(calls) == 1
    assert prepare(cfg, 275, 3).path == data.path
    assert len(calls) == 1
    assert prepare(cfg, 276, 3).path != data.path
    source.write_text(source.read_text(encoding="utf-8").replace("fox", "cat"), encoding="utf-8")
    assert prepare(cfg, 275, 3).metadata["version"] != data.metadata["version"]


def test_shift_replay_and_context(tmp_path):
    data = prepare(DataConfig(cache_dir=str(tmp_path), limit=40), 280, 10)
    gen = torch.Generator().manual_seed(8)
    state = gen.get_state()
    inputs, targets = data.batch("train", 8, 64, gen)
    assert inputs.shape == (8, 64) and inputs.dtype == torch.long
    assert torch.equal(inputs[:, 1:], targets[:, :-1])
    replay = Corpus(data.path).batch("train", 8, 64, gen.set_state(state))
    assert all(torch.equal(a, b) for a, b in zip((inputs, targets), replay, strict=True))
    tokens = data.tokens("test")
    assert isinstance(tokens, np.memmap) and tokens.dtype == np.dtype("<u2")
    assert not tokens.flags.writeable
    x, y = data.batch("test", 1, len(tokens) - 1, gen)
    assert x[0].tolist() == tokens[:-1].tolist()
    assert y[0].tolist() == tokens[1:].tolist()
    with pytest.raises(ValueError, match="context"):
        data.batch("test", 1, len(tokens), gen)
    with pytest.raises(ValueError, match="split"):
        data.tokens("unknown")


def test_jsonl_format_errors(tmp_path):
    path = tmp_path / "bad.jsonl"
    path.write_text('{"content": "bad"}', encoding="utf-8")
    with pytest.raises(ValueError, match="bad.jsonl:1"):
        prepare(DataConfig(source=str(path), cache_dir=str(tmp_path)), 259, 0)


def test_reuse_pinned_source_cache(tmp_path, monkeypatch):
    cfg = DataConfig(source="tinystories", revision="a" * 40, cache_dir=str(tmp_path))
    rows = {"train": ["one", "two", "three", "four"], "validation": ["one"]}
    monkeypatch.setattr(sources, "_stream", lambda *_: rows)
    data = prepare(cfg, 259, 8)
    assert data.metadata["duplicates"]["overlap_with_official_validation"] == 1
    monkeypatch.setattr(sources, "_stream", lambda *_: pytest.fail("unexpected network call"))
    again = prepare(cfg, 260, 8)
    assert again.metadata["version"] == data.metadata["version"]


def test_independent_split_seed(tmp_path):
    cfg = DataConfig(cache_dir=str(tmp_path), limit=30, split_seed=0)
    fixed = prepare(cfg, 265, 21)
    assert fixed.metadata["seed"] == 0
    assert prepare(cfg, 265, 9).path == fixed.path
    variable = cfg.model_copy(update={"split_seed": None})
    a = prepare(variable, 265, 21)
    b = prepare(variable, 265, 9)
    assert a.metadata["seed"] == 21
    assert (
        a.metadata["splits"]["test"]["documents_sha256"]
        != b.metadata["splits"]["test"]["documents_sha256"]
    )


@pytest.mark.network
@pytest.mark.skipif(os.environ.get("NEUROCORE_FULL_DATA") != "1", reason="full corpus transfer")
def test_tinystories_full_stream():
    """Explicit opt-in. Read every row of the pinned Hub release in bounded batches."""
    splits = sources.stream_splits("f54c09fd23315a6f9c86f9dc80f725de7d8f9c64")
    for name, count in (("train", 2119719), ("validation", 21990)):
        rows = 0
        for batch in splits[name].iter(batch_size=512):
            assert all(isinstance(text, str) for text in batch["text"])
            rows += len(batch["text"])
        assert rows == count


def test_excluded_probe_cannot_reenter_either_split(tmp_path, monkeypatch):
    cfg = DataConfig(
        source="tinystories",
        revision="c" * 40,
        cache_dir=str(tmp_path),
        limit=40,
        exclude_prefix=20,
    )
    rows = {
        "train": [f"story-{i}" for i in range(20)] + ["b", "c", "d", "e", "x", "story-0"],
        "validation": ["x", "y", "z", "story-1"],
    }
    monkeypatch.setattr(sources, "_stream", lambda *_: rows)
    train, val, meta = sources.load_documents(cfg)
    assert train == ["b", "c", "d", "e"] and val == ["z"]
    assert meta["excluded_recurrences"] == 3
    assert (
        prepare(cfg, 300, 42).path
        != prepare(cfg.model_copy(update={"exclude_prefix": 0}), 300, 42).path
    )
    with pytest.raises(ValueError):
        DataConfig(exclude_prefix=1)
