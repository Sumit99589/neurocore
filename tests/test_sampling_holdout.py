"""Exercise the chained evaluation holdout without access to live TinyStories."""

import json
from hashlib import sha256
from pathlib import Path

import pytest

from neurocore.tokenizer import ByteBPE


def snapshot(rows):
    return sha256(json.dumps(rows, ensure_ascii=False).encode()).hexdigest()


@pytest.fixture
def archive(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path("scripts").resolve()))
    import sampling_holdout as study

    monkeypatch.chdir(tmp_path)
    micro = Path("reports/raw/micro")
    full = Path("reports/raw/full")
    micro.mkdir(parents=True)
    full.mkdir(parents=True)
    tokenizer = ByteBPE.train(["only training data"], 264)
    path = Path("tokenizer.json")
    tokenizer.save(path)
    tokenizer_hash = sha256(path.read_bytes()).hexdigest()
    old = {"train": ["only training data"], "validation": ["old validation row"]}
    earlier_test = ["a new held-out row 🐦"]
    original = {
        "revision": "locked",
        "source_sha256": snapshot(old),
        "split_rows": {"train": 1, "validation": 1},
    }
    previous = {
        "revision": "locked",
        "prior_source_sha256": snapshot(old),
        "prior_rows": original["split_rows"],
        "tokenizer_sha256": tokenizer_hash,
        "source_start": 1,
        "source_stop_exclusive": 2,
        "skipped_duplicate_indices": [],
        "license": "demo",
        **study.pack(tmp_path, earlier_test, tokenizer),
    }
    (micro / "evidence.json").write_text(json.dumps(original))
    (micro / "selection.json").write_text(json.dumps({"tokenizer_sha256": tokenizer_hash}))
    (full / "holdout.json").write_text(json.dumps(previous))
    combined = {"train": old["train"] + earlier_test, "validation": old["validation"]}
    extension = [
        *old["train"],
        *earlier_test,
        *old["validation"],
        "first fresh story",
        "first fresh story",
        "second fresh story",
        "third fresh story",
        "fourth fresh story",
    ]
    monkeypatch.setattr(
        study,
        "PREFIX",
        {"source_sha256": snapshot(combined), "split_rows": {"train": 2, "validation": 1}},
    )
    select = study.select
    monkeypatch.setattr(study, "select", lambda rows, prefix: select(rows, prefix, count=4))

    def stream(revision):
        assert revision == "locked"
        return {
            "train": ({"text": d} for d in combined["train"] + extension),
            "validation": ({"text": d} for d in combined["validation"]),
        }

    monkeypatch.setattr(study, "stream_splits", stream)
    return study, path, full / "holdout.json"


def test_every_prior_partition_and_duplicates_excluded(archive):
    study, tokenizer, _ = archive
    out = Path("fresh")
    manifest = study.prepare_holdout(tokenizer, out)
    assert manifest["documents"] == 4
    assert manifest["skipped_duplicate_indices"] == [2, 3, 4, 6]
    assert manifest["exact_prior_overlap"] == manifest["exact_within_fresh"] == 0
    assert manifest["source_start"] == 2 and manifest["source_stop_exclusive"] == 10
    assert manifest["word_trigrams"]["fresh_vs_prior"]["pairs"] == 12
    assert sha256((out / "test.bin").read_bytes()).hexdigest() == manifest["sha256"]
    assert sum(manifest["document_lengths"]) == manifest["tokens"]
    assert json.loads((out / "manifest.json").read_text()) == manifest


@pytest.mark.parametrize(
    ("key", "error"),
    [
        ("tokenizer_sha256", "tokenizer"),
        ("prior_source_sha256", "Micro source"),
        ("documents_sha256", "text checksum"),
        ("sha256", "packing"),
        ("source_stop_exclusive", "intervals"),
    ],
)
def test_previous_archive_drift_stops_publication(archive, key, error):
    study, tokenizer, path = archive
    previous = json.loads(path.read_text())
    previous[key] = 3 if key == "source_stop_exclusive" else "changed"
    path.write_text(json.dumps(previous))
    with pytest.raises(ValueError, match=error):
        study.prepare_holdout(tokenizer, Path("fresh"))
    assert not Path("fresh/manifest.json").exists()
    assert not Path("fresh/test.bin").exists()
