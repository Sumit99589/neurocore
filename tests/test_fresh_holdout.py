"""Offline checks for document isolation, shingle audit and packing."""

import json
import runpy
from hashlib import sha256
from itertools import combinations, product

import numpy as np
import pytest

from neurocore.data.pipeline import _shingles
from neurocore.tokenizer import ByteBPE

holdout = runpy.run_path("scripts/fresh_holdout.py")


def previous():
    rows = {"train": ["old 1", "old 2"], "validation": ["valid"]}
    evidence = {
        "split_rows": {k: len(v) for k, v in rows.items()},
        "source_sha256": sha256(json.dumps(rows).encode()).hexdigest(),
    }
    return rows, evidence


def stream(rows):
    return {k: ({"text": s} for s in values) for k, values in rows.items()}


def test_fresh_selection_excludes_both_prefixes_and_new_duplicates():
    rows, evidence = previous()
    rows["train"].extend([" old 2 ", "fresh", "valid", "fresh", "new", "last", "unseen"])
    rows["validation"].append("unused validation")
    docs, prior, skipped = holdout["select"](stream(rows), evidence, count=3)
    assert docs == ["fresh", "new", "last"]
    assert prior == ["old 1", "old 2", "valid"]
    assert skipped == [2, 4, 5]


@pytest.mark.parametrize("changed", ["train", "validation"])
def test_drift_rejected(changed):
    rows, evidence = previous()
    rows[changed][0] = "changed"
    with pytest.raises(ValueError, match="prefix"):
        holdout["select"](stream(rows), evidence, count=1)


def test_reject_short_or_repeated_extension():
    rows, evidence = previous()
    rows["train"].extend(["old 1"] * 5 + ["outside", "bounds"])
    with pytest.raises(ValueError, match="insufficient"):
        holdout["select"](stream(rows), evidence, count=2)


def test_inverted_index_matches_all_pairs():
    fresh = ["a b c d e f g", "A b c d e f", "c d e f", "unrelated clean document"]
    prior = ["A B C D E F", "a b c d", "yet another example"]
    report = holdout["similarity"](fresh, prior)
    for group, pairs in [
        ("within_fresh", combinations(fresh, 2)),
        ("fresh_vs_prior", product(fresh, prior)),
    ]:
        scores = []
        for a, b in pairs:
            x, y = _shingles(a), _shingles(b)
            scores.append(len(x & y) / len(x | y))
        assert report[group] == {
            "pairs": len(scores),
            "max_jaccard": max(scores),
            "jaccard_ge_0.8": sum(x >= 0.8 for x in scores),
        }


def test_packed_holdout_matches_corpus_convention(tmp_path):
    tokenizer = ByteBPE.train(["only training data"], 265)
    texts = ["初めまして", "an unseen story", "🦊"]
    data = holdout["pack"](tmp_path, texts, tokenizer)
    packed = np.fromfile(tmp_path / "test.bin", dtype="<u2")
    assert data["dtype"] == "<u2"
    assert data["tokens"] == sum(data["document_lengths"]) == len(packed)
    assert data["bytes"] == sum(len(t.encode()) for t in texts)
    assert data["sha256"] == sha256(packed).hexdigest()
    assert data["document_lengths"] == [len(tokenizer.encode(t)) + 2 for t in texts]
    assert packed.tolist() == [i for t in texts for i in [1, *tokenizer.encode(t), 2]]
