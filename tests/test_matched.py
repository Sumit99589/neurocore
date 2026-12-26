import json
import math
from collections import Counter
from hashlib import sha256
from itertools import pairwise

import pytest
import torch

from neurocore.config import Config
from neurocore.data import prepare
from neurocore.evaluation.matched import _SampledBigram, matched_score
from neurocore.training import train


@pytest.fixture
def training_run(tmp_path):
    cfg = Config(
        seed=17,
        data={"limit": 40, "cache_dir": str(tmp_path / "cache")},
        model={"dim": 16, "hidden": 32, "layers": 1, "context": 7, "vocab_size": 300},
        train={
            "device": "cpu",
            "threads": 1,
            "steps": 4,
            "validate_every": 2,
            "batch_size": 3,
            "accumulation": 2,
            "validation_tokens": 32,
            # Keep the validation optimum at the first check, before the final update.
            "lr": 1e-50,
        },
    )
    return cfg, train(cfg, tmp_path / "runs")


def test_matches_manual_window_counts_and_likelihood(training_run, monkeypatch):
    cfg, run = training_run
    assert json.loads((run / "best.json").read_text())["checkpoint"] == "step-000002"
    corpus = prepare(cfg.data, cfg.model.vocab_size, cfg.seed)
    data = corpus.tokens("train").tolist()
    generator = torch.Generator().manual_seed(cfg.seed)
    # Independent replay from raw indices. Preserve within-document and packed
    # transitions when present, never connect the end of one draw to the next.
    pairs = []
    for _ in range(2 * 2):
        starts = torch.randint(len(data) - 7, (3,), generator=generator)
        for start in starts.tolist():
            pairs.extend(pairwise(data[start : start + 8]))
    counts = Counter(pairs)
    outgoing = Counter(a for a, _ in pairs)
    vocab = cfg.model.vocab_size
    sampled = _SampledBigram(corpus, cfg, 2)
    assert sampled.pairs == {a * vocab + b: n for (a, b), n in counts.items()}
    assert sampled.outgoing == outgoing

    def forbidden(*args, **kwargs):
        pytest.fail("replaying draws must not load optimizer state")

    monkeypatch.setattr(torch, "load", forbidden)
    before = torch.get_rng_state()
    report = matched_score(run, "validation")
    assert torch.equal(before, torch.get_rng_state())
    held_out = corpus.tokens("validation").tolist()
    nll = -math.fsum(
        math.log((counts[a, b] + 0.1) / (outgoing[a] + 0.1 * vocab)) for a, b in pairwise(held_out)
    )
    size = sum(len(corpus.tokenizer.token_bytes(i)) for i in held_out[1:])
    assert report["training_targets"] == len(pairs) == 84
    assert report["observed_pairs"] == len(counts)
    assert report["steps"] == 2
    assert report["alpha"] == 0.1
    assert report["tokens"] == len(held_out) - 1
    assert report["bytes"] == size
    assert report["loss"] == pytest.approx(nll / (len(held_out) - 1))
    assert report["perplexity"] == pytest.approx(math.exp(report["loss"]))
    assert report["bits_per_byte"] == pytest.approx(nll / (size * math.log(2)))
    encoded = b"".join((a * vocab + b).to_bytes(4, "little") for a, b in pairs)
    assert report["sampled_pairs_sha256"] == sha256(encoded).hexdigest()


def test_reject_inconsistent_replay(training_run):
    _, run = training_run
    with pytest.raises(ValueError, match="validation or test"):
        matched_score(run, "train")
    metrics = run / "metrics.jsonl"
    rows = [json.loads(line) for line in metrics.read_text().splitlines()]
    rows[1]["tokens"] += 1
    metrics.write_text("".join(json.dumps(row) + "\n" for row in rows))
    with pytest.raises(ValueError, match="token budget"):
        matched_score(run, "validation")
    system = run / "system.json"
    info = json.loads(system.read_text())
    system.write_text(json.dumps(info | {"world_size": 2}))
    with pytest.raises(ValueError, match="single-process"):
        matched_score(run, "validation")


def test_no_random_draw_replay_for_single_pass(training_run):
    _, run = training_run
    path = run / "config.json"
    settings = json.loads(path.read_text())
    settings["train"]["sampling"] = "single_pass"
    path.write_text(json.dumps(settings))
    with pytest.raises(ValueError, match="replacement"):
        matched_score(run, "validation")
