"""Recalculate published aggregate statistics from per-seed logs, with no model downloads."""

import json
import math
from hashlib import sha256
from pathlib import Path
from statistics import mean, stdev

import pytest

ROOT = Path("reports/raw/micro")


def read(path):
    return json.loads(path.read_text())


@pytest.mark.parametrize("split", ["validation", "test"])
def test_cohort_and_scores(split):
    archive = read(ROOT / "selection.json")
    scores = read(ROOT / "summary.json")[split]
    sampler = {item["seed"]: item for item in read(ROOT / "sampler_audit.json")}
    selections = archive["selections"]
    assert [s["seed"] for s in selections] == [42, 43, 44]
    assert len({s["weight_sha256"] for s in selections}) == 3
    rows = []
    for item in selections:
        seed = item["seed"]
        folder = ROOT / f"seed-{seed}"
        manifest = folder / "dataset.json"
        assert sha256(manifest.read_bytes()).hexdigest() == archive["dataset_sha256"]
        data = read(manifest)
        assert data["excluded_source_prefix"] == 20 and data["excluded_validation_prefix"] == 2
        assert data["splits"]["train"]["documents"] == 4500
        check = data["splits"][split]
        assert check["documents"] == 500
        history = [json.loads(r) for r in (folder / "metrics.jsonl").read_text().splitlines()]
        assert [r["step"] for r in history] == list(range(501))
        selected = min((r for r in history[1:] if "val_loss" in r), key=lambda r: r["val_loss"])
        assert selected["step"] == item["step"] and selected["val_loss"] == item["val_loss"]
        row = read(folder / f"{split}.json")
        rows.append(row)
        assert row["checkpoint"] == item["checkpoint"]
        assert row["documents_sha256"] == check["documents_sha256"]
        assert row["bigram"] == scores["bigram"]
        assert row["matched_bigram"]["training_targets"] == selected["tokens"]
        assert sampler[seed]["checkpoint_sampler_state_match"]
        assert (
            row["matched_bigram"]["sampled_pairs_sha256"] == sampler[seed]["sampled_pairs_sha256"]
        )
        for model in (row, row["bigram"], row["matched_bigram"]):
            assert model["tokens"] == check["tokens"] - 1 == scores["tokens"]
            assert model["bytes"] == check["bytes"] == scores["bytes"]
            assert model["perplexity"] == pytest.approx(math.exp(model["loss"]))
            bpb = model["loss"] * model["tokens"] / model["bytes"] / math.log(2)
            assert model["bits_per_byte"] == pytest.approx(bpb)
    for name in ["micro", "matched_bigram"]:
        models = rows if name == "micro" else [r[name] for r in rows]
        for key in ("loss", "perplexity", "bits_per_byte"):
            values = [r[key] for r in models]
            assert scores[name][key] == pytest.approx(dict(mean=mean(values), sd=stdev(values)))
