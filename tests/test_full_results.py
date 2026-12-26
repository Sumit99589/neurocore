"""Check archived endpoint identities, arithmetic and independent sources of uncertainty."""

import json
import math
from hashlib import sha256
from pathlib import Path
from statistics import mean, stdev

import numpy as np
import pytest
import yaml

from neurocore.evaluation.paired import bootstrap

ROOT = Path("reports/raw/full")
OLD = Path("reports/raw/micro")


def read(path):
    return json.loads(path.read_text())


def test_frozen_protocol_and_training_coverage():
    plan = yaml.safe_load(Path("experiments/full.yaml").read_text())
    archive = read(ROOT / "selection.json")
    prior = read(OLD / "selection.json")
    fresh = read(ROOT / "holdout.json")
    assert archive["protocol"] == plan
    assert archive["tokenizer_sha256"] == prior["tokenizer_sha256"] == fresh["tokenizer_sha256"]
    assert archive["dataset_sha256"] == prior["dataset_sha256"]
    assert archive["test_sha256"] == fresh["sha256"]
    assert fresh["prior_source_sha256"] == read(OLD / "evidence.json")["source_sha256"]
    assert fresh["source_start"] == fresh["prior_rows"]["train"] == 5020
    assert fresh["exact_prior_overlap"] == fresh["exact_within_fresh"] == 0
    assert len(fresh["document_lengths"]) == fresh["documents"] == 500
    assert sum(fresh["document_lengths"]) == fresh["tokens"]
    audits = read(ROOT / "coverage.json")["runs"]
    selected = archive["selections"]
    assert [s["seed"] for s in selected] == [42, 43, 44]
    assert len({s["order_sha256"] for s in audits}) == 3
    assert len({s["weight_sha256"] for s in selected}) == 3
    for s, old, coverage in zip(selected, prior["selections"], audits, strict=True):
        folder = ROOT / f"seed-{s['seed']}"
        assert (
            sha256((folder / "dataset.json").read_bytes()).hexdigest() == archive["dataset_sha256"]
        )
        assert s["seed"] == old["seed"] == coverage["seed"]
        assert s["weight_sha256"] == coverage["weight_sha256"]
        assert s["short_sha256"] == old["weight_sha256"]
        assert s["step"] == coverage["checkpoint_updates"] == 4103
        assert s["training_targets"] == coverage["unique_transition_positions"] == 1050320
        assert coverage["last_update_targets"] == 208 and coverage["ignored_padding"] == 48
        assert coverage["order_sha256"] == read(folder / "pass.json")["order_sha256"]
        rows = [json.loads(line) for line in (folder / "metrics.jsonl").read_text().splitlines()]
        assert [r["step"] for r in rows] == list(range(s["step"] + 1))
        assert [r["tokens"] for r in rows] == [min(i * 256, 1050320) for i in range(len(rows))]
        assert rows[-1]["val_loss"] == s["val_loss"]
        assert rows[0]["val_loss"] == s["initial_loss"] == old["initial_loss"]
        assert read(folder / "test.json")["documents_sha256"] == fresh["documents_sha256"]
        assert read(folder / "test.json")["checkpoint"] == s["checkpoint"]


def check_score(row, summary):
    assert row["tokens"] == summary["tokens"]
    assert row["bytes"] == summary["bytes"]
    assert row["perplexity"] == pytest.approx(math.exp(row["loss"]))
    assert row["bits_per_byte"] == pytest.approx(
        row["loss"] * row["tokens"] / math.log(2) / row["bytes"]
    )


@pytest.mark.parametrize("split", ["test", "validation"])
def test_aggregates(split):
    summary = read(ROOT / "summary.json")[split]
    controls = read(ROOT / "selection.json")["controls"]
    seeds = [read(ROOT / f"seed-{s}/{split}.json") for s in (42, 43, 44)]
    for name in ("bigram", "tuned_bigram", "discount_bigram", "ensemble"):
        check_score(summary[name], summary)
        if name in controls and split == "validation":
            assert summary[name]["loss"] == pytest.approx(
                min(s["loss"] for s in controls[name]["grid"])
            )
    if split == "test":
        assert summary["tokens"] == read(ROOT / "holdout.json")["tokens"] - 1
    models = {"micro": seeds}
    if split == "test":
        models["previous"] = [r["previous"] for r in seeds]
    else:
        for c, sensitivity in summary["context_sensitivity"].items():
            vals = [r["context_sensitivity"][c]["perplexity"] for r in seeds]
            assert sensitivity["perplexity"] == pytest.approx(dict(mean=mean(vals), sd=stdev(vals)))
        assert summary["micro"] == summary["context_sensitivity"]["128"]
    for name, rows in models.items():
        for r in rows:
            check_score(r, summary)
        for key in ("loss", "perplexity", "bits_per_byte"):
            vals = [r[key] for r in rows]
            assert summary[name][key] == pytest.approx(dict(mean=mean(vals), sd=stdev(vals)))
    assert summary["ensemble"]["loss"] <= summary["micro"]["loss"]["mean"] + 1e-10


def test_block_sums_and_pair_effects():
    summary = read(ROOT / "summary.json")["test"]
    blocks = read(ROOT / "blocks.json")
    plan = read(ROOT / "selection.json")["protocol"]["bootstrap"]
    assert len(blocks["targets"]) == 50
    assert sum(blocks["targets"]) == summary["tokens"]
    parts = summary["pair_analysis"].values()
    assert sum(r["targets"] for r in parts) == summary["tokens"]
    for key, sums in blocks["nll"].items():
        value = summary[key]["loss"]
        if key in ("micro", "previous"):
            value = value["mean"]
        assert np.sum(sums) / summary["tokens"] == pytest.approx(value)
        weighted = sum(r["targets"] * r["mean_nats"][key] for r in parts)
        assert weighted / summary["tokens"] == pytest.approx(value)
    replay = bootstrap(blocks, "micro", plan["seed"], plan["replicates"])
    for key, effect in summary["micro_minus_control_nats"].items():
        assert effect["ci95"] == pytest.approx(replay[key]["ci95"])
        assert effect["delta"] == pytest.approx(replay[key]["delta"])
        assert effect["blocks_favoring_reference"] == replay[key]["blocks_favoring_reference"]
