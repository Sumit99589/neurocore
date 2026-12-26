"""Cross-check the portable study evidence without network access or model weights."""

import importlib
import json
import math
from hashlib import sha256
from pathlib import Path
from statistics import mean, stdev

import numpy as np
import pytest
import yaml

from neurocore.evaluation.paired import bootstrap

ROOT = Path("reports/raw/sampling")
PLAN = yaml.safe_load(Path("experiments/sampling.yaml").read_text())


def read(path):
    return json.loads(path.read_text())


def test_blind_scores_replay(monkeypatch):
    monkeypatch.syspath_prepend(str(Path("scripts").resolve()))
    tool = importlib.import_module("blind_sampling")
    scores = tool.unmask(ROOT)
    assert scores == read(ROOT / "review.json")
    assert scores["items"] == 108 and scores["ratings"] == 324
    assert all(r["wins"] + r["ties"] + r["losses"] == 36 for r in scores["contrasts"].values())
    assert all(0 <= r["exact"] <= 1 for r in scores["agreement"].values())
    prompts = read(Path(PLAN["generation"]["prompts"]))
    records = read(ROOT / "samples.json")
    for s in PLAN["seeds"]:
        for i, p in enumerate(prompts):
            items = [r for r in records if r["seed"] == s and r["prompt_id"] == p["id"]]
            assert {r["arm"] for r in items} == set(PLAN["arms"])
            for item in items:
                assert item["criterion"] == p["criterion"] and item["prompt"] == p["prompt"]
                assert item["sampling_seed"] == 8100 + 100 * (s - 42) + i
                assert 1 <= len(item["ids"]) <= 64
                assert item["eos"] or len(item["ids"]) == 64
    assert (
        len(
            {
                tuple(v["id"] for v in read(ROOT / f"blind/packet-{i}.json")["items"])
                for i in [1, 2, 3, "external"]
            }
        )
        == 4
    )


def test_coverage_and_order():
    frozen = read(ROOT / "selection.json")
    assert frozen["protocol"] == PLAN
    assert len({r["weight_sha256"] for r in frozen["selections"]}) == 9
    coverage = read(ROOT / "coverage.json")
    assert len(coverage["runs"]) == 9
    assert coverage["identical_lr_schedules"] and coverage["matched_final_cpu_rng_by_seed"]
    ref = read(ROOT.parent / "full/selection.json")
    assert frozen["tokenizer_sha256"] == ref["tokenizer_sha256"] == coverage["tokenizer_sha256"]
    assert frozen["dataset_sha256"] == ref["dataset_sha256"]
    assert frozen["controls"] == ref["controls"]
    for seed in PLAN["seeds"]:
        rows = [r for r in coverage["runs"] if r["seed"] == seed]
        assert {r["arm"] for r in rows} == set(PLAN["arms"])
        assert len({r["final_cpu_rng_sha256"] for r in rows}) == 1
        assert len({r["initial_loss"] for r in rows}) == 1
        histories = []
        for row in rows:
            arm = row["arm"]
            folder = ROOT / f"{arm}-{seed}"
            assert (
                sha256((folder / "dataset.json").read_bytes()).hexdigest()
                == frozen["dataset_sha256"]
            )
            assert row["steps"] == 4103 and row["targets"] == 1050320
            assert row["last_update_targets"] == 208 and row["ignored_padding"] == 48
            assert row["unique_positions"] + row["duplicate_draws"] == row["targets"]
            assert (row["unique_positions"] == row["targets"]) == (arm == "full")
            if arm == "random":
                assert row["corpus_batch_match"] is True
            if arm == "full":
                assert row["weight_sha256"] == next(
                    r["weight_sha256"] for r in ref["selections"] if r["seed"] == seed
                )
            cfg = read(folder / "config.json")
            assert cfg["train"]["sampling"] == PLAN["arms"][arm]
            log = [json.loads(s) for s in (folder / "metrics.jsonl").read_text().splitlines()]
            assert len(log) == 4104
            assert [s["tokens"] for s in log] == [min(i * 256, 1050320) for i in range(4104)]
            lrs = [s["lr"] for s in log[1:]]
            assert sha256(np.array(lrs, dtype="<f8")).hexdigest() == row["lr_sha256"]
            histories.append(lrs)
        assert histories[0] == histories[1] == histories[2]


def test_paired_scores():
    summary = read(ROOT / "summary.json")
    blocks = read(ROOT / "blocks.json")
    manifest = read(ROOT / "holdout.json")
    assert manifest["exact_prior_overlap"] == manifest["exact_within_fresh"] == 0
    assert (
        manifest["source_start"] == read(ROOT.parent / "full/holdout.json")["source_stop_exclusive"]
    )
    assert sum(manifest["document_lengths"]) - 1 == summary["tokens"] == sum(blocks["targets"])
    assert len(blocks["targets"]) == 50
    for arm in PLAN["arms"]:
        vals = [read(ROOT / f"{arm}-{s}/score.json") for s in PLAN["seeds"]]
        for split in ("test", "validation"):
            for key in ("loss", "perplexity", "bits_per_byte"):
                seq = [v[split][key] for v in vals]
                assert summary["arms"][arm][split][key] == pytest.approx(
                    dict(mean=mean(seq), sd=stdev(seq))
                )
        for v in vals:
            assert v["test"]["tokens"] == summary["tokens"]
            assert v["test"]["perplexity"] == pytest.approx(math.exp(v["test"]["loss"]))
            assert v["test"]["bytes"] == summary["bytes"]
        nll = sum(blocks["nll"][arm]) / summary["tokens"]
        assert nll == pytest.approx(summary["arms"][arm]["test"]["loss"]["mean"])
    # The inference exports must reproduce every held-out score and all 108 generations.
    checks = read(ROOT / "verification.json")
    runs = {f"{arm}-{seed}" for arm in PLAN["arms"] for seed in PLAN["seeds"]}
    assert len(checks) == len(runs) and {r["run"] for r in checks} == runs
    for check in checks:
        assert check["hashes_match"] and check["matched_generations"] == 12
        expected = read(ROOT / check["run"] / "score.json")["test"]
        assert check["test"]["tokens"] == expected["tokens"]
        assert check["test"]["bytes"] == expected["bytes"]
        assert abs(check["test"]["loss"] - expected["loss"]) == check["absolute_error"] < 2e-6
    spec = PLAN["bootstrap"]
    for contrast, data in summary["contrasts"].items():
        a, b = contrast.split("_minus_")
        other = bootstrap(blocks, a, spec["seed"], spec["replicates"])[b]
        assert data["ci95"] == pytest.approx(other["ci95"])
        assert data["delta"] == pytest.approx(mean(data["seed_deltas"]))
        assert data["delta"] == pytest.approx(other["delta"])
    for arm, parts in summary["exposure"].items():
        n = sum(r["targets"] for r in parts.values())
        assert n == 3 * 512 * 128
        for field, code in (("shuffled", "full"), ("other", arm)):
            loss = sum(r["targets"] * r[field] for r in parts.values()) / n
            assert loss == pytest.approx(summary["arms"][code]["panel_loss"])
