"""Replay a full pass independently, using only trusted local runs and training data.

This checks the deterministic sampler, saved order hash, log counters and checkpoint
progress. Replayed token pairs are not a separate trace captured during training.
"""

import argparse
import json
import math
from hashlib import sha256
from pathlib import Path

import numpy as np
import torch
import yaml

from neurocore.config import load_config
from neurocore.data.epoch import ShuffledPass
from neurocore.data.pipeline import restore_corpus
from neurocore.training.runtime import write_json


def read(path):
    return json.loads(path.read_text())


def replay(data, cfg, recorded):
    """Reconstruct a permutation of aligned blocks; compare each padded x/y batch."""
    width, size = cfg.model.context, cfg.train.batch_size
    targets = len(data) - 1
    n, tail = divmod(targets, width)
    rng = torch.Generator().manual_seed(cfg.seed)
    order = torch.randperm(n, generator=rng).tolist()
    if tail:
        order.append(n)
    starts = np.array(order, dtype="<i8") * width
    digest = sha256(starts).hexdigest()
    expected = dict(order_sha256=digest, targets=targets, windows=len(order), steps=cfg.train.steps)
    if recorded != expected or cfg.train.steps != math.ceil(len(order) / size):
        raise ValueError("pass manifest differs from seed or corpus")

    sampler = ShuffledPass(data, width, size, cfg.seed)
    # Check every transition *position*, including repeated word pairs at distinct offsets.
    offsets = (starts[:, None] + np.arange(width)).ravel()
    valid = offsets[:targets]
    if not np.all(np.bincount(valid, minlength=targets) == 1):
        raise ValueError("expected each adjacent position once")
    inputs = np.zeros(len(offsets), dtype=np.int64)
    labels = np.full(len(offsets), -100, dtype=np.int64)
    inputs[:targets], labels[:targets] = data[valid], data[valid + 1]
    for i in range(cfg.train.steps):
        chunk = slice(i * size * width, (i + 1) * size * width)
        x, y = sampler.batch(i)
        if not np.array_equal(x.numpy(), inputs[chunk].reshape(-1, width)) or not np.array_equal(
            y.numpy(), labels[chunk].reshape(-1, width)
        ):
            raise ValueError(f"training pairs or padding disagree at update {i + 1}")
    pairs = np.column_stack((inputs[:targets], labels[:targets])).astype("<u2")
    return {
        **expected,
        "unique_transition_positions": len(valid),
        "last_update_targets": targets - (cfg.train.steps - 1) * size * width,
        "ignored_padding": len(offsets) - targets,
        "replayed_pairs_u16le_sha256": sha256(pairs).hexdigest(),
    }


def verify_run(run, cfg, data):
    status = read(run / "status.json")
    t = cfg.train
    if status["status"] != "completed" or status["step"] != t.steps:
        raise ValueError(f"incomplete run {run}")
    if read(run / "config.json") != cfg.model_dump() or t.sampling != "single_pass":
        raise ValueError("unexpected run configuration")
    rows = [json.loads(line) for line in (run / "metrics.jsonl").read_text().splitlines()]
    if len(rows) != t.steps + 1:
        raise ValueError("incomplete log")
    for i, row in enumerate(rows):
        expected = min(i * cfg.model.context * t.batch_size, len(data) - 1)
        if row["step"] != i or row["tokens"] != expected:
            raise ValueError(f"progress mismatch at step {i}")
        if i:
            elapsed = row["step_seconds"]
            consumed = expected - rows[i - 1]["tokens"]
            if elapsed <= 0 or not math.isclose(row["tokens_per_sec"] * elapsed, consumed):
                raise ValueError(f"throughput mismatch at step {i}")
            if not all(math.isfinite(row[k]) for k in ("train_loss", "grad_norm", "lr")):
                raise ValueError(f"nonfinite metric at step {i}")
        if (i % t.validate_every == 0 or i == t.steps) and not math.isfinite(row["val_loss"]):
            raise ValueError(f"nonfinite validation at step {i}")

    checkpoint = run / f"step-{t.steps:06d}"
    state = torch.load(checkpoint / "resume.pt", weights_only=True, map_location="cpu")
    counts = {float(opt["step"]) for opt in state["optimizer"]["state"].values()}
    if (
        state["step"] != t.steps
        or state["scheduler"]["last_epoch"] != t.steps
        or counts != {t.steps}
    ):
        raise ValueError("checkpoint, scheduler or optimizer update count mismatch")
    return {
        "seed": cfg.seed,
        "weight_sha256": sha256((checkpoint / "model.safetensors").read_bytes()).hexdigest(),
        "checkpoint_updates": state["step"],
        "metrics_rows": len(rows),
        **replay(data, cfg, read(run / "pass.json")),
    }


def audit():
    plan = yaml.safe_load(Path("experiments/full.yaml").read_text())
    if plan["seeds"] != [42, 43, 44]:
        raise ValueError("unexpected study seeds")
    reference = read(Path("reports/raw/micro/selection.json"))
    evidence = []
    for seed in plan["seeds"]:
        run = Path("runs") / f"full-{seed}"
        cfg = load_config(
            plan["base"], [*plan["overrides"], f"seed={seed}", f"train.run={run.name}"]
        )
        for file in ("dataset", "tokenizer"):
            if (
                sha256((run / f"{file}.json").read_bytes()).hexdigest()
                != reference[f"{file}_sha256"]
            ):
                raise ValueError("training manifest or tokenizer changed since the earlier study")
        data = restore_corpus(run, cfg, "validation").tokens("train")
        if cfg.train.steps != 4103 or len(data) - 1 != 1_050_320:
            raise ValueError("unexpected training budget")
        evidence.append(verify_run(run, cfg, data))
    if len({row["order_sha256"] for row in evidence}) != len(evidence):
        raise ValueError("expected distinct window permutations")
    return {
        "method": "Sampler replay against independently reconstructed positions and training logs",
        "train_sha256": sha256(data).hexdigest(),
        "tokenizer_sha256": reference["tokenizer_sha256"],
        "runs": evidence,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=Path("artifacts/full/coverage.json"))
    output = parser.parse_args().output
    torch.set_num_threads(1)
    result = audit()
    output.parent.mkdir(parents=True, exist_ok=True)
    write_json(output, result)
    print(json.dumps(result, indent=2))
