"""Replay the nine registered schedules using trusted local checkpoints, without scoring.

Coverage counts refer to positions in the training stream. A repeated position is
counted once for each visit after its first. Terminal RNG agreement is a check on
consumption, not a record of the dropout mask at each individual update.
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
from neurocore.data import Corpus
from neurocore.data.epoch import WindowPlan
from neurocore.training.runtime import write_json

ARMS = {"full": "single_pass", "aligned": "aligned_draws", "random": "offset_draws"}
ARCHIVE = Path("reports/raw/full")


def read(path):
    return json.loads(path.read_text())


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


class Positions(Corpus):
    """Exercise the original Corpus.batch on position IDs, even when text repeats."""

    def __init__(self, targets):
        self.indices = np.arange(targets + 1)

    def tokens(self, split):
        return self.indices


def reconstruct(arm, seed, targets, width, size):
    rng = torch.Generator().manual_seed(seed)
    n, tail = divmod(targets, width)
    if arm == "random":
        corpus = Positions(targets)
        order = []
        for _ in range(0, math.ceil(targets / width), size):
            x, y = corpus.batch("train", size, width, rng)
            if not torch.equal(x + 1, y):
                raise ValueError("Corpus.batch targets do not follow inputs")
            order.extend(x[:, 0].tolist())
        return np.array(order[: math.ceil(targets / width)], dtype="<i8")
    if arm == "full":
        order = torch.randperm(n, generator=rng).tolist()
    elif arm == "aligned":
        order = [torch.randint(n, (), generator=rng).item() for _ in range(n)]
    else:
        raise ValueError("unknown study arm")
    if tail:
        order.append(n)
    return np.array(order, dtype="<i8") * width


def replay(arm, cfg, data, recorded):
    """Compare every input and label, including masked slots, to the independent schedule."""
    targets = len(data) - 1
    width, size = cfg.model.context, cfg.train.batch_size
    starts = reconstruct(arm, cfg.seed, targets, width, size)
    manifest = dict(
        order_sha256=sha256(starts).hexdigest(),
        targets=targets,
        steps=math.ceil(len(starts) / size),
        windows=len(starts),
    )
    plan = WindowPlan(data, width, size, cfg.seed, cfg.train.sampling)
    if (
        recorded != manifest
        or plan.steps != cfg.train.steps
        or not np.array_equal(plan.starts, starts)
    ):
        raise ValueError("recorded order, schedule or step count mismatch")
    # Truncate by draw count. The final offset draw can start anywhere in the stream.
    positions = (starts[:, None] + np.arange(width)).ravel()[:targets]
    counts = np.bincount(positions, minlength=targets)
    if (
        len(positions) != targets
        or len(counts) != targets
        or (arm == "full" and np.any(counts != 1))
    ):
        raise ValueError("invalid coverage")
    unique = int(np.count_nonzero(counts))
    pairs = np.column_stack((data[positions], data[positions + 1])).astype("<u2")
    expected = np.empty((len(starts) * width, 2), dtype=np.int64)
    expected[:targets] = pairs
    expected[targets:] = (0, -100)
    for i in range(plan.steps):
        x, y = plan.batch(i)
        block = expected[i * size * width : (i + 1) * size * width].reshape(-1, width, 2)
        if not np.array_equal(x.numpy(), block[:, :, 0]) or not np.array_equal(
            y.numpy(), block[:, :, 1]
        ):
            raise ValueError(f"wrong input, label or padding at update {i + 1}")
    return {
        **manifest,
        "unique_positions": unique,
        "coverage_fraction": unique / targets,
        "duplicate_draws": int(np.maximum(counts - 1, 0).sum()),
        "positions_drawn_multiple_times": int(np.count_nonzero(counts > 1)),
        "missing_positions": int(np.count_nonzero(counts == 0)),
        "aligned_windows": int(np.count_nonzero(starts % width == 0)),
        "last_update_targets": targets - (plan.steps - 1) * size * width,
        "ignored_padding": len(expected) - targets,
        "replayed_pairs_u16le_sha256": sha256(pairs).hexdigest(),
        "corpus_batch_match": True if arm == "random" else None,
    }


def progress(rows, cfg, targets, initial_loss):
    t = cfg.train
    if len(rows) != t.steps + 1 or rows[0]["val_loss"] != initial_loss:
        raise ValueError("incomplete history or unequal initial validation loss")
    for step, row in enumerate(rows):
        if row["step"] != step or row["tokens"] != min(
            targets, step * cfg.model.context * t.batch_size
        ):
            raise ValueError(f"incorrect progress at step {step}")
        validate = step % t.validate_every == 0 or step == t.steps
        if validate != ("val_loss" in row) or (validate and not math.isfinite(row["val_loss"])):
            raise ValueError(f"incorrect validation schedule at step {step}")
        if not step:
            continue
        if step <= t.warmup:
            factor = step / t.warmup
        else:
            phase = (step - t.warmup - 1) / max(1, t.steps - t.warmup - 1)
            factor = 0.55 + 0.45 * math.cos(math.pi * phase)
        if row["lr"] != t.lr * factor:
            raise ValueError(f"wrong learning rate at step {step}")
        if not all(math.isfinite(row[key]) for key in ("train_loss", "grad_norm")):
            raise ValueError(f"nonfinite update at step {step}")
    return sha256(np.array([r["lr"] for r in rows[1:]], dtype="<f8")).hexdigest()


def checkpoint_rng(path, cfg):
    state = torch.load(path / "resume.pt", weights_only=True, map_location="cpu", mmap=True)
    steps = cfg.train.steps
    counts = {float(v["step"]) for v in state["optimizer"]["state"].values()}
    if state["step"] != steps or state["scheduler"]["last_epoch"] != steps or counts != {steps}:
        raise ValueError("optimizer, scheduler or checkpoint update mismatch")
    # Each WindowPlan uses a private generator. The fallback sampler must be untouched.
    (random,) = state["random"]
    original = torch.Generator().manual_seed(cfg.seed).get_state()
    if state["device"] != "cpu" or not torch.equal(random["sampler"], original):
        raise ValueError("unexpected device or fallback sampler used")
    return sha256(random["cpu"].numpy()).hexdigest()


def verify(arm, cfg, data, archive, original, coverage):
    run = Path("runs") / cfg.train.run
    status = read(run / "status.json")
    if status["status"] != "completed" or status["step"] != cfg.train.steps:
        raise ValueError(f"incomplete run {run}")
    if read(run / "config.json") != cfg.model_dump():
        raise ValueError(f"configuration mismatch {run}")
    for name in ("dataset", "tokenizer"):
        if digest(run / f"{name}.json") != archive[f"{name}_sha256"]:
            raise ValueError(f"{name} differs from frozen study")
    rows = [json.loads(line) for line in (run / "metrics.jsonl").read_text().splitlines()]
    rates = progress(rows, cfg, len(data) - 1, original["initial_loss"])
    path = run / f"step-{cfg.train.steps:06d}"
    row = {
        "arm": arm,
        "seed": cfg.seed,
        "weight_sha256": digest(path / "model.safetensors"),
        "final_cpu_rng_sha256": checkpoint_rng(path, cfg),
        "lr_sha256": rates,
        "initial_loss": rows[0]["val_loss"],
        **replay(arm, cfg, data, read(run / "pass.json")),
    }
    if arm == "full":
        if (
            row["weight_sha256"] != original["weight_sha256"]
            or rows[-1]["val_loss"] != original["val_loss"]
        ):
            raise ValueError("frozen full endpoint changed")
        for field in (
            "order_sha256",
            "replayed_pairs_u16le_sha256",
            "steps",
            "targets",
            "weight_sha256",
        ):
            if row[field] != coverage[field]:
                raise ValueError(f"archived full-pass {field} changed")
    return row


def audit():
    plan = yaml.safe_load(Path("experiments/sampling.yaml").read_text())
    base = yaml.safe_load(Path(plan["reference"]).read_text())
    archive = read(ARCHIVE / "selection.json")
    coverage = read(ARCHIVE / "coverage.json")
    if plan["arms"] != ARMS or plan["seeds"] != [42, 43, 44] or plan["seeds"] != base["seeds"]:
        raise ValueError("unexpected arms or seeds")
    # Read only the cached training stream and validation fingerprint. Never fetch the dataset.
    manifest = read(ARCHIVE / "seed-42/dataset.json")
    cache = Path(read(ARCHIVE / "seed-42/config.json")["data"]["cache_dir"])
    folder = next((p.parent for p in cache.glob("*/metadata.json") if read(p) == manifest), None)
    if folder is None:
        raise ValueError("missing original packed corpus")
    train = np.memmap(folder / "train.bin", mode="r", dtype=manifest["dtype"])
    if (
        sha256(train).hexdigest() != coverage["train_sha256"]
        or digest(folder / "validation.bin") != manifest["splits"]["validation"]["sha256"]
        or len(train) - 1 != plan["training_targets"]
    ):
        raise ValueError("changed training or validation stream")
    runs = []
    for seed in plan["seeds"]:
        original = next(row for row in archive["selections"] if row["seed"] == seed)
        frozen = next(row for row in coverage["runs"] if row["seed"] == seed)
        cfg = load_config(
            base["base"], [*base["overrides"], f"seed={seed}", f"train.run=full-{seed}"]
        )
        if (
            cfg.model_dump() != read(ARCHIVE / f"seed-{seed}/config.json")
            or cfg.train.steps != plan["endpoint"]
            or cfg.train.steps != original["step"]
            or len(train) - 1 != original["training_targets"]
        ):
            raise ValueError("changed registered training protocol")
        for arm, mode in ARMS.items():
            settings = cfg.train.model_copy(update={"sampling": mode, "run": f"{arm}-{seed}"})
            current = cfg.model_copy(update={"train": settings})
            runs.append(verify(arm, current, train, archive, original, frozen))
        if len({row["final_cpu_rng_sha256"] for row in runs[-len(ARMS) :]}) != 1:
            raise ValueError(f"terminal CPU RNG states differ at seed {seed}")
    if len({row["lr_sha256"] for row in runs}) != 1:
        raise ValueError("unmatched learning rates")
    return {
        "method": "Deterministic schedule replay, checked against manifests, logs and local resume states",
        "train_sha256": coverage["train_sha256"],
        "tokenizer_sha256": archive["tokenizer_sha256"],
        "identical_lr_schedules": True,
        "matched_initial_loss_by_seed": True,
        "matched_final_cpu_rng_by_seed": True,
        "runs": runs,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=Path("artifacts/sampling/coverage.json"))
    destination = parser.parse_args().output
    torch.set_num_threads(1)
    evidence = audit()
    destination.parent.mkdir(parents=True, exist_ok=True)
    write_json(destination, evidence)
    print(destination)
