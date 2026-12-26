"""Offline audit checks using synthetic, intentionally repetitive token streams."""

import runpy
from hashlib import sha256

import numpy as np
import pytest
import torch

from neurocore.config import Config
from neurocore.data.epoch import WindowPlan

audit = runpy.run_path("scripts/audit_sampling.py")


def fixture(arm):
    return Config(
        seed=42,
        model={"context": 8},
        train=dict(
            steps=3,
            batch_size=2,
            validate_every=2,
            lr=0.001,
            warmup=1,
            sampling=audit["ARMS"][arm],
        ),
    )


@pytest.mark.parametrize("arm", ["full", "aligned", "random"])
def test_replay_coverage(arm):
    cfg = fixture(arm)
    data = np.ones(46, dtype="<u2")
    plan = WindowPlan(data, 8, 2, cfg.seed, cfg.train.sampling)
    details = dict(order_sha256=plan.digest, steps=3, targets=45, windows=6)
    row = audit["replay"](arm, cfg, data, details)
    seen = [i for s in plan.starts for i in range(s, s + 8)][:45]
    assert row["unique_positions"] == len(set(seen))
    assert row["missing_positions"] == row["duplicate_draws"] == 45 - len(set(seen))
    assert row["positions_drawn_multiple_times"] == sum(seen.count(i) > 1 for i in set(seen))
    assert row["last_update_targets"] == 13 and row["ignored_padding"] == 3
    if arm == "random":
        assert row["corpus_batch_match"] and row["aligned_windows"] < 6
    else:
        assert row["aligned_windows"] == 6
    if arm == "full":
        assert row["unique_positions"] == 45
    with pytest.raises(ValueError, match="order"):
        audit["replay"](arm, cfg, data, {**details, "order_sha256": "changed"})


def test_replay_detects_bad_tail(monkeypatch):
    cfg = fixture("random")
    data = np.arange(46)
    plan = WindowPlan(data, 8, 2, cfg.seed, cfg.train.sampling)
    details = dict(order_sha256=plan.digest, steps=3, targets=45, windows=6)
    batch = WindowPlan.batch

    def corrupt(self, index):
        x, y = batch(self, index)
        if index == 2:
            y[-1, -1] = 0
        return x, y

    monkeypatch.setattr(WindowPlan, "batch", corrupt)
    with pytest.raises(ValueError, match="padding"):
        audit["replay"]("random", cfg, data, details)


def test_exact_lr_tokens_and_initial_validation():
    check = audit["progress"]
    cfg = fixture("aligned")
    rates = [0.001, 0.001, 0.001 * (0.55 - 0.45)]
    rows = [dict(step=0, tokens=0, val_loss=4.0)]
    for i, lr in enumerate(rates, 1):
        row = dict(step=i, tokens=min(45, i * 16), lr=lr, train_loss=4, grad_norm=1)
        if i >= 2:
            row["val_loss"] = 3.0
        rows.append(row)
    assert check(rows, cfg, 45, 4.0) == sha256(np.asarray(rates, dtype="<f8")).hexdigest()
    with pytest.raises(ValueError, match="initial"):
        check(rows, cfg, 45, 4.1)
    with pytest.raises(ValueError, match="progress"):
        check(rows, cfg, 46, 4.0)
    rows[2]["lr"] = np.nextafter(rows[2]["lr"], 0)
    with pytest.raises(ValueError, match="learning rate"):
        check(rows, cfg, 45, 4.0)


def test_resume_progress_and_random_state(tmp_path):
    cfg = fixture("full")
    rng = torch.Generator().manual_seed(cfg.seed)
    state = dict(
        step=3,
        device="cpu",
        scheduler={"last_epoch": 3},
        optimizer={"state": {0: {"step": torch.tensor(3)}}},
        random=[dict(cpu=rng.get_state(), sampler=rng.get_state())],
    )
    torch.save(state, tmp_path / "resume.pt")
    check = audit["checkpoint_rng"]
    assert check(tmp_path, cfg) == sha256(rng.get_state().numpy()).hexdigest()
    state["scheduler"]["last_epoch"] = 2
    torch.save(state, tmp_path / "resume.pt")
    with pytest.raises(ValueError, match="update mismatch"):
        check(tmp_path, cfg)
