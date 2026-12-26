"""Exact replay of an interrupted, shuffled single pass on offline fixtures."""

import json
import math
import runpy

import pytest
import torch

from neurocore.config import Config
from neurocore.data import prepare
from neurocore.training import load_checkpoint, train

verify_run = runpy.run_path("scripts/audit_full.py")["verify_run"]


def test_single_pass_resume_and_audit(tmp_path):
    cfg = Config(
        data=dict(cache_dir=str(tmp_path / "cache"), limit=7),
        model=dict(vocab_size=259, layers=1, dim=16, hidden=32, context=64, dropout=0.2),
        train=dict(
            sampling="single_pass",
            threads=1,
            device="cpu",
            batch_size=2,
            sample_every=0,
            validate_every=3,
            validation_tokens=32,
            save_every=3,
            warmup=1,
        ),
    )
    data = prepare(cfg.data, cfg.model.vocab_size, cfg.seed).tokens("train")
    count = len(data) - 1
    steps = math.ceil(count / 128)
    assert steps >= 3 and count % 64
    cfg = cfg.model_copy(update={"train": cfg.train.model_copy(update={"steps": steps})})
    uninterrupted = train(cfg, tmp_path / "uninterrupted")
    resumed = train(cfg, tmp_path / "resumed", stop_after=2)
    with pytest.raises(ValueError, match="incomplete run"):
        verify_run(resumed, cfg, data)
    manifest = resumed / "pass.json"
    raw = manifest.read_text()
    manifest.write_text(json.dumps({**json.loads(raw), "order_sha256": "invalid"}))
    with pytest.raises(ValueError, match="window order"):
        train(resume=resumed / "step-000002")
    manifest.write_text(raw)
    train(resume=resumed / "step-000002")
    report = verify_run(resumed, cfg, data)
    assert report["unique_transition_positions"] == count
    assert report["ignored_padding"] == -count % 64
    assert report["last_update_targets"] == count % 128
    assert report["checkpoint_updates"] == steps
    checkpoint = f"step-{steps:06d}"
    expected, _ = load_checkpoint(uninterrupted / checkpoint)
    actual, _ = load_checkpoint(resumed / checkpoint)
    for a, b in zip(expected.parameters(), actual.parameters(), strict=True):
        assert torch.equal(a, b)
    log = resumed / "metrics.jsonl"
    rows = log.read_text().splitlines()
    rows[-1] = json.dumps({**json.loads(rows[-1]), "tokens": steps * 128})
    log.write_text("\n".join(rows) + "\n")
    with pytest.raises(ValueError, match="progress mismatch"):
        verify_run(resumed, cfg, data)
