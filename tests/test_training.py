import json

import pytest
import torch

from neurocore.config import Config
from neurocore.training import load_checkpoint, train
from neurocore.training.runtime import check_precision, records
from neurocore.training.validation import windows


def tiny(tmp_path, **options):
    opts = dict(
        steps=6,
        threads=1,
        accumulation=2,
        batch_size=2,
        sample_every=0,
        validate_every=3,
        save_every=2,
        keep=1,
        validation_tokens=128,
        device="cpu",
    )
    return Config(data=dict(cache_dir=str(tmp_path / "cache"), limit=80), train=opts | options)


def test_resume_exact(tmp_path):
    cfg = tiny(tmp_path)
    full = train(cfg, tmp_path / "full")
    part = train(cfg, tmp_path / "part", stop_after=2)
    assert json.loads((part / "status.json").read_text())["status"] == "paused"
    train(resume=part / "step-000002")
    assert not (part / "step-000002").exists()
    expected, _ = load_checkpoint(full / "step-000006")
    actual, _ = load_checkpoint(part / "step-000006")
    for a, b in zip(actual.parameters(), expected.parameters(), strict=True):
        assert torch.equal(a, b)
    history = records(part / "metrics.jsonl")
    assert [m.get("train_loss") for m in history] == [
        m.get("train_loss") for m in records(full / "metrics.jsonl")
    ]
    assert json.loads((part / "best.json").read_text())["loss"] == min(
        m["val_loss"] for m in history[1:] if "val_loss" in m
    )
    load_checkpoint(part / "best")
    with pytest.raises(FileExistsError):
        train(cfg, tmp_path / "part")


def test_windows():
    x, y = list(windows(list(range(10)), 5, 2))[0]
    assert y.tolist() == [[1, 2, 3, 4, 5], [6, 7, 8, 9, -100]]
    assert x[1].tolist() == [5, 6, 7, 8, 0]
    with pytest.raises(ValueError):
        check_precision(torch.device("cpu"), "fp16")


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_gpu(tmp_path):
    run = train(tiny(tmp_path, device="cuda", precision="fp16"), tmp_path)
    assert records(run / "metrics.jsonl")[-1]["gpu_allocated_mb"] > 0


def test_reject_corrupt_resume(tmp_path):
    cfg = tiny(tmp_path)
    part = train(cfg, tmp_path / "part", stop_after=2)
    tokens = next((tmp_path / "cache").glob("*/train.bin"))
    with tokens.open("r+b") as f:
        f.write(b"\0\0")
    with pytest.raises(ValueError, match="differ"):
        train(resume=part / "step-000002")
