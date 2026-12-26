"""A checkpoint directory contains portable weights and a separate local resume payload."""

import json
import shutil
import tempfile
from pathlib import Path

import torch
from safetensors.torch import load_model, save_model

from neurocore.config import Config
from neurocore.models import Decoder
from neurocore.tokenizer import load_tokenizer

from .runtime import write_json


def resolve(path):
    path = Path(path)
    if path.name == "best":
        name = json.loads((path.parent / "best.json").read_text())["checkpoint"]
        if not name.startswith("step-") or not name[5:].isdigit():
            raise ValueError("invalid best checkpoint")
        path = path.parent / name
    if not (path / "model.safetensors").is_file():
        raise FileNotFoundError(f"no checkpoint at {path}")
    return path


def load_checkpoint(path, device="cpu"):
    path = resolve(path)
    cfg = Config.model_validate_json((path.parent / "config.json").read_text())
    model = Decoder(cfg.model)
    load_model(model, str(path / "model.safetensors"))
    tokenizer = load_tokenizer(path.parent / "tokenizer.json")
    if tokenizer.vocab_size != cfg.model.vocab_size:
        raise ValueError("incompatible tokenizer")
    return model.to(device).eval(), tokenizer


def save_checkpoint(run, model, state, keep):
    name = f"step-{state['step']:06d}"
    with tempfile.TemporaryDirectory(dir=run) as staging:
        tmp = Path(staging)
        save_model(model, str(tmp / "model.safetensors"))
        torch.save(state, tmp / "resume.pt")
        tmp.rename(run / name)
    best = f"step-{state['best_step']:06d}"
    if not state["best_step"]:
        best = None
    else:
        write_json(run / "best.json", dict(checkpoint=best, loss=state["best_loss"]))
    steps = sorted(
        (p for p in run.glob("step-*") if p.is_dir() and p.name[5:].isdigit()),
        key=lambda p: int(p.name[5:]),
    )
    for old in steps[:-keep]:
        if old.name != best:
            shutil.rmtree(old)
