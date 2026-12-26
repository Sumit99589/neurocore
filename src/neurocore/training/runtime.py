"""Device selection, process-local randomness, telemetry and atomic logging."""

import json
import os
import platform
import random
import subprocess
from pathlib import Path

import numpy as np
import psutil
import torch
import torch.distributed as dist


def device_for(name="auto"):
    if name == "auto":
        name = (
            "cuda"
            if torch.cuda.is_available()
            else "mps"
            if torch.backends.mps.is_available()
            else "cpu"
        )
    if name == "cuda":
        if not torch.cuda.is_available():
            raise ValueError("CUDA requested but unavailable")
        index = int(os.getenv("LOCAL_RANK", "0"))
        torch.cuda.set_device(index)
        return torch.device("cuda", index)
    if name == "mps" and not torch.backends.mps.is_available():
        raise ValueError("MPS requested but unavailable")
    return torch.device(name)


def check_precision(device, precision):
    if precision == "fp32":
        return
    if device.type != "cuda":
        raise ValueError("mixed precision training is enabled only on CUDA")
    if precision == "bf16" and not torch.cuda.is_bf16_supported(including_emulation=False):
        raise ValueError("native CUDA BF16 required")


def sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elif device.type == "mps":
        torch.mps.synchronize()


def hardware(device):
    cpu = platform.processor() or platform.machine()
    info = Path("/proc/cpuinfo")
    if info.exists():
        cpu = next(
            (
                s.partition(":")[2].strip()
                for s in info.read_text().splitlines()
                if s.startswith("model name")
            ),
            cpu,
        )
    return dict(
        device=str(device),
        cpu=cpu,
        threads=torch.get_num_threads(),
        ram_gb=round(psutil.virtual_memory().total / 2**30, 2),
        torch=str(torch.__version__),
        platform=platform.platform(),
        python=platform.python_version(),
        gpu=torch.cuda.get_device_name(device) if device.type == "cuda" else None,
    )


def git_commit():
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], stderr=subprocess.DEVNULL, text=True
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def memory(device):
    info = {"cpu_mb": psutil.Process().memory_info().rss / 2**20}
    if device.type == "cuda":
        info.update(
            gpu_allocated_mb=torch.cuda.memory_allocated(device) / 2**20,
            gpu_reserved_mb=torch.cuda.memory_reserved(device) / 2**20,
        )
    return info


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed % 2**32)
    torch.manual_seed(seed)


def rng_state(sampler, device):
    key, arr, *rest = np.random.get_state()
    state = dict(
        cpu=torch.get_rng_state(),
        numpy=(key, arr.tolist(), *rest),
        python=random.getstate(),
        sampler=sampler.get_state(),
    )
    if device.type == "cuda":
        state["cuda"] = torch.cuda.get_rng_state(device)
    if device.type == "mps":
        state["mps"] = torch.mps.get_rng_state()
    return state


def restore_rng(state, sampler, device):
    torch.set_rng_state(state["cpu"])
    np.random.set_state(tuple(state["numpy"]))
    random.setstate(state["python"])
    sampler.set_state(state["sampler"])
    if device.type == "cuda":
        torch.cuda.set_rng_state(state["cuda"], device)
    if device.type == "mps":
        torch.mps.set_rng_state(state["mps"])


def collect(value, world):
    if world == 1:
        return [value]
    items = [None] * world
    dist.all_gather_object(items, value)
    return items


def write_json(path, data):
    tmp = path.with_suffix(".partial")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False))
    tmp.replace(path)


def append(path, data):
    with path.open("a") as f:
        f.write(json.dumps(data, allow_nan=False) + "\n")


def records(path):
    if not path.exists():
        return []
    lines = path.read_text().splitlines(keepends=True)
    return [json.loads(line) for line in lines if line.endswith("\n")]


class Tracker:
    def __init__(self, run, cfg, step):
        self.run = run
        self.writer = self.remote = None
        if cfg.train.tensorboard:
            from torch.utils.tensorboard import SummaryWriter

            self.writer = SummaryWriter(str(run / "tb"), purge_step=step + 1 if step else None)
        if cfg.train.wandb:
            import wandb

            self.remote = wandb.init(project="neurocore", name=run.name, config=cfg.model_dump())

    def log(self, metrics):
        append(self.run / "metrics.jsonl", metrics)
        if self.writer:
            for k, v in metrics.items():
                self.writer.add_scalar(k, v, metrics["step"])
        if self.remote:
            self.remote.log(metrics, step=metrics["step"])

    def close(self):
        if self.writer:
            self.writer.close()
        if self.remote:
            self.remote.finish()
