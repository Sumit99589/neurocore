"""Reproduce the fixed experiment design, training one or all seeds without scoring test."""

import argparse
import os
from pathlib import Path

import yaml

from neurocore.config import load_config
from neurocore.data import prepare
from neurocore.training import train


def configuration(spec, seed):
    if seed not in spec["seeds"]:
        raise ValueError("seed outside experiment plan")
    return load_config(
        spec["base"], [*spec["overrides"], f"seed={seed}", f"train.run=micro-{seed}"]
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--seed", type=int, help="single planned seed (default: train all sequentially)"
    )
    parser.add_argument("--prepare-only", action="store_true")
    args = parser.parse_args()
    if int(os.getenv("WORLD_SIZE", 1)) != 1:
        raise ValueError("this protocol assumes one process per seed")
    plan = yaml.safe_load(Path("experiments/micro.yaml").read_text())
    for seed in plan["seeds"] if args.seed is None else [args.seed]:
        cfg = configuration(plan, seed)
        data = prepare(cfg.data, cfg.model.vocab_size, cfg.seed)
        counts = [data.metadata["splits"][s]["documents"] for s in ("train", "validation", "test")]
        if counts != [4500, 500, 500] or data.tokenizer.vocab_size != 2048:
            raise ValueError("unexpected split sizes or vocabulary for the pinned source")
        print(seed, data.path, flush=True)
        if not args.prepare_only:
            print(train(cfg), flush=True)
