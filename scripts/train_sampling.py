"""Repeat the full-pass training protocol, changing only the sampler."""

import argparse
from pathlib import Path

import yaml
from train_full import checked_corpus
from train_full import configuration as reference

from neurocore.config import Config, configure
from neurocore.training import train

PLAN = yaml.safe_load(Path("experiments/sampling.yaml").read_text())


def configuration(arm, seed):
    base = reference(seed)
    original = Config.model_validate_json(
        Path(f"reports/raw/full/seed-{seed}/config.json").read_text()
    )
    if base != original or base.train.steps != PLAN["endpoint"]:
        raise ValueError("reference changed since the full-pass study")
    return configure(
        base.model_dump(), [f"train.sampling={PLAN['arms'][arm]}", f"train.run={arm}-{seed}"]
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--arm", choices=PLAN["arms"], help="default: both replacement arms")
    parser.add_argument("--seed", type=int, choices=PLAN["seeds"])
    parser.add_argument("--prepare-only", action="store_true")
    args = parser.parse_args()
    for arm in [args.arm] if args.arm else ["aligned", "random"]:
        for seed in [args.seed] if args.seed else PLAN["seeds"]:
            cfg = configuration(arm, seed)
            data = checked_corpus(cfg)
            if len(data.tokens("train")) - 1 != PLAN["training_targets"]:
                raise ValueError("wrong transition budget")
            print(arm, seed, data.path, flush=True)
            if not args.prepare_only:
                print(train(cfg), flush=True)
