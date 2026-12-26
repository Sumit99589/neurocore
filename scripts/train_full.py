"""Run one complete, shuffled pass with the pinned earlier tokenizer and split."""

import argparse
import json
from hashlib import sha256
from pathlib import Path

import yaml

from neurocore.config import load_config
from neurocore.data import prepare
from neurocore.training import train

PLAN = yaml.safe_load(Path("experiments/full.yaml").read_text())


def configuration(seed):
    if seed not in PLAN["seeds"]:
        raise ValueError("unplanned seed")
    return load_config(PLAN["base"], [*PLAN["overrides"], f"seed={seed}", f"train.run=full-{seed}"])


def checked_corpus(cfg):
    corpus = prepare(cfg.data, cfg.model.vocab_size, cfg.seed)
    old = Path("reports/raw/micro")
    previous = json.loads((old / "seed-42/dataset.json").read_text())
    if corpus.metadata != previous:
        raise ValueError("split or provenance changed since the short-budget experiment")
    for split in ("train", "validation"):
        if sha256(corpus.tokens(split)).hexdigest() != previous["splits"][split]["sha256"]:
            raise ValueError(f"unexpected {split} stream")
    frozen = json.loads((old / "selection.json").read_text())
    if (
        sha256((corpus.path / "tokenizer.json").read_bytes()).hexdigest()
        != frozen["tokenizer_sha256"]
    ):
        raise ValueError("tokenizer changed")
    return corpus


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, choices=PLAN["seeds"])
    parser.add_argument("--prepare-only", action="store_true")
    args = parser.parse_args()
    for seed in [args.seed] if args.seed is not None else PLAN["seeds"]:
        cfg = configuration(seed)
        print(seed, checked_corpus(cfg).path, flush=True)
        if not args.prepare_only:
            print(train(cfg), flush=True)
