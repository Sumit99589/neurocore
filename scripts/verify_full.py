"""Check extracted Safetensors and published scores without using optimizer state."""

import argparse
import json
import math
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import torch

from neurocore.generation import stream
from neurocore.training import load_checkpoint, score


def read(path):
    return json.loads(path.read_text())


class FreshCorpus:
    """Expose just the pinned evaluation stream to the standard validation scorer."""

    def __init__(self, path, manifest, tokenizer):
        self.tokenizer = tokenizer
        self.data = np.memmap(path, dtype=manifest["dtype"], mode="r")
        if sha256(self.data).hexdigest() != manifest["sha256"]:
            raise ValueError("wrong fresh stream")

    def tokens(self, split):
        if split != "fresh":
            raise ValueError("expected fresh split")
        return self.data


def verify(task):
    root, evidence, test, row, tokenizer_hash = task
    torch.set_num_threads(1)
    seed = row["seed"]
    folder = root / f"full-{seed}"
    checkpoint = folder / f"step-{row['step']:06d}"
    if (
        sha256((checkpoint / "model.safetensors").read_bytes()).hexdigest() != row["weight_sha256"]
        or sha256((folder / "tokenizer.json").read_bytes()).hexdigest() != tokenizer_hash
    ):
        raise ValueError("weights or tokenizer differ from the published study")
    ref = read(evidence / f"seed-{seed}/test.json")
    model, tokenizer = load_checkpoint(checkpoint)
    example = ref["samples"][0]
    actual = list(
        stream(model, tokenizer, example["prompt"], seed=example["seed"], **ref["sampling"])
    )
    if [r["id"] for r in actual] != example["ids"]:
        raise ValueError("opening generation differed under this software/hardware configuration")
    status = dict(seed=seed, opening_ids_equal=True, hashes_equal=True)
    if test:
        data = FreshCorpus(test, read(evidence / "holdout.json"), tokenizer)
        # Here we sum batch losses via the standard evaluator instead of storing
        # ordered target NLLs. Use a different batch size and allow FP32 rounding.
        result = score(model, data, split="fresh", batch_size=4)
        if (
            result["tokens"] != ref["tokens"]
            or result["bytes"] != ref["bytes"]
            or not math.isclose(result["loss"], ref["loss"], abs_tol=2e-6, rel_tol=0)
        ):
            raise ValueError("rescored holdout differs from the study")
        status.update(result, abs_loss_difference=abs(result["loss"] - ref["loss"]))
    return status


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path("full-checkpoints"))
    parser.add_argument("--evidence", type=Path, default=Path("reports/raw/full"))
    parser.add_argument("--test", type=Path, help="optional path to freshly packed test.bin")
    parser.add_argument("--workers", type=int, choices=(1, 2, 3), default=1)
    args = parser.parse_args()
    frozen = read(args.evidence / "selection.json")
    tasks = [
        (args.root, args.evidence, args.test, s, frozen["tokenizer_sha256"])
        for s in frozen["selections"]
    ]
    if args.workers == 1:
        results = [verify(t) for t in tasks]
    else:
        with ProcessPoolExecutor(args.workers, mp_context=get_context("spawn")) as pool:
            results = list(pool.map(verify, tasks))
    print(json.dumps(results, indent=2))
