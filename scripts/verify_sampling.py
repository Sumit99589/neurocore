"""Verify the extracted inference archive against independent published fingerprints."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from multiprocessing import get_context
from pathlib import Path

import torch
from verify_full import FreshCorpus

from neurocore.generation import stream
from neurocore.training import load_checkpoint, score


def read(path):
    return json.loads(path.read_text())


def verify(task):
    root, evidence, entry, test, all_prompts = task
    torch.set_num_threads(1)
    frozen = read(evidence / "selection.json")
    folder = root / entry["run"]
    checkpoint = folder / f"step-{entry['step']:06d}"
    for path, identity in (
        (checkpoint / "model.safetensors", entry["weight_sha256"]),
        (folder / "tokenizer.json", frozen["tokenizer_sha256"]),
        (folder / "dataset.json", frozen["dataset_sha256"]),
    ):
        if sha256(path.read_bytes()).hexdigest() != identity:
            raise ValueError(f"incorrect file {path}")
    if read(folder / "config.json") != read(evidence / entry["run"] / "config.json"):
        raise ValueError("configuration mismatch")
    model, tok = load_checkpoint(checkpoint)
    samples = [
        r
        for r in read(evidence / "samples.json")
        if (r["seed"], r["arm"]) == (entry["seed"], entry["arm"])
    ]
    sampling = frozen["protocol"]["generation"]["sampling"]
    if len(samples) != 12:
        raise ValueError("wrong prompt count")
    checked = samples if all_prompts else samples[:1]
    for sample in checked:
        events = list(
            stream(model, tok, sample["prompt"], seed=sample["sampling_seed"], **sampling)
        )
        if [r["id"] for r in events] != sample["ids"] or "".join(
            r["text"] for r in events
        ) != sample["continuation"]:
            raise ValueError(f"generation differs for {folder} {sample['prompt_id']}")
    result = dict(run=entry["run"], hashes_match=True, matched_generations=len(checked))
    if test:
        fresh = FreshCorpus(test, read(evidence / "holdout.json"), tok)
        actual = score(model, fresh, split="fresh", batch_size=4)
        expected = read(evidence / entry["run"] / "score.json")["test"]
        diff = abs(actual["loss"] - expected["loss"])
        if (
            diff > 2e-6
            or actual["tokens"] != expected["tokens"]
            or actual["bytes"] != expected["bytes"]
        ):
            raise ValueError(f"fresh scores differ for {folder}")
        result.update(test=actual, absolute_error=diff)
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, default=Path("sampling-checkpoints"))
    p.add_argument("--evidence", type=Path, default=Path("reports/raw/sampling"))
    p.add_argument("--test", type=Path, help="optional path to the new sampling test.bin")
    p.add_argument("--workers", type=int, choices=(1, 2, 3, 4), default=1)
    p.add_argument("--all-prompts", action="store_true")
    a = p.parse_args()
    jobs = [
        (a.root, a.evidence, e, a.test, a.all_prompts)
        for e in read(a.evidence / "selection.json")["selections"]
    ]
    if a.workers == 1:
        results = list(map(verify, jobs))
    else:
        with ProcessPoolExecutor(a.workers, mp_context=get_context("spawn")) as pool:
            results = list(pool.map(verify, jobs))
    print(json.dumps(results, indent=2))
