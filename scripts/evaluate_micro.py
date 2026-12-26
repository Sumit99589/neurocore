"""Freeze the three validation selections, score the same splits, and archive the evidence."""

import argparse
import json
import shutil
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from multiprocessing import get_context
from pathlib import Path
from statistics import mean, stdev

import yaml
from train_micro import configuration

from neurocore.config import Config
from neurocore.evaluation import evaluate
from neurocore.evaluation.matched import matched_score
from neurocore.training.checkpoint import resolve
from neurocore.training.runtime import records, write_json

FILES = (
    "config.json",
    "dataset.json",
    "system.json",
    "metrics.jsonl",
    "samples.jsonl",
    "best.json",
)


def read(path):
    return json.loads(path.read_text())


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def freeze(plan, output):
    """All seeds must finish on one corpus before any selected test score can be computed."""
    selection = []
    hashes = set()
    for seed in plan["seeds"]:
        cfg = configuration(plan, seed)
        run = Path("runs") / cfg.train.run
        status = read(run / "status.json")
        if status["status"] != "completed" or status["step"] != cfg.train.steps:
            raise ValueError(f"incomplete run {run}")
        if cfg != Config.model_validate_json((run / "config.json").read_text()):
            raise ValueError(f"configuration mismatch {run}")
        rows = records(run / "metrics.jsonl")
        if [r["step"] for r in rows] != list(range(cfg.train.steps + 1)):
            raise ValueError(f"incomplete log {run}")
        best = min(
            (r for r in rows if r["step"] > 0 and "val_loss" in r), key=lambda r: r["val_loss"]
        )
        path = resolve(run / "best")
        if (
            int(path.name[5:]) != best["step"]
            or read(run / "best.json")["loss"] != best["val_loss"]
        ):
            raise ValueError(f"checkpoint mismatch for {run}")
        hashes.add((digest(run / "dataset.json"), digest(run / "tokenizer.json")))
        selection.append(
            dict(
                seed=seed,
                run=str(run),
                step=best["step"],
                checkpoint=str(path),
                val_loss=best["val_loss"],
                initial_loss=rows[0]["val_loss"],
                training_targets=best["tokens"],
                weight_sha256=digest(path / "model.safetensors"),
            )
        )
    if len(hashes) != 1:
        raise ValueError("dataset or tokenizer differs between seeds")
    dataset_hash, tok_hash = hashes.pop()
    frozen = dict(dataset_sha256=dataset_hash, tokenizer_sha256=tok_hash, selections=selection)
    output.mkdir(parents=True, exist_ok=True)
    write_json(output / "selection.json", frozen)
    return selection


def score_run(task):
    selection, output = task
    seed = selection["seed"]
    run = Path(selection["run"])
    checkpoint = Path(selection["checkpoint"])
    folder = output / f"seed-{seed}"
    folder.mkdir(exist_ok=True)
    for name in FILES:
        shutil.copyfile(run / name, folder / name)
    for split in ["validation", "test"]:
        if (
            digest(checkpoint / "model.safetensors") != selection["weight_sha256"]
            or resolve(run / "best") != checkpoint
        ):
            raise ValueError("selection changed during scoring")
        result = evaluate(checkpoint, split=split, device="cpu")
        matched = matched_score(run, split)
        data = read(folder / "dataset.json")["splits"][split]
        for stats in (result, result["bigram"], matched):
            if stats["tokens"] != data["tokens"] - 1 or stats["bytes"] != data["bytes"]:
                raise ValueError("coverage mismatch")
        if matched["training_targets"] != selection["training_targets"]:
            raise ValueError("replay and checkpoint have different token budgets")
        result["matched_bigram"] = matched
        write_json(folder / f"{split}.json", result)
        print(f"seed {seed} {split} scored {result['tokens']} targets", flush=True)


def aggregate(output, selection):
    summary = {}
    for split in ["validation", "test"]:
        rows = [read(output / f"seed-{s['seed']}" / f"{split}.json") for s in selection]
        if any(row["bigram"] != rows[0]["bigram"] for row in rows):
            raise ValueError("common bigram results disagree")
        stats = {
            "tokens": rows[0]["tokens"],
            "bytes": rows[0]["bytes"],
            "bigram": rows[0]["bigram"],
        }
        for key in ("micro", "matched_bigram"):
            values = rows if key == "micro" else [r[key] for r in rows]
            stats[key] = {}
            for field in ("loss", "perplexity", "bits_per_byte"):
                xs = [v[field] for v in values]
                stats[key][field] = {"mean": mean(xs), "sd": stdev(xs)}
        stats["delta_nats_vs_full"] = stats["micro"]["loss"]["mean"] - stats["bigram"]["loss"]
        stats["delta_nats_vs_matched"] = (
            stats["micro"]["loss"]["mean"] - stats["matched_bigram"]["loss"]["mean"]
        )
        summary[split] = stats
    write_json(output / "summary.json", summary)
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=Path("artifacts/micro"))
    parser.add_argument("--workers", type=int, choices=(1, 2, 3), default=1)
    args = parser.parse_args()
    plan = yaml.safe_load(Path("experiments/micro.yaml").read_text())
    selection = freeze(plan, args.output)
    jobs = [(s, args.output) for s in selection]
    if args.workers == 1:
        for job in jobs:
            score_run(job)
    else:
        with ProcessPoolExecutor(args.workers, mp_context=get_context("spawn")) as pool:
            list(pool.map(score_run, jobs))
    print(json.dumps(aggregate(args.output, selection), indent=2))
