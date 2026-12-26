"""Fixed-budget comparisons. Report final validation metrics without test-set selection."""

import json
import os
from pathlib import Path

import yaml

from neurocore.config import load_config
from neurocore.data import prepare
from neurocore.models import inspect_model
from neurocore.training import load_checkpoint, score, train
from neurocore.training.runtime import check_precision, device_for, records, write_json


def plan(spec):
    cases = []
    budget = None
    for seed in spec["seeds"]:
        for label, settings in spec["cases"].items():
            cfg = load_config(
                spec["base"],
                [*spec["common"], *settings, f"seed={seed}", f"train.run=abl-{label}-{seed}"],
            )
            t = cfg.train
            signature = (
                t.steps,
                t.batch_size * cfg.model.context * t.accumulation,
                t.threads,
                t.device,
                cfg.data,
            )
            if budget is None:
                budget = signature
            if budget != signature or t.patience or cfg.data.split_seed is None:
                raise ValueError(
                    "require fixed updates, tokens/update, hardware, data and split seed"
                )
            cases.append((label, cfg))
    return cases


def study(path, root="runs", output="artifacts/ablation.json"):
    if int(os.getenv("WORLD_SIZE", 1)) != 1:
        raise ValueError("run ablations in a single process")
    spec = yaml.safe_load(Path(path).read_text())
    results = []
    docs = None
    dest = Path(output)
    dest.parent.mkdir(exist_ok=True, parents=True)
    for label, cfg in plan(spec):
        t = cfg.train
        device = device_for(t.device)
        result = dict(case=label, seed=cfg.seed, run=t.run)
        results.append(result)
        try:
            check_precision(device, t.precision)
        except ValueError as e:
            result.update(status="pending", reason=str(e))
            write_json(dest, results)
            continue
        data = prepare(cfg.data, cfg.model.vocab_size, cfg.seed)
        fingerprint = {k: s["documents_sha256"] for k, s in data.metadata["splits"].items()}
        if docs is not None and docs != fingerprint:
            raise ValueError("document split drift")
        docs = fingerprint
        run = train(cfg, root=root)
        rows = records(run / "metrics.jsonl")
        model, _ = load_checkpoint(run / f"step-{t.steps:06d}", device)
        val = score(model, data, batch_size=t.batch_size)
        elapsed = sum(r.get("step_seconds", 0) for r in rows)
        result.update(
            status="completed",
            **val,
            parameters=inspect_model(model.config)["parameters"],
            train_tokens=rows[-1]["tokens"],
            train_tokens_per_sec=rows[-1]["tokens"] / elapsed,
            documents=docs,
            system=json.loads((run / "system.json").read_text()),
        )
        del model
        write_json(dest, results)
    return results
