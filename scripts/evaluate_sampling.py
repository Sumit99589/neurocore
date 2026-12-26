"""Freeze final weights, mask generations and score the matched sampling study."""

import argparse
import json
import shutil
from concurrent.futures import ProcessPoolExecutor
from contextlib import nullcontext
from hashlib import sha256
from multiprocessing import get_context
from pathlib import Path
from statistics import mean, stdev

import numpy as np
import torch
from audit_sampling import audit
from blind_sampling import create
from evaluate_full import FILES, controls_scores, digest, read, verify
from sampling_holdout import PREFIX
from train_sampling import PLAN, checked_corpus, configuration

from neurocore.evaluation import ngram_metrics
from neurocore.evaluation.controls import fit_controls
from neurocore.evaluation.exposure import by_exposure, panel, panel_nll, visits
from neurocore.evaluation.paired import across_seeds, bootstrap, decoder_nll, metrics, paired_blocks
from neurocore.generation import stream
from neurocore.training import load_checkpoint
from neurocore.training.runtime import records, write_json

GEN = PLAN["generation"]
ARMS = list(PLAN["arms"])
SEEDS = PLAN["seeds"]
REPORT = Path("reports/raw/full")


def freeze(output, fresh):
    """Validate all input identities before evaluating any of the nine endpoints."""
    if (output / "selection.json").exists():
        raise FileExistsError("refusing to overwrite frozen evidence, choose a new --output")
    coverage = audit()
    corpus = checked_corpus(configuration("full", 42))
    prior = read(REPORT / "selection.json")
    meta = read(fresh / "manifest.json")
    if (
        meta["source_start"] != PLAN["fresh_source_offset"]
        or meta["prior_source_sha256"] != PREFIX["source_sha256"]
        or meta["prior_rows"] != PREFIX["split_rows"]
        or meta["revision"] != corpus.metadata["revision"]
        or meta["tokenizer_sha256"] != prior["tokenizer_sha256"]
        or meta["exact_prior_overlap"]
        or meta["exact_within_fresh"]
        or meta["documents"] != PLAN["fresh_documents"]
        or len(meta["document_lengths"]) != meta["documents"]
        or sum(meta["document_lengths"]) != meta["tokens"]
    ):
        raise ValueError("unexpected sampling holdout")
    controls = fit_controls(
        corpus.tokens("train"), corpus.tokens("validation"), corpus.tokenizer.vocab_size
    )
    if controls.selection != prior["controls"]:
        raise ValueError("validation-only control settings changed")
    output.mkdir(parents=True, exist_ok=True)
    entries = []
    for row in coverage["runs"]:
        arm, seed = row["arm"], row["seed"]
        name = f"{arm}-{seed}"
        root = Path("runs") / name
        folder = output / name
        path = root / f"step-{PLAN['endpoint']:06d}"
        verify(path, row, meta["tokenizer_sha256"])
        logs = records(root / "metrics.jsonl")
        entries.append(
            dict(
                arm=arm,
                seed=seed,
                run=name,
                checkpoint=str(path),
                weight_sha256=row["weight_sha256"],
                tokens=logs[-1]["tokens"],
                step=logs[-1]["step"],
                prefix_loss=logs[-1]["val_loss"],
            )
        )
        folder.mkdir(exist_ok=True)
        for filename in FILES:
            shutil.copyfile(root / filename, folder / filename)
    frozen = dict(
        protocol=PLAN,
        selections=entries,
        controls=controls.selection,
        tokenizer_sha256=meta["tokenizer_sha256"],
        dataset_sha256=prior["dataset_sha256"],
        test_sha256=meta["sha256"],
        prompts_sha256=digest(Path(GEN["prompts"])),
        rubric_sha256=digest(Path(GEN["rubric"])),
    )
    write_json(output / "coverage.json", coverage)
    write_json(output / "holdout.json", meta)
    write_json(output / "selection.json", frozen)
    print("Locked all endpoints, schedules, coverage and control settings", flush=True)


def sample_model(model, tok, entry, prompts):
    rows = []
    for index, p in enumerate(prompts):
        seed = GEN["seed_base"] + 100 * (entry["seed"] - 42) + index
        events = list(stream(model, tok, p["prompt"], seed=seed, **GEN["sampling"]))
        ids = [e["id"] for e in events]
        rows.append(
            dict(
                arm=entry["arm"],
                seed=entry["seed"],
                prompt_id=p["id"],
                prompt=p["prompt"],
                criterion=p["criterion"],
                sampling_seed=seed,
                ids=ids,
                eos=bool(ids and ids[-1] == tok.eos_id),
                continuation="".join(e["text"] for e in events),
            )
        )
    return rows


def generate_run(task):
    entry, token_hash = task
    torch.set_num_threads(1)
    path = Path(entry["checkpoint"])
    verify(path, entry, token_hash)
    model, tok = load_checkpoint(path)
    return sample_model(model, tok, entry, read(Path(GEN["prompts"])))


def score_run(task):
    entry, output, fresh = task
    torch.set_num_threads(1)
    path = Path(entry["checkpoint"])
    meta = read(output / "holdout.json")
    verify(path, entry, meta["tokenizer_sha256"])
    model, tok = load_checkpoint(path)
    cfg = configuration(entry["arm"], entry["seed"])
    corpus = checked_corpus(cfg)
    valid = corpus.tokens("validation")
    test = np.memmap(fresh / "test.bin", dtype=meta["dtype"], mode="r")
    v = decoder_nll(model, valid, cfg.model.context)
    nll = decoder_nll(model, test, cfg.model.context)
    result = {
        "test": metrics(nll, meta["bytes"]),
        "validation": metrics(v, corpus.metadata["splits"]["validation"]["bytes"]),
    }
    if entry["arm"] == "full":
        archived = read(REPORT / f"seed-{entry['seed']}/validation.json")
        if abs(result["validation"]["loss"] - archived["loss"]) > 1e-7:
            raise ValueError("archived validation no longer reproduces")
    train = corpus.tokens("train")
    pos = panel(len(train) - 1, cfg.model.context)
    probe = panel_nll(model, train, pos)
    result["panel_loss"] = float(probe.mean())
    write_json(output / entry["run"] / "score.json", result)
    print("Scored", entry["run"], flush=True)
    return (entry["arm"], entry["seed"]), (nll, probe, visits(train, pos, cfg), result)


def aggregate(output, corpus, controls, meta, test, scores):
    masks = PLAN["bootstrap"]
    sample_rows = read(output / "samples.json")
    train = corpus.tokens("train")
    x = controls_scores(train, test, meta["bytes"], controls, corpus.tokenizer.vocab_size)
    summary = dict(
        tokens=len(test) - 1,
        bytes=meta["bytes"],
        arms={},
        controls={k: metrics(v, meta["bytes"]) for k, v in x.items()},
    )
    for arm in ARMS:
        group = [scores[arm, seed] for seed in SEEDS]
        x[arm] = np.mean([a[0] for a in group], axis=0)
        samples = [r for r in sample_rows if r["arm"] == arm]
        sequences = [r["ids"][:-1] if r["eos"] else r["ids"] for r in samples]
        summary["arms"][arm] = dict(
            test=across_seeds([a[3]["test"] for a in group]),
            validation=across_seeds([a[3]["validation"] for a in group]),
            panel_loss=mean(a[3]["panel_loss"] for a in group),
            eos_count=sum(r["eos"] for r in samples),
            ngrams={str(n): ngram_metrics(sequences, n) for n in (1, 2, 3, 4)},
        )
    blocks = paired_blocks(x, meta["document_lengths"], masks["stories_per_block"])
    write_json(output / "blocks.json", blocks)
    contrasts = {}
    for ref, arm in [("full", "aligned"), ("full", "random"), ("aligned", "random")]:
        deltas = [float((scores[ref, s][0] - scores[arm, s][0]).mean()) for s in SEEDS]
        effect = bootstrap(blocks, ref, masks["seed"], masks["replicates"])[arm]
        contrasts[f"{ref}_minus_{arm}"] = dict(**effect, seed_deltas=deltas, seed_sd=stdev(deltas))
    summary["contrasts"] = contrasts
    summary["exposure"] = {}
    for arm in ("aligned", "random"):
        strata = by_exposure(
            np.concatenate([scores[arm, s][2] for s in SEEDS]),
            np.concatenate([scores["full", s][1] for s in SEEDS]),
            np.concatenate([scores[arm, s][1] for s in SEEDS]),
        )
        summary["exposure"][arm] = strata
    write_json(output / "summary.json", summary)
    print(json.dumps(summary["contrasts"], indent=2), flush=True)


def run(output, fresh, workers, resume=False):
    torch.set_num_threads(1)
    if not resume:
        freeze(output, fresh)
    frozen = read(output / "selection.json")
    meta = read(output / "holdout.json")
    if (
        PLAN != frozen["protocol"]
        or frozen["test_sha256"] != meta["sha256"]
        or frozen["prompts_sha256"] != digest(Path(GEN["prompts"]))
        or frozen["rubric_sha256"] != digest(Path(GEN["rubric"]))
    ):
        raise ValueError("inputs changed after freeze")
    corpus = checked_corpus(configuration("full", 42))
    tok = corpus.tokenizer
    controls = fit_controls(corpus.tokens("train"), corpus.tokens("validation"), tok.vocab_size)
    if controls.selection != frozen["controls"]:
        raise ValueError("frozen controls changed")
    test = np.fromfile(fresh / "test.bin", dtype=meta["dtype"])
    starts = np.cumsum(meta["document_lengths"]) - meta["document_lengths"]
    byte_count = np.array([len(tok.token_bytes(i)) for i in range(tok.vocab_size)])[test].sum()
    if (
        sha256(test).hexdigest() != meta["sha256"]
        or byte_count != meta["bytes"]
        or not np.all(test[starts] == tok.bos_id)
        or not np.all(test[starts - 1] == tok.eos_id)
    ):
        raise ValueError("fresh stream integrity error")
    with (
        ProcessPoolExecutor(workers, mp_context=get_context("spawn"))
        if workers > 1
        else nullcontext()
    ) as pool:
        fn = pool.map if pool else map
        jobs = frozen["selections"]
        if not (output / "blind/commitment.json").exists():
            samples = [
                r
                for rows in fn(generate_run, [(e, meta["tokenizer_sha256"]) for e in jobs])
                for r in rows
            ]
            write_json(output / "samples.json", samples)
            create(output)
        print("Masked packets ready", flush=True)
        scores = dict(fn(score_run, [(entry, output, fresh) for entry in jobs]))
    aggregate(output, corpus, controls, meta, test, scores)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--fresh", type=Path, default=Path("artifacts/sampling-data"))
    parser.add_argument("--output", type=Path, default=Path("artifacts/sampling"))
    parser.add_argument("--workers", type=int, choices=(1, 2, 3, 4), default=1)
    parser.add_argument("--resume", action="store_true", help="resume a frozen evaluation")
    run(**vars(parser.parse_args()))
