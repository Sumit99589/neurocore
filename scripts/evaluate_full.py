"""Freeze every planned endpoint before jointly scoring the fresh holdout.

This command expects trusted local training outputs, including resume payloads for the
coverage audit. It publishes only aggregate statistics, logs, hashes and generated text.
"""

import argparse
import json
import math
import shutil
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import torch
from audit_full import audit
from train_full import PLAN, checked_corpus, configuration

from neurocore.evaluation import Bigram, _generate, _training_stats
from neurocore.evaluation.controls import fit_controls
from neurocore.evaluation.paired import (
    across_seeds,
    bootstrap,
    decoder_nll,
    ensemble_nll,
    metrics,
    pair_analysis,
    paired_blocks,
)
from neurocore.training import load_checkpoint
from neurocore.training.runtime import records, write_json

FILES = (
    "config.json",
    "system.json",
    "dataset.json",
    "metrics.jsonl",
    "samples.jsonl",
    "pass.json",
    "best.json",
)
SHORT = Path("reports/raw/micro")


def read(path):
    return json.loads(path.read_text())


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def verify(path, row, token_hash):
    if (
        digest(path / "model.safetensors") != row["weight_sha256"]
        or digest(path.parent / "tokenizer.json") != token_hash
    ):
        raise ValueError(f"weights or tokenizer changed for {path}")


def freeze(output, fresh, short_root):
    """Fail closed on incomplete training, coverage gaps or mismatched earlier weights."""
    corpus = checked_corpus(configuration(PLAN["seeds"][0]))
    coverage = audit()
    output.mkdir(parents=True, exist_ok=True)
    write_json(output / "coverage.json", coverage)
    old = read(SHORT / "selection.json")
    meta = read(fresh / "manifest.json")
    if (
        meta["source_start"] != PLAN["fresh_source_offset"]
        or meta["prior_source_sha256"] != read(SHORT / "evidence.json")["source_sha256"]
        or meta["documents"] != PLAN["fresh_documents"]
        or meta["exact_prior_overlap"]
        or meta["exact_within_fresh"]
        or meta["tokenizer_sha256"] != old["tokenizer_sha256"]
        or meta["revision"] != corpus.metadata["revision"]
        or sum(meta["document_lengths"]) != meta["tokens"]
        or len(meta["document_lengths"]) != meta["documents"]
    ):
        raise ValueError("unexpected fresh split")
    write_json(output / "holdout.json", meta)
    selections = []
    for row, prior in zip(coverage["runs"], old["selections"], strict=True):
        seed = row["seed"]
        run = Path("runs") / configuration(seed).train.run
        checkpoint = run / f"step-{row['steps']:06d}"
        short = short_root / f"micro-{seed}" / f"step-{prior['step']:06d}"
        if seed != prior["seed"]:
            raise ValueError("earlier seed mismatch")
        verify(short, prior, old["tokenizer_sha256"])
        verify(checkpoint, row, old["tokenizer_sha256"])
        logs = records(run / "metrics.jsonl")
        selections.append(
            dict(
                seed=seed,
                checkpoint=str(checkpoint),
                weight_sha256=row["weight_sha256"],
                step=row["steps"],
                training_targets=row["targets"],
                initial_loss=logs[0]["val_loss"],
                val_loss=logs[-1]["val_loss"],
                short_checkpoint=str(short),
                short_sha256=prior["weight_sha256"],
                short_targets=prior["training_targets"],
            )
        )
        folder = output / f"seed-{seed}"
        folder.mkdir(exist_ok=True)
        for name in FILES:
            shutil.copyfile(run / name, folder / name)
    controls = fit_controls(
        corpus.tokens("train"), corpus.tokens("validation"), corpus.tokenizer.vocab_size
    )
    if PLAN["primary_baseline"]["alpha"] != controls.selection["bigram"]["alpha"]:
        raise ValueError("changed primary control")
    frozen = dict(
        rule="Final update of each complete pass. Previous endpoints fixed by earlier study.",
        tokenizer_sha256=old["tokenizer_sha256"],
        dataset_sha256=old["dataset_sha256"],
        test_sha256=meta["sha256"],
        selections=selections,
        controls=controls.selection,
        protocol=PLAN,
    )
    write_json(output / "selection.json", frozen)
    print("Frozen all six checkpoints and bigram settings", flush=True)
    return corpus, controls, frozen, meta


def score_seed(task):
    entry, valid, test, meta, output = task
    torch.set_num_threads(1)
    seed, checkpoint = entry["seed"], Path(entry["checkpoint"])
    folder = output / f"seed-{seed}"
    verify(checkpoint, entry, meta["tokenizer_sha256"])
    model, tokenizer = load_checkpoint(checkpoint)
    context = model.config.context
    vbytes = read(folder / "dataset.json")["splits"]["validation"]["bytes"]
    validation = decoder_nll(model, valid, context)
    primary = decoder_nll(model, test, context)
    generation = _generate(model, tokenizer, torch.device("cpu"), 48)
    older = Path(entry["short_checkpoint"])
    verify(older, {"weight_sha256": entry["short_sha256"]}, meta["tokenizer_sha256"])
    short, _ = load_checkpoint(older)
    if model.config != short.config:
        raise ValueError("short and full configurations differ")
    previous = decoder_nll(short, test, context)
    result = dict(
        checkpoint=str(checkpoint),
        split="fresh",
        documents_sha256=meta["documents_sha256"],
        parameters=sum(p.numel() for p in model.parameters()),
        **metrics(primary, meta["bytes"]),
        **_training_stats(checkpoint.parent, entry["step"]),
        **generation,
        previous=metrics(previous, meta["bytes"]),
    )
    write_json(folder / "test.json", result)
    print(f"Scored both budgets on {len(primary)} fresh targets for seed {seed}", flush=True)
    sensitivity = {}
    for size in PLAN["validation_contexts"]:
        nll = validation if size == context else decoder_nll(model, valid, size)
        sensitivity[str(size)] = metrics(nll, vbytes)
        print(f"Validation seed {seed}, reset every {size} tokens", flush=True)
    write_json(
        folder / "validation.json",
        dict(**metrics(validation, vbytes), context_sensitivity=sensitivity),
    )
    return validation, primary, previous


def controls_scores(train, data, byte_count, controls, vocab_size):
    by_name = controls.nll(data)
    original = Bigram(train, vocab_size).score(data, byte_count)
    if not math.isclose(
        original["loss"], float(by_name["bigram"].mean()), abs_tol=1e-12, rel_tol=0
    ):
        raise ValueError("fixed bigram disagrees with original sparse scorer")
    return by_name


def aggregate(output, corpus, controls, meta, test, scores):
    valid, primary, previous = zip(*scores, strict=True)
    validation = corpus.tokens("validation")
    train = corpus.tokens("train")
    vbytes = corpus.metadata["splits"]["validation"]["bytes"]
    vocab = corpus.tokenizer.vocab_size
    summary = {}
    for split, data, nbytes, values in [
        ("validation", validation, vbytes, valid),
        ("test", test, meta["bytes"], primary),
    ]:
        arrays = controls_scores(train, data, nbytes, controls, vocab)
        arrays["ensemble"] = ensemble_nll(values)
        stats = {k: metrics(v, nbytes) for k, v in arrays.items()}
        stats["tokens"] = len(data) - 1
        stats["bytes"] = nbytes
        stats["micro"] = across_seeds([metrics(v, nbytes) for v in values])
        if split == "validation":
            by_seed = [read(output / f"seed-{s}/validation.json") for s in PLAN["seeds"]]
            stats["context_sensitivity"] = {
                str(c): across_seeds([r["context_sensitivity"][str(c)] for r in by_seed])
                for c in PLAN["validation_contexts"]
            }
        else:
            stats["previous"] = across_seeds([metrics(v, nbytes) for v in previous])
            arrays["micro"] = np.mean(values, axis=0)
            arrays["previous"] = np.mean(previous, axis=0)
            plan = PLAN["bootstrap"]
            blocks = paired_blocks(arrays, meta["document_lengths"], plan["stories_per_block"])
            stats["micro_minus_control_nats"] = bootstrap(
                blocks, "micro", plan["seed"], plan["replicates"]
            )
            write_json(output / "blocks.json", blocks)
            if PLAN["group_test_by_training_pair_presence"]:
                stats["pair_analysis"] = pair_analysis(train, test, vocab, arrays)
        summary[split] = stats
    write_json(output / "summary.json", summary)
    print(json.dumps(summary["test"], indent=2))


def main(output, fresh, short_root, workers):
    torch.set_num_threads(1)
    corpus, controls, frozen, meta = freeze(output, fresh, short_root)
    test = np.fromfile(fresh / "test.bin", dtype=meta["dtype"])
    if sha256(test).hexdigest() != frozen["test_sha256"] or len(test) != meta["tokens"]:
        raise ValueError("fresh tokens differ from manifest")
    starts = np.cumsum(meta["document_lengths"]) - meta["document_lengths"]
    tok = corpus.tokenizer
    if not (np.all(test[starts] == tok.bos_id) and np.all(test[starts - 1] == tok.eos_id)):
        raise ValueError("invalid story boundaries")
    sizes = np.array([len(tok.token_bytes(i)) for i in range(tok.vocab_size)])
    if int(sizes[test].sum()) != meta["bytes"]:
        raise ValueError("incorrect fresh byte denominator")
    valid = np.asarray(corpus.tokens("validation"))
    tasks = [(s, valid, test, meta, output) for s in frozen["selections"]]
    if workers == 1:
        scores = [score_seed(task) for task in tasks]
    else:
        with ProcessPoolExecutor(workers, mp_context=get_context("spawn")) as pool:
            scores = list(pool.map(score_seed, tasks))
    aggregate(output, corpus, controls, meta, test, scores)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=Path("artifacts/full"))
    parser.add_argument("--fresh", type=Path, default=Path("artifacts/full-data"))
    parser.add_argument("--short-root", type=Path, default=Path("runs"))
    parser.add_argument("--workers", type=int, choices=(1, 2, 3), default=1)
    main(**vars(parser.parse_args()))
