"""Direct PyTorch training, with one optimizer update per reported step."""

import json
import math
import os
from contextlib import nullcontext
from pathlib import Path
from time import perf_counter

import torch
import torch.distributed as dist
from safetensors.torch import load_model
from torch.nn import functional as F
from torch.nn.parallel import DistributedDataParallel

from neurocore.config import Config
from neurocore.data.epoch import WindowPlan
from neurocore.data.pipeline import prepare, restore_corpus
from neurocore.models import Decoder

from .checkpoint import load_checkpoint, resolve, save_checkpoint
from .runtime import (
    Tracker,
    append,
    check_precision,
    collect,
    device_for,
    git_commit,
    hardware,
    memory,
    records,
    restore_rng,
    rng_state,
    seed_all,
    sync,
    write_json,
)
from .validation import score

__all__ = ["load_checkpoint", "train", "score"]


def lr_factor(index, steps, warmup):
    """Zero-based update index. First warmup step is nonzero. Cosine floor is 10%."""
    if index < warmup:
        return (index + 1) / warmup
    progress = (index - warmup) / max(1, steps - warmup - 1)
    return 0.55 + 0.45 * math.cos(math.pi * min(progress, 1.0))


def train(cfg: Config | None = None, root="runs", resume=None, stop_after=None):
    if resume:
        resume = resolve(resume)
        run = resume.parent
        cfg = Config.model_validate_json((run / "config.json").read_text())
    elif cfg is not None:
        run = Path(root) / cfg.train.run
    else:
        raise ValueError("configuration or resume checkpoint required")
    t = cfg.train
    torch.set_num_threads(t.threads)
    device = device_for(t.device)
    check_precision(device, t.precision)
    world = int(os.getenv("WORLD_SIZE", 1))
    if world > 1:
        if device.type == "mps":
            raise ValueError("MPS DDP unsupported")
        dist.init_process_group("nccl" if device.type == "cuda" else "gloo")
    rank = dist.get_rank() if world > 1 else 0
    try:
        return _execute(cfg, run, resume, device, world, rank, stop_after)
    finally:
        if world > 1:
            dist.destroy_process_group()


def _update(model, cfg, sampler, corpus, device, world, optimizer, scaler, params, batch=None):
    t = cfg.train
    original = rng_state(sampler, device) if scaler.is_enabled() else None
    for attempt in range(17):
        optimizer.zero_grad(set_to_none=True)
        total = torch.zeros((), device=device)
        for micro in range(t.accumulation):
            x, y = (
                batch
                if batch is not None
                else corpus.batch("train", t.batch_size, cfg.model.context, sampler)
            )
            delay = world > 1 and micro < t.accumulation - 1
            with model.no_sync() if delay else nullcontext():
                with torch.autocast(
                    device.type,
                    enabled=t.precision != "fp32",
                    dtype=torch.bfloat16 if t.precision == "bf16" else torch.float16,
                ):
                    logits = model(x.to(device))
                    loss = (
                        F.cross_entropy(logits.flatten(0, 1), y.to(device).flatten())
                        / t.accumulation
                    )
                total += loss.detach()
                scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        gradients = [p.grad for p in params if p.grad is not None]
        grad = torch.nn.utils.get_total_norm(gradients)
        if not torch.isfinite(grad):
            if original is None or attempt == 16:
                raise FloatingPointError("nonfinite gradient norm")
            # Retry the same minibatches and dropout masks at a lower FP16 scale.
            # The optimizer and scheduler must not advance on a skipped update.
            scaler.update(new_scale=scaler.get_scale() * scaler.get_backoff_factor())
            restore_rng(original, sampler, device)
            continue
        torch.nn.utils.clip_grads_with_norm_(params, t.clip, grad)
        scaler.step(optimizer)
        scaler.update()
        return total, grad, attempt


def _execute(cfg, run, resume, device, world, rank, stop_after):
    t = cfg.train
    seed_all(cfg.seed)
    corpus = (
        restore_corpus(run, cfg, "validation")
        if resume
        else prepare(cfg.data, cfg.model.vocab_size, cfg.seed)
    )
    if corpus.tokenizer.vocab_size != cfg.model.vocab_size:
        cfg = cfg.model_copy(
            update={
                "model": cfg.model.model_copy(update={"vocab_size": corpus.tokenizer.vocab_size})
            }
        )
    if len(corpus.tokens("train")) <= cfg.model.context:
        raise ValueError("training stream shorter than context + 1")
    epoch = None
    if t.sampling != "replacement":
        if world != 1 or t.accumulation != 1 or t.patience:
            raise ValueError(
                f"{t.sampling} requires one process, accumulation=1 and no early stopping"
            )
        epoch = WindowPlan(
            corpus.tokens("train"), cfg.model.context, t.batch_size, cfg.seed, t.sampling
        )
        if epoch.steps != t.steps:
            raise ValueError(f"{t.sampling} requires train.steps={epoch.steps} for this corpus")
        if resume and json.loads((run / "pass.json").read_text())["order_sha256"] != epoch.digest:
            raise ValueError("window order differs from the original run")
    if not rank and not resume:
        run.mkdir(parents=True, exist_ok=False)
        if epoch:
            write_json(
                run / "pass.json",
                dict(
                    order_sha256=epoch.digest,
                    windows=len(epoch.starts),
                    targets=epoch.targets,
                    steps=epoch.steps,
                ),
            )
        write_json(run / "config.json", cfg.model_dump())
        write_json(run / "dataset.json", corpus.metadata)
        write_json(
            run / "system.json", dict(hardware=hardware(device), git=git_commit(), world_size=world)
        )
        corpus.tokenizer.save(run / "tokenizer.json")
    if world > 1:
        dist.barrier()
    raw = Decoder(cfg.model, t.activation_checkpoint).to(device)
    model = torch.compile(raw) if t.compile else raw
    if world > 1:
        model = DistributedDataParallel(
            model, device_ids=[device.index] if device.type == "cuda" else None
        )
    params = list(raw.parameters())
    nparams = sum(p.numel() for p in params)
    optimizer = torch.optim.AdamW(
        [
            {"params": [p for p in params if p.ndim >= 2]},
            {"params": [p for p in params if p.ndim < 2], "weight_decay": 0.0},
        ],
        lr=t.lr,
        weight_decay=t.weight_decay,
        betas=(0.9, 0.95),
    )
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda i: lr_factor(i, t.steps, t.warmup)
    )
    scaler = torch.amp.GradScaler("cuda", enabled=t.precision == "fp16")
    sampler = torch.Generator().manual_seed(cfg.seed + rank)
    start = best_step = bad = 0
    best_loss = math.inf
    if resume:
        if any(
            int(p.name[5:]) > int(resume.name[5:])
            for p in run.glob("step-*")
            if p.name[5:].isdigit()
        ):
            raise ValueError("resume the most recent checkpoint to avoid overwriting later work")
        state = torch.load(resume / "resume.pt", map_location="cpu", weights_only=True)
        if len(state["random"]) != world or state["device"] != device.type:
            raise ValueError("resume requires same device type and world size")
        load_model(raw, str(resume / "model.safetensors"), device=str(device))
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        scaler.load_state_dict(state["scaler"])
        start, best_step, best_loss, bad = (
            state[k] for k in ("step", "best_step", "best_loss", "bad")
        )
        if start >= t.steps:
            raise ValueError("training already complete")
        if not rank:
            for name in ("metrics.jsonl", "samples.jsonl"):
                path = run / name
                path.write_text(
                    "".join(json.dumps(r) + "\n" for r in records(path) if r["step"] <= start)
                )
    tracker = Tracker(run, cfg, start) if not rank else None
    seed_all(cfg.seed + rank)
    if resume:
        restore_rng(state["random"][rank], sampler, device)
    per_step = world * t.batch_size * cfg.model.context * t.accumulation

    def status(value, step):
        if not rank:
            write_json(run / "status.json", dict(status=value, step=step, pid=os.getpid()))

    def validation():
        # Keep checkpoint and early stopping decisions identical on every rank.
        result = [None]
        if not rank:
            result[0] = score(raw, corpus, batch_size=t.batch_size, limit=t.validation_tokens)
        if world > 1:
            dist.broadcast_object_list(result, src=0)
        return dict(val_loss=result[0]["loss"], perplexity=result[0]["perplexity"])

    step = start
    status("running", step)
    try:
        if not start:
            first = validation()
            if tracker:
                tracker.log(dict(step=0, tokens=0, flops=0, **first, **memory(device)))
        for step in range(start + 1, t.steps + 1):
            sync(device)
            begin = perf_counter()
            lr = optimizer.param_groups[0]["lr"]
            total, grad, retries = _update(
                model,
                cfg,
                sampler,
                corpus,
                device,
                world,
                optimizer,
                scaler,
                params,
                batch=epoch.batch(step - 1) if epoch else None,
            )
            scheduler.step()
            if world > 1:
                dist.all_reduce(total)
            sync(device)
            elapsed = perf_counter() - begin
            seen = min(step * per_step, epoch.targets) if epoch else step * per_step
            metrics = dict(
                step=step,
                train_loss=total.item() / world,
                lr=lr,
                grad_norm=grad.item(),
                fp16_retries=retries,
                tokens=seen,
                tokens_per_sec=(seen - (step - 1) * per_step) / elapsed,
                step_seconds=elapsed,
                flops=6 * nparams * seen,
                **memory(device),
            )
            improved = False
            if step % t.validate_every == 0 or step == t.steps:
                stats = validation()
                metrics.update(stats)
                improved = stats["val_loss"] < best_loss
                if improved:
                    best_loss, best_step, bad = stats["val_loss"], step, 0
                else:
                    bad += 1
            stopped = bool(t.patience and bad >= t.patience)
            paused = bool(stop_after and step >= stop_after and step < t.steps)
            if tracker:
                tracker.log(metrics)
                if t.sample_every and step % t.sample_every == 0:
                    from neurocore.generation import generate

                    raw.eval()
                    sample = generate(
                        raw, corpus.tokenizer, "Once upon a time", max_new_tokens=48, seed=cfg.seed
                    )
                    raw.train()
                    append(run / "samples.jsonl", dict(step=step, text=sample))
            if improved or stopped or paused or step % t.save_every == 0 or step == t.steps:
                random_states = collect(rng_state(sampler, device), world)
                if not rank:
                    save_checkpoint(
                        run,
                        raw,
                        dict(
                            step=step,
                            optimizer=optimizer.state_dict(),
                            scheduler=scheduler.state_dict(),
                            scaler=scaler.state_dict(),
                            random=random_states,
                            device=device.type,
                            best_loss=best_loss,
                            best_step=best_step,
                            bad=bad,
                        ),
                        t.keep,
                    )
            if stopped or paused:
                break
        status("early_stopped" if stopped else "paused" if paused else "completed", step)
        return run
    except BaseException:
        status("interrupted", step)
        raise
    finally:
        if tracker:
            tracker.close()
