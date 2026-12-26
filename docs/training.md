# Training guide

Use the repository root as the current directory. Activate the locked environment with `source .venv/bin/activate`. The equivalent Windows command is `.venv\Scripts\Activate.ps1`. Executing the installed `neurocore` entry point keeps your selected extras installed. A bare `uv run` can resync the environment without optional groups.

## Single process

```sh
neurocore doctor
neurocore inspect --config configs/smoke.yaml
neurocore train --config configs/smoke.yaml --set train.run=my-run \
  --set train.accumulation=2 --set model.position=rope --set train.tensorboard=true
tensorboard --logdir runs/my-run/tb
```

Override any YAML leaf with repeated `--set section.key=value` flags, or use `--set seed=7`. A run directory is created exclusively. Pick a different run name for each new training invocation. The data cache is shared. The tokenizer can exhaust available merges before reaching the requested size. Training then uses the fitted vocabulary and records both sizes in the dataset manifest. The inspector operates on the requested configuration until data fitting.

To exercise the pinned TinyStories prefix, install with `uv sync --locked --extra hf` and run `neurocore train --config configs/stories-probe.yaml --set train.tensorboard=true`. This uses 18 training documents after the split, enough for integration testing. The other TinyStories presets use larger bounded prefixes. Inspect them before committing to training. See [dataset preparation](data.md) for custom files.

## Updates and selection

1. Seed Python, NumPy, PyTorch and a separate CPU window sampler. DDP uses identical initial weights and rank-offset sampler and dropout seeds.
2. By default, sample with replacement. Each optimizer update processes `batch_size × context × accumulation × world_size` targets. For targets y and logits z the objective is the mean of $\log\sum_v \exp z_v-z_y$. Every microbatch has equal size. Divide by the accumulation count before backpropagation. DDP synchronizes only the last backward pass in each update.
3. Unscale if needed, measure pre-clipping global gradient L2 norm, clip, then apply AdamW (β₁ = 0.9, β₂ = 0.95). Norm vectors and offsets have no weight decay. The learning rate warms up linearly from the first nonzero update. A cosine then decays to 10% of peak when at least two post-warmup updates remain. For short tests with fewer total steps than warmup, only warmup runs.
4. Record validation at initialization and every `validate_every` steps, including the final update. Use FP32 evaluation on a fixed prefix capped at `validation_tokens`. Rank zero broadcasts the score to all ranks. Preserve the lowest post-update validation loss. A positive `patience` stops after that many consecutive unsuccessful validation checks. Periodic samples have independent RNGs. Set `sample_every=0` to disable.
5. Hold the test split until configuration and selection are frozen. See [evaluation](evaluation.md).

## One shuffled pass

Use `train.sampling=single_pass` with `train.steps` equal to the ceiling of (training IDs minus one) divided by (context × batch size). The trainer verifies this before creating a run. Use one process, accumulation 1 and patience 0. The default `replacement` mode continues to support DDP, accumulation and early stopping.

Each pass uses a private CPU generator seeded with the run seed. It shuffles the start positions of non-overlapping complete windows, then appends any partial window. The final right-padded labels use ignore index −100. Causal attention keeps padding out of earlier predictions. A token at a window boundary serves as the last label of one window and the first input of the next. Each transition contributes exactly once. Each update uses the mean over its valid targets, including the smaller final batch. Logs and the FLOPs estimate use actual target counts.

The checkpoint step is the cursor into the permutation. On restart the trainer regenerates the order from the seed and checks its little-endian int64 SHA-256 against `pass.json`. An interrupted pass can be resumed under the same conditions as the default sampler. The [full-pass study](../reports/FULL.md) uses the last update as its endpoint, regardless of whether the validation minimum happened earlier.

## Checkpoints and restart

```sh
neurocore train --set train.run=restart --stop-after 40
neurocore train --resume runs/restart/step-000040
neurocore generate --checkpoint runs/restart/best --prompt "Once upon a time"
```

A step directory is published by renaming a completed staging directory. It contains `model.safetensors` and a local `resume.pt` with optimizer, scheduler, scaler, step, best validation state, early-stopping counter and per-rank randomness including the sampler. `best.json` points to a retained step. Rotation keeps the newest `keep` periodic, improved or final snapshots plus the best if it is older. Generation and evaluation use the model weights, configuration and tokenizer. Only resume reads the PyTorch payload with restricted loading. Keep run directories trusted.

Restart from the latest completed step directory in place. The CLI restores its original configuration and requires the original data or reproducible cache. It checks the manifest, packed train and validation digests, tokenizer bytes, device type and world size. Logs after the chosen step are truncated to match it. A hard kill may leave a temporary folder or incomplete last JSONL record. The reader ignores an unterminated line. Updates since the last complete snapshot need to be recomputed. Use `--stop-after` to deliberately create a pause checkpoint without changing the scheduled horizon.

The regression test compares every parameter and every training loss after a CPU restart with dropout and gradient accumulation. Exact replay requires identical data and software, device and kernel selection, thread settings, process topology and deterministic kernels. Accelerator operations, compilation, device-specific reductions and nondeterministic kernels can change results. Timing, memory and external tracker history are inherently variable. W&B sessions can restart independently from the local JSONL history.

## Logs and hardware

`runs/<name>/config.json` records resolved settings. `dataset.json` records source, split digests, vocabulary and preprocessing. `system.json` includes Git HEAD if available, PyTorch, host hardware and world size. A Git revision alone does not capture uncommitted local edits. `status.json` records the process ID and lifecycle. `samples.jsonl` holds generated completions.

`metrics.jsonl` contains one initial validation record and one object per optimizer update. `train_loss` and `val_loss` are nats per target. `perplexity` refers to validation. `lr` is the rate used for this update. `grad_norm` precedes clipping. `step_seconds` includes training data sampling, transfers, optimization and synchronization. It excludes validation, sample generation and saves. `tokens` is cumulative across ranks and `tokens_per_sec` is the current global rate. `flops` estimates cumulative training work as 6 × unique parameters × target tokens. This proxy ignores quadratic attention, activation recomputation, rejected FP16 attempts and other overhead. `cpu_mb` is process RSS in MiB. CUDA reports allocated and reserved MiB. DDP records rank-zero memory. Host RAM can exceed container quotas. These are samples, not allocator peaks.

- Device auto-selection prefers CUDA, then MPS, then CPU. The Linux and Windows uv lock uses CPU wheels. For CUDA use a separate environment with Python 3.12 and the matching PyTorch 2.8.0 wheel from [PyTorch](https://pytorch.org/get-started/previous-versions/), then install `pip install -e '.[hf]'`. Verify `neurocore doctor`. This changes the hardware dependency set and should be locked separately for a published GPU study. Running the standard uv sync replaces that installation.
- FP32 is default. CUDA supports optional `train.precision=fp16` with dynamic loss scaling or `bf16` with native BF16 hardware. Unsupported requests fail explicitly. An FP16 gradient overflow retries the same batches and RNG state at a reduced scale up to 16 times. Other nonfinite gradients fail fast. `train.activation_checkpoint=true` recomputes blocks during backward. `train.compile=true` opts into torch.compile and may require a C++ compiler, extra RAM and startup time.
- For a local CPU DDP check, use `torchrun --standalone --nproc-per-node=2 --no-python neurocore train --set train.device=cpu --set train.run=ddp --set train.threads=1 --set train.steps=4 --set train.accumulation=2`. For CUDA use one process per device. DDP uses Gloo on CPU and NCCL on CUDA, requires shared data and output storage, and does not support MPS. Resume with the same launcher.
- TensorBoard is opt-in per run. For W&B install `uv sync --locked --extra tracking` and run `WANDB_MODE=offline neurocore train --set train.run=tracked --set train.wandb=true`. Online W&B sends run configuration and metrics to an external service when configured. Do not share private paths or credentials.

## Equal-budget replacement controls

The [sampling experiment](../experiments/SAMPLING.md) uses two optional schedules alongside `single_pass`. All three have identical budget checks and restart requirements. Set `train.sampling=aligned_draws` to sample complete aligned windows independently with replacement and finish with the same partial tail. Set `train.sampling=offset_draws` for arbitrary positions as in the default sampler, with the last draw masked to the exact remaining budget. The aligned tail always occupies its original location. The last arbitrary window can start anywhere a complete window fits. Both plans reconstruct from the seed, with the digest in `pass.json` and the update counter in the checkpoint. Only `single_pass` guarantees that every label is encountered exactly once.

The default `replacement` setting still accepts custom step budgets, accumulation and distributed workers, using all targets in every batch. The study-specific modes run one process per model with no gradient accumulation or early stopping.
