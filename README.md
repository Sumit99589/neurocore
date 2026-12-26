# NeuroCore

A decoder-only language model laboratory built directly in PyTorch. Follow a document from its UTF-8 bytes through learned BPE merges, train a transformer from random weights, then inspect predictions, masked attention and experiment logs in **NeuroCore Studio**.

[Research report](reports/README.md) · [Ablations](reports/ABLATIONS.md) · [Benchmarks](reports/BENCHMARKS.md) · [Architecture](docs/architecture.md) · [Model cards](examples/README.md) · [Portfolio](PORTFOLIO.md)

## Shuffled versus random training

**Shuffling reduced test perplexity by 1.18% versus random window starts.** Micro scored lowest with shuffling at every seed. Each run used 1,050,320 targets and an identical learning-rate schedule over 4,103 updates. The nine checkpoints include the original three shuffled models and six newly trained models. All scored the same 126,510 targets in 500 previously unused stories.

| Sampling method | Training positions covered | Test perplexity ↓ | Blinded AI rating ↑ |
| --- | ---: | ---: | ---: |
| One shuffled pass | 100% | **24.69 ± 0.28** | **2.34 / 8** |
| Aligned windows with replacement | 63.01% | 24.94 ± 0.17 | 2.06 / 8 |
| Random starts with replacement | 62.76% | 24.99 ± 0.32 | 2.26 / 8 |

The ± values are sample standard deviations over seeds 42, 43 and 44. Three blinded AI reviewers rated all 108 continuations. Shuffling had a small quality advantage over aligned draws. Its advantage over random starts was inconclusive. All three methods struggled with coherence. No human ratings were collected.

The one-pass study below used **different test stories**. Its 29.41 and the 24.69 here come from exactly the same three checkpoints. Compare models within each study.

[Full analysis and reproduction](reports/SAMPLING.md) · [Archived scores](reports/raw/sampling/summary.json) · [Unmasked continuations and reasons](reports/STORY_REVIEW.md) · [Nine-checkpoint guide](docs/sampling-checkpoints.md) · [Human replication](docs/review-page.md)

![Fresh-test results, learning curves and blinded generation scores](reports/figures/sampling.svg)

## One full pass on TinyStories

**Micro reached 29.41 ± 0.41 test perplexity.** All three individual decoders beat the full-training bigram on a fresh 500-story holdout. Lower perplexity is better.

| Model | Training targets per model | Test perplexity |
| --- | ---: | ---: |
| Micro after one shuffled pass | 1,050,320 | **29.41 ± 0.41** |
| Bigram with fixed α = 0.1 | 1,050,320 | 45.22 |
| Bigram with validation-selected α | 1,050,320 | 41.84 |
| Bigram with interpolated discounting | 1,050,320 | 39.00 |
| Earlier Micro, rescored on the fresh set | 128,000 | 82.27 ± 1.14 |

We trained the 3,475,712-parameter Micro preset from scratch on the same 4,500 training stories for seeds 42, 43 and 44. Every training transition contributed once per seed. All models scored the same 106,693 fresh targets. Values after ± are sample standard deviations across seeds.

Mean perplexity was **35.0% lower** than the original bigram’s and **24.6% lower** than the strongest additional bigram’s. Relative to the earlier 500-update models on these same stories, it fell by **64.3%**. The schedule and sampling method also changed. The generation samples still show inconsistent characters and repetition.

[Study, raw evidence and reproduction](reports/FULL.md) · [Full-pass checkpoint guide](docs/full-checkpoints.md) · [Original 500-step study](reports/MICRO.md)

![Full-pass validation, fresh-test comparisons and context sensitivity](reports/figures/full.svg)

## Earlier integration runs

The 111,232-parameter Smoke model learned a deliberately repetitive synthetic fixture. Validation loss fell from 5.9550 to 0.4563 nats over 100 CPU updates. On a separate TinyStories integration run with only 18 training stories the decoder **lost to the bigram**. The tiny validation and test samples limit any conclusion about story generation.

| Frozen run | Test targets | Decoder perplexity | Smoothed bigram perplexity |
| --- | ---: | ---: | ---: |
| [Synthetic fixture](reports/raw/smoke/test.json) | 2,928 | 1.575 | 2.113 |
| [TinyStories probe](reports/raw/stories-probe/test.json) | 1,068 | 53.533 | 23.694 |

![Measured training losses and throughput](reports/figures/training.svg)

## First run

Use a terminal in the extracted repository root. Install [uv](https://docs.astral.sh/uv/getting-started/installation/) and Python 3.12. The project supports Python 3.11–3.12. The CPU lock was tested with Python 3.12.14, uv 0.13.9 and PyTorch 2.8.0+cpu on Linux. Initial package installation needs registry access. The commands below use local synthetic data after installation.

```bash
uv sync --locked --python 3.12
source .venv/bin/activate
neurocore doctor
neurocore data prepare
neurocore tokenizer train --text "Once upon a time 🐇"
neurocore inspect --config configs/smoke.yaml
neurocore train --config configs/smoke.yaml
neurocore evaluate --checkpoint runs/smoke/best
neurocore generate --prompt "Once upon a time" --temperature 0 --max-new-tokens 64 --use-cache
neurocore benchmark --repeats 10
pytest -q
```

On Windows activate `.venv\Scripts\Activate.ps1`. Use `--set train.run=smoke2` to avoid overwriting an existing run and then use `--checkpoint runs/smoke2/best`. The training command prepares any missing cache, writes JSONL metrics and publishes step directories. The evaluate command defaults to validation. Reserve `--split test` for a frozen selection. To inspect an already trained example before doing any training, use the following command.

```bash
neurocore generate --checkpoint examples/fixture-demo/best --prompt "Once upon a time" --temperature 0 --max-new-tokens 72
```

## Studio

![NeuroCore Studio showing the archived smoke run, recorded loss and best checkpoint](docs/studio.png)

Install Node.js 24 with npm. The eight views cover run overview, live training metrics, experiment comparison, tokenization and merge traces, tensor shapes, per-head attention, streamed text generation with raw token probabilities, and editable architecture budgets.

```bash
npm --prefix studio ci
npm --prefix studio run build
neurocore serve
```

Open [Studio](http://127.0.0.1:8787) or the [interactive API schema](http://127.0.0.1:8787/docs). Three recorded fixture runs include real Safetensors weights and logs. Local runs take precedence by name. A separate training shell can write new runs while the dashboard polls. The API is local and unauthenticated. See [API reference](docs/api.md) and [frontend development](studio/README.md).

## Architecture and budgets

One pre-normalized decoder supports learned positions or RoPE, LayerNorm or RMSNorm, GELU or SwiGLU, tied or independent output weights, MHA or GQA, explicit attention or PyTorch SDPA, and incremental KV reuse. Training, tokenization, layer definitions, sampling and perplexity aggregation live in this repository. No external model service, trainer or pretrained language weights are needed.

| Preset | Layers × width | Heads / KV | Context | Requested vocabulary | Unique parameters | FP32 MiB |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| [Smoke](configs/smoke.yaml) | 2 × 64 | 4 / 4 | 64 | 384 | 111,232 | 0.42 |
| [Micro](configs/micro.yaml) | 4 × 256 | 4 / 2 | 128 | 2,048 | 3,475,712 | 13.26 |
| [Small](configs/small.yaml) | 8 × 384 | 6 / 3 | 256 | 4,096 | 14,555,520 | 55.52 |
| [Base](configs/base.yaml) | 12 × 512 | 8 / 4 | 512 | 8,192 | 39,596,544 | 151.05 |

These counts come from enumerating the actual configured parameters on the meta device. Fitted vocabularies can be smaller. Weight memory excludes activations, gradients, allocator overhead and optimizer state. Inspect without downloading a dataset using `neurocore inspect --config configs/base.yaml`.

Smoke needs no GPU. The reference machine had a four-core CPU quota, a 16 GiB memory limit and about 30 GiB free disk. Peak sampled training-process RSS was 339.1 MiB for Smoke. Allow several GiB for packages, downloads and build caches. Micro reached 401.4 MiB sampled RSS per process in the full-pass CPU study. Small and Base hardware sizing remains estimated. See [training](docs/training.md) for device selection, CUDA installation, precision gates and deterministic restart conditions.

## Research workflow

```bash
# Reproduce the two training budgets in a fresh checkout
uv sync --locked --extra hf
source .venv/bin/activate
python scripts/train_micro.py
python scripts/evaluate_micro.py --output artifacts/micro
python scripts/plot_micro.py --input-dir artifacts/micro --output-dir artifacts/figures
# One shuffled pass per seed and a separate 500-story test
python scripts/fresh_holdout.py
python scripts/train_full.py
python scripts/evaluate_full.py
python scripts/plot_full.py --input-dir artifacts/full --output-dir artifacts/figures
# Match budgets and schedules on two replacement samplers and three seeds
python scripts/sampling_holdout.py
python scripts/train_sampling.py
python scripts/evaluate_sampling.py --workers 3
# Verify the published blinded ratings and plot results without retraining
python scripts/blind_sampling.py verify --output reports/raw/sampling
python scripts/plot_sampling.py
# Earlier integration probe with the official validation prefix
neurocore train --config configs/stories-probe.yaml --set train.tensorboard=true
neurocore evaluate --checkpoint runs/stories-probe/best
# Local UTF-8, one document per nonempty TXT line or JSONL object with a text field
neurocore train --set data.source=datasets/stories.jsonl --set train.run=local
# Controlled comparisons and regenerating the bundled figures
neurocore ablate --root artifacts/comparisons --output artifacts/ablation.json
python scripts/plots.py
```

The local-data example requires your file. Micro, Small and Base use a bounded, revision-pinned [TinyStories](https://huggingface.co/datasets/roneneldan/TinyStories) source and optional Hugging Face ByteLevel backend. Smoke and the probe use the custom BPE. The checked-in experiment spec runs 27 CPU comparisons. Six mixed-precision cases remain pending on CPU. `scripts/plots.py` defaults to the recorded inputs in `reports/raw/`. For fresh results pass `--only ablation --input-dir artifacts --output-dir artifacts/figures`.

## Repository guide

| Area | Responsibilities |
| --- | --- |
| [tokenizer](src/neurocore/tokenizer) · [data](src/neurocore/data) | [Byte BPE](docs/tokenizer.md), optional Rust implementation, [document isolation, caching and packing](docs/data.md) |
| [models](src/neurocore/models) · [training](src/neurocore/training) | [Math, diagram and references](docs/architecture.md), optimizer, DDP, tracking and snapshots |
| [generation](src/neurocore/generation) · [evaluation](src/neurocore/evaluation) | [Sampling and caching](docs/generation.md), [held-out metrics, baseline and prompt set](docs/evaluation.md) |
| [experiments](src/neurocore/experiments) · [configs](configs) | [Benchmark protocol](benchmarks/README.md), [paired study](experiments/ablation.yaml), model presets |
| [api](src/neurocore/api) · [cli](src/neurocore/cli) · [studio](studio) | Validated HTTP operations, command entry point and React client |
| [tests](tests) · [scripts](scripts) · [reports](reports) | Offline regression suite, reproducible plots and raw evidence |

## Container

```sh
docker build -t neurocore .
docker run --rm -p 127.0.0.1:8787:8787 neurocore
```

The CPU image builds Studio, installs the core package without dev or HF extras and serves recorded examples under a non-root account. For training, override the container command with `neurocore train --config configs/smoke.yaml` and mount a writable volume at `/app/runs` to retain outputs.

## Limits and next work

The demo models reproduce fragments of a template and can switch characters or objects mid-story. They have no general chat or factual reliability. Bounded prefixes can be biased. Exact document separation does not eliminate near duplicates. Attention weights alone cannot explain causation. Timing varies on shared hosts. Full-corpus training, full-data verification and accelerator replication remain pending. The [matched sampler study](reports/SAMPLING.md) uses three seeds, a bounded training split and 12 fixed prompts. Its blinded AI scores have yet to be replicated by human readers.

[Verification record](docs/verification.md) · [Contributing](CONTRIBUTING.md) · [Design decisions](docs/decisions.md) · [Roadmap](ROADMAP.md) · [MIT license](LICENSE). The synthetic fixtures and released example weights use MIT. Third-party dataset and library terms remain separate.
