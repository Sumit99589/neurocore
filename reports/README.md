# NeuroCore research report

## Shuffled versus random training

**Shuffling reduced test perplexity by 1.18% versus random window starts.** Micro scored lowest with shuffling at every seed. Each run used 1,050,320 targets and an identical learning-rate schedule over 4,103 updates. The nine checkpoints include the original three shuffled models and six newly trained models. All scored the same 126,510 targets in 500 previously unused stories.

| Sampling method | Training positions covered | Test perplexity ↓ | Blinded AI rating ↑ |
| --- | ---: | ---: | ---: |
| One shuffled pass | 100% | **24.69 ± 0.28** | **2.34 / 8** |
| Aligned windows with replacement | 63.01% | 24.94 ± 0.17 | 2.06 / 8 |
| Random starts with replacement | 62.76% | 24.99 ± 0.32 | 2.26 / 8 |

The ± values are sample standard deviations over seeds 42, 43 and 44. Three blinded AI reviewers rated all 108 continuations. Shuffling had a small quality advantage over aligned draws. Its advantage over random starts was inconclusive. All three methods struggled with coherence. No human ratings were collected.

The one-pass study below used **different test stories**. Its 29.41 and the 24.69 here come from exactly the same three checkpoints. Compare models within each study.

[Full analysis and reproduction](SAMPLING.md) · [Archived scores](raw/sampling/summary.json) · [Unmasked continuations and reasons](STORY_REVIEW.md) · [Nine-checkpoint guide](../docs/sampling-checkpoints.md) · [Human replication](../docs/review-page.md)

![Fresh-test results, learning curves and blinded generation scores](figures/sampling.svg)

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

![One-pass validation, independent test comparisons and context sensitivity](figures/full.svg)

[Detailed full-pass study](FULL.md) · [New scores](raw/full/summary.json) · [Coverage audit](raw/full/coverage.json) · [Fresh test manifest](raw/full/holdout.json) · [Checkpoint guide](../docs/full-checkpoints.md)

## Earlier 500-update study on the original holdout

The following numbers use the **original** 500 test stories. The full-pass comparison above uses a different holdout and rescores all earlier checkpoints there.

**Micro beat the bigram when both saw the same sampled token pairs. The bigram won when it could count the entire training split.** Across seeds 42, 43 and 44, Micro averaged **80.13 ± 1.32** test perplexity. The full-training bigram scored **44.61**, and the bigram trained on the same sampled windows averaged **89.42 ± 0.41**. Lower is better.

| Model | Training targets per run | Test loss in nats | Test perplexity | Test bits/byte |
| --- | ---: | ---: | ---: | ---: |
| Full-training bigram | 1,050,320 | 3.7979 | 44.61 | 1.5294 |
| Micro, three-seed mean | 128,000 | 4.3835 | 80.13 | 1.7653 |
| Sampled bigram, three-seed mean | 128,000 | 4.4934 | 89.42 | 1.8095 |

The 3,475,712-parameter [Micro preset](../configs/micro.yaml) ran for 500 updates per seed on CPU. A single tokenizer and partition were shared across all three random initializations. We removed every document from the earlier probe, reserved 500 fresh test stories before fitting BPE and kept 500 official validation stories. Validation selected the final checkpoint in each run. Mean loss on the 4,096-target selection prefix fell from 7.6541 to 4.1180 nats. Full validation perplexity averaged 71.08.

![Training validation loss and test losses by model and seed](figures/micro.svg)

The test comparison covers the same 116,664 shifted targets per model. With matching window draws, Micro had 10.4% lower mean perplexity than the paired baseline in aggregate and a lower score for every seed. The full-training baseline had access to over eight times as many training transitions. It achieved the lowest loss. All ± values are sample standard deviations over seeds on a single split. This comparison does not establish how a longer training run would perform.

[Read the full study, generation excerpts and reproduction steps](MICRO.md) · [Per-seed checkpoint selection](raw/micro/selection.json) · [Metrics](raw/micro/summary.json) · [Replay checks](raw/micro/sampler_audit.json)

## Earlier smoke and integration experiments

**The decoder learned the synthetic story template. It lost to a smoothed bigram on the TinyStories probe.** After 100 CPU updates, the fixture model reached test perplexity 1.575 versus 2.113 for the bigram. On two held-out TinyStories documents the corresponding values were 53.533 and 23.694. Both runs started from random weights. The TinyStories sample is too small to estimate performance on the full dataset.

[Paired ablations](ABLATIONS.md) compare nine FP32 settings over three seeds. [Microbenchmarks](BENCHMARKS.md) measure attention and decoding latency separately from these training runs.

## Smoke and probe methodology

Each experiment used a two-layer pre-norm decoder with width 64, four query and four key-value heads, learned positions, LayerNorm, a 192-wide GELU feed-forward layer, tied embeddings, reference attention and 0.1 dropout. Both used seed 42, FP32, AdamW, peak learning rate 0.003, five warmup updates, cosine decay and gradient clipping at norm 1. Each update sampled eight packed windows of length 64 with replacement. This yielded 51,200 training targets per model.

| Run and manifest | Train / validation / test documents | Packed train tokens | BPE fit documents | Vocabulary | Parameters |
| --- | ---: | ---: | ---: | ---: | ---: |
| [Smoke fixture](raw/smoke/dataset.json) | 400 / 50 / 50 | 23,422 | 300 | 384 | 111,232 |
| [TinyStories probe](raw/stories-probe/dataset.json) | 18 / 2 / 2 | 7,931 | 18 | 300 | 105,856 |

The [split protocol](../docs/data.md) removed exact overlap and reserved test documents before training the reference byte tokenizer. For TinyStories we used the first 20 train documents of revision `f54c09fd23315a6f9c86f9dc80f725de7d8f9c64`, held two out for test and retained the first two official validation documents. The prefix can be unrepresentative. The offline fixture varies a single template, so even distinct held-out documents share long phrases with training documents.

We evaluated validation loss at initialization and every 20 updates. The [fixture](raw/smoke/best.json) and [probe](raw/stories-probe/best.json) both reached their lowest recorded validation loss at step 100. Only validation determined checkpoint selection. We scored the frozen checkpoints separately on test. Each run has one seed, so the table gives point measurements.

![Per-update training loss, validation loss and throughput for both runs](figures/training.svg)

| Run and training log | First → last batch loss | Initial → final validation loss | Training tokens/s | Highest sampled RSS |
| --- | ---: | ---: | ---: | ---: |
| [Fixture](raw/smoke/metrics.jsonl) | 5.9591 → 0.5118 | 5.9550 → 0.4563 | 13,208 | 339.1 MiB |
| [TinyStories](raw/stories-probe/metrics.jsonl) | 5.7122 → 3.9646 | 5.7200 → 4.1162 | 8,284 | 341.3 MiB |

Throughput divides cumulative targets by summed update durations. It excludes validation, checkpoint writes and logging. The [fixture system](raw/smoke/system.json) and [probe system](raw/stories-probe/system.json) record an AMD EPYC 7763 CPU, two PyTorch threads, Python 3.12.14 and PyTorch 2.8.0+cpu. The runs used different corpus and vocabulary sizes. Timing fluctuations on the shared machine limit speed comparisons.

## Held-out predictions

We summed negative log probabilities over all next-token targets, including the partial final window. Loss is the sum divided by the number of targets in nats. Perplexity is the exponential of that loss. Bits per byte (BPB) uses the corresponding UTF-8 byte denominator. BOS and EOS contribute to loss but add zero bytes. The train-only bigram used fixed additive smoothing of 0.1 and the same tokens. See the [metric definitions](../docs/evaluation.md).

| Scored split and evidence | Targets | Decoder loss | Bigram loss | Decoder perplexity | Bigram perplexity | Decoder BPB | Bigram BPB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| [Fixture validation](raw/smoke/validation.json) | 2,911 | 0.4563 | 0.7498 | 1.578 | 2.116 | 0.1816 | 0.2983 |
| [Fixture test](raw/smoke/test.json) | 2,928 | 0.4540 | 0.7480 | 1.575 | 2.113 | 0.1812 | 0.2986 |
| [TinyStories validation](raw/stories-probe/validation.json) | 1,042 | 4.1162 | 3.5039 | 61.326 | 33.246 | 3.9921 | 3.3984 |
| [TinyStories test](raw/stories-probe/test.json) | 1,068 | 3.9803 | 3.1652 | 53.533 | 23.694 | 3.9038 | 3.1044 |

The fixture decoder saved 0.2940 nats per test target against the bigram. The probe decoder cost an extra 0.8151 nats per test target. These correspond to +2.64 and −7.70 nats saved per target per million decoder parameters, respectively. Compare token losses within each corpus because the units of segmentation differ. This experiment cannot isolate the effects of training data diversity, tokenizer size and optimization budget.

## What the completions show

The [six fixed prompts](../src/neurocore/evaluation/prompts.json) used sampling seeds 42–47, temperature 0.8, top-p 0.95 and a maximum of 48 new IDs. The following excerpts come from the validation evaluation files. They are qualitative observations without a blinded human score.

The fixture model continued *Once upon a time* with the following text.

> , Max gave the ball back. "Is this your book?" asked Mia. "Yes!" said a small rabbit. "I lost it by the pond." Mia gave the tree." Mia gave the boat back.

The model reproduced familiar sentences but switched among a ball, book and boat. It also returned to familiar rabbit dialogue in the moon-and-robot prompt. The TinyStories model began its opening completion with `idolloeytet fve at srr f andayw`. Its samples did not sustain readable sentences.

| Validation evaluation | Sampled IDs | IDs/s | Distinct trigrams | Repeated trigrams |
| --- | ---: | ---: | ---: | ---: |
| [Fixture completions](raw/smoke/validation.json) | 284 | 494.3 | 120 / 271 | 36 / 271 |
| [TinyStories completions](raw/stories-probe/validation.json) | 288 | 271.4 | 275 / 276 | 0 / 276 |

Distinct counts pool unique trigrams across completions. Repeated counts include occurrences after the first within a completion. Neither crosses prompt boundaries or includes EOS. The near-maximal trigram diversity in the probe illustrates why diversity alone cannot establish fluency. Single-pass generation timings include CPU sampling and probability inspection. Both test evaluation files repeat the fixed prompts, so they supply no additional independent samples.

## Distributed smoke check

A separate [two-process CPU run](raw/ddp-check/system.json) used one thread per process, gradient accumulation of two and four optimizer updates. It processed 8,192 global targets. [Validation loss](raw/ddp-check/metrics.jsonl) fell from 5.9550 to 5.2349. This checks the distributed execution path. Its global batch and schedule differ from the main runs, so we draw no scaling conclusions.

## Reproduction

Run from a fresh project directory. Existing run names are protected against accidental overwrite. TinyStories needs network access for the first download. The fixture needs only the installed packages.

```sh
uv sync --locked --extra hf
source .venv/bin/activate
neurocore train --config configs/smoke.yaml
neurocore train --config configs/stories-probe.yaml --set train.tensorboard=true
neurocore evaluate --checkpoint runs/smoke/best --device cpu > runs/smoke/validation.json
neurocore evaluate --checkpoint runs/stories-probe/best --device cpu > runs/stories-probe/validation.json
```

After freezing the configurations and checkpoints, reproduce the held-out measurements.

```sh
neurocore evaluate --checkpoint runs/smoke/best --device cpu --split test > runs/smoke/test.json
neurocore evaluate --checkpoint runs/stories-probe/best --device cpu --split test > runs/stories-probe/test.json
```

Run the independent distributed check and regenerate the archived charts or just the two new training curves.

```sh
torchrun --standalone --nproc-per-node 2 --no-python .venv/bin/neurocore train \
  --config configs/smoke.yaml --set train.run=ddp-check --set train.steps=4 \
  --set train.threads=1 --set train.accumulation=2 --set train.sample_every=0
python scripts/plots.py
python scripts/plots.py --only training --input-dir runs --output-dir artifacts/figures
```

## Conclusions across studies

The smoke experiment established that the decoder could learn a synthetic fixture. The TinyStories probe and the 500-step Micro runs trailed the full-training bigram. The one-pass experiment reversed that result across three seeds. On the fresh test set, mean Micro loss was 0.4304 nats per token lower than the primary bigram’s. The [paired 95% interval](FULL.md) for Micro minus bigram was [−0.4483, −0.4131]. These results apply to one bounded split. Narrative consistency remains a weakness.

The [matched experiment](SAMPLING.md) fixed the budget and learning rates. On a separate holdout, shuffling improved loss by 0.01019 nats per target over aligned replacement draws and 0.01182 over random starts. The smallest improvement in perplexity was still positive in every seed. The much larger gap between 500 and 4,103 updates cannot be attributed to the sampler alone. The complete validation set recovered the test ranking while the short monitoring prefix reversed it.
