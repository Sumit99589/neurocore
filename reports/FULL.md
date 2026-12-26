# One full pass on TinyStories

**Micro beat the full-training bigram on all three seeds.** On 500 fresh stories, the 3,475,712-parameter decoder averaged **29.41 ± 0.41 perplexity**, 35.0% below the original bigram’s **45.22**. Even after validation-based smoothing selection, the strongest bigram scored **39.00**, leaving a 24.6% advantage for Micro. Lower perplexity indicates better next-token prediction.

[Study plan](../experiments/full.yaml) · [Checkpoint identities and control settings](raw/full/selection.json) · [Aggregate results](raw/full/summary.json) · [Coverage audit](raw/full/coverage.json) · [Model card](../docs/full-checkpoints.md)

![Training curve, fresh test perplexity, validation context sensitivity and paired block intervals](figures/full.svg)

## Fresh test results

Every row covers the same 106,693 next-token targets, including the earlier checkpoints rescored on these new documents. The ± values are sample standard deviations across three seeds on one split. Seed links include the original short-run model’s fresh score and six final generation samples.

| Model | Training targets per model | Loss, nats/target | Perplexity ↓ | Bits/byte |
| --- | ---: | ---: | ---: | ---: |
| [Micro 42](raw/full/seed-42/test.json) | 1,050,320 | 3.3968 | 29.87 | 1.3526 |
| [Micro 43](raw/full/seed-43/test.json) | 1,050,320 | 3.3698 | 29.07 | 1.3419 |
| [Micro 44](raw/full/seed-44/test.json) | 1,050,320 | 3.3769 | 29.28 | 1.3447 |
| **Micro mean ± SD** | **1,050,320** | **3.3812 ± 0.0140** | **29.41 ± 0.41** | **1.3464 ± 0.0056** |
| Primary bigram, α = 0.1 | 1,050,320 | 3.8115 | 45.22 | 1.5178 |
| Additive bigram, α = 0.01 | 1,050,320 | 3.7340 | 41.84 | 1.4869 |
| Interpolated bigram, D = 0.55 | 1,050,320 | 3.6635 | 39.00 | 1.4589 |
| Earlier Micro mean ± SD | 128,000 | 4.4100 ± 0.0138 | 82.27 ± 1.14 | 1.7561 ± 0.0055 |
| Equal probability mixture of three full-pass models | 1,050,320 each | 3.3242 | 27.78 | 1.3237 |

The earlier models scored 83.58, 81.77 and 81.48 in seed order on this fresh test set. Mean perplexity fell by **64.3%** at the longer budget. Comparing to the original study’s 80.13 would confound the change of model with the change of test stories. The equal probability mixture reduced perplexity a further 5.5% relative to the single-model mean. This requires three forward passes per prediction.

## How consistent was the gain?

We averaged the three models’ losses at each target, then compared that average with each alternative. For each of 10,000 bootstrap draws, we resampled the same 50 groups of ten consecutive stories for all models and divided by the drawn target count. A negative difference favors the full-pass single-model average.

| Comparator | Difference, nats/target | Paired 95% interval | Groups favoring Micro |
| --- | ---: | ---: | ---: |
| Fixed bigram | −0.4304 | [−0.4483, −0.4131] | 50/50 |
| Tuned additive bigram | −0.3528 | [−0.3698, −0.3361] | 50/50 |
| Interpolated discount bigram | −0.2824 | [−0.3007, −0.2647] | 50/50 |
| Earlier Micro | −1.0288 | [−1.0428, −1.0153] | 50/50 |
| Three-model mixture | +0.0570 | [+0.0555, +0.0584] | 0/50 |

These [block-level estimates](raw/full/blocks.json) describe variation over the evaluation sample conditional on six fixed checkpoints. They cannot quantify training randomness or uncertainty across other data sources. Packed attention sometimes crosses story-group boundaries. The intervals use an approximate independence assumption between groups. Secondary comparisons are exploratory.

## Which targets benefited?

We separated positions where the adjacent token pair appeared in training from those where the pair never appeared. This concerns pairs of subword IDs. A new pair can consist of two familiar tokens.

| Test pair | Targets | Micro mean loss | Fixed bigram loss | Interpolated bigram loss |
| --- | ---: | ---: | ---: | ---: |
| Seen in training | 101,219 | 3.1707 | 3.5333 | 3.3538 |
| Unseen in training | 5,474 | 7.2731 | 8.9569 | 9.3910 |

Micro had lower mean loss in both groups. Unseen pairs formed only 5.13% of the stream but contributed 20.1% of the total reduction in negative log likelihood against the primary bigram. The other 79.9% came from previously seen pairs. Against the interpolated bigram, the corresponding share from unseen pairs was 38.5%.

## How much context helped?

We kept every weight fixed, reset context at different intervals and rescored all 112,130 validation targets. A window of size L provides one to L input tokens depending on position in the window.

| Reset interval | Mean validation loss | Mean validation perplexity ± SD |
| --- | ---: | ---: |
| 1 token | 4.0674 | 58.41 ± 0.54 |
| 8 tokens | 3.5070 | 33.35 ± 0.29 |
| 32 tokens | 3.2757 | 26.46 ± 0.26 |
| 128 tokens | 3.1859 | 24.19 ± 0.23 |

With just the previous token available, Micro trailed the fixed and interpolated bigrams on validation (40.60 and 34.88). At eight tokens it beat both. This demonstrates sensitivity to context in these fitted models. Resetting the context also changes how frequently the model sees the beginning of a window. These results do not estimate how a model trained at each shorter length would perform.

## Training record

| Seed and training log | Validation prefix, start → finish | Full validation loss | Full validation perplexity | Train targets/s | Max sampled RSS, MiB |
| --- | ---: | ---: | ---: | ---: | ---: |
| [42](raw/full/seed-42/metrics.jsonl) | 7.6710 → 3.1281 | 3.1968 | [24.45](raw/full/seed-42/validation.json) | 647 | 399.6 |
| [43](raw/full/seed-43/metrics.jsonl) | 7.6683 → 3.1193 | 3.1790 | [24.02](raw/full/seed-43/validation.json) | 634 | 401.4 |
| [44](raw/full/seed-44/metrics.jsonl) | 7.6229 → 3.1402 | 3.1821 | [24.10](raw/full/seed-44/validation.json) | 636 | 398.3 |

Mean loss on the fixed validation prefix fell from 7.6541 to 3.1292 nats per token. The three FP32 jobs ran concurrently on a shared AMD EPYC 7763 CPU with one PyTorch thread each, Python 3.12.14 and PyTorch 2.8.0+cpu. Training used revision `47d49de`. Throughput excludes validation, generation and checkpointing. Shared CPU contention made throughput variable, so timing comparisons to the earlier study would be unreliable. The training compute proxy 6 × parameters × targets is 21.90 trillion FLOPs per seed, excluding attention overhead and padding.

## What changed

The [earlier study](MICRO.md) compared 128,000 targets sampled in random windows per model with a bigram that counted all 1,050,320 training transitions. Its test stories had already informed the decision to extend training. We therefore fixed the endpoint and reserved a different set of stories. To compare training budgets directly, we scored the three frozen earlier models again on the **new** test stream.

### Data and isolation

- Eldan and Li’s [TinyStories](https://huggingface.co/datasets/roneneldan/TinyStories) at revision `f54c09fd23315a6f9c86f9dc80f725de7d8f9c64` is listed under CDLA-Sharing-1.0. The source is synthetic English stories. This study covers one bounded subset.
- The [training manifest](raw/full/seed-42/dataset.json) and serialized tokenizer matched the preceding experiment byte for byte. There were 4,500 training documents and 500 official validation documents. The 2,048-ID Hugging Face ByteLevel BPE had been fitted on 4,000 training stories only. Neither study used its test documents in vocabulary learning.
- We matched the source fingerprint for the earlier 5,020 train-source rows and 502 official validation rows. The next 500 unique source rows, indices 5,020–5,519 inclusive, supplied the [fresh holdout](raw/full/holdout.json). There were no exact duplicates within it or with earlier documents, including both the original probe and earlier test set.
- The highest casefolded word-trigram Jaccard similarity was 0.143 across 2,761,000 fresh-to-prior comparisons and 0.107 across 124,750 pairs within the new set. No pair reached 0.8. Shared templates and paraphrases can pass this check. [Data preparation and limits](../docs/fresh_holdout.md) describe the selection rule.

### One training pass

We initialized three copies of the same [3,475,712-parameter Micro decoder](../configs/micro.yaml) from scratch with seeds 42, 43 and 44. The four width-256 blocks use RoPE, RMSNorm, SwiGLU, four query heads, two KV heads, scaled dot-product attention, 0.1 dropout and tied token embeddings. The initial validation loss for each seed exactly matched its predecessor.

The [sampler](../src/neurocore/data/epoch.py) permuted 8,205 complete 128-target windows separately for each seed, then appended the remaining 80-target window. The first 4,102 updates contributed 256 labels each. The last update contributed 208. The other 48 positions were right-padded and excluded from the mean loss. Each training position contributed exactly once, including transitions between packed stories. Window boundaries reset attention. [Independent replay](raw/full/coverage.json) checked all indices, batch inputs and targets, saved order hashes, log counters and optimizer and scheduler progress. This verifies the deterministic reconstruction from the saved run state.

AdamW used betas (0.9, 0.95), decay 0.01, norm clipping at 1, 25 warmup updates to 0.0005 and cosine decay to 0.00005. Each seed received 1,050,320 training targets. Across the runs this totals 3,150,960 target presentations on the same corpus. The earlier model used sampling with replacement and a 500-step schedule. The new comparison therefore changes budget, coverage, alignment of windows and the learning-rate trajectory together.

### Selection and scoring

The [plan](../experiments/full.yaml) committed before fitting the models fixed the final update as the endpoint for all seeds. Validation used the first 4,096 targets every 200 steps and again at completion. Seed 43 reached its best monitored loss at update 4,000. Its final loss was 0.0016 nats higher. Seeds 42 and 44 reached their lowest monitored losses at the final update. We used all three final checkpoints. The validation diagnostics did not trigger early stopping.

The primary control uses the same add-0.1 bigram as before. All three controls counted the 1,050,320 transitions once, observing 96,891 distinct ID pairs. The two additional [smoothing rules](../docs/controls.md) used all 112,130 validation targets to choose α = 0.01 and a single discount D = 0.55. The latter interpolates a Kneser–Ney continuation distribution with a 0.01 pseudocount for each vocabulary ID. We [froze the weights and control choices](raw/full/selection.json) before scoring the new holdout.

The test stream comprised 106,694 IDs and 386,537 UTF-8 text bytes. We predicted every ID after the first BOS exactly once. All losses include EOS and subsequent BOS tokens. Each decoder used non-overlapping 128-token windows, including the last partial window. Each bigram received only the previous token. This matches training-pair exposure between the full-pass decoder and the count models, while leaving differences in context, parameters and compute.

For each run, perplexity is exp(total negative log likelihood / valid targets). Bits per byte is total negative log likelihood divided by ln(2) and by the text byte count. Reported means and sample standard deviations use three **per-run** results. The separate probability mixture averages predictions for each target, requiring all three models at inference. [Evaluation details](../docs/evaluation.md) give formulas and [raw results](raw/full/summary.json) preserve full precision.

## Text generation and limitations

We used the [six fixed prompts](../src/neurocore/evaluation/prompts.json), decoding seeds 42–47, temperature 0.8, top-p 0.95 and a cap of 48 generated IDs per continuation. All three models continued “Once upon a time” with the same phrase, “, there was a little girl named Lily.” Seed 43 followed it with “She loved to play with her mom, but she was very happy.” The other prompts reveal brittleness. When Ben opened a box containing a red ball, none of the three continuations mentioned the ball. Two models began the missing-hat continuation with “She saw a voice”. One dialogue sample contained garbled quotation marks.

| Seed | New IDs/s | Distinct token trigrams | Repeated trigrams within samples | Earlier repeat rate |
| --- | ---: | ---: | ---: | ---: |
| [42](raw/full/seed-42/test.json) | 66.5 | 90.22% | 3.26% | 0.76% |
| [43](raw/full/seed-43/test.json) | 77.2 | 94.20% | 2.90% | 1.81% |
| [44](raw/full/seed-44/test.json) | 78.7 | 92.39% | 2.17% | 2.91% |

Across 18 continuations the full-pass models repeated 23 of 828 token trigrams within their respective samples. The [earlier cohort](MICRO.md) repeated 13 of 744. These tiny samples differ in completion lengths. Lower test loss did not translate to a uniform reduction in repetition. No blinded human scores were collected. Sample speeds reflect concurrent CPU work.

**Conclusion.** On this split, a complete shuffled pass put every individual decoder ahead of the full-training bigram, including the validation-selected discount variant. The estimated gain applies to next-token prediction on this sample. The source order, one partition, three initializations and small prompt set limit generalization. The extra controls are exploratory. We cannot attribute the gain to a single change in training.

The [completed follow-up](SAMPLING.md) compares shuffling with two replacement methods at the same 1,050,320-target budget, schedule and seed values. It uses another held-out set and includes a blinded AI evaluation of 108 continuations. The studies leave open whether further training would improve character and object consistency.

## Release verification

The [export check](raw/full/verification.json) reloaded all three Safetensors files from `NeuroCore-Micro-full-pass.zip`. The weight and tokenizer hashes and the complete first prompt’s generated token sequence matched in every run. The standard validation loop used batches of four, compared with eight in the ordered evaluator. The largest absolute difference across the three test losses was 6.25 × 10⁻⁹ nats per token. An independent dense count table also reproduced the losses of all three sparse bigram controls to twelve decimal places.

## Reproduction

The commands below run from the repository root on CPU. To reproduce the comparison, first extract the **earlier**, 500-update `NeuroCore-Micro-checkpoints.zip` there. Its weights are used only for the paired historical comparison. Each new full pass always starts from random weights.

```bash
uv sync --locked --extra hf
source .venv/bin/activate
python scripts/train_full.py --prepare-only
python scripts/fresh_holdout.py --tokenizer micro-checkpoints/micro-42/tokenizer.json
python scripts/train_full.py
python scripts/evaluate_full.py --short-root micro-checkpoints --output artifacts/full
python scripts/plot_full.py --input-dir artifacts/full --output-dir artifacts/figures
python scripts/export_full.py --evidence artifacts/full
```

To retrain the 500-step cohort locally instead of downloading its archive, use `python scripts/train_micro.py` first. Replace the tokenizer path with `runs/micro-42/tokenizer.json` and omit `--short-root micro-checkpoints`. The scorer requires the original frozen short-run weight hashes. If another platform produces different bytes, use the archived short-run weights for that comparison. The fresh source and tokenizer require the locked data dependencies and initial internet access.

Training defaults to running seeds sequentially. For the measured concurrent schedule, run `python scripts/train_full.py --seed 42`, `--seed 43` and `--seed 44` as three separate processes after preparation. After all three complete, add `--workers 3` to evaluation. The [audit script](../scripts/audit_full.py) is called by evaluation and reads local resume state. Use only trusted runs.

To skip training, extract `NeuroCore-Micro-full-pass.zip` into the source root and follow the [checkpoint guide](../docs/full-checkpoints.md). The bundled source, reports, plots and metrics work without the external weight archives. The archives contain inference weights and tokenizers. They omit raw stories and optimizer states.
