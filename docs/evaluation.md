# Evaluating a frozen checkpoint

Run from the same working directory as training so local source paths still resolve.

```sh
uv run --locked neurocore evaluate --checkpoint runs/smoke/best --device cpu > validation.json
```

The CLI defaults to validation. Select settings and checkpoints using validation only. After the model, tokenizer, budget and decoding protocol are fixed, append `--split test` to evaluate the held-out test partition. Keep this result separate from ablations. The evaluation reproduces the original [data preparation](data.md) and checks the manifest, tokenizer artifact and the actual train and chosen split token-file digests. The requested vocabulary size is used for fitting, since some training partitions exhaust their possible merges early. Use `--extra hf` with uv when reproducing a Hugging Face run.

## Predictive performance

In evaluation mode with FP32 weights and dropout disabled, cover every shifted target exactly once. For a packed stream of length N, the number M of targets is N − 1. Each fixed-length window starts with a fresh attention context and predicts the first token of the next window from its last input. The last window is right-padded as needed. Its synthetic labels use the ignore index −100. This gives different context lengths for different positions, so report the context size with scores. Training-time validation can use a shorter prefix. This command scores the full selected partition.

Let S be the sum of negative natural log probabilities for all M targets. Report

| Field | Definition |
| --- | --- |
| `loss` | S / M in nats per target |
| `perplexity` | exp(S / M) |
| `bits_per_byte` | S / (ln(2) × B) where B is the number of UTF-8 bytes in the targets |
| `nats_saved_vs_bigram_per_million_parameters` | (bigram loss − decoder loss) × 10⁶ / unique decoder parameters |

Sum token losses before dividing. Averaging batch perplexities gives incorrect weight to partial batches and introduces a nonlinear averaging error. Special BOS and EOS targets contribute to S and M and have zero bytes. A zero byte denominator yields JSON null. For comparisons across vocabularies, use bits per byte on identical ordered documents and retain the same special-token convention. Token perplexities and n-gram statistics depend on segmentation. The parameter-normalized statistic can be negative. Compare it alongside raw losses with a fixed tokenizer, data and budget.

The **bigram baseline** counts every adjacent train pair, including EOS → BOS, then evaluates the same M targets. For previous ID a and next ID b the probability is

```text
p(b | a) = (count(a, b) + 0.1) / (count(a, *) + 0.1 × vocabulary_size)
```

The smoothing constant is fixed in advance. An unseen context gives a uniform distribution. The count tables scale with observed transitions, avoiding a dense square vocabulary matrix. This baseline has access to the entire training stream once. A short decoder run may sample considerably less data or revisit the same sequences.

## Matched bigram control

The [Micro evaluation script](../scripts/evaluate_micro.py) also records `matched_bigram`. [Sampler replay](../src/neurocore/evaluation/matched.py) reconstructs each accepted training window through the validation-selected update using the training PyTorch version and CPU RNG seed. It directly counts aligned input/target pairs within windows, retaining repeated draws and excluding synthetic transitions between draws. The baseline uses the same additive constant 0.1 and the same held-out stream as the standard full-training bigram. To verify a trusted local checkpoint's RNG state and an independently computed ordered pair digest, use `python scripts/audit_micro.py --input-dir artifacts/micro`.

## Generation and qualitative review

[Six versioned prompts](../src/neurocore/evaluation/prompts.json) probe openings, dialogue, object consistency, causal continuation, resolution and transfer to an unfamiliar scene. Each entry includes a specific review criterion. Preserve the prompt order. Sampling uses seeds 42 through 47, temperature 0.8, top-p 0.95, unrestricted top-k, no repetition penalty and a default cap of 48 generated IDs. EOS may end the continuation early. The JSON retains every prompt, criterion, decoded continuation, seed and generated ID sequence. Set `--max-new-tokens 0` to skip sampling.

For each order 1 through 4 count overlapping token n-grams from the completions alone, excluding EOS. No n-gram crosses a prompt boundary. `distinct_ratio` counts the union of unique n-grams divided by total occurrences. `repeat_rate` counts occurrences after the first within each individual continuation, divided by the same total. Identical phrases in different completions can reduce diversity without increasing within-completion repetition. Both ratios are null when there are no eligible n-grams. Short samples, noise and invalid UTF-8 can yield high diversity.

For human assessment, randomize and blind the model identities. Rate each output independently on the prompt-specific criterion, grammatical readability and absence of loops. Use 0 for failed, 1 for partial and 2 for satisfied. Flag truncation separately, retain the source completion, report per-criterion counts and include reviewer disagreements. No automated human ratings are inferred from the token metrics. This small English prompt set is a diagnostic with intentional overlap in theme and wording with the offline fixture. It cannot establish general reasoning ability or safety.

## Throughput and memory

Training throughput divides cumulative training targets by summed synchronized update durations through the chosen checkpoint. It excludes validation, checkpointing and sample logging, and is null for incomplete histories. Generation throughput counts sampled IDs, including EOS, over device-synchronized time for all prompts. This includes prompt encoding, uncached model calls, CPU sampling and probability inspection. It excludes checkpoint loading and held-out scoring. Use repeated trials on idle hardware for performance comparisons.

Memory fields use MiB despite their historical `_mb` suffix. `memory` is a post-evaluation process RSS and, on CUDA, allocator snapshot. `training_sampled_max_mb` reports the largest values observed in per-step logs through this checkpoint. Samples can miss transient peaks. The evaluation hardware is recorded separately from the training environment in the run's `system.json`.

## Fresh one-pass comparison

The [one-pass protocol](../experiments/full.yaml) prespecifies final checkpoints. [Coverage verification](../scripts/audit_full.py) checks the model and scheduler steps, every logged token count and all replayed windows against independent index reconstruction. [Evaluation](../scripts/evaluate_full.py) freezes hashes for both training budgets and the smoothing choices before scoring the [fresh stories](fresh_holdout.md). The [additional count controls](controls.md) isolate sensitivity to bigram smoothing.

The ordered scorer evaluates non-overlapping windows, ignores right padding and stores one FP32 cross-entropy per target, reducing in FP64. Summaries report arithmetic means and sample standard deviations of **per-seed** metrics. Within each run the pooled token loss is exponentiated once. An equal-weight probability mixture gives a separate prediction rule that requires all three decoders. Its loss for target i is

```text
log(3) − logsumexp(−loss_42[i], −loss_43[i], −loss_44[i])
```

For paired estimates, use the mean of the three per-target losses as the single-model reference. Group the test sequence into 50 fixed blocks of ten consecutive stories in source order. Attribute each loss to the story containing its target token. Store total NLL and target counts per block. Draw 50 blocks uniformly with replacement for each of 10,000 paired resamples using NumPy seed 2026. For each draw, divide the summed NLL difference by the summed target count. The 2.5th and 97.5th percentiles give a descriptive 95% interval in nats per target. Negative differences favor a single full-pass Micro run on average. These intervals condition on fixed training runs. They do not model training randomness or sampling of other corpora. Packed context can cross a block boundary. Clustering contiguous stories reduces sensitivity to this dependence without eliminating it. Secondary comparisons are exploratory with no multiplicity correction.

Two further diagnostics use fixed models. The first divides test targets according to whether the immediately preceding ID and target ID ever occurred together in the training stream. The second changes the evaluation window length on the complete validation split. A reset interval of one token gives the decoder just the preceding token. An interval of 128 supplies one to 128 inputs depending on position. Scores reflect both context availability and reset frequency. The decoder received no retraining at shorter lengths.
