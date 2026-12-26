# Presenting NeuroCore

Use only statements that reflect your actual contribution. Reproduce the experiments and be prepared to defend their limitations.

## Résumé bullet templates

- Implemented a decoder-only language modeling framework in PyTorch with deterministic byte-level BPE, rotary grouped-query attention, inspectable reference attention and an SDPA backend.
- Built an offline training and evaluation workflow with token-weighted cross-entropy, sparse bigram comparison and deterministic CPU resume tests that compare every model parameter.
- Ran a 27-run, three-seed CPU ablation study controlling training targets and document partitions. Reported bits per byte alongside parameter counts across nine settings.
- Compared three training samplers across nine paired-seed runs with identical learning rates and target counts. Measured 1.18% lower mean test perplexity for shuffling versus random starts. Reported the [inconclusive story score difference](reports/SAMPLING.md) in 324 blinded AI reviews.
- Trained three 3.48M-parameter decoders for one pass over a 4,500-story TinyStories split. Verified 1,050,320 training positions per model and measured 29.41 ± 0.41 perplexity against 45.22 for an add-0.1 bigram on [500 fresh stories](reports/FULL.md).
- Trained a 111,232-parameter decoder from scratch on a synthetic story template. Reduced validation loss from 5.955 to 0.456 nats in 100 updates. A separate 18-story TinyStories probe trailed the bigram baseline.
- Connected a FastAPI backend to a React research dashboard for per-head attention, BPE traces, streamed generation probabilities and recorded experiment comparison.

If citing performance, link the [raw evidence](reports/raw), [hardware and benchmark methodology](reports/BENCHMARKS.md) and [study limitations](reports/ABLATIONS.md). A synthetic fixture result does not establish broad language understanding.

## Interview preparation

| Question | Demonstrate or discuss |
| --- | --- |
| Where can target leakage enter? | Split documents before BPE fitting, inspect shifted labels and prove prefix invariance under suffix edits. |
| How should perplexity be aggregated? | Sum NLL over eligible targets, divide by their total count and exponentiate once. Use BPB across vocabularies. |
| Why does RoPE use coordinate pairs? | Derive the relative rotation identity and show the norm-preservation test. |
| What does GQA save? | Compare KV projection sizes and persistent cache shapes. Identify the temporary cost of explicit expansion. |
| What changes with a non-square causal mask? | Derive the prefix offset and compare cached logits to the uncached path. |
| How can a run resume exactly? | Explain sampler state, model RNGs, scheduler position, optimizer moments, dropout and hardware caveats. |
| Why did the probe lose to a bigram? | Discuss sample size, subword coverage, optimization and baseline inductive bias without claiming a single cause. |
| Are attention heatmaps explanations? | Discuss value vectors, nonlinearities, residual paths and controlled counterfactuals. |
| Did RoPE win the study? | Show paired deltas, parameter changes and template dependence. Propose a larger blinded evaluation. |
| Which timing applies to a user? | Separate isolated attention, teacher-forced cache timing and end-to-end UTF-8 generation. |

## Discussing the full-pass study

- How would you prove a shuffled epoch covered every transition exactly once, including boundary labels and the partial final batch?
- Why rescore frozen earlier models on the new test set? Explain how changing both the documents and the checkpoint can mislead a comparison.
- Why use both seed variation and a paired block bootstrap? Describe which randomness each captures, and why token-level independent resampling could be optimistic.
- How can the discount bigram outperform additive smoothing? Derive the continuation distribution and verify that the conditional probabilities sum to one.
- How does an arithmetic mean of perplexities differ from the perplexity of an equal-weight mixture of three models?
