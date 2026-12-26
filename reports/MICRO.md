# Micro on TinyStories · three training seeds

**The full-data bigram had the lowest test perplexity at 44.61.** Micro averaged **80.13 ± 1.32**. When the bigram counted only the token pairs sampled by each Micro run, its mean rose to **89.42 ± 0.41**. Every seed showed the same ordering. This is an experiment with a short training budget, a fixed smoothing rule and one document split.

[Study specification](../experiments/micro.yaml) · [Training preset](../configs/micro.yaml) · [Frozen selections](raw/micro/selection.json) · [Aggregate scores](raw/micro/summary.json) · [Research report](README.md)

![Validation loss trajectories, differences between seeds and held-out comparison](figures/micro.svg)

## Held-out comparison

Each row uses all 116,664 shifted targets in the same 500 test stories, spanning 417,949 text bytes. Lower scores are better. Each seed link opens the full result, including its paired control.

| Model | Training transitions | Nats per token | Perplexity | Bits per byte |
| --- | ---: | ---: | ---: | ---: |
| [Micro 42](raw/micro/seed-42/test.json) | 128,000 | 4.4022 | 81.63 | 1.7728 |
| [Micro 43](raw/micro/seed-43/test.json) | 128,000 | 4.3771 | 79.61 | 1.7627 |
| [Micro 44](raw/micro/seed-44/test.json) | 128,000 | 4.3713 | 79.14 | 1.7603 |
| **Micro mean ± SD** | **128,000 per seed** | **4.3835 ± 0.0164** | **80.13 ± 1.32** | **1.7653 ± 0.0066** |
| Bigram on seed 42 draws | 128,000 | 4.4987 | 89.90 | 1.8116 |
| Bigram on seed 43 draws | 128,000 | 4.4910 | 89.21 | 1.8086 |
| Bigram on seed 44 draws | 128,000 | 4.4905 | 89.17 | 1.8083 |
| **Sampled bigram mean ± SD** | **128,000 per seed** | **4.4934 ± 0.0046** | **89.42 ± 0.41** | **1.8095 ± 0.0018** |
| **Bigram on full training stream** | **1,050,320** | **3.7979** | **44.61** | **1.5294** |

Micro used 0.5856 more nats per test target than the full-training baseline and 0.1099 fewer than the matched baseline. Its mean perplexity was 79.6% higher than the first and 10.4% lower than the second. The matched control fixes which adjacent transitions were seen and their multiplicities. It leaves differences in context, compute, parameterization and optimization. Smoothing matters because many of the 2,048² possible transitions are rare. We kept the project's additive constant α = 0.1 for both controls.

## Design and audit

- **Source.** [TinyStories](https://huggingface.co/datasets/roneneldan/TinyStories) by Eldan and Li, revision `f54c09fd23315a6f9c86f9dc80f725de7d8f9c64`, CDLA-Sharing-1.0. We streamed the first 5,020 train and 502 official validation documents. The first download process reported a Python shutdown error after the cache write. A separate download completed cleanly and reproduced the entire 4,699,546-byte snapshot and the earlier probe prefix byte for byte. See [verification](raw/micro/evidence.json).
- **Isolation.** We excluded the earlier 20 source and two validation stories and any exact recurrences. The remaining 5,000 source stories had no exact duplicates or overlap with the remaining 500 official validation stories. We reserved 500 source documents for test using the deterministic hash ranking with split seed 42. The remaining 4,500 formed training. See [prefix audit](raw/micro/prefix_audit.json), [manifest](raw/micro/seed-42/dataset.json) and [split procedure](../docs/data.md).
- **Tokenizer.** The preset uses Hugging Face ByteLevel BPE with 2,048 total IDs, trained on 4,000 training documents only. All seeds used the same serialized tokenizer and packed streams. Training contains 1,050,321 IDs, validation 112,131 and test 116,665. Vocabulary and data differ from the original 300-ID probe, so comparing their token perplexities as a learning curve would be misleading.
- **Micro.** Each 3,475,712-parameter decoder started randomly. Four width-256 blocks use RoPE, RMSNorm, SwiGLU with width 704, four query heads, two KV heads, SDPA, tied embeddings and dropout 0.1. The three FP32 CPU jobs ran concurrently with one PyTorch thread each on an AMD EPYC 7763 host, Python 3.12.14 and PyTorch 2.8.0+cpu. The training revision was `a25f981`.
- **Budget.** Each AdamW update used two independent 128-token packed windows. All three runs took 500 updates with 25 warmup steps, peak learning rate 0.0005, cosine decay to 0.00005, weight decay 0.01 and clipping at 1. The 128,000 targets per run equal 12.2% of one training pass by count. With replacement, the runs covered 120,021, 119,319 and 120,793 distinct transition positions. These are positions, not distinct token pairs.
- **Controls.** The primary bigram fitted all train transitions once and observed 96,891 distinct pairs. We also replayed the exact CPU window draws up to each checkpoint, counting only within-window input and target pairs. We checked the replay against the saved sampler state and separately reconstructed the ordered pair digest directly from the stream. See [sampler audit](raw/micro/sampler_audit.json). Neither control fits on held-out text.

## Validation and checkpoint choice

We monitored a fixed 4,096-target validation prefix at initialization and every 50 updates. The lowest post-update prefix loss selected step 500 in every run. We froze all three weight hashes before scoring full validation and test. No test results were used to choose a seed, smoothing constant, checkpoint or training budget.

| Training log | Initial → selected prefix loss | Full validation loss | Full validation PPL | Sampled bigram validation PPL | Training targets/s |
| --- | ---: | ---: | ---: | ---: | ---: |
| [42](raw/micro/seed-42/metrics.jsonl) | 7.6710 → 4.1282 | 4.2810 | [72.31](raw/micro/seed-42/validation.json) | 81.14 | 1,345 |
| [43](raw/micro/seed-43/metrics.jsonl) | 7.6683 → 4.1270 | 4.2545 | [70.42](raw/micro/seed-43/validation.json) | 80.54 | 1,372 |
| [44](raw/micro/seed-44/metrics.jsonl) | 7.6229 → 4.0988 | 4.2559 | [70.52](raw/micro/seed-44/validation.json) | 80.40 | 1,376 |

Full validation covered 112,130 targets. Micro averaged 71.08 ± 1.06 perplexity, the full-stream bigram reached 40.60, and the sampled bigram averaged 80.69 ± 0.39. Training throughput excludes evaluation and checkpointing. The three concurrent processes shared a CPU quota, so the throughput numbers describe this run only.

For each model and split, sum negative log probabilities over valid targets, divide by target count, then exponentiate once. Right-padding labels are ignored and BOS/EOS count toward loss. Bits per byte uses the negative log probability sum divided by the natural log of two and by UTF-8 text bytes. See [evaluation](../docs/evaluation.md). The tables give arithmetic means and sample standard deviations of per-seed metrics. The full bigram is identical across seeds. Variation across three random initializations and draws on one split cannot estimate uncertainty across different corpora.

## Reading the samples

All checkpoints received the same [six fixed prompts](../src/neurocore/evaluation/prompts.json) and decoding seeds, with temperature 0.8, top-p 0.95 and at most 48 new IDs. For “Once upon a time”, seed 42 began “there was a girl named Lily. They were so excited. She loved to be a smallen on the toys.” Seed 43 repeated “there was a time” and seed 44 switched from a house to a girl without a clear connection. These are excerpts from the recorded evaluations. The models learned common openings but still produced broken words, inconsistent references and weak plots. No blinded human scores were collected.

**Follow-up.** The [one-pass study](FULL.md) uses a fresh holdout, the same tokenizer and all training positions exactly once. It includes the earlier weights rescored on the new stories. A budget-matched comparison of sampling methods remains open. The short budget, bounded source order and possible near duplicates limit claims about the full dataset.

## Reproduction

Run from the NeuroCore repository root with new run names available. The first command installs the pinned HF extra. The preparation step reuses a revision-tracked cache.

```sh
uv sync --locked --extra hf
source .venv/bin/activate
python scripts/train_micro.py --prepare-only
python scripts/train_micro.py
python scripts/evaluate_micro.py --output artifacts/micro
python scripts/audit_micro.py --input-dir artifacts/micro
python scripts/plot_micro.py --input-dir artifacts/micro --output-dir artifacts/figures
```

The default runs the three seeds sequentially. To reproduce the parallel schedule instead, launch `python scripts/train_micro.py --seed 42`, then 43 and 44 in separate processes after preparation and use `--workers 3` for evaluation. Wait for all training processes to complete before evaluation. The audit reads trusted local resume states. The summary, per-seed JSON, checkpoint hashes, source verification and figure are in the source release. The raw training stories and optimizer states remain local.

## Optional weight archive

The separate `NeuroCore-Micro-checkpoints.zip` supplies the three frozen inference checkpoints and fitted tokenizers. Extract it into the repository root to create `micro-checkpoints/`. Install the HF extra before loading. This archive has no optimizer states. Only use these experimental checkpoints to study small language models. They are unsuitable for factual answers or reliable storytelling.

```sh
neurocore generate --checkpoint micro-checkpoints/micro-42/best --prompt "Once upon a time" --max-new-tokens 48 --top-p 0.95
neurocore serve --root micro-checkpoints
```

For a fresh reproduction, `python scripts/export_micro.py --evidence artifacts/micro` creates a separate weight archive after evaluation.
