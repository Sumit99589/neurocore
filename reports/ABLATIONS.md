# Decoder ablations on the offline story fixture

**RoPE had the lowest mean validation bits per byte at this budget.** It reduced the metric relative to learned positions for each of three seeds. The smaller vocabulary had the largest increase. The changes are descriptive results for a single, highly repetitive synthetic corpus.

[Study specification](../experiments/ablation.yaml) · [Raw results for every case and seed](raw/ablation.json) · [Main research report](README.md)

## Controls

We ran nine FP32 configurations for seeds 42, 43 and 44 on one AMD EPYC 7763 CPU thread with PyTorch 2.8.0+cpu. The study used [Smoke](../configs/smoke.yaml) as its reference and fixed the document split seed at 42. Each of the 27 completed runs used the same ordered 400 training, 50 validation and 50 test documents. The runner checks partition digests and fits BPE on the same 300 training documents. No test losses enter the study.

Each model trained from scratch for 80 AdamW updates of 512 targets each, totaling 40,960 training targets. The peak learning rate was 0.003 with five warmup updates, cosine decay and dropout 0.1. We scored the final checkpoint on the entire validation stream. Using the same final update avoids selecting a different stopping point for each variant. The [100-update smoke run](README.md) used a different schedule length.

The reference has two layers, width 64, four attention heads, four key-value heads, learned positional embeddings, LayerNorm, GELU with width 192, tied embeddings and reference attention. It uses a 384-entry vocabulary and context length 64. Each variant changes the named factor plus any adjustments documented below.

## Measurements

All seed columns report validation bits per byte (BPB), where lower is better. The denominator is 10,555 UTF-8 bytes across the same 50 documents. The 320-entry vocabulary produces 5,116 shifted targets, compared with 2,911 in every other case. Using BPB places those tokenizations on a common byte scale. SD is the sample standard deviation over three seeds. The last column averages the within-seed difference from the reference before rounding.

| Configuration | Parameters | Seed 42 | Seed 43 | Seed 44 | Mean ± SD | Mean Δ BPB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Reference | 111,232 | 0.2612 | 0.2647 | 0.2589 | 0.2616 ± 0.0029 | — |
| RoPE | 107,136 | 0.1974 | 0.1834 | 0.1870 | 0.1892 ± 0.0073 | −0.0724 |
| RMSNorm | 110,912 | 0.2716 | 0.2783 | 0.2726 | 0.2742 ± 0.0036 | +0.0126 |
| SwiGLU, width 128 | 111,232 | 0.3842 | 0.3785 | 0.4556 | 0.4061 ± 0.0430 | +0.1445 |
| Two key-value heads | 103,040 | 0.2668 | 0.2774 | 0.2636 | 0.2693 ± 0.0072 | +0.0077 |
| PyTorch SDPA | 111,232 | 0.2612 | 0.2647 | 0.2589 | 0.2616 ± 0.0029 | ≈ 0.0000 |
| Three layers | 152,448 | 0.2883 | 0.2683 | 0.2657 | 0.2741 ± 0.0123 | +0.0125 |
| Context 32, batch 16 | 109,184 | 0.2352 | 0.2334 | 0.2362 | 0.2349 ± 0.0014 | −0.0267 |
| Vocabulary 320 | 107,136 | 0.7403 | 0.7394 | 0.7319 | 0.7372 ± 0.0046 | +0.4756 |

![Per-seed validation BPB differences from reference with parameter counts](figures/ablation.svg)

## Interpretation and confounds

- **Positions and normalization.** Replacing learned positions with RoPE removed 4,096 parameters. Its paired improvements ranged from 0.0638 to 0.0813 BPB. RMSNorm removed 320 bias parameters and raised mean BPB by 0.0126. Neither comparison isolates the mathematical operation from its change in parameters.
- **Feed-forward networks.** Three width-128 projections in SwiGLU match the parameter count of two width-192 projections in GELU. The difference includes gating and a narrower intermediate representation. A common initialization and schedule may favor one configuration.
- **Attention.** GQA with two key-value heads saved 8,192 parameters and gave slightly higher losses. The backend switch alone preserved shapes and parameter count. Across all seeds, the largest absolute FP32 BPB difference between reference and SDPA was below 6.3 × 10⁻⁹. See the [separate latency experiment](BENCHMARKS.md) for timing evidence.
- **Depth.** The third block added 41,216 parameters and extra work per target. The extra capacity did not improve validation BPB in this short run. Token matching leaves compute unequal.
- **Context.** Halving the context doubled the number of sampled windows per update, shortened the position table and reset evaluation context more frequently. This also changes the distribution of available history. The improvement cannot be attributed to shorter attention spans alone.
- **Vocabulary.** The smaller vocabulary reduced tied embedding parameters and divided text into more tokens. A fixed token budget then exposed the model to fewer text bytes per update on average. A future study should match both byte exposure and model capacity separately.

Repeated seeds vary model initialization, dropout and sampling. A shared seed cannot guarantee identical random draws after a shape or window change. Three seeds on a shared document split provide limited evidence about uncertainty across corpora. The reported range and SD describe observed variation. They do not establish statistical significance or identify a universal architecture ranking.

## Pending and reproduction

All three FP16 and three BF16 attempts are **pending** because the CPU execution policy requires CUDA for these modes. There are no fallback FP32 measurements in those rows. A future accelerator study should rerun the FP32 controls on the same GPU. Larger-model and TinyStories replications also remain pending.

From the repository root, use a fresh output directory for each repetition. The CLI writes its aggregate JSON incrementally while retaining per-run checkpoints and histories in the selected root.

```sh
uv run --locked neurocore ablate --spec experiments/ablation.yaml \
  --root artifacts/comparisons --output artifacts/ablation.json
uv run --locked python scripts/plots.py --only ablation \
  --input-dir artifacts --output-dir artifacts/figures
```

The plotting script requires three completed, matching seeds for each measured case. The archived plot can be rebuilt directly with `uv run --locked python scripts/plots.py --only ablation`.
