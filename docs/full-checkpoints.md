# NeuroCore Micro · one-pass checkpoints

This inference release contains three 3,475,712-parameter causal decoders, each with a fitted byte-level tokenizer, FP32 Safetensors, configuration, training log and evaluation files. Extract the companion ZIP into the source tree to create `full-checkpoints/`. No training or dataset connection is needed for generation after installing dependencies.

```bash
uv sync --locked --extra hf
source .venv/bin/activate
python scripts/verify_full.py
neurocore generate --checkpoint full-checkpoints/full-42/step-004103 --prompt "Once upon a time" --seed 42 --temperature 0.8 --top-p 0.95 --top-k 0 --max-new-tokens 48
neurocore serve --root full-checkpoints
```

Build Studio before serving, following the source README. Replace 42 in the checkpoint path with 43 or 44 to try the other models. The explicit `step-004103` identifies the fixed study endpoint for every run. The bundle omits optimizer states, the source stories and any earlier steps. It includes a `best` alias only if the endpoint was also the validation minimum.

## Model card

- **Purpose.** Inspect a small English decoder, study next-token learning and reproduce the full-pass comparison. The models have no instruction tuning, safety alignment or established factual reliability. Generation can include repetition, inconsistent narratives, offensive content or fragments of training data. Do not rely on these models for advice or deploy them as unmoderated children's content generators.
- **Architecture.** Four pre-normalized blocks at width 256, four query and two KV heads, context 128, RoPE, RMSNorm, SwiGLU with width 704, tied embeddings and a 2,048-ID ByteLevel BPE vocabulary. Use the accompanying NeuroCore implementation. These weights require no external model service.
- **Source.** 4,500 stories from [TinyStories](https://huggingface.co/datasets/roneneldan/TinyStories) by Eldan and Li at revision `f54c09fd23315a6f9c86f9dc80f725de7d8f9c64`, listed under CDLA-Sharing-1.0. The tokenizer used 4,000 training stories. The included MIT license covers the NeuroCore code. Review the source dataset terms for downstream uses.
- **Optimization.** Random initialization for seeds 42, 43 and 44. Each model used AdamW on CPU for 4,103 updates. Shuffling applied to aligned blocks of 128 pairs with no repeated positions. The final batch contributed 208 labels. All 1,050,320 training transitions contributed once per seed.
- **Measurement.** See `summary.json`, each run's `test.json` with six generation samples, and `reports/FULL.md` in the source release. The held-out comparison is conditional on one bounded dataset split. Across-seed variation and paired intervals over story groups address different sources of uncertainty.

## Repeat scoring without retraining

The project CLI's regular `--split test` refers to the original split stored in the training manifest. The **fresh** study uses a different 500-story stream. To reconstruct that evaluation set from the pinned release and compare the exported weights against the published scores, use these commands from the source root.

```bash
python scripts/fresh_holdout.py --tokenizer full-checkpoints/full-42/tokenizer.json
python scripts/verify_full.py --test artifacts/full-data/test.bin
```

The first command requires Hugging Face dataset access. The second checks the model hashes, opening token sequences and test cross-entropies using the standard evaluator with a different batch size. Generation is sensitive to floating-point kernels. Exact replay is expected on the original CPU software stack. The short-budget models and the analytical ensemble are separate from these three individual models.
