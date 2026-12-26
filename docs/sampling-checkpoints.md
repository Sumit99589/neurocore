# Micro sampling study • model card

The companion archive `NeuroCore-Micro-sampling.zip` holds nine inference checkpoints. Extract it into the source root to create `sampling-checkpoints/`. Each run includes FP32 Safetensors, its tokenizer, training and sampling metadata, training logs and fresh evaluation scores. The archive omits raw documents and optimizer states. Only the fixed final update is included for each run. Use the explicit step path even if an alias for the best validation checkpoint is available.

| Folder prefix | Training window schedule |
| --- | --- |
| `full-` | Shuffled aligned windows without replacement |
| `aligned-` | Aligned windows drawn with replacement |
| `random-` | Uniform random starts drawn with replacement |

Append training seed 42, 43 or 44 to any prefix. For example, these commands run from the extracted source tree.

```bash
uv sync --locked --extra hf
source .venv/bin/activate
python scripts/verify_sampling.py
neurocore generate --checkpoint sampling-checkpoints/random-42/step-004103 --prompt "One day, a rabbit" --seed 42 --top-p 0.95
neurocore serve --root sampling-checkpoints
```

Build the Studio frontend as described in the source README before serving. Generation and verification of the recorded first continuation work offline after installation. To check every generated token and rescore every model on the new 500-story evaluation set, run the following. The first command needs dataset access.

```bash
python scripts/sampling_holdout.py --tokenizer sampling-checkpoints/full-42/tokenizer.json
python scripts/verify_sampling.py --all-prompts --test artifacts/sampling-data/test.bin
```

The standard CLI test split refers to the earlier training manifest. Use this study-specific command to score the new source rows. Exact generation replay depends on the original CPU and software stack. The verification script uses the standard validation loop with a different batch size to check cross-entropies with a small numerical tolerance.

## Intended use and provenance

These exploratory English models are for learning, evaluation and controlled comparisons of data sampling. They are unsuitable for factual answers or unsupervised use by children. Expect repetition, inconsistent plots, grammar errors, memorized fragments and potentially inappropriate language. The research report in `reports/SAMPLING.md` documents evaluation and limitations, including the use of AI reviewers.

All models share the same 3,475,712-parameter architecture with 4 blocks, 256 hidden dimensions, grouped-query attention, rotary positions, RMSNorm, SwiGLU, context 128 and tied embeddings. Each used a 2,048-ID ByteLevel BPE fitted on 4,000 of the 4,500 training stories. All models started from random weights and trained for 4,103 AdamW updates on CPU, with 1,050,320 valid shifted targets per run. The six replacement runs follow the same seed-specific initialization as the three archived shuffled models.

The training data come from Eldan and Li's [TinyStories](https://huggingface.co/datasets/roneneldan/TinyStories) revision `f54c09fd23315a6f9c86f9dc80f725de7d8f9c64`, listed under CDLA-Sharing-1.0. The MIT license applies to NeuroCore source code. Review the dataset terms before redistribution or downstream use.
