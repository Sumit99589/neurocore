# NeuroCore Micro · experimental weights

This is the companion inference bundle for the NeuroCore Micro TinyStories study. Extract the archive in the root of the accompanying source release. Each of `micro-42`, `micro-43` and `micro-44` contains the best validation-selected FP32 Safetensors checkpoint, tokenizer, training logs, configuration and split metadata. The file `selection.json` records hashes. There is no optimizer state or raw corpus.

```sh
uv sync --locked --extra hf
source .venv/bin/activate
neurocore generate --checkpoint micro-checkpoints/micro-42/best --prompt "Once upon a time" --max-new-tokens 48 --top-p 0.95
neurocore serve --root micro-checkpoints
```

Follow the source README to build Studio before starting the server. Generation works offline with installed dependencies. To reproduce validation metrics from the pinned data source, run `neurocore evaluate --checkpoint micro-checkpoints/micro-42/best`. The first evaluation needs dataset access unless the source is cached.

## Model card

These three 3,475,712-parameter, four-layer autoregressive decoders were trained from random initialization for 500 AdamW steps each on the same 4,500-story training partition of [TinyStories](https://huggingface.co/datasets/roneneldan/TinyStories) by Eldan and Li. Dataset revision `f54c09fd23315a6f9c86f9dc80f725de7d8f9c64` is listed under CDLA-Sharing-1.0. Each model sampled 128,000 targets with a 128-token context. The model uses byte-level BPE with 2,048 IDs, RoPE, grouped-query attention, RMSNorm and SwiGLU. It needs the accompanying NeuroCore implementation.

The original release's held-out perplexities for training seeds 42, 43 and 44 were 81.63, 79.61 and 79.14. The full-stream bigram scored 44.61. A control counting the pairs sampled in training averaged 89.42. See `reports/MICRO.md` in the source release for the exact protocol and limitations. These small, undertrained English models produce repetitions, broken words and inconsistent stories. Use them only for research and software testing. They have no demonstrated factuality, safety or instruction-following ability.
