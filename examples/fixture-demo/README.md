---
license: mit
language: en
tags:
- pytorch
- safetensors
- neurocore
---
# NeuroCore · Fixture demo

**Intended use** is offline study of a small autoregressive decoder. This checkpoint uses project-authored synthetic English stories, one template with variations, seed 42 and a 400/50/50 train/validation/test split. The reference tokenizer learned merges on 300 training documents. Exact deduplication leaves substantial phrase overlap. Generalization and safety are unestablished.

**Architecture** uses 99,136 unique FP32 parameters, two layers of width 64, four query heads, 2 KV heads, 64-token context, rope positions, rms normalization, GELU, tied embeddings, sdpa attention and a vocabulary of 392 tokens.

**Training** used CPU AdamW with dropout 0.1, batch size eight and peak learning rate 0.003. The selected checkpoint at step 400 saw 204,800 target positions and scored 0.277637 validation nats per token. BPE exhausted the available merges at 392 of 448 requested tokens. Greedy generation follows a predictable template but changes Tess to Mia in a recorded example. No test metric is claimed.

```sh
neurocore train --config configs/fixture-demo.yaml
neurocore generate --checkpoint examples/fixture-demo/best --temperature 0 --max-new-tokens 72
```

[Weights](step-000400/model.safetensors) · [Configuration](config.json) · [Data manifest](dataset.json) · [Log](metrics.jsonl) · [License](../../LICENSE)

SHA-256 of the Safetensors file is `c17d85ddcda1009177ac67d7f074928ea26570749426bf1137146cb20ed9a6e9`.
