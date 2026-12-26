---
license: mit
language: en
tags:
- pytorch
- safetensors
- neurocore
---
# NeuroCore · RoPE study, seed 42

**Intended use** is offline study of a small autoregressive decoder. This checkpoint uses project-authored synthetic English stories, one template with variations, seed 42 and a 400/50/50 train/validation/test split. The reference tokenizer learned merges on 300 training documents. Exact deduplication leaves substantial phrase overlap. Generalization and safety are unestablished.

**Architecture** uses 107,136 unique FP32 parameters, two layers of width 64, four query heads, 4 KV heads, 64-token context, rope positions, layer normalization, GELU, tied embeddings, reference attention and a vocabulary of 384 tokens.

**Training** used CPU AdamW with dropout 0.1, batch size eight and peak learning rate 0.003. The selected checkpoint at step 80 saw 40,960 target positions and scored 0.496015 validation nats per token. This is one seed of the positional embedding comparison. The other seeds and all matched baselines appear in the [ablation report](../../reports/ABLATIONS.md). No test metric is claimed.

```sh
neurocore ablate --root artifacts/comparisons
neurocore generate --checkpoint examples/abl-rope-42/best --temperature 0 --max-new-tokens 72
```

[Weights](step-000080/model.safetensors) · [Configuration](config.json) · [Data manifest](dataset.json) · [Log](metrics.jsonl) · [License](../../LICENSE)

SHA-256 of the Safetensors file is `29e94a9ac1ff3bb62466238bb41b43f8c84f9723c9583c68445e11d773e37cbe`.
