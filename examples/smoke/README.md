---
license: mit
language: en
tags:
- pytorch
- safetensors
- neurocore
---
# NeuroCore · Smoke

**Intended use** is offline study of a small autoregressive decoder. This checkpoint uses project-authored synthetic English stories, one template with variations, seed 42 and a 400/50/50 train/validation/test split. The reference tokenizer learned merges on 300 training documents. Exact deduplication leaves substantial phrase overlap. Generalization and safety are unestablished.

**Architecture** uses 111,232 unique FP32 parameters, two layers of width 64, four query heads, 4 KV heads, 64-token context, learned positions, layer normalization, GELU, tied embeddings, reference attention and a vocabulary of 384 tokens.

**Training** used CPU AdamW with dropout 0.1, batch size eight and peak learning rate 0.003. The selected checkpoint at step 100 saw 51,200 target positions and scored 0.456333 validation nats per token. Test cross-entropy was 0.4540 nats and test perplexity was 1.575 over 2,928 targets. The story can switch the item and its owner partway through.

```sh
neurocore train --config configs/smoke.yaml
neurocore generate --checkpoint examples/smoke/best --temperature 0 --max-new-tokens 72
```

[Weights](step-000100/model.safetensors) · [Configuration](config.json) · [Data manifest](dataset.json) · [Log](metrics.jsonl) · [License](../../LICENSE)

SHA-256 of the Safetensors file is `6c3b370b85ea021bcc334baae090fb6844a48539fc99eddcd997b1cb345dd76f`.
