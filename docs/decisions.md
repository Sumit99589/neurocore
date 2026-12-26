# Engineering decisions

## 001 · Preserve the mathematical reference

One parameterized decoder owns both attention paths. The reference path exposes the causal mask and normalized probabilities. SDPA uses the same tensors, giving comparison tests a common state dict. Capture switches only the selected layer to the reference operation. Explicit KV expansion trades temporary memory for portability. The cache retains compact heads.

## 002 · Split at the document boundary

Canonicalize and remove exact overlap before BPE learns merges. Keep an independent split seed for multiseed studies. Store split and stream digests. This costs a preprocessing pass and bounded in-memory document storage but makes contamination checks auditable. Near duplicates remain a limitation.

## 003 · Support exact local restarts

Store data sampler and model random states separately. Checkpoint only at optimizer boundaries and keep inference weights in Safetensors. Preserve the earliest best step on ties. Requiring the latest snapshot for an in-place resume avoids divergent history. Resuming individual microbatches is out of scope.

## 004 · Keep experiments inspectable offline

Use JSONL and explicit immutable example weights. Studio reads the same logs as the plots and displays their source. Training runs as a user-launched process. There are no browser endpoints that execute commands, upload files or start a training job. Telemetry providers are optional.

## 005 · Fix budget before comparisons

Use paired model seeds, one split seed and equal updates and tokens per update for the CPU study. A fixed token budget does not imply equal compute or equal UTF-8 bytes. Report parameter changes and bits per byte. Keep the test split outside all choices.
