# Fresh TinyStories evaluation data

After training the three full-pass runs, run this from the repository root with the locked HF extra installed.

```sh
python scripts/fresh_holdout.py --tokenizer runs/full-42/tokenizer.json
```

This command streams a bounded extension of the [pinned TinyStories release](https://huggingface.co/datasets/roneneldan/TinyStories/tree/f54c09fd23315a6f9c86f9dc80f725de7d8f9c64) under CDLA-Sharing-1.0. It validates the SHA-256 of the tokenizer against the [earlier selection](../reports/raw/micro/selection.json). The default path points to the original `runs/micro-42/tokenizer.json`. Every run in both cohorts uses an identical tokenizer fitted on the same 4,000 training stories. The command never refits it.

## Isolation and sampling

1. Re-read the first 5,020 source train rows and 502 official validation rows. Strip outer whitespace using the original preprocessing rule. Verify the serialized joint prefix against the [prior snapshot digest](../reports/raw/micro/evidence.json). This covers training, validation, the earlier test partition and the initial probe.
2. Begin at zero-based index 5,020 in the source train stream. Retain the first 500 texts in source order that match neither a prior text nor another accepted text exactly. Skip repeated rows, recording their indices, and fail if the next 1,000 rows provide too few unique stories. The 4,500-document training split stays unchanged.
3. Audit every fresh-to-prior and fresh-to-fresh pair for near duplicates. Each document becomes a set of distinct trigrams of whitespace-separated, casefolded words. Punctuation stays attached. Count intersections using an inverted index and compute Jaccard similarity as intersection size divided by union size. Pairs with no shared trigram score zero. The audit reports the maximum and the number at or above 0.8 in each group. It does not alter membership.

A contiguous extension may reflect source-order effects. The lexical check can miss paraphrases, partial copying and template similarities. A clean audit only rules out overlaps under these rules within the bounded sample.

## Files and scoring

The local output directory defaults to `artifacts/full-data`. Use `--output` to write another copy. Only the manifest belongs in the report.

- `test.jsonl` contains the 500 accepted texts in source order.
- `test.bin` is the same little-endian unsigned 16-bit packed format used by the main pipeline. Each story includes one BOS and one EOS. The builder verifies every packed story decodes back to its original text.
- `manifest.json` records input hashes, source interval, duplicate checks, token and UTF-8 byte counts, token stream hash, and ordered document lengths including BOS/EOS.

For next-token prediction, the number of scored targets is `tokens - 1` across the packed stream. UTF-8 byte accounting excludes special tokens. When grouping by the target story, subtract one from the first length only. Each subsequent story includes its BOS predicted from the previous EOS. Packing permits context across adjacent documents. Reserve these texts for final evaluation after freezing model and baseline choices.
