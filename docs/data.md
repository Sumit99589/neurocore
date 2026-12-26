# Data and split protocol

## Sources

NeuroCore uses [TinyStories](https://huggingface.co/datasets/roneneldan/TinyStories) for its Micro, Small and Base presets. Eldan and Li describe this synthetic English corpus in [TinyStories (2023)](https://arxiv.org/abs/2305.07759). The pinned [dataset card](https://huggingface.co/datasets/roneneldan/TinyStories/blob/f54c09fd23315a6f9c86f9dc80f725de7d8f9c64/README.md) lists [CDLA-Sharing-1.0](https://cdla.dev/sharing-1-0/). Review its terms before redistributing data. The source package does not include TinyStories text.

Install the optional dependencies with `uv sync --locked --extra hf`. For a small first download, set the following in a configuration file.

```yaml
data:
  source: tinystories
  revision: f54c09fd23315a6f9c86f9dc80f725de7d8f9c64
  limit: 200
  tokenizer_docs: 100
  split_seed: 42
  backend: reference
  approximate: true
```

Hugging Face Datasets streams the official train and validation Parquet files. A limit of 200 reads up to 200 train documents and 20 validation documents. Reads may transfer extra bytes for metadata and complete storage blocks. The limit is a prefix in the source order. It is **not a random sample** of the entire dataset. Non-pinned revisions such as `main` require a network lookup and may change between runs. The resolved commit and limit key a local source snapshot in `cache/sources/`. With this snapshot, a pinned preparation can be repeated offline. Run the bounded integration probe with `NEUROCORE_NETWORK=1 uv run --locked --extra hf pytest -q tests/test_data.py -k tinystories_remote`.

For an optional **full-data integration test**, run `NEUROCORE_FULL_DATA=1 uv run --locked --extra hf pytest -q tests/test_data.py -k tinystories_full_stream`. This explicitly transfers about 1 GB of Parquet data, plus storage and network overhead. It streams every row, checking text types and counts against the pinned [Hub size metadata](https://datasets-server.huggingface.co/size?dataset=roneneldan%2FTinyStories). It does not fit a model or retain the full corpus in memory.

The offline fixture is a project-authored set of 720 short stories assembled from a single template, deterministically shuffled before limiting. The smoke config selects 500. Exact document isolation still leaves nearly identical sentences across splits, by design. The fixture can reveal faulty shifts, training failures and regressions. Its metrics say little about generalization to other text.

For private local data use a UTF-8 `.txt` with one document per nonempty line, or a UTF-8 `.jsonl` with one object per nonempty line and a string field named `text`. Escape newlines within a JSON string to preserve paragraphs. Supply the source license explicitly.

```yaml
data:
  source: datasets/my_stories.jsonl
  license: private
  limit: 1000
  tokenizer_docs: 500
  cache_dir: cache
```

All loaders strip outer whitespace. No Unicode normalization or case folding is applied to training text. Limits count documents before duplicate handling. Local revisions hash the bounded text actually loaded. File content beyond the limit has no effect. Keep the source and caches private, since reversibly tokenized documents and paths may be sensitive.

## Excluding previous studies

The [Micro study](../reports/MICRO.md) reads 5,020 source stories and 502 official validation stories. Setting `data.exclude_prefix=20` removes the previous 20 source and two validation stories plus any exact copies elsewhere in either loaded prefix. A positive value N applies to TinyStories only. It drops N training-source rows and max(1, floor(N/10)) official validation rows **before** the partition algorithm. `data.limit` includes the dropped rows. Zero preserves the original cache convention. The manifest records the excluded set's digest, counts and any repeated copies.

## Isolation and contamination

1. Give the bounded official validation partition precedence. Keep its order and any internal repetitions for faithful evaluation of that prefix. Remove exact matches from the training pool, and collapse exact duplicates within that pool. Equality compares cleaned strings.
2. Rank unique remaining documents by SHA-256 of the canonical JSON pair `[split_seed, document]`. The default `data.split_seed` is 42, independent of the model seed. Set it to `null` to follow the model seed. Take the first 10% rounded down, with at least one document, for a separate test split. Without an official validation set, take another equally sized slice for validation. Keep the rest for training. Reject empty partitions.
3. Fit the chosen tokenizer on at most `tokenizer_docs` documents from the start of the ordered **train** partition. The reference tokenizer enforces its own byte limit. Reduce `tokenizer_docs` for long text. Encode each split separately.
4. Select training checkpoints and hyperparameters on validation alone. Freeze choices before evaluating test. For comparisons, match the stored per-split `documents_sha256` digests, including across tokenizer sizes.

With `approximate: true`, the manifest also reports a diagnostic for each split pair. It compares the first 100 documents of each side using set Jaccard similarity of case-folded whitespace-delimited word trigrams. It skips documents shorter than three words and reports the maximum and count at or above 0.8. This diagnostic never changes membership. It cannot catch all paraphrases, excerpts, duplicates outside the bounded prefixes or undocumented overlap with other sources. Avoid selecting experiments based on test diagnostics.

## Packing and cache layout

Within each split, append `BOS, text IDs, EOS` for each document. Save a little-endian unsigned 16-bit stream. The vocabulary cap of 65,536 includes the three reserved IDs. Windows can cross document boundaries within a split. A later document can attend to previous documents in its context, and the model learns to predict BOS after EOS. There is no padding and the regular causal mask applies to the full window.

For context length L and stream length N, sample start positions uniformly with replacement in [0, N − L). Read L + 1 contiguous IDs, then use all but the last for inputs and all but the first for targets. Only sampled windows are converted to 64-bit tensors. The caller owns the CPU generator, so restoring its state restores the sample sequence.

Each `cache/<digest>/` contains a tokenizer, `train.bin`, `validation.bin`, `test.bin` and `metadata.json`. The manifest records source and revision, content digest, effective split seed (`seed`), preprocessing settings, tokenizer fit size and digest, duplicate counts, per-split document and packed token counts, UTF-8 bytes excluding special tokens, lengths and hashes. Token length statistics include BOS and EOS. Bytes per text token excludes them. Packed streams are read-only memory maps. The cache key includes the preprocessing schema, bounded source, seed, backend and vocabulary request. Bump the schema after incompatible preprocessing changes.

The loader materializes the selected raw documents for sorting and deduplication. A document limit does not bound the size of individual lines. Use reasonable subset sizes, especially for untrusted or long documents. Full-corpus distributed preprocessing would require external sorting, sharded manifests and stronger contamination audits.
