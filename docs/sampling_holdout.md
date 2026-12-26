# Sampling study holdout

Run from the repository root in the locked environment with the HF extra installed. The default tokenizer path is `runs/full-42/tokenizer.json`. If using an exported checkpoint, pass an equivalent file with `--tokenizer PATH`.

```sh
python scripts/sampling_holdout.py
```

## Which data remain unseen?

The first study used 5,020 source train rows and 502 official validation rows, including the initial probe. The subsequent [full-pass evaluation](fresh_holdout.md) used the next 500 train-source rows. This experiment excludes all 6,022 texts before selecting another 500 from the same pinned [TinyStories](https://huggingface.co/datasets/roneneldan/TinyStories/tree/f54c09fd23315a6f9c86f9dc80f725de7d8f9c64) release.

The script starts at zero-based source train row 5,520. It accepts the first 500 stories in order that match neither earlier texts nor another newly selected story after stripping outer whitespace. It logs duplicate indices and stops with an error if the next 1,000 rows contain too few unique stories. Neither vocabulary learning nor training accesses this extension. Freeze all choices before evaluating models on these data.

## Provenance and overlap checks

- The combined prefix digest covers 5,520 train and 502 validation rows. Compute it by appending the preceding evaluation texts in order to the `train` list of the first source snapshot. Serialize the dictionary in `train`, `validation` order with Python's `json.dumps(rows, ensure_ascii=False)`, encode as UTF-8 and take SHA-256.
- The script streams the prior rows again. It checks the combined digest, then verifies the original snapshot against the [Micro evidence](../reports/raw/micro/evidence.json) and both the text and packed token digests against the [full-pass manifest](../reports/raw/full/holdout.json). The supplied tokenizer must match both published tokenizer hashes.
- The [earlier lexical audit](fresh_holdout.md) runs over every pair of new stories and every new story against every prior record. It measures Jaccard similarity of distinct casefolded word trigrams and reports maxima and counts at or above 0.8. This diagnostic leaves the membership unchanged. Source order may bias this sample, and low lexical overlap cannot exclude paraphrases or shared story templates.

## Local files

The default output is `artifacts/sampling-data`. Pass `--output DIR` to change it. Preserve only `manifest.json` in the report. The ignored `test.jsonl` stores the selected text, and `test.bin` stores the corresponding little-endian unsigned 16-bit IDs with one BOS and EOS per document. A round trip checks every story. The manifest records UTF-8 byte counts, the ordered lengths including BOS/EOS and the packed stream hash.

There are `tokens - 1` next-token targets in the packed stream. When grouping scores by target document, shorten only the first document's count by one. Each subsequent BOS is a target predicted from the prior EOS, and model context may cross document boundaries.
