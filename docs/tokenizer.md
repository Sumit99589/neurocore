# Byte-level BPE

```bash
uv run neurocore tokenizer train --config configs/smoke.yaml --text 'A fox 🦊'
uv run --extra hf neurocore tokenizer train --set data.backend=hf --text 'A fox 🦊'
```

Both commands call the data pipeline. It splits and deduplicates documents first, fits on at most `data.tokenizer_docs` training documents and reuses the resulting cache. The CLI prints the path to a single versioned JSON artifact. To inspect it from Python, use the path from your run.

```python
from neurocore.tokenizer import load_tokenizer

tok = load_tokenizer("cache/<fingerprint>/tokenizer.json")
print(tok.vocabulary())
print(tok.frequencies(["a short example", "a longer example"]).most_common(5))
print(tok.inspect("東京 🐱"))
```

## Reference algorithm

The reserved IDs are 0 for padding, 1 for BOS and 2 for EOS. IDs 3–258 represent the byte values 0–255 in order. Text is never normalized. A literal string such as `<eos>` consists of ordinary bytes. The packer inserts structural IDs explicitly.

1. Split each document into Unicode word runs, punctuation runs and individual whitespace characters. An ordinary space immediately before a run attaches to it. Split long runs at 64 code points. Convert each span to UTF-8 and retain its multiplicity.
2. For every adjacent pair of IDs, sum its count in each unique span times that span's multiplicity. Count overlapping positions at this stage. A heap selects the largest count, breaking ties by ascending numeric pair. An inverted index limits updates to spans containing the winner.
3. Replace the winning pair from left to right, without overlaps. Assign its concatenated bytes the next ID. For example, the four adjacent `aa` pairs in `aaaaa` yield two replacements and one trailing `a`.
4. Repeat until no pairs remain or the target vocabulary size is reached. The target includes specials. Always use the saved tokenizer's actual vocabulary size when preparing the decoder.

Encoding reconstructs the same spans, applies the earliest learned available merge until none remain and caches up to 8,192 distinct spans per instance. The Studio trace groups actual replacements by merge rank. Its count is the number of replacements in this prompt. The sum of counts is the difference between input byte length and output token count.

Decoding concatenates token bytes before UTF-8 decoding, skipping special IDs. `token_bytes(i)` provides the raw bytes. Isolated incomplete bytes in display strings are escaped. Generated sequences can end mid-character or be malformed. The default decoder substitutes U+FFFD, and `decode(ids, errors="strict")` raises for such sequences. Compression is UTF-8 bytes per ordinary text token, defined as zero for empty input. This metric measures sequence length, excluding vocabulary storage and the cost of representing token IDs.

## Limits and comparison backend

Reference training rejects over 4 MiB of UTF-8 text. Lower the document budget for long documents. Python sets of span indices and the lazy heap can consume many times the corpus size. Updating common pairs can still touch most unique spans in a round. Encoding can rescan a span at every merge, hence the length cap. Span boundaries prevent cross-word merges and favor some writing systems. These trade-offs support inspectability on small corpora.

The optional `hf` backend uses the Rust BPE trainer and ByteLevel pre-tokenizer from Hugging Face Tokenizers, with the full 256-byte alphabet and no artificial prefix space. Native IDs are offset by three in NeuroCore. The `native` field stores the Hugging Face JSON string and can be opened with `tokenizers.Tokenizer.from_str`. For native interoperability, remove the three special IDs from sequences and subtract three from remaining IDs. The serialized ByteLevel decoder can then reconstruct the original text. The Rust backend uses its own pre-tokenization and merge rules. Its IDs and trained weights are incompatible with the reference vocabulary. It supplies no reference merge trace. Always retain each checkpoint's own tokenizer.
