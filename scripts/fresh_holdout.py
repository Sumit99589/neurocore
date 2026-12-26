"""Reserve a new evaluation stream beyond every TinyStories row used in the Micro study."""

import argparse
import json
from collections import Counter, defaultdict
from contextlib import closing
from hashlib import sha256
from itertools import chain, islice
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from neurocore.data.pipeline import DTYPE, _pack, _shingles
from neurocore.data.sources import TINYSTORIES, _clean, stream_splits
from neurocore.tokenizer import load_tokenizer

PREVIOUS = Path("reports/raw/micro")


def select(rows, evidence, count=500):
    """Verify both old prefixes and keep the next unique documents in source order."""
    sizes = evidence["split_rows"]
    with closing(iter(rows["train"])) as train, closing(iter(rows["validation"])) as valid:
        old = {
            "train": [_clean(r["text"]) for r in islice(train, sizes["train"])],
            "validation": [_clean(r["text"]) for r in islice(valid, sizes["validation"])],
        }
        snapshot = json.dumps(old, ensure_ascii=False).encode()
        if sha256(snapshot).hexdigest() != evidence["source_sha256"]:
            raise ValueError("source prefix differs from the published Micro study")
        prior = old["train"] + old["validation"]
        seen = set(prior)
        fresh, skipped = [], []
        for index, row in enumerate(islice(train, 2 * count), start=sizes["train"]):
            doc = _clean(row["text"])
            if doc in seen:
                skipped.append(index)
                continue
            seen.add(doc)
            fresh.append(doc)
            if len(fresh) == count:
                return fresh, prior, skipped
    raise ValueError("insufficient unique documents in the bounded extension")


def similarity(fresh, prior):
    """Exact word-trigram Jaccard over all pairs with at least one new document."""
    postings = defaultdict(list)
    lengths = []

    def compare(docs, build):
        hits = pairs = 0
        maximum = 0.0
        for doc in docs:
            grams = _shingles(doc)
            if not grams:
                raise ValueError("trigram audit requires at least three words per document")
            pairs += len(lengths)
            counts = Counter(chain.from_iterable(postings.get(g, ()) for g in grams))
            for index, shared in counts.items():
                score = shared / (len(grams) + lengths[index] - shared)
                hits += score >= 0.8
                maximum = max(maximum, score)
            if build:
                for gram in grams:
                    postings[gram].append(len(lengths))
                lengths.append(len(grams))
        return {"pairs": pairs, "jaccard_ge_0.8": hits, "max_jaccard": maximum}

    within = compare(fresh, True)
    return {"within_fresh": within, "fresh_vs_prior": compare(prior, False)}


def pack(folder, docs, tokenizer):
    stats = _pack(folder / "test.bin", docs, tokenizer)
    tokens = np.fromfile(folder / "test.bin", dtype=DTYPE)
    ends = np.flatnonzero(tokens == tokenizer.eos_id) + 1
    lengths = np.diff(ends, prepend=0)
    for doc, end, size in zip(docs, ends, lengths, strict=True):
        ids = tokens[end - size : end]
        if ids[0] != tokenizer.bos_id or tokenizer.decode(ids[1:-1], errors="strict") != doc:
            raise ValueError("packed document failed byte-level round trip")
    if ends[-1] != len(tokens):
        raise ValueError("unexpected data after final EOS")
    return {**stats, "document_lengths": lengths.tolist(), "dtype": DTYPE}


def prepare_holdout(tokenizer_path, output):
    evidence = json.loads((PREVIOUS / "evidence.json").read_text())
    tokenizer_hash = json.loads((PREVIOUS / "selection.json").read_text())["tokenizer_sha256"]
    if sha256(tokenizer_path.read_bytes()).hexdigest() != tokenizer_hash:
        raise ValueError("tokenizer differs from the published Micro study")
    tokenizer = load_tokenizer(tokenizer_path)
    docs, prior, skipped = select(stream_splits(evidence["revision"]), evidence)
    first = evidence["split_rows"]["train"]
    manifest = {
        "source": TINYSTORIES,
        "revision": evidence["revision"],
        "license": "cdla-sharing-1.0",
        "source_split": "train",
        "source_start": first,
        "source_stop_exclusive": first + len(docs) + len(skipped),
        "skipped_duplicate_indices": skipped,
        "prior_rows": evidence["split_rows"],
        "prior_source_sha256": evidence["source_sha256"],
        "tokenizer_sha256": tokenizer_hash,
        "exact_prior_overlap": len(set(prior) & set(docs)),
        "exact_within_fresh": len(docs) - len(set(docs)),
        "word_trigrams": similarity(docs, prior),
    }
    output.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output) as staging:
        temp = Path(staging)
        manifest.update(pack(temp, docs, tokenizer))
        with (temp / "test.jsonl").open("w", encoding="utf-8") as f:
            for doc in docs:
                print(json.dumps({"text": doc}, ensure_ascii=False), file=f)
        (temp / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
        for name in ("test.jsonl", "test.bin", "manifest.json"):
            (temp / name).replace(output / name)
    return manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--tokenizer", type=Path, default=Path("runs/micro-42/tokenizer.json"))
    parser.add_argument("--output", type=Path, default=Path("artifacts/full-data"))
    args = parser.parse_args()
    stats = prepare_holdout(args.tokenizer, args.output)
    print(json.dumps({k: v for k, v in stats.items() if k != "document_lengths"}, indent=2))
