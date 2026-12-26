"""Reserve a fresh TinyStories sample after the two prior evaluation cohorts."""

import argparse
import json
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory

from fresh_holdout import pack, select, similarity

from neurocore.data.sources import TINYSTORIES, digest, stream_splits
from neurocore.tokenizer import load_tokenizer

# Hash of the previously archived source plus the full-pass evaluation documents,
# serialized as the original train/validation snapshot. Recomputed below by component.
PREFIX = {
    "split_rows": {"train": 5520, "validation": 502},
    "source_sha256": "005659cfe07de59470e854fa0fc4fe94fef588caf074681b1cd7abcbca080457",
}


def verify_prior(prior, micro, full, tokenizer, staging):
    """Also reproduce the earlier source, holdout texts and packed IDs independently."""
    start = micro["split_rows"]["train"]
    stop = full["source_stop_exclusive"]
    if (
        full["revision"] != micro["revision"]
        or full["source_start"] != start
        or full["prior_rows"] != micro["split_rows"]
        or stop - start != full["documents"]
        or full["skipped_duplicate_indices"]
        or len(prior) != stop + micro["split_rows"]["validation"]
    ):
        raise ValueError("prior source intervals disagree")
    old = {"train": prior[:start], "validation": prior[stop:]}
    snapshot = sha256(json.dumps(old, ensure_ascii=False).encode()).hexdigest()
    if snapshot != micro["source_sha256"] or snapshot != full["prior_source_sha256"]:
        raise ValueError("Micro source checksum mismatch")
    stories = prior[start:stop]
    if digest(stories) != full["documents_sha256"]:
        raise ValueError("full-pass holdout text checksum mismatch")
    replayed = pack(staging, stories, tokenizer)
    if any(full[k] != v for k, v in replayed.items()):
        raise ValueError("full-pass holdout packing mismatch")


def prepare_holdout(tokenizer_path, output):
    raw = Path("reports/raw")
    micro = json.loads((raw / "micro/evidence.json").read_text())
    full = json.loads((raw / "full/holdout.json").read_text())
    expected = json.loads((raw / "micro/selection.json").read_text())["tokenizer_sha256"]
    if (
        sha256(tokenizer_path.read_bytes()).hexdigest() != expected
        or full["tokenizer_sha256"] != expected
    ):
        raise ValueError("tokenizer differs from the prior studies")
    tokenizer = load_tokenizer(tokenizer_path)
    docs, prior, skipped = select(stream_splits(micro["revision"]), PREFIX)
    first = PREFIX["split_rows"]["train"]
    output.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output) as staging:
        temp = Path(staging)
        verify_prior(prior, micro, full, tokenizer, temp)
        manifest = {
            "source": TINYSTORIES,
            "revision": micro["revision"],
            "license": full["license"],
            "source_split": "train",
            "source_start": first,
            "source_stop_exclusive": first + len(docs) + len(skipped),
            "skipped_duplicate_indices": skipped,
            "prior_rows": PREFIX["split_rows"],
            "prior_source_sha256": PREFIX["source_sha256"],
            "tokenizer_sha256": expected,
            "exact_prior_overlap": len(set(prior) & set(docs)),
            "exact_within_fresh": len(docs) - len(set(docs)),
            "word_trigrams": similarity(docs, prior),
            **pack(temp, docs, tokenizer),
        }
        with (temp / "test.jsonl").open("w", encoding="utf-8") as f:
            for doc in docs:
                print(json.dumps({"text": doc}, ensure_ascii=False), file=f)
        (temp / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
        for name in ("test.jsonl", "test.bin", "manifest.json"):
            (temp / name).replace(output / name)
    return manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--tokenizer", type=Path, default=Path("runs/full-42/tokenizer.json"))
    parser.add_argument("--output", type=Path, default=Path("artifacts/sampling-data"))
    args = parser.parse_args()
    stats = prepare_holdout(args.tokenizer, args.output)
    print(json.dumps({k: v for k, v in stats.items() if k != "document_lengths"}, indent=2))
