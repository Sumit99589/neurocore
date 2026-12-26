"""Create separate review packets, freeze all returned scores, then unmask."""

import argparse
import json
import secrets
from hashlib import sha256
from pathlib import Path

import yaml

from neurocore.evaluation.blind import VISIBLE, analyze, packet, validate_sheet
from neurocore.training.runtime import write_json

PLAN = yaml.safe_load(Path("experiments/sampling.yaml").read_text())
REVIEWERS = range(1, 1 + PLAN["generation"]["reviewers"])


def read(path):
    return json.loads(path.read_text())


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def create(output, salt=None):
    samples = read(output / "samples.json")
    folder = output / "blind"
    folder.mkdir(exist_ok=False)
    if salt is None:
        salt = secrets.randbits(64)
    # A separate fourth packet supports voluntary human replication.
    keys = {"salt": salt, "samples_sha256": digest(output / "samples.json"), "packets": {}}
    for i in [*REVIEWERS, "external"]:
        public, private = packet(samples, f"{salt}/{i}")
        path = folder / f"packet-{i}.json"
        write_json(path, public)
        keys["packets"][str(i)] = dict(mapping=private, sha256=digest(path))
    write_json(folder / "mapping.json", keys)
    write_json(
        folder / "commitment.json",
        dict(
            mapping_sha256=digest(folder / "mapping.json"),
            rubric_sha256=digest(Path(PLAN["generation"]["rubric"])),
            prompts_sha256=digest(Path(PLAN["generation"]["prompts"])),
        ),
    )


def freeze(output):
    """No mapping is loaded while checking the blinded rating sheets."""
    folder = output / "blind"
    fingerprints = {}
    for i in REVIEWERS:
        path = folder / f"ratings-{i}.json"
        validate_sheet(read(folder / f"packet-{i}.json"), read(path))
        fingerprints[path.name] = digest(path)
    fingerprints["commitment.json"] = digest(folder / "commitment.json")
    frozen = folder / "frozen.json"
    if frozen.exists() and read(frozen) != fingerprints:
        raise ValueError("a frozen rating sheet changed")
    write_json(frozen, fingerprints)


def unmask(output):
    folder = output / "blind"
    frozen = read(folder / "frozen.json")
    for name in ["commitment.json", *[f"ratings-{i}.json" for i in REVIEWERS]]:
        if digest(folder / name) != frozen[name]:
            raise ValueError("review evidence changed")
    checks = read(folder / "commitment.json")
    if (
        digest(folder / "mapping.json") != checks["mapping_sha256"]
        or digest(Path(PLAN["generation"]["rubric"])) != checks["rubric_sha256"]
        or digest(Path(PLAN["generation"]["prompts"])) != checks["prompts_sha256"]
    ):
        raise ValueError("blinding protocol changed")
    keys = read(folder / "mapping.json")
    if digest(output / "samples.json") != keys["samples_sha256"]:
        raise ValueError("samples changed")
    samples = read(output / "samples.json")
    reviews = []
    for i in REVIEWERS:
        path = folder / f"packet-{i}.json"
        visible = read(path)
        meta = keys["packets"][str(i)]
        regenerated, mapping = packet(samples, f"{keys['salt']}/{i}")
        if meta["sha256"] != digest(path) or visible != regenerated or mapping != meta["mapping"]:
            raise ValueError("rating packet does not match the committed order")
        ratings = validate_sheet(visible, read(folder / f"ratings-{i}.json"))
        rows = [None] * len(samples)
        for sample in visible["items"]:
            index = mapping[sample["id"]]
            if any(sample[k] != samples[index][k] for k in VISIBLE):
                raise ValueError("mismatched item")
            rows[index] = ratings[sample["id"]]
        reviews.append(rows)
    prompts = read(Path(PLAN["generation"]["prompts"]))
    stats = analyze(
        samples,
        reviews,
        list(PLAN["arms"]),
        PLAN["seeds"],
        [p["id"] for p in prompts],
        PLAN["bootstrap"]["replicates"],
        PLAN["bootstrap"]["seed"],
    )
    return stats


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("create", "freeze", "score", "verify"))
    parser.add_argument("--output", type=Path, default=Path("artifacts/sampling"))
    parser.add_argument("--salt", type=int, help="reproduce an archived masking order")
    args = parser.parse_args()
    if args.action == "create":
        create(args.output, args.salt)
    elif args.action == "freeze":
        freeze(args.output)
    else:
        stats = unmask(args.output)
        path = args.output / "review.json"
        if args.action == "score":
            write_json(path, stats)
        elif stats != read(path):
            raise ValueError("stored scores differ from reconstruction")
        print(json.dumps(stats, indent=2))
