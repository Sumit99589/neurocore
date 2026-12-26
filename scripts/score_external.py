"""Unmask complete, optional human replications separately from the AI panel."""

import argparse
import json
from collections import defaultdict
from hashlib import sha256
from pathlib import Path
from statistics import mean

CRITERIA = ("fit", "coherence", "readability", "nonrepetition")


def read(path):
    return json.loads(path.read_text())


def score(archive, sheet):
    folder = archive / "blind"
    key = read(folder / "mapping.json")
    group = key["packets"]["external"]
    samples = read(archive / "samples.json")
    packet = read(folder / "packet-external.json")["items"]
    if (
        sha256((archive / "samples.json").read_bytes()).hexdigest() != key["samples_sha256"]
        or sha256((folder / "packet-external.json").read_bytes()).hexdigest() != group["sha256"]
        or sha256((folder / "mapping.json").read_bytes()).hexdigest()
        != read(folder / "commitment.json")["mapping_sha256"]
    ):
        raise ValueError("review key or packet changed")
    rows = sheet["ratings"]
    if len(rows) != len(packet) or set(group["mapping"]) != {r["id"] for r in rows}:
        raise ValueError("a complete sheet for the external packet is required")
    groups = defaultdict(list)
    for row in rows:
        if (
            not row.get("note", "").strip()
            or type(row.get("cutoff")) is not bool
            or any(type(row[k]) is not int or not 0 <= row[k] <= 2 for k in CRITERIA)
        ):
            raise ValueError("invalid response")
        item = samples[group["mapping"][row["id"]]]
        groups[item["arm"]].append(row)
    return {
        arm: dict(
            items=len(group),
            total=mean(sum(r[k] for k in CRITERIA) for r in group),
            criteria={k: mean(r[k] for r in group) for k in CRITERIA},
        )
        for arm, group in groups.items()
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("rating_file", type=Path)
    parser.add_argument("--evidence", type=Path, default=Path("reports/raw/sampling"))
    args = parser.parse_args()
    print(json.dumps(score(args.evidence, read(args.rating_file)), indent=2))
