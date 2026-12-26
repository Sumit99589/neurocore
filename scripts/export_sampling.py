"""Export all nine frozen endpoints with a portable path for each trained decoder."""

import argparse
import json
from hashlib import sha256
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile


def read(path):
    return json.loads(path.read_text())


def export(output, evidence):
    study = read(evidence / "selection.json")
    plan = study["protocol"]
    root = "sampling-checkpoints"
    expected = {(a, s) for a in plan["arms"] for s in plan["seeds"]}
    if (
        len(study["selections"]) != len(expected)
        or {(v["arm"], v["seed"]) for v in study["selections"]} != expected
    ):
        raise ValueError("expected all sampling endpoints")
    with ZipFile(output, "w", compression=ZIP_DEFLATED, compresslevel=2) as archive:
        archive.write("docs/sampling-checkpoints.md", f"{root}/README.md")
        archive.write("LICENSE", f"{root}/LICENSE")
        for name in (
            "selection.json",
            "coverage.json",
            "holdout.json",
            "summary.json",
            "samples.json",
        ):
            archive.write(evidence / name, f"{root}/{name}")
        for item in study["selections"]:
            name = f"{item['arm']}-{item['seed']}"
            run = Path("runs") / name
            source = evidence / name
            step = f"step-{plan['endpoint']:06d}"
            weight = f"{step}/model.safetensors"
            prefix = f"{root}/{name}"
            status = read(run / "status.json")
            if (
                status["status"] != "completed"
                or status["step"] != plan["endpoint"]
                or item["checkpoint"] != str(run / step)
            ):
                raise ValueError(f"missing endpoint {name}")
            for file, expected_hash in (
                (weight, item["weight_sha256"]),
                ("tokenizer.json", study["tokenizer_sha256"]),
                ("dataset.json", study["dataset_sha256"]),
            ):
                if sha256((run / file).read_bytes()).hexdigest() != expected_hash:
                    raise ValueError(f"hash mismatch {run / file}")
            for file in (weight, "tokenizer.json"):
                archive.write(run / file, f"{prefix}/{file}")
            for file in (
                "config.json",
                "dataset.json",
                "system.json",
                "metrics.jsonl",
                "samples.jsonl",
                "pass.json",
            ):
                if (run / file).read_bytes() != (source / file).read_bytes():
                    raise ValueError(f"evidence changed for {name}")
                archive.write(source / file, f"{prefix}/{file}")
            archive.write(source / "score.json", f"{prefix}/score.json")
            if read(source / "best.json")["checkpoint"] == step:
                archive.write(source / "best.json", f"{prefix}/best.json")
            archive.writestr(
                f"{prefix}/status.json", json.dumps(dict(status="completed", step=status["step"]))
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--evidence", type=Path, default=Path("reports/raw/sampling"))
    parser.add_argument("--output", type=Path, default=Path("NeuroCore-Micro-sampling.zip"))
    args = parser.parse_args()
    export(args.output, args.evidence)
