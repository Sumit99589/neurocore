"""Build a portable inference bundle of the final, full-pass checkpoints."""

import argparse
import json
from hashlib import sha256
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile


def read(path):
    return json.loads(path.read_text())


def export(output, evidence):
    frozen = read(evidence / "selection.json")
    root = "full-checkpoints"
    if [s["seed"] for s in frozen["selections"]] != [42, 43, 44]:
        raise ValueError("expected all three full-pass checkpoints")
    with ZipFile(output, "w", compression=ZIP_DEFLATED, compresslevel=3) as archive:
        archive.write("docs/full-checkpoints.md", f"{root}/README.md")
        archive.write("LICENSE", f"{root}/LICENSE")
        for name in ("selection.json", "coverage.json", "holdout.json", "summary.json"):
            archive.write(evidence / name, f"{root}/{name}")
        for row in frozen["selections"]:
            run = Path("runs") / f"full-{row['seed']}"
            checkpoint = f"step-{row['step']:06d}"
            weights = f"{checkpoint}/model.safetensors"
            source = evidence / f"seed-{row['seed']}"
            if read(run / "status.json")["status"] != "completed" or (
                read(source / "config.json")["train"]["steps"] != row["step"]
            ):
                raise ValueError(f"incomplete run {run}")
            for name, identity in (
                (weights, "weight"),
                ("tokenizer.json", "tokenizer"),
                ("dataset.json", "dataset"),
            ):
                checksum = (
                    row["weight_sha256"] if identity == "weight" else frozen[f"{identity}_sha256"]
                )
                if sha256((run / name).read_bytes()).hexdigest() != checksum:
                    raise ValueError(f"{run / name} no longer matches this study")
            prefix = f"{root}/{run.name}"
            for name in (weights, "tokenizer.json"):
                archive.write(run / name, f"{prefix}/{name}")
            for name in (
                "config.json",
                "dataset.json",
                "pass.json",
                "system.json",
                "metrics.jsonl",
                "samples.jsonl",
            ):
                if (run / name).read_bytes() != (source / name).read_bytes():
                    raise ValueError(f"{run / name} changed since evaluation")
                archive.write(source / name, f"{prefix}/{name}")
            for name in ("validation.json", "test.json"):
                archive.write(source / name, f"{prefix}/{name}")
            if read(source / "best.json")["checkpoint"] == checkpoint:
                archive.write(source / "best.json", f"{prefix}/best.json")
            archive.writestr(
                f"{prefix}/status.json", json.dumps(dict(status="completed", step=row["step"]))
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=Path("NeuroCore-Micro-full-pass.zip"))
    parser.add_argument("--evidence", type=Path, default=Path("reports/raw/full"))
    args = parser.parse_args()
    export(args.output, args.evidence)
