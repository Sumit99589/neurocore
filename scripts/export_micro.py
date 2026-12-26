"""Export the validation-selected Micro weights separately from the lightweight source release."""

import argparse
import json
from hashlib import sha256
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile


def export(output, evidence):
    frozen = json.loads((evidence / "selection.json").read_text())
    with ZipFile(output, "w", compression=ZIP_DEFLATED, compresslevel=3) as archive:
        archive.write(evidence / "selection.json", "micro-checkpoints/selection.json")
        archive.write("docs/micro-checkpoints.md", "micro-checkpoints/README.md")
        archive.write("LICENSE", "micro-checkpoints/LICENSE")
        for s in frozen["selections"]:
            run = Path("runs") / f"micro-{s['seed']}"
            step = f"step-{s['step']:06d}"
            relative = f"{step}/model.safetensors"
            for name, checksum in (
                (relative, s["weight_sha256"]),
                ("tokenizer.json", frozen["tokenizer_sha256"]),
                ("dataset.json", frozen["dataset_sha256"]),
            ):
                if sha256((run / name).read_bytes()).hexdigest() != checksum:
                    raise ValueError(f"{run / name} differs from the frozen selection")
            for name in (
                relative,
                "config.json",
                "tokenizer.json",
                "best.json",
                "system.json",
                "metrics.jsonl",
                "samples.jsonl",
                "dataset.json",
            ):
                path = run / name
                if (
                    name not in (relative, "tokenizer.json")
                    and path.read_bytes() != (evidence / f"seed-{s['seed']}" / name).read_bytes()
                ):
                    raise ValueError(f"{path} differs from the archived evidence")
                archive.write(path, f"micro-checkpoints/{run.name}/{name}")
            status = json.loads((run / "status.json").read_text())
            archive.writestr(
                f"micro-checkpoints/{run.name}/status.json",
                json.dumps({"status": status["status"], "step": status["step"]}),
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=Path("NeuroCore-Micro-checkpoints.zip"))
    parser.add_argument("--evidence", type=Path, default=Path("reports/raw/micro"))
    args = parser.parse_args()
    export(args.output, args.evidence)
