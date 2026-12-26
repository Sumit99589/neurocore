"""Package recorded fixture models for local review, excluding all optimizer state."""

import json
import shutil
from pathlib import Path


def freeze(source, root=Path("examples")):
    dest = root / source.name
    checkpoint = json.loads((source / "best.json").read_text())["checkpoint"]
    if json.loads((source / "dataset.json").read_text())["source"] != "fixture":
        raise ValueError("only synthetic fixture runs may be bundled")
    (dest / checkpoint).mkdir(parents=True, exist_ok=True)
    for name in [
        "metrics.jsonl",
        "samples.jsonl",
        "tokenizer.json",
        "config.json",
        "system.json",
        "dataset.json",
        "best.json",
        f"{checkpoint}/model.safetensors",
    ]:
        if (source / name).exists():
            shutil.copy2(source / name, dest / name)
    (dest / "status.json").write_text(
        json.dumps({"status": "completed", "step": int(checkpoint[5:])})
    )


if __name__ == "__main__":
    freeze(Path("runs/smoke"))
    freeze(Path("runs/fixture-demo"))
    freeze(Path("artifacts/comparisons/abl-rope-42"))
