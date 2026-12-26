"""Check archived metrics against the bundled inference artifacts without using test data."""

import hashlib
import json
from pathlib import Path

import pytest

from neurocore.config import Config
from neurocore.data import prepare
from neurocore.training import load_checkpoint, score
from neurocore.training.checkpoint import resolve


@pytest.mark.parametrize("name", ["smoke", "abl-rope-42", "fixture-demo"])
def test_archived_checkpoint(name, tmp_path):
    folder = Path("examples") / name
    manifest = json.loads((folder / "dataset.json").read_text())
    cfg = Config.model_validate_json((folder / "config.json").read_text())
    data = prepare(
        cfg.data.model_copy(update={"cache_dir": str(tmp_path)}),
        manifest["requested_vocab_size"],
        cfg.seed,
    )
    assert manifest == data.metadata
    model, _ = load_checkpoint(folder / "best")
    result = score(model, data)
    assert result["loss"] == pytest.approx(
        json.loads((folder / "best.json").read_text())["loss"], abs=2e-5
    )
    digest = hashlib.sha256(
        (resolve(folder / "best") / "model.safetensors").read_bytes()
    ).hexdigest()
    assert digest in (folder / "README.md").read_text()
