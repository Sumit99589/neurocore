"""An offline public CLI workflow exercising all artifacts without subprocess startup."""

import json
import sys

from neurocore.cli import main


def test_local_workflow(monkeypatch, capsys, tmp_path):
    from pathlib import Path

    config = str(Path("configs/smoke.yaml").resolve())
    monkeypatch.chdir(tmp_path)

    def run(*args):
        monkeypatch.setattr(sys, "argv", ["neurocore", *args])
        main()
        return capsys.readouterr().out

    run(
        "train",
        "--config",
        config,
        "--set",
        "train.steps=2",
        "--set",
        "train.threads=1",
        "--set",
        "train.sample_every=2",
        "--set",
        "train.batch_size=2",
    )
    assert (tmp_path / "runs/smoke/samples.jsonl").is_file()
    assert run("generate", "--prompt", "Hi", "--max-new-tokens", "2").startswith("Hi")
    results = json.loads(run("evaluate", "--max-new-tokens", "2"))
    assert results["tokens"] > 0 and results["bigram"]["loss"] > 0
