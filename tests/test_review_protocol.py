import importlib
import json
from pathlib import Path

import pytest
import yaml


def test_frozen_review_roundtrip(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path("scripts").resolve()))
    tool = importlib.import_module("blind_sampling")
    plan = yaml.safe_load(Path("experiments/sampling.yaml").read_text())
    prompts = json.loads(Path(plan["generation"]["prompts"]).read_text())
    assert len({p["prompt"] for p in prompts}) == 12
    samples = [
        dict(
            arm=a,
            seed=s,
            prompt_id=p["id"],
            prompt=p["prompt"],
            criterion=p["criterion"],
            continuation="A story.",
        )
        for p in prompts
        for s in plan["seeds"]
        for a in plan["arms"]
    ]
    (tmp_path / "samples.json").write_text(json.dumps(samples))
    tool.create(tmp_path, salt=34)
    out = tmp_path / "blind"
    for i in tool.REVIEWERS:
        items = json.loads((out / f"packet-{i}.json").read_text())["items"]
        ratings = [
            dict(
                id=v["id"],
                fit=2,
                readability=1,
                coherence=1,
                nonrepetition=1,
                cutoff=False,
                note="A note.",
            )
            for v in items
        ]
        (out / f"ratings-{i}.json").write_text(json.dumps(dict(ratings=ratings)))
    with pytest.raises(FileNotFoundError):
        tool.unmask(tmp_path)
    tool.freeze(tmp_path)
    score = tool.unmask(tmp_path)
    assert score["ratings"] == 324 and score["items"] == 108
    assert score["contrasts"]["full_minus_random"]["ties"] == 36
    with (out / "ratings-1.json").open("a") as f:
        f.write(" ")
    with pytest.raises(ValueError, match="changed"):
        tool.unmask(tmp_path)
    with pytest.raises(ValueError, match="changed"):
        tool.freeze(tmp_path)


def test_external_scoring_excludes_partial_exports(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path("scripts").resolve()))
    tool = importlib.import_module("blind_sampling")
    external = importlib.import_module("score_external")
    items = [
        dict(
            arm=k,
            seed=42,
            prompt_id="x",
            prompt="Today",
            criterion="Time",
            continuation=" is sunny.",
        )
        for k in ["a", "b", "c"]
    ]
    (tmp_path / "samples.json").write_text(json.dumps(items))
    tool.create(tmp_path, salt=44)
    packet = json.loads((tmp_path / "blind/packet-external.json").read_text())
    ratings = [
        dict(
            id=v["id"],
            fit=2,
            readability=2,
            coherence=2,
            nonrepetition=1,
            cutoff=False,
            note="Sample.",
        )
        for v in packet["items"]
    ]
    assert external.score(tmp_path, dict(ratings=ratings))["b"]["total"] == 7
    with pytest.raises(ValueError, match="complete"):
        external.score(tmp_path, dict(ratings=ratings[:-1]))
