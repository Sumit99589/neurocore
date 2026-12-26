import pytest
import yaml

from neurocore.experiments import plan, study


def test_budget(tmp_path):
    spec = yaml.safe_load(open("experiments/ablation.yaml"))
    assert len(plan(spec)) == 33
    spec["cases"] = {"short": ["model.context=32"], "default": []}
    with pytest.raises(ValueError):
        plan(spec)
    spec["cases"] = {"default": [], "half": ["train.precision=fp16"]}
    spec["seeds"] = [1]
    spec["common"] += [f"data.cache_dir={tmp_path}/cache", "train.steps=2"]
    path = tmp_path / "spec.yaml"
    path.write_text(yaml.safe_dump(spec))
    done, pending = study(path, tmp_path, tmp_path / "result.json")
    assert done["train_tokens"] == 1024 and pending["status"] == "pending"
