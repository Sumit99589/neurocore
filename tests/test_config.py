import pytest

from neurocore.config import Config, ModelConfig, load_config


@pytest.mark.parametrize(
    "bad",
    [
        {"heads": 3},
        {"kv_heads": 3},
        {"dim": 60, "position": "rope"},
        {"norm": "oops"},
        {"heeds": 4},
    ],
)
def test_validation(bad):
    with pytest.raises(ValueError):
        ModelConfig(**bad)


def test_override():
    assert load_config("configs/smoke.yaml") == Config()
    assert load_config("configs/smoke.yaml", ["model.tie=false"]).model.tie is False
    with pytest.raises(ValueError):
        load_config("configs/smoke.yaml", ["modl.tie=true"])
