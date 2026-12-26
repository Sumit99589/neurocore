import json

import pytest
from fastapi.testclient import TestClient

from neurocore.api import create_app
from neurocore.config import Config
from neurocore.training import train


@pytest.fixture(scope="module")
def client(tmp_path_factory):
    base = tmp_path_factory.mktemp("api")
    train(
        Config(
            train=dict(steps=2, threads=1, device="cpu"),
            model=dict(backend="sdpa"),
            data=dict(cache_dir=str(base / "cache")),
        ),
        base,
    )
    with TestClient(create_app(base, archive=None, studio=None)) as c:
        yield c


def test_inspection(client):
    assert client.get("/api/health").json()["status"] == "ok"
    overview = client.get("/api/overview").json()
    (run,) = overview["runs"]
    assert run["name"] == "smoke"
    assert "best" in run["checkpoints"]
    assert run["status"] == "completed"
    assert client.get("/api/runs/smoke/status").json()["latest"]["step"] == 2
    assert len(client.get("/api/runs/smoke").json()["metrics"]) == 3
    assert client.get("/api/runs/nonexistent").status_code == 404
    assert client.post("/api/inspect", json={"heads": 3}).status_code == 422
    assert client.post("/api/inspect", json={"layers": 4096}).status_code == 422
    assert client.post("/api/inspect", json=run["config"]["model"]).json() == run["inspection"]
    assert (
        client.post("/api/tokenize", json={"run": "smoke", "text": "rain ☀"}).json()["decoded"]
        == "rain ☀"
    )


def test_capture(client):
    body = {"run": "smoke", "prompt": "Once upon a time", "layer": 1, "head": 3}
    output = client.post("/api/attention", json=body).json()
    assert len(output["matrix"]) == len(output["tokens"]) > 2
    for i, row in enumerate(output["matrix"]):
        assert sum(row) == pytest.approx(1)
        assert not any(row[i + 1 :])
    assert client.post("/api/attention", json=body | {"layer": 2}).status_code == 422
    assert client.post("/api/attention", json=body | {"prompt": "猫" * 140}).status_code == 422


def test_stream(client):
    body = {"run": "smoke", "prompt": "Hi", "max_new_tokens": 4}
    data = client.post("/api/generate", json=body).json()
    with client.stream("POST", "/api/generate", json=body | {"stream": True}) as r:
        events = [json.loads(line) for line in r.iter_lines()]
    assert events == data["tokens"]
    assert 1 <= len(events) <= 4 and len(events[0]["top"]) == 5
    for extra in [
        {"checkpoint": "../model"},
        {"run": "../x"},
        {"max_new_tokens": 129},
        {"stop_tokens": [-1]},
    ]:
        assert client.post("/api/generate", json=body | extra).status_code == 422
    assert (
        client.post("/api/generate", json=body | {"checkpoint": "step-123456"}).status_code == 404
    )
