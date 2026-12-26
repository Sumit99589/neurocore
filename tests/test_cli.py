import json
import sys

from neurocore.cli import main


def invoke(monkeypatch, capsys, *args):
    monkeypatch.setattr(sys, "argv", ["neurocore", *args])
    main()
    return json.loads(capsys.readouterr().out)


def test_prepare_then_inspect(monkeypatch, capsys, tmp_path):
    settings = ["--set", f"data.cache_dir={tmp_path}", "--set", "data.limit=40"]
    data = invoke(monkeypatch, capsys, "data", "prepare", *settings)
    report = invoke(monkeypatch, capsys, "tokenizer", "train", *settings, "--text", "🍎 in Zürich")
    assert report["decoded"] == "🍎 in Zürich"
    assert report["path"] == data["path"] + "/tokenizer.json"
