"""Build only synthetic review packets. No browsers or network needed for CI."""

import base64
import hashlib
import json
import re
import runpy
import subprocess
import sys
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "review_page.py"
render = runpy.run_path(str(SCRIPT))["render"]
ITEM = {"id": "SYN-A", "prompt": "One day", "criterion": "Weather", "continuation": ""}


def test_untrusted_review_text_is_inert_and_metadata_excluded(tmp_path):
    attack = "</template><script>window.unsafe=true</script>🌻\u2028&"
    packet = {
        "private": "DO-NOT-EXPORT",
        "items": [
            dict(ITEM, key="PRIVATE-KEY"),
            dict(ITEM, id="SYN-B", continuation=attack),
        ],
    }
    path = tmp_path / "packet.json"
    path.write_text(json.dumps(packet), encoding="utf-8")
    output = tmp_path / "forms" / "review.html"
    subprocess.run(
        [sys.executable, str(SCRIPT), "--packet", str(path), "--out", str(output)], check=True
    )
    html = output.read_text(encoding="utf-8")
    assert attack not in html and html.count("<script>") == 1
    digest, payload = re.search(
        r'<template id="packet" data-digest="([a-f0-9]+)">([^<]+)</template>', html
    ).groups()
    raw = base64.b64decode(payload, validate=True)
    assert json.loads(raw) == [ITEM, dict(ITEM, id="SYN-B", continuation=attack)]
    assert digest == hashlib.sha256(raw).hexdigest()
    assert "default-src 'none'" in html
    for tag in ("script", "style"):
        source = html.split(f"<{tag}>")[1].split(f"</{tag}>")[0]
        encoded = base64.b64encode(hashlib.sha256(source.encode()).digest()).decode()
        assert f"{tag}-src 'sha256-{encoded}'" in html
    assert "innerHTML" not in html
    assert "DO-NOT-EXPORT" not in html and "PRIVATE-KEY" not in html


@pytest.mark.parametrize(
    "items",
    [None, [], [ITEM, ITEM], [dict(ITEM, prompt=" ")], [dict(ITEM, continuation=None)], [{}]],
)
def test_bad_packet(items):
    with pytest.raises(ValueError):
        render({"items": items})
