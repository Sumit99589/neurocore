import json

import numpy as np
import pytest
import torch

from neurocore.config import ModelConfig
from neurocore.evaluation.blind import CRITERIA, analyze, packet, validate_sheet
from neurocore.evaluation.exposure import by_exposure, panel, panel_nll
from neurocore.models import Decoder


def sample_panel():
    return [
        dict(arm=a, seed=42, prompt_id=p, prompt=p, criterion="Continue", continuation=f"{i} x")
        for a in ["one", "two"]
        for i, p in enumerate(["hi", "there"])
    ]


def test_packet_and_validation():
    rows = sample_panel()
    visible, key = packet(rows, 194)
    assert packet(rows, 194) == (visible, key)
    assert packet(rows, 201)[1] != key
    assert sorted(key.values()) == list(range(len(rows)))
    for item in visible["items"]:
        assert set(item) == {"id", "prompt", "criterion", "continuation"}
        assert item["continuation"] == rows[key[item["id"]]]["continuation"]
    ratings = [dict(id=i, cutoff=False, note="Readable", **dict.fromkeys(CRITERIA, 2)) for i in key]
    assert list(validate_sheet(visible, dict(ratings=ratings))) == list(key)
    for changed in [
        ratings[:3],
        ratings[:-1] + ratings[:1],
        [ratings[0] | {"fit": True}] + ratings[1:],
        [ratings[0] | {"cutoff": None}] + ratings[1:],
        [ratings[0] | {"note": " "}] + ratings[1:],
    ]:
        with pytest.raises(ValueError):
            validate_sheet(visible, dict(ratings=changed))


def test_ordinal_agreement_and_pairing():
    samples = sample_panel()
    r = [dict(cutoff=False, **dict.fromkeys(CRITERIA, k)) for k in [1, 2, 0, 1]]
    stats = analyze(samples, [r, r, r], ["one", "two"], [42], ["hi", "there"], 500)
    assert stats["arms"]["one"]["total"] == 6
    assert stats["agreement"]["fit"]["linear_kappa"] == 1
    assert stats["contrasts"]["one_minus_two"] == dict(
        mean=4, prompt_ci95=[4, 4], wins=2, ties=0, losses=0
    )
    assert json.loads(json.dumps(stats, allow_nan=False)) == stats
    reversed_panel = analyze(samples, [r, r[::-1]], ["one", "two"], [42], ["hi", "there"])
    assert reversed_panel["contrasts"]["one_minus_two"]["ties"] == 2
    assert reversed_panel["agreement"]["fit"]["exact"] == 0.5


def test_panel_boundaries():
    train = np.arange(241, dtype="<u2")
    pos = panel(len(train) - 1, 8, count=5)
    assert pos.shape == (5, 8) and np.unique(pos).size == 40
    model = Decoder(ModelConfig(context=8, dim=16, hidden=24, layers=1, vocab_size=259)).eval()
    loss = panel_nll(model, train, pos)
    with torch.inference_mode():
        for i, window in enumerate(pos):
            logits = model(torch.tensor(window).unsqueeze(0))
            expected = -logits[0, -1].log_softmax(-1)[window[-1] + 1]
            assert loss[(i + 1) * 8 - 1] == pytest.approx(expected.item(), abs=1e-5)
    groups = by_exposure(np.array([2, 0, 3, 1]), np.array([1.0, 2.0, 3.0, 4.0]), np.ones(4))
    assert groups["multiple"] == dict(targets=2, shuffled=2.0, other=1.0, delta=1.0)
