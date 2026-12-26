"""Training-exposure diagnostics on a fixed random panel of complete windows."""

import numpy as np
import torch
from torch.nn import functional as F

from neurocore.data.epoch import WindowPlan


def panel(targets, context, count=512, seed=2027):
    """Select complete aligned windows without replacement, independently of training."""
    chosen = np.random.default_rng(seed).choice(targets // context, count, replace=False)
    return np.sort(chosen)[:, None] * context + np.arange(context)


def visits(train, positions, cfg):
    plan = WindowPlan(train, cfg.model.context, cfg.train.batch_size, cfg.seed, cfg.train.sampling)
    drawn = (plan.starts[:, None] + np.arange(cfg.model.context)).ravel()[: plan.targets]
    return np.bincount(drawn, minlength=plan.targets)[positions].ravel()


@torch.inference_mode()
def panel_nll(model, train, positions):
    """Score the original labels, avoiding invented transitions between sampled windows."""
    model.eval()
    rows = []
    for i in range(0, len(positions), 8):
        batch = positions[i : i + 8]
        x = torch.tensor(train[batch], dtype=torch.long)
        y = torch.tensor(train[batch + 1], dtype=torch.long)
        loss = F.cross_entropy(model(x).flatten(0, 1), y.flatten(), reduction="none")
        rows.append(loss.double().cpu().numpy())
    return np.concatenate(rows)


def by_exposure(counts, reference, alternative):
    """Compare the two predictors on the same subset for every exposure stratum."""
    result = {}
    for name, mask in (("zero", counts == 0), ("one", counts == 1), ("multiple", counts >= 2)):
        if mask.any():
            ref, alt = float(reference[mask].mean()), float(alternative[mask].mean())
            result[name] = dict(targets=int(mask.sum()), shuffled=ref, other=alt, delta=ref - alt)
    return result
