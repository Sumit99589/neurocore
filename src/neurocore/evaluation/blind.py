"""Masked continuation review and paired analysis with prompts as sampling units."""

import random
from itertools import combinations
from statistics import mean

import numpy as np

CRITERIA = ("fit", "coherence", "readability", "nonrepetition")
VISIBLE = ("prompt", "criterion", "continuation")


def packet(samples, seed):
    """Permute samples and generate unrelated public identifiers. Keep the key separate."""
    rng = random.Random(seed)
    order = list(range(len(samples)))
    rng.shuffle(order)
    codes = rng.sample(range(100000, 1000000), len(order))
    items, key = [], {}
    for index, code in zip(order, codes, strict=True):
        label = str(code)
        items.append({"id": label, **{k: samples[index][k] for k in VISIBLE}})
        key[label] = index
    return {"items": items}, key


def validate_sheet(packet_data, sheet):
    """Validate each sheet without access to the treatment mapping."""
    ids = [v["id"] for v in packet_data["items"]]
    data = sheet["ratings"]
    if len(ids) != len(set(ids)) or len(ids) != len(data) or set(ids) != {r["id"] for r in data}:
        raise ValueError("missing, repeated or unknown item code")
    for r in data:
        if any(type(r[k]) is not int or not 0 <= r[k] <= 2 for k in CRITERIA):
            raise ValueError("use integer scores from 0 to 2")
        if type(r.get("cutoff")) is not bool or not str(r.get("note") or "").strip():
            raise ValueError("every response needs a cutoff flag and a short observation")
    return {r["id"]: r for r in data}


def _agreement(column):
    """Pairwise equality and linear-weighted Cohen kappa on ordinal ratings."""
    details = []
    for i, j in combinations(range(len(column)), 2):
        a, b = column[i], column[j]
        observed = float(np.abs(a - b).mean())
        expected = float(np.abs(a[:, None] - b[None, :]).mean())
        details.append(
            dict(
                raters=[i + 1, j + 1],
                exact=float(np.mean(a == b)),
                linear_kappa=1 - observed / expected if expected else None,
            )
        )
    kappas = [d["linear_kappa"] for d in details if d["linear_kappa"] is not None]
    return dict(
        exact=mean(d["exact"] for d in details),
        linear_kappa=mean(kappas) if kappas else None,
        pairs=details,
    )


def analyze(samples, reviews, arms, seeds, prompts, replicates=10000, seed=2027):
    """Rows are individually unmasked only after all reviewer files have been frozen."""
    if len(reviews) < 2 or any(len(r) != len(samples) for r in reviews):
        raise ValueError("expected complete matched reviews")
    n = len(samples)
    keys = {(s["arm"], s["seed"], s["prompt_id"]): i for i, s in enumerate(samples)}
    if len(keys) != n or n != len(arms) * len(seeds) * len(prompts):
        raise ValueError("unbalanced sample panel")
    scores = np.array([[[r[k] for k in CRITERIA] for r in review] for review in reviews])
    cutoff = np.array([[r["cutoff"] for r in review] for review in reviews])
    totals = scores.sum(axis=2)
    # Every arm is indexed identically by prompt then training seed.
    cells = {a: np.array([[keys[a, s, p] for s in seeds] for p in prompts]) for a in arms}
    by_arm = {}
    for arm, idx in cells.items():
        cube = scores[:, idx, :]
        overall = totals[:, idx]
        by_arm[arm] = dict(
            n=int(idx.size),
            total=float(overall.mean()),
            criteria={k: float(cube[..., i].mean()) for i, k in enumerate(CRITERIA)},
            by_reviewer=overall.mean(axis=(1, 2)).tolist(),
            by_seed=dict(zip(map(str, seeds), overall.mean(axis=(0, 1)).tolist(), strict=True)),
            by_prompt=dict(zip(prompts, overall.mean(axis=(0, 2)).tolist(), strict=True)),
            cutoff_fraction=float(cutoff[:, idx].mean()),
        )
    # Sum across reviewers before comparing, so equal ratings always give exact ties.
    sums = totals.sum(axis=0)
    draws = np.random.default_rng(seed).integers(0, len(prompts), size=(replicates, len(prompts)))
    comparisons = {}
    for a, b in combinations(arms, 2):
        d = sums[cells[a]] - sums[cells[b]]
        prompt_delta = d.mean(axis=1) / len(reviews)
        reps = prompt_delta[draws].mean(axis=1)
        comparisons[f"{a}_minus_{b}"] = dict(
            mean=float(prompt_delta.mean()),
            prompt_ci95=np.quantile(reps, [0.025, 0.975]).tolist(),
            wins=int((d > 0).sum()),
            ties=int((d == 0).sum()),
            losses=int((d < 0).sum()),
        )
    agreement = {k: _agreement(scores[:, :, i]) for i, k in enumerate(CRITERIA)}
    spread = np.ptp(totals, axis=0)
    return dict(
        items=n,
        ratings=int(n * len(reviews)),
        raters=len(reviews),
        arms=by_arm,
        agreement=agreement,
        contrasts=comparisons,
        largest_disagreements=[
            dict(sample_index=int(i), totals=totals[:, i].tolist())
            for i in np.argsort(-spread, kind="stable")[:5]
        ],
    )
