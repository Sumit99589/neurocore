"""Plot matched Micro validation histories and full held-out test scores."""

import argparse
import json
from pathlib import Path

import numpy as np
from matplotlib import pyplot as plt
from matplotlib.ticker import MaxNLocator

if __package__:
    from .plots import BLUE, GOLD, GRID, INK, MUTED, TEAL, canvas, read
else:
    from plots import BLUE, GOLD, GRID, INK, MUTED, TEAL, canvas, read

STYLES = {42: (TEAL, "o", "-"), 43: (BLUE, "s", "--"), 44: (GOLD, "^", ":")}


def load_run(folder, seed):
    cfg = read(folder / "config.json")
    data = read(folder / "dataset.json")
    result = read(folder / "test.json")
    bigram = result["bigram"]
    matched = result["matched_bigram"]
    splits = data["splits"]
    test = splits["test"]
    if (
        cfg["seed"] != seed
        or result["split"] != "test"
        or result["dataset_version"] != data["version"]
        or result["documents_sha256"] != test["documents_sha256"]
        or matched["split"] != "test"
        or matched["seed"] != seed
        or matched["alpha"] != bigram["alpha"]
        or not result["tokens"] == bigram["tokens"] == matched["tokens"] == test["tokens"] - 1
        or not result["bytes"] == bigram["bytes"] == matched["bytes"] == test["bytes"]
    ):
        raise ValueError(f"seed {seed} requires a complete test score matching the run manifest")

    records = [json.loads(s) for s in (folder / "metrics.jsonl").read_text().splitlines()]
    validation = [row for row in records if "val_loss" in row]
    steps = [row["step"] for row in validation]
    loss = [row["val_loss"] for row in validation]
    if (
        not steps
        or steps[0] != 0
        or steps[-1] != cfg["train"]["steps"]
        or any(np.diff(steps) <= 0)
        or not np.isfinite([*loss, result["loss"], bigram["loss"], matched["loss"]]).all()
    ):
        raise ValueError(f"seed {seed} requires a complete finite validation history")

    selected = int(Path(result["checkpoint"]).name.removeprefix("step-"))
    counts = {row["step"]: row["tokens"] for row in records}
    if matched["steps"] != selected or counts.get(selected) != matched["training_targets"]:
        raise ValueError(f"seed {seed} matched bigram used a different training budget")

    # Use the recorded prefix limit and stream length. The initial BOS has no target.
    shared = {
        "model": cfg["model"],
        "parameters": result["parameters"],
        "splits": splits,
        "steps": steps,
        "budget": records[-1]["tokens"],
        "prefix": min(cfg["train"]["validation_tokens"], splits["validation"]["tokens"] - 1),
        "targets": result["tokens"],
        "bigram": bigram,
    }
    return shared, loss, (result["loss"], matched["loss"])


def plot(shared, validation, scores):
    training_docs = shared["splits"]["train"]["documents"]
    fig = canvas(
        "Micro on TinyStories",
        f"{shared['parameters']:,} parameters   ·   {training_docs:,} training documents"
        f"   ·   {shared['budget']:,} training targets per seed",
        6.5,
    )
    curve = fig.add_axes([0.102, 0.435, 0.398, 0.30])
    deviation = fig.add_axes([0.102, 0.226, 0.398, 0.14], sharex=curve)
    comparison = fig.add_axes([0.63, 0.226, 0.233, 0.509])
    curve.set_title(
        f"Validation prefix   ·   {shared['prefix']:,} targets",
        loc="left",
        pad=14,
        fontsize=11,
        weight="bold",
    )
    comparison.set_title(
        f"Full test set   ·   {shared['targets']:,} targets",
        loc="left",
        pad=14,
        fontsize=11,
        weight="bold",
    )
    steps = shared["steps"]
    center = np.mean(list(validation.values()), axis=0)
    for i, (seed, values) in enumerate(validation.items()):
        color, marker, style = STYLES[seed]
        # Stagger marker positions without perturbing potentially overlapping traces.
        curve.plot(
            steps,
            values,
            color=color,
            lw=1.8,
            ls=style,
            marker=marker,
            ms=6,
            markevery=(i, len(validation)),
            label=f"Seed {seed}",
            mec="white",
            mew=0.65,
        )
        deviation.plot(
            steps,
            values - center,
            color=color,
            ls=style,
            lw=1.3,
            marker=marker,
            ms=4,
            mec="white",
            mew=0.4,
        )
    curve.tick_params(labelbottom=False)
    curve.grid(axis="y")
    curve.yaxis.set_major_locator(MaxNLocator(nbins=5))
    curve.set_ylabel("Nats/token")
    deviation.axhline(0, color=MUTED, linewidth=0.8, zorder=0)
    deviation.set_ylabel("Δ from mean")
    deviation.set_xlabel("Optimizer update")
    bound = max(abs(v) for v in deviation.get_ylim())
    deviation.set_ylim(-bound, bound)
    deviation.yaxis.set_major_locator(MaxNLocator(nbins=4, symmetric=True))
    deviation.xaxis.set_major_locator(MaxNLocator(nbins=6, integer=True))
    deviation.set_xlim(-0.03 * steps[-1], 1.03 * steps[-1])
    fig.legend(
        *curve.get_legend_handles_labels(),
        loc="center",
        bbox_to_anchor=(0.5, 0.804),
        ncol=3,
        frameon=False,
    )

    baseline = shared["bigram"]["loss"]
    comparison.axvline(baseline, ls="--", lw=1, color=MUTED)
    labels = []
    for seed, (decoder, matched) in scores.items():
        labels.extend(
            [(f"Micro {seed}", decoder, seed, True), (f"Matched {seed}", matched, seed, False)]
        )
    labels.append(("Full bigram", baseline, None, True))
    for i, (_, value, seed, filled) in enumerate(labels):
        color, marker, _ = STYLES[seed] if seed is not None else (INK, "D", None)
        comparison.hlines(i, baseline, value, color=color, alpha=0.5, lw=1.5)
        comparison.scatter(
            value,
            i,
            facecolor=color if filled else "white",
            marker=marker,
            s=55,
            zorder=3,
            edgecolor=color,
            lw=1.5,
        )
        comparison.text(
            1.34,
            i,
            f"{value:.4f}",
            ha="right",
            va="center",
            color=INK,
            transform=comparison.get_yaxis_transform(),
            fontfamily="DejaVu Sans Mono",
        )
        if not filled:
            comparison.axhline(i + 0.5, xmin=-0.39, xmax=1.34, clip_on=False, color=GRID, lw=0.8)
    comparison.set_yticks(range(len(labels)), [label for label, *_ in labels])
    comparison.set_ylim(len(labels) - 0.5, -0.5)
    comparison.tick_params(axis="y", pad=9, colors=INK)
    comparison.margins(x=0.10)
    comparison.xaxis.set_major_locator(MaxNLocator(nbins=4))
    comparison.grid(axis="x")
    comparison.set_xlabel("Nats/token")
    fig.text(
        0.055,
        0.087,
        "Lower cross-entropy is better. The lower panel subtracts the mean validation loss across seeds at each update.",
        color=MUTED,
        size=9,
    )
    fig.text(
        0.055,
        0.043,
        f"Matched bigrams use the same training windows as each seed. The full bigram uses all training pairs. Both use α = {shared['bigram']['alpha']:g}.",
        color=MUTED,
        size=9,
    )
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, default=Path("reports/raw/micro"))
    parser.add_argument("--output-dir", type=Path, default=Path("reports/figures"))
    args = parser.parse_args()
    shared = None
    histories, scores = {}, {}
    for seed in STYLES:
        meta, histories[seed], scores[seed] = load_run(args.input_dir / f"seed-{seed}", seed)
        if shared is not None and shared != meta:
            raise ValueError(
                "incompatible models, data, budgets, validation schedules or baselines"
            )
        shared = meta
    figure = plot(shared, histories, scores)
    args.output_dir.mkdir(exist_ok=True, parents=True)
    path = args.output_dir / "micro.svg"
    figure.savefig(path, metadata={"Date": None})
    path.write_text(
        "\n".join(line.rstrip() for line in path.read_text(encoding="utf-8").splitlines()) + "\n",
        encoding="utf-8",
    )
    plt.close(figure)


if __name__ == "__main__":
    main()
