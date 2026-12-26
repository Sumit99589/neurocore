"""Regenerate the sampling-study panels from the frozen scores and blinded ratings."""

import argparse
import json
from pathlib import Path

import numpy as np
from matplotlib import pyplot as plt
from matplotlib.ticker import StrMethodFormatter
from plots import BLUE, GOLD, INK, MUTED, TEAL, canvas, read

ARMS = {
    "full": ("Shuffled", TEAL, "o"),
    "aligned": ("Aligned draws", GOLD, "s"),
    "random": ("Random starts", BLUE, "^"),
}


def histories(source, arm, seeds):
    curves = []
    for seed in seeds:
        rows = [
            json.loads(line)
            for line in (source / f"{arm}-{seed}/metrics.jsonl").read_text().splitlines()
        ]
        if rows[-1]["tokens"] != 1050320 or len(rows) != 4104:
            raise ValueError("incomplete or unmatched budget")
        samples = [(r["step"], r["val_loss"]) for r in rows if "val_loss" in r]
        curves.append(np.array(samples))
    data = np.stack(curves)
    if not (data[:, :, 0] == data[0, :, 0]).all():
        raise ValueError("mismatched validation histories")
    return data[0, :, 0], data[:, :, 1]


def header(ax, label):
    ax.set_title(label, loc="left", pad=15, weight="bold", size=11)
    ax.tick_params(colors=MUTED, labelsize=9, pad=6)


def plot(source, dest):
    stats = read(source / "summary.json")
    plan = read(source / "selection.json")["protocol"]
    review = read(source / "review.json")
    seeds = plan["seeds"]
    fig = canvas(
        "Sampling the same training budget",
        f"Micro   /   1,050,320 targets per run   /   4,103 updates   /   {stats['tokens']:,} fresh targets   /   {review['items']} masked continuations",
        8.6,
    )
    curve = fig.add_axes([0.101, 0.563, 0.348, 0.235])
    score = fig.add_axes([0.636, 0.563, 0.300, 0.235])
    quality = fig.add_axes([0.101, 0.167, 0.348, 0.232])
    paired = fig.add_axes([0.636, 0.167, 0.300, 0.232])
    header(curve, "A    Validation loss by sampler")
    header(score, "B    Fresh test perplexity by seed")
    header(quality, "C    Blinded AI ratings by dimension")
    header(paired, "D    Rating differences and 95% intervals")
    categories = ["fit", "coherence", "readability", "nonrepetition"]
    for i, (arm, (name, color, marker)) in enumerate(ARMS.items()):
        x, ys = histories(source, arm, seeds)
        visible = x >= 400
        curve.plot(
            x[visible],
            ys[:, visible].mean(axis=0),
            label=name,
            marker=marker,
            lw=1.8,
            ms=4.8,
            markevery=(i, 3),
            c=color,
        )
        ppls = [read(source / f"{arm}-{s}/score.json")["test"]["perplexity"] for s in seeds]
        center = stats["arms"][arm]["test"]["perplexity"]["mean"]
        if not np.isclose(center, np.mean(ppls)):
            raise ValueError("summary failed seed check")
        score.scatter(ppls, i + np.array([-0.15, 0, 0.15]), c=color, marker=marker, s=45, alpha=0.8)
        score.plot([center, center], [i - 0.31, i + 0.31], c=INK, lw=1.4)
        score.annotate(
            f"{center:.2f}",
            (max(ppls), i),
            xytext=(9, -3),
            textcoords="offset points",
            color=INK,
            size=9,
        )
        values = review["arms"][arm]["criteria"]
        quality.bar(
            np.arange(4) + (i - 1) * 0.25, [values[k] for k in categories], width=0.21, color=color
        )
        if i > 0:
            r = review["contrasts"][f"full_minus_{arm}"]
            low, high = r["prompt_ci95"]
            y = i - 1
            paired.plot([low, high], [y, y], c=color, lw=3, solid_capstyle="round")
            paired.scatter(
                [r["mean"]], [y], s=60, marker=marker, c=color, edgecolors="white", zorder=4
            )
            paired.annotate(
                f"{r['mean']:+.2f}",
                (r["mean"], y),
                xytext=(0, 12),
                textcoords="offset points",
                ha="center",
                weight="bold",
                color=color,
                size=9,
            )
    fig.legend(
        *curve.get_legend_handles_labels(),
        frameon=False,
        loc="upper left",
        ncol=3,
        bbox_to_anchor=(0.045, 0.89),
        columnspacing=2.8,
        fontsize=10,
    )
    curve.xaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
    curve.set_xticks([400, 1000, 2000, 3000, 4000])
    curve.set_ylabel("Nats per target", size=9)
    curve.set_xlabel("Updates from step 400", size=9)
    curve.grid(axis="y")
    labels = [row[0] for row in ARMS.values()]
    score.set_yticks(range(3), labels)
    score.set_ylim(2.5, -0.5)
    score.set_xlabel("Perplexity   ·   lower is better", size=9)
    score.grid(axis="x")
    lo, hi = score.get_xlim()
    score.set_xlim(lo - (hi - lo) * 0.02, hi + (hi - lo) * 0.22)
    quality.set_xticks(np.arange(4), ["Prompt fit", "Coherence", "Readability", "No loops"])
    quality.set_ylim(0, 2)
    quality.set_ylabel("Mean score out of 2", size=9)
    quality.grid(axis="y")
    paired.axvline(0, c=MUTED, ls="--", lw=1)
    paired.set_yticks([0, 1], labels[1:])
    paired.set_ylim(1.5, -0.5)
    paired.set_xlabel("Shuffled minus alternative   ·   points out of 8", size=9)
    paired.margins(x=0.13)
    paired.grid(axis="x")
    fig.text(
        0.055,
        0.076,
        "A averages three seeds on a fixed 4,096-target validation prefix. B shows one point per seed and a black tick for each mean.",
        size=9,
        color=MUTED,
    )
    fig.text(
        0.055,
        0.051,
        "C and D use three blinded AI reviews per item. Intervals resample 12 prompts with the seeds and reviewers held together.",
        size=9,
        color=MUTED,
    )
    dest.mkdir(exist_ok=True, parents=True)
    svg = dest / "sampling.svg"
    fig.savefig(svg, metadata={"Date": None})
    svg.write_text("\n".join(line.rstrip() for line in svg.read_text().splitlines()) + "\n")
    fig.savefig(dest / "sampling.png", dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--input-dir", type=Path, default=Path("reports/raw/sampling"))
    p.add_argument("--output-dir", type=Path, default=Path("reports/figures"))
    a = p.parse_args()
    plot(a.input_dir, a.output_dir)
