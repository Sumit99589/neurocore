"""Rebuild the full-pass figure from the archived scores and per-step logs."""

import argparse
import json
from pathlib import Path

import numpy as np
from matplotlib import pyplot as plt
from matplotlib.ticker import StrMethodFormatter
from plots import BLUE, GOLD, INK, MUTED, TEAL, canvas, read

NAMES = {
    "previous": "Micro · 500 updates",
    "bigram": "Bigram · α = 0.1",
    "tuned_bigram": "Bigram · tuned α",
    "discount_bigram": "Bigram · discount",
    "micro": "Micro · one pass",
    "ensemble": "Micro · mixture",
}
COLORS = dict(
    previous=MUTED, bigram=GOLD, tuned_bigram=GOLD, discount_bigram=GOLD, micro=TEAL, ensemble=BLUE
)


def title(ax, name):
    ax.set_title(name, loc="left", weight="bold", fontsize=11, pad=14)
    ax.tick_params(axis="both", labelsize=9, colors=MUTED, pad=6)


def score_rows(ax, test):
    names = list(NAMES)
    ppl = [test[k]["perplexity"] for k in names]
    values = [v["mean"] if isinstance(v, dict) else v for v in ppl]
    bars = ax.barh(names, values, height=0.56, color=[COLORS[k] for k in names])
    ax.set_yticks(np.arange(len(names)), [NAMES[k] for k in names])
    ax.invert_yaxis()
    ax.bar_label(bars, fmt="%.2f", padding=5, color=INK, size=9)
    ax.set_xlim(0, max(values) * 1.19)
    ax.set_xlabel("Perplexity   ·   lower is better", fontsize=9)
    ax.grid(axis="x")


def intervals(ax, test):
    rows = test["micro_minus_control_nats"]
    names = [k for k in NAMES if k in rows]
    ax.axvline(0, color=MUTED, lw=1, ls="--")
    for y, name in enumerate(names):
        r = rows[name]
        lo, hi = r["ci95"]
        ax.plot([lo, hi], [y, y], color=COLORS[name], lw=3, solid_capstyle="round")
        ax.scatter(r["delta"], y, color=COLORS[name], s=40, edgecolor="white", zorder=3)
        ax.annotate(
            f"{r['delta']:+.3f}",
            (hi, y),
            xytext=(8, -3),
            textcoords="offset points",
            fontsize=9,
            color=INK,
        )
    ax.set_yticks(range(len(names)), [NAMES[k] for k in names])
    ax.set_ylim(len(names) - 0.45, -0.55)
    left, right = ax.get_xlim()
    ax.set_xlim(left, right + (right - left) * 0.23)
    ax.set_xlabel("Micro minus comparator   ·   nats per target", fontsize=9)
    ax.grid(axis="x")


def plot(source, dest):
    summary = read(source / "summary.json")
    test = summary["test"]
    frozen = read(source / "selection.json")
    curves = []
    for entry in frozen["selections"]:
        folder = source / f"seed-{entry['seed']}"
        history = [json.loads(s) for s in (folder / "metrics.jsonl").read_text().splitlines()]
        rows = [r for r in history if "val_loss" in r]
        steps = [r["step"] for r in rows]
        if (curves and curves[0][0] != steps) or steps[-1] != entry["step"]:
            raise ValueError("inconsistent validation histories")
        curves.append((steps, [r["val_loss"] for r in rows]))
    fig = canvas(
        "Micro after one pass through TinyStories",
        f"4,500 training stories   /   {entry['training_targets']:,} targets per run"
        f"   /   seeds 42, 43, 44   /   {test['tokens']:,} fresh test targets",
        8.25,
    )
    val = fig.add_axes([0.105, 0.562, 0.33, 0.245])
    comparison = fig.add_axes([0.641, 0.562, 0.297, 0.245])
    context = fig.add_axes([0.105, 0.172, 0.33, 0.232])
    delta = fig.add_axes([0.641, 0.172, 0.297, 0.232])
    title(val, "A    Validation loss during training")
    title(comparison, "B    Fresh test set   ·   500 stories")
    title(context, "C    Validation with shorter windows")
    title(delta, "D    Paired differences   ·   95% intervals")
    values = np.array([v for _, v in curves])
    avg = values.mean(axis=0)
    val.fill_between(steps, values.min(axis=0), values.max(axis=0), color=TEAL, alpha=0.2)
    val.plot(steps, avg, "o-", color=TEAL, lw=1.8, ms=4)
    val.set_xticks([0, 1000, 2000, 3000, 4000])
    val.xaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
    val.set_ylabel("Nats per target", fontsize=9)
    val.set_xlabel("AdamW updates", fontsize=9)
    val.annotate(
        f"{avg[-1]:.3f}",
        (steps[-1], avg[-1]),
        xytext=(-4, 12),
        ha="right",
        textcoords="offset points",
        weight="bold",
        color=TEAL,
    )
    val.grid(axis="y")
    score_rows(comparison, test)
    resets = summary["validation"]["context_sensitivity"]
    labels = list(resets)
    heights = [s["perplexity"]["mean"] for s in resets.values()]
    yerr = [s["perplexity"]["sd"] for s in resets.values()]
    context.bar(
        labels,
        heights,
        color=[BLUE] * (len(labels) - 1) + [TEAL],
        width=0.54,
        yerr=yerr,
        error_kw={"ecolor": INK, "capsize": 3, "lw": 1},
    )
    for i, (y, err) in enumerate(zip(heights, yerr, strict=True)):
        context.text(i, y + err + max(heights) * 0.035, f"{y:.2f}", ha="center", fontsize=9)
    context.set_ylim(0, max(heights) * 1.2)
    context.set_ylabel("Perplexity", fontsize=9)
    context.set_xlabel("Reset interval in tokens   ·   fixed weights", fontsize=9)
    context.grid(axis="y")
    intervals(delta, test)
    fig.text(
        0.055,
        0.068,
        "A uses a fixed 4,096-target prefix. C uses all validation targets and shows mean ± sample SD. B reports arithmetic means",
        color=MUTED,
        size=9,
    )
    fig.text(
        0.055,
        0.045,
        "for single models and a probability mixture for the ensemble. D resamples 50 blocks of ten stories. Negative values favor Micro.",
        color=MUTED,
        size=9,
    )
    dest.mkdir(exist_ok=True, parents=True)
    svg = dest / "full.svg"
    fig.savefig(svg, metadata={"Date": None})
    svg.write_text("\n".join(line.rstrip() for line in svg.read_text().splitlines()) + "\n")
    fig.savefig(dest / "full.png", dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-dir", type=Path, default=Path("reports/raw/full"))
    parser.add_argument("--output-dir", type=Path, default=Path("reports/figures"))
    args = parser.parse_args()
    plot(args.input_dir, args.output_dir)
