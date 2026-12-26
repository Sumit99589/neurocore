"""Rebuild deterministic vector figures from NeuroCore's archived measurements."""

import argparse
import json
from pathlib import Path
from statistics import mean

import matplotlib as mpl
import numpy as np
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator

INK = "#172F3C"
MUTED = "#506977"
GRID = "#D9E4E6"
TEAL = "#00796E"
BLUE = "#43679E"
GOLD = "#B25F16"

mpl.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "text.color": INK,
        "axes.labelcolor": INK,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.spines.left": False,
        "axes.edgecolor": GRID,
        "axes.axisbelow": True,
        "grid.color": GRID,
        "grid.linewidth": 0.7,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "xtick.major.size": 0,
        "ytick.major.size": 0,
        "axes.labelpad": 9,
        "svg.hashsalt": "neurocore",
    }
)


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def canvas(title, subtitle, height):
    fig = plt.figure(figsize=(11.4, height))
    fig.text(0.055, 1 - 0.48 / height, title, size=19, weight="bold")
    fig.text(0.055, 1 - 0.79 / height, subtitle, color=MUTED)
    fig.add_artist(Line2D([0.055, 0.945], [1 - 0.99 / height] * 2, color=GRID, lw=1))
    return fig


def training(source):
    fig = canvas(
        "Loss and throughput during training",
        "Each column follows a separate run. Token losses depend on the corpus and vocabulary.",
        7.7,
    )
    axes = fig.subplots(2, 2, sharex="col", sharey="row", gridspec_kw={"height_ratios": [1.25, 1]})
    fig.subplots_adjust(left=0.095, right=0.94, top=0.735, bottom=0.14, wspace=0.12, hspace=0.34)
    for column, (name, label) in enumerate(
        [("smoke", "Synthetic fixture"), ("stories-probe", "TinyStories subset")]
    ):
        folder = source / name
        rows = [json.loads(line) for line in (folder / "metrics.jsonl").read_text().splitlines()]
        train = [r for r in rows if "train_loss" in r]
        val = [r for r in rows if "val_loss" in r]
        loss, speed = axes[:, column]
        if (folder / "dataset.json").exists():
            data = read(folder / "dataset.json")
            n = data["splits"]["train"]["documents"]
            vocabulary = data["vocab_size"]
            label += f"   ·   {n:,} train docs   ·   V = {vocabulary:,}"
        loss.set_title(label, loc="left", fontsize=11, weight="bold", pad=14)
        steps = [row["step"] for row in train]
        loss.plot(
            steps, [r["train_loss"] for r in train], color=BLUE, lw=1.4, label="Training batch"
        )
        loss.plot(
            [r["step"] for r in val],
            [r["val_loss"] for r in val],
            color=TEAL,
            lw=1.8,
            marker="o",
            mec="white",
            ms=6,
            label="Validation",
        )
        loss.set_ylim(bottom=0)
        loss.set_xlim(-0.015 * steps[-1], steps[-1] * 1.015)
        loss.xaxis.set_major_locator(MaxNLocator(nbins=5, integer=True))
        speed.plot(
            steps, [r["tokens_per_sec"] / 1000 for r in train], color=BLUE, lw=1.1, alpha=0.85
        )
        rate = train[-1]["tokens"] / sum(r["step_seconds"] for r in train)
        speed.axhline(rate / 1000, color=TEAL, lw=1.6, ls="--")
        speed.set_title(
            f"Overall throughput   {rate:,.0f} tokens/s", loc="left", size=10, color=TEAL
        )
        speed.set_ylim(bottom=0)
        speed.set_xlabel("Optimizer update")
        for axis in (loss, speed):
            axis.grid(axis="y")
            axis.yaxis.set_major_locator(MaxNLocator(nbins=5))
    axes[0, 0].set_ylabel("Cross-entropy (nats/token)")
    axes[1, 0].set_ylabel("Throughput (10³ tokens/s)")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="center", bbox_to_anchor=(0.5, 0.826), ncol=2, frameon=False)
    fig.text(
        0.055,
        0.032,
        "Throughput includes every update. Dashed lines show total tokens divided by summed update time.",
        color=MUTED,
        size=9,
    )
    return fig


def table_axis(fig, labels, headings):
    """Align the numeric summary with the plotted data rows."""
    axis = fig.add_axes([0.24, 0.18, 0.48, 0.57])
    axis.set_ylim(len(labels) - 0.5, -0.5)
    axis.set_yticks(range(len(labels)), labels)
    axis.tick_params(axis="y", pad=12, colors=INK)
    axis.grid(axis="x")
    for y in range(len(labels) - 1):
        axis.axhline(y + 0.5, xmin=-0.36, xmax=1.45, clip_on=False, color=GRID, lw=0.6)
    for x, label in zip((1.22, 1.45), headings, strict=True):
        axis.text(x, 1.04, label, ha="right", transform=axis.transAxes, color=MUTED, size=9)
    return axis


def summary(axis, row, left, right):
    for x, value in [(1.22, left), (1.45, right)]:
        axis.text(
            x,
            row,
            value,
            ha="right",
            va="center",
            transform=axis.get_yaxis_transform(),
            fontfamily="DejaVu Sans Mono",
            fontsize=10,
        )


def ablation(source):
    labels = {
        "rope": "RoPE",
        "rms": "RMSNorm",
        "swiglu": "SwiGLU",
        "gqa": "Grouped queries",
        "sdpa": "SDPA",
        "depth": "Three layers",
        "context": "32-token context",
        "vocab": "320-token vocabulary",
        "fp16": "FP16",
        "bf16": "BF16",
    }
    cases = {}
    pending = set()
    for r in read(source / "ablation.json"):
        if r["status"] == "completed":
            cases.setdefault(r["case"], {})[r["seed"]] = r
        else:
            pending.add(r["case"])
    reference = cases.pop("reference")
    seeds = sorted(reference)
    rows = list(cases.values())
    if any(sorted(row) != seeds for row in rows) or len(seeds) != 3:
        raise ValueError("paired figure requires three matching completed seeds per case")
    if any(
        r["train_tokens"] != reference[s]["train_tokens"]
        or r["documents"] != reference[s]["documents"]
        for row in rows
        for s, r in row.items()
    ):
        raise ValueError("mismatched token budgets or document splits")
    base = np.array([reference[s]["bits_per_byte"] for s in seeds])
    ref = reference[seeds[0]]
    fig = canvas(
        "Paired changes in validation bits per byte",
        f"Reference mean {base.mean():.4f} BPB   ·   {ref['parameters']:,} parameters   ·   {ref['train_tokens']:,} training tokens per run",
        7.0,
    )
    axis = table_axis(fig, [labels.get(k, k) for k in cases], ["Mean BPB", "Parameters"])
    axis.axvline(0, lw=1.3, color=INK)
    for i, row in enumerate(rows):
        values = np.array([row[s]["bits_per_byte"] for s in seeds])
        delta = values - base
        axis.hlines(i, min(delta), max(delta), color=MUTED, lw=1.2)
        for j, (color, marker) in enumerate(zip([TEAL, BLUE, GOLD], ["o", "s", "^"], strict=True)):
            axis.scatter(
                delta[j],
                i + (j - 1) * 0.18,
                s=44,
                color=color,
                marker=marker,
                label=f"Seed {seeds[j]}" if not i else None,
                edgecolor="white",
                lw=0.7,
                zorder=4,
            )
        summary(axis, i, f"{mean(values):.4f}", f"{row[seeds[0]]['parameters']:,}")
    axis.set_xlabel("Variant − reference (bits/byte)     ·     Lower is better")
    axis.xaxis.set_major_locator(MaxNLocator(nbins=7))
    fig.legend(
        loc="center left",
        bbox_to_anchor=(0.047, 0.813),
        ncol=3,
        frameon=False,
        handletextpad=0.4,
        columnspacing=1.2,
    )
    note = "Lines span observed seed differences. Each marker uses its matching reference seed."
    if pending:
        note += " Pending runs include " + ", ".join(sorted(x.upper() for x in pending)) + "."
    fig.text(0.055, 0.045, note, color=MUTED, size=9)
    return fig


def benchmark(source):
    results = read(source / "benchmark.json")
    hw = results["hardware"]
    labels = {
        "attention_reference": "Reference attention",
        "attention_sdpa": "SDPA",
        "forward_backward": "Forward + backward",
        "decode_uncached": "Uncached decoding",
        "decode_cached": "KV-cached decoding",
    }
    threads = "thread" if hw["threads"] == 1 else "threads"
    fig = canvas(
        "Microbenchmark latency",
        f"{hw['device'].upper()}   ·   {hw['threads']} CPU {threads}   ·   {results['repeats']} timed trials after {results['warmup']} warmups   ·   FP32",
        6,
    )
    axis = table_axis(fig, list(labels.values()), ["Median (ms)", "MAD (ms)"])
    axis.set_xscale("log")
    for i, key in enumerate(labels):
        result = results["cases"][key]
        samples = np.array(result["samples_ms"])
        middle = result["median_ms"]
        axis.hlines(i, samples.min(), samples.max(), lw=1.5, color=GRID)
        axis.scatter(
            samples,
            i + np.linspace(-0.17, 0.17, len(samples)),
            s=21,
            color=TEAL,
            alpha=0.72,
            zorder=3,
        )
        axis.scatter(middle, i, s=60, marker="D", color=INK, edgecolor="white", zorder=4)
        summary(axis, i, f"{middle:.3f}", f"{result['mad_ms']:.3f}")
    ticks = [m * 10.0**p for p in range(-5, 8) for m in [1, 2, 5]]
    ticks = [t for t in ticks if axis.get_xlim()[0] <= t <= axis.get_xlim()[1]]
    axis.set_xticks(ticks, [f"{v:g}" for v in ticks])
    axis.minorticks_off()
    axis.set_xlabel("Time per trial (ms, log scale)")
    fig.text(
        0.055,
        0.80,
        "Circles show trials. Diamonds mark medians. MAD is the median absolute deviation.",
        color=MUTED,
        size=9,
    )
    tokens = results["cases"]["attention_reference"]["tokens_per_trial"]
    fig.text(
        0.055,
        0.035,
        f"Attention and forward + backward use {tokens:,} tokens. Decoding predicts {results['decode_predictions']} tokens from a {results['decode_prompt_tokens']}-token prompt.",
        size=9,
        color=MUTED,
    )
    return fig


def main():
    charts = {"training": training, "ablation": ablation, "benchmark": benchmark}
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, default=Path("reports/raw"))
    parser.add_argument("--output-dir", type=Path, default=Path("reports/figures"))
    parser.add_argument("--only", choices=charts)
    args = parser.parse_args()
    args.output_dir.mkdir(exist_ok=True, parents=True)
    for name, chart in charts.items():
        if args.only is None or name == args.only:
            fig = chart(args.input_dir)
            fig.savefig(args.output_dir / f"{name}.svg", metadata={"Date": None})
            plt.close(fig)


if __name__ == "__main__":
    main()
