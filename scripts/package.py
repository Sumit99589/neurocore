"""Release committed sources as a ZIP and as an offline, script-free research page."""

import argparse
import base64
import hashlib
import io
import json
import subprocess
import zipfile
from pathlib import Path
from statistics import mean
from string import Template


def sampling_values(archive):
    """Derive all public values from the exact source archive embedded on the page."""
    root = "neurocore/reports/raw/sampling/"

    def read(name):
        return json.loads(archive.read(root + name))

    nominal = read("selection.json")
    plan = nominal["protocol"]
    stats = read("summary.json")
    review = read("review.json")
    controls = read("coverage.json")
    fresh = read("holdout.json")
    if not (
        fresh["sha256"] == nominal["test_sha256"]
        and fresh["tokens"] == stats["tokens"] + 1
        and controls["identical_lr_schedules"]
        and review["ratings"] == 324
    ):
        raise ValueError("inconsistent sampling evidence")
    colors = {"full": "#007868", "aligned": "#ad591c", "random": "#365f9e"}
    names = {"full": "Shuffled", "aligned": "Aligned draws", "random": "Random starts"}
    metrics, quality, traces, legend = [], [], {}, []
    by_seed = []
    for arm in plan["arms"]:
        label = names[arm]
        rows = [v for v in controls["runs"] if v["arm"] == arm]
        if len(rows) != 3 or any(r["targets"] != plan["training_targets"] for r in rows):
            raise ValueError("unmatched exposure")
        rates = mean(row["coverage_fraction"] for row in rows)
        histories = []
        results = []
        for seed in plan["seeds"]:
            folder = f"{arm}-{seed}/"
            results.append(read(folder + "score.json")["test"])
            rows = [
                json.loads(s) for s in archive.read(root + folder + "metrics.jsonl").splitlines()
            ]
            if (
                rows[-1]["step"] != plan["endpoint"]
                or rows[-1]["tokens"] != plan["training_targets"]
            ):
                raise ValueError("unmatched schedule")
            histories.append(
                {r["step"]: r["val_loss"] for r in rows if "val_loss" in r and r["step"] >= 400}
            )
        traces[arm] = {i: mean(h[i] for h in histories) for i in histories[0]}
        legend.append(f'<span><i style="background:{colors[arm]}"></i>{label}</span>')
        score = stats["arms"][arm]["test"]
        ppl = score["perplexity"]
        if abs(ppl["mean"] - mean(r["perplexity"] for r in results)) > 1e-8:
            raise ValueError("aggregate mismatch")
        metrics.append(
            f'<tr><th scope="row">{label}</th><td>{rates:.1%}</td>'
            f"<td>{score['loss']['mean']:.4f}</td><td><b>{ppl['mean']:.2f}</b> ± {ppl['sd']:.2f}</td>"
            f"<td>{score['bits_per_byte']['mean']:.3f}</td></tr>"
        )
        cells = "".join(f"<td>{v['perplexity']:.3f}</td>" for v in results)
        by_seed.append(f'<tr><th scope="row">{label}</th>{cells}</tr>')
        r = review["arms"][arm]
        cells = "".join(
            f"<td>{r['criteria'][key]:.2f}</td>"
            for key in ["fit", "coherence", "readability", "nonrepetition"]
        )
        quality.append(
            f'<tr><th scope="row">{label}</th>{cells}<td><b>{r["total"]:.2f}</b></td></tr>'
        )
    ymin = min(min(x.values()) for x in traces.values()) - 0.035
    ymax = max(max(x.values()) for x in traces.values()) + 0.035

    def y(value):
        return 12 + 143 * (ymax - value) / (ymax - ymin)

    chart = []
    for i in range(4):
        v = ymin + (ymax - ymin) * i / 3
        chart.append(
            f'<path d="M45 {y(v):.2f}H412" stroke="#d6e1dc" stroke-dasharray="4 3"/>'
            f'<text x="35" y="{y(v) + 4:.2f}" text-anchor="end">{v:.2f}</text>'
        )
    for arm in reversed(names):
        points = " ".join(
            f"{45 + 367 * (i - 400) / (plan['endpoint'] - 400):.2f},{y(v):.2f}"
            for i, v in traces[arm].items()
        )
        chart.append(
            f'<polyline points="{points}" fill="none" stroke="{colors[arm]}" stroke-width="2.6" stroke-linejoin="round"/>'
            f'<circle cx="412" cy="{y(traces[arm][plan["endpoint"]]):.2f}" r="3.3" fill="{colors[arm]}"/>'
        )

    def gap(alternative):
        a, b = [stats["arms"][k]["test"]["perplexity"]["mean"] for k in ("full", alternative)]
        return f"{abs(a / b - 1):.1%} {'lower' if a < b else 'higher'}"

    def effect(data, key):
        lo, hi = data[key]
        v = data["delta" if key == "ci95" else "mean"]
        return f"{v:+.3f} &nbsp; [{lo:+.3f}, {hi:+.3f}]"

    qa = review["contrasts"]["full_minus_aligned"]
    return dict(
        chart="".join(chart),
        legend="".join(legend),
        metrics="".join(metrics),
        quality="".join(quality),
        by_seed="".join(by_seed),
        random_loss=effect(stats["contrasts"]["full_minus_random"], "ci95"),
        random_rating=effect(review["contrasts"]["full_minus_random"], "prompt_ci95"),
        gap_a=gap("aligned"),
        gap_r=gap("random"),
        targets=f"{stats['tokens']:,}",
        bigram=f"{stats['controls']['bigram']['perplexity']:.2f}",
        loss_effect=effect(stats["contrasts"]["full_minus_aligned"], "ci95"),
        review_effect=effect(qa, "prompt_ci95"),
        wins=qa["wins"],
        losses=qa["losses"],
        ties=qa["ties"],
        repeats=f"{mean(x['exact'] for x in review['agreement'].values()):.1%}",
    )


def release(destination):
    destination.mkdir(exist_ok=True, parents=True)
    payload = subprocess.check_output(
        ["git", "archive", "--format=zip", "--prefix=neurocore/", "HEAD"]
    )
    with zipfile.ZipFile(io.BytesIO(payload)) as z:
        if z.testzip():
            raise ValueError("ZIP failed CRC verification")
        names = [n for n in z.namelist() if not n.endswith("/")]
        values = sampling_values(z)
        template = Template(z.read("neurocore/scripts/download.html.in").decode())
    doc = template.substitute(
        size=f"{len(payload) / 2**20:.2f}",
        count=len(names),
        digest=hashlib.sha256(payload).hexdigest(),
        data=base64.b64encode(payload).decode(),
        rev=subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], text=True).strip(),
        **values,
    )
    (destination / "NeuroCore.zip").write_bytes(payload)
    (destination / "NeuroCore.html").write_text(doc, encoding="utf-8")
    print(len(names), "files", len(payload), "bytes", hashlib.sha256(payload).hexdigest())


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=Path("dist"))
    release(parser.parse_args().out)
