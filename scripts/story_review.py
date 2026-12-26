"""Turn verified, unmasked evidence into a reader-friendly prompt-by-prompt audit."""

import argparse
import html
import json
from pathlib import Path
from statistics import mean

from blind_sampling import unmask

from neurocore.evaluation.blind import CRITERIA


def read(path):
    return json.loads(path.read_text())


def escape(value):
    return html.escape(value, quote=False).replace("|", "&#124;").replace("\n", "<br>")


def render(src):
    summary = unmask(src)
    if summary != read(src / "review.json"):
        raise ValueError("replay disagrees with frozen scores")
    labels = {"full": "Shuffled", "aligned": "Aligned draws", "random": "Random starts"}
    folder = src / "blind"
    mapping = read(folder / "mapping.json")["packets"]
    samples = read(src / "samples.json")
    by_sample = [[] for _ in samples]
    for i in range(1, summary["raters"] + 1):
        key = mapping[str(i)]["mapping"]
        for r in read(folder / f"ratings-{i}.json")["ratings"]:
            by_sample[key[r["id"]]].append(r)

    def total(r):
        return sum(r[k] for k in CRITERIA)

    lines = [
        "# Story review • unmasked evidence",
        "",
        "This page reveals model identities. For a new blinded assessment use only the separate rating form.",
        "",
        "Each section shows all nine responses to one prompt. The three AI reviewers saw them in separate random orders. The displayed order groups responses by training seed. Scores run from 0 to 2 for each dimension. The cutoff flag records a reviewer’s judgment of an unfinished ending. The stop condition comes from generation. Text is reproduced without correcting spelling or grammar.",
        "",
        "[Study](SAMPLING.md) · [Rating rubric](../docs/blind-rubric.md) · [All generated IDs](raw/sampling/samples.json)",
        "",
    ]
    prompts = read(Path("experiments/blind_prompts.json"))
    for n, p in enumerate(prompts, 1):
        ix = [i for i, s in enumerate(samples) if s["prompt_id"] == p["id"]]
        lines.extend(
            [
                f"## {n}. {escape(p['prompt'])}",
                "",
                p["criterion"],
                "",
                "| Method | Seed | Mean / 8 | Review 1 | Review 2 | Review 3 |",
                "| --- | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        for i in ix:
            s = samples[i]
            scores = [total(r) for r in by_sample[i]]
            lines.append(
                f"| {labels[s['arm']]} | {s['seed']} | {mean(scores):.2f} | "
                + " | ".join(map(str, scores))
                + " |"
            )
        lines.extend(
            [
                "",
                "<details>",
                "<summary>Read all nine continuations and the 27 judgments</summary>",
                "",
            ]
        )
        for i in ix:
            s = samples[i]
            stop = "EOS" if s["eos"] else "64-ID cap"
            lines.extend(
                [
                    f"### {labels[s['arm']]} · seed {s['seed']} · {stop} · item index {i}",
                    "",
                    "<blockquote>" + escape(s["continuation"]) + "</blockquote>",
                    "",
                    "| Review | Fit | Coherence | Readability | No loops | Cutoff | Reason |",
                    "| --- | ---: | ---: | ---: | ---: | --- | --- |",
                ]
            )
            for reviewer, r in enumerate(by_sample[i], 1):
                flag = "Yes" if r["cutoff"] else "No"
                values = " | ".join(str(r[k]) for k in CRITERIA)
                lines.append(f"| {reviewer} | {values} | {flag} | {escape(r['note'])} |")
            lines.append("")
        lines.extend(["</details>", ""])
    return "\n".join(lines)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--evidence", type=Path, default=Path("reports/raw/sampling"))
    p.add_argument("--out", type=Path, default=Path("reports/STORY_REVIEW.md"))
    args = p.parse_args()
    args.out.write_text(render(args.evidence), encoding="utf-8")
