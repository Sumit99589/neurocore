"""Optional independent sampler check for locally trained, trusted Micro snapshots."""

import argparse
import json
from hashlib import sha256
from pathlib import Path

import torch

from neurocore.config import Config
from neurocore.data.pipeline import restore_corpus


def audit(folder):
    evidence = []
    for selected in json.loads((folder / "selection.json").read_text())["selections"]:
        seed = selected["seed"]
        run = Path("runs") / f"micro-{seed}"
        cfg = Config.model_validate_json((run / "config.json").read_text())
        if cfg.train.accumulation != 1 or cfg.seed != seed:
            raise ValueError("unexpected run configuration")
        data = restore_corpus(run, cfg, "validation").tokens("train")
        checkpoint = run / f"step-{selected['step']:06d}"
        state = torch.load(checkpoint / "resume.pt", weights_only=True, map_location="cpu")
        generator = torch.Generator().manual_seed(seed)
        content = sha256()
        covered = set()
        for _ in range(selected["step"]):
            starts = torch.randint(
                len(data) - cfg.model.context, (cfg.train.batch_size,), generator=generator
            )
            for start in starts.tolist():
                end = start + cfg.model.context
                covered.update(range(start, end))
                window = data[start : end + 1].astype("<u4")
                content.update((window[:-1] * cfg.model.vocab_size + window[1:]).astype("<u4"))
        if not torch.equal(generator.get_state(), state["random"][0]["sampler"]):
            raise ValueError("replayed sampler state differs from checkpoint")
        for split in ("validation", "test"):
            scores = json.loads((folder / f"seed-{seed}" / f"{split}.json").read_text())
            if scores["matched_bigram"]["sampled_pairs_sha256"] != content.hexdigest():
                raise ValueError("sampled bigram pair sequence differs from replay")
        evidence.append(
            dict(
                seed=seed,
                step=selected["step"],
                checkpoint_sampler_state_match=True,
                sampled_pairs_sha256=content.hexdigest(),
                unique_transition_positions=len(covered),
            )
        )
    (folder / "sampler_audit.json").write_text(json.dumps(evidence, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-dir", type=Path, default=Path("artifacts/micro"))
    torch.set_num_threads(1)
    audit(parser.parse_args().input_dir)
