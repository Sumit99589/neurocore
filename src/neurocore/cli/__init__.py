"""Terminal interface. Import heavyweight optional dependencies only for their subcommands."""

import argparse
import json

from neurocore.config import load_config


def show(value):
    print(json.dumps(value, indent=2, ensure_ascii=False, default=str))


def settings(parser):
    parser.add_argument("--config", default="configs/smoke.yaml")
    parser.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")


def parser():
    root = argparse.ArgumentParser(prog="neurocore")
    commands = root.add_subparsers(dest="command", required=True)
    commands.add_parser("doctor")
    for name, sub in [("data", "prepare"), ("tokenizer", "train")]:
        item = commands.add_parser(name).add_subparsers(required=True).add_parser(sub)
        settings(item)
        if name == "tokenizer":
            item.add_argument("--text", default="Once upon a time")
    settings(commands.add_parser("inspect"))
    train = commands.add_parser("train")
    settings(train)
    train.add_argument("--resume")
    train.add_argument("--stop-after", type=int)
    for name in ("generate", "evaluate"):
        cmd = commands.add_parser(name)
        cmd.add_argument("--checkpoint", default="runs/smoke/best")
        cmd.add_argument("--device", default="auto", choices=["cpu", "cuda", "mps", "auto"])
        cmd.add_argument("--max-new-tokens", type=int, default=48)
        if name == "evaluate":
            cmd.add_argument("--split", choices=["validation", "test"], default="validation")
        else:
            cmd.add_argument("--prompt", default="Once upon a time")
            cmd.add_argument("--temperature", type=float, default=0.8)
            cmd.add_argument("--top-k", type=int, default=0)
            cmd.add_argument("--top-p", type=float, default=1.0)
            cmd.add_argument("--repetition-penalty", type=float, default=1.0)
            cmd.add_argument("--seed", type=int, default=42)
            cmd.add_argument("--stop-tokens", type=int, nargs="*")
            cmd.add_argument("--use-cache", action="store_true")
    bench = commands.add_parser("benchmark")
    settings(bench)
    bench.add_argument("--repeats", type=int, default=10)
    study = commands.add_parser("ablate")
    study.add_argument("--spec", default="experiments/ablation.yaml")
    study.add_argument("--root", default="runs")
    study.add_argument("--output", default="artifacts/ablation.json")
    serve = commands.add_parser("serve")
    serve.add_argument("--host", default="127.0.0.1")
    serve.add_argument("--port", type=int, default=8787)
    serve.add_argument("--root", default="runs")
    serve.add_argument("--device", choices=["auto", "cpu", "cuda", "mps"], default="cpu")
    return root


def main():
    args = parser().parse_args()
    if args.command == "doctor":
        import platform

        import psutil
        import torch

        return show(
            dict(
                python=platform.python_version(),
                torch=torch.__version__,
                cuda=torch.cuda.is_available(),
                mps=torch.backends.mps.is_available(),
                cpu_threads=psutil.cpu_count(),
                host_memory=psutil.virtual_memory().total,
            )
        )
    import torch

    torch.set_num_threads(2)
    if args.command == "serve":
        import uvicorn

        from neurocore.api import create_app

        return uvicorn.run(
            create_app(root=args.root, device=args.device), host=args.host, port=args.port
        )
    if args.command in ("generate", "evaluate"):
        from neurocore.training.runtime import device_for

        device = device_for(args.device)
        if args.command == "evaluate":
            from neurocore.evaluation import evaluate

            return show(
                evaluate(
                    args.checkpoint,
                    split=args.split,
                    device=str(device),
                    max_new_tokens=args.max_new_tokens,
                )
            )
        from neurocore.generation import stream
        from neurocore.training import load_checkpoint

        model, tokenizer = load_checkpoint(args.checkpoint, device)
        print(args.prompt, end="", flush=True)
        for event in stream(
            model,
            tokenizer,
            args.prompt,
            temperature=args.temperature,
            top_k=args.top_k,
            top_p=args.top_p,
            seed=args.seed,
            max_new_tokens=args.max_new_tokens,
            repetition_penalty=args.repetition_penalty,
            stop_tokens=args.stop_tokens,
            use_cache=args.use_cache,
        ):
            print(event["text"], end="", flush=True)
        print()
        return
    if args.command == "ablate":
        from neurocore.experiments import study

        return show(study(args.spec, args.root, args.output))
    if args.command == "benchmark":
        from neurocore.experiments.benchmark import run_benchmark

        return show(run_benchmark(load_config(args.config, args.set), args.repeats))
    if args.command == "train":
        from neurocore.training import train

        if args.resume and args.set:
            raise ValueError("resume uses saved settings")
        cfg = None if args.resume else load_config(args.config, args.set)
        return show(dict(run=train(cfg, resume=args.resume, stop_after=args.stop_after)))
    cfg = load_config(args.config, args.set)
    if args.command == "inspect":
        from neurocore.models import inspect_model

        return show(inspect_model(cfg.model))
    if args.command in ("tokenizer", "data"):
        from neurocore.data import prepare

        corpus = prepare(cfg.data, cfg.model.vocab_size, cfg.seed)
        if args.command == "tokenizer":
            return show(
                dict(path=corpus.path / "tokenizer.json", **corpus.tokenizer.inspect(args.text))
            )
        return show(dict(path=corpus.path, metadata=corpus.metadata))
