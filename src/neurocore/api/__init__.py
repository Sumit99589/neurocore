"""Read-only local Studio API. Never load optimizer state or user-supplied files."""

import json
import re
from functools import lru_cache
from pathlib import Path
from threading import Lock
from typing import Annotated

import psutil
import torch
from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import Field

from neurocore.config import Config, ModelConfig, Schema, load_config
from neurocore.data import prepare
from neurocore.generation import stream
from neurocore.models import inspect_model
from neurocore.tokenizer import load_tokenizer
from neurocore.training import load_checkpoint
from neurocore.training.checkpoint import resolve
from neurocore.training.runtime import device_for, hardware, records

Name = Annotated[str, Field(pattern=r"^[a-zA-Z0-9][a-zA-Z0-9_.-]{0,63}$")]
Prompt = Annotated[str, Field(max_length=512)]


class TokenRequest(Schema):
    run: Name | None = None
    text: str = Field(max_length=2048)


class Selection(Schema):
    run: Name
    checkpoint: str = Field(default="best", pattern=r"^(best|step-[0-9]{6,10})$")
    prompt: Prompt = ""


class AttentionRequest(Selection):
    layer: int = Field(default=0, ge=0)
    head: int = Field(default=0, ge=0)


class GenerationRequest(Selection):
    stream: bool = False
    seed: int = Field(default=42, ge=0, lt=2**32)
    max_new_tokens: int = Field(default=48, ge=1, le=128)
    temperature: float = Field(default=0.8, ge=0, le=3)
    top_k: int = Field(default=0, ge=0, le=65536)
    top_p: float = Field(default=1, gt=0, le=1)
    repetition_penalty: float = Field(default=1, ge=1, le=3)
    stop_tokens: list[int] = Field(default_factory=list, max_length=16)
    use_cache: bool = True


def read(path, default=None):
    return json.loads(path.read_text()) if path.is_file() else default


@lru_cache(maxsize=32)
def inspection(c):
    if c.layers > 48 or c.dim > 4096 or c.hidden > 16384 or c.context > 8192:
        raise HTTPException(422, "local limits: 48 layers, width 4096, FFN 16384, context 8192")
    return inspect_model(c)


def summary(path, archived):
    config = Config.model_validate_json((path / "config.json").read_text())
    status = read(path / "status.json", {"status": "initializing"})
    if status["status"] == "running" and not psutil.pid_exists(status["pid"]):
        status["status"] = "interrupted"
    checkpoints = sorted(
        (
            p.name
            for p in path.glob("step-*")
            if (p / "model.safetensors").is_file() and re.fullmatch(r"step-[0-9]{6,10}", p.name)
        ),
        reverse=True,
    )
    if read(path / "best.json", {}).get("checkpoint") in checkpoints:
        checkpoints.insert(0, "best")
    rows = records(path / "metrics.jsonl")
    return dict(
        name=path.name,
        config=config.model_dump(),
        inspection=inspection(config.model),
        latest=rows[-1] if rows else None,
        status=status["status"],
        checkpoints=checkpoints,
        archived=archived,
        system=read(path / "system.json"),
        best=read(path / "best.json"),
    )


def create_app(root="runs", archive="examples", studio="studio/dist", device="cpu"):
    app = FastAPI(title="NeuroCore Studio", version="0.1.0")
    device = device_for(device)
    lock = Lock()
    roots = [Path(root)]
    if archive:
        roots.append(Path(archive))

    def catalog():
        paths = {}
        for folder in roots:
            for p in sorted(
                folder.glob("*/config.json"), key=lambda p: p.stat().st_mtime, reverse=True
            ):
                if (
                    not p.parent.is_symlink()
                    and re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_.-]{0,63}", p.parent.name)
                    and (p.parent / "dataset.json").exists()
                    and (p.parent / "tokenizer.json").exists()
                ):
                    paths.setdefault(p.parent.name, p.parent)
        return paths

    def location(name):
        path = catalog().get(name)
        if path is None:
            raise HTTPException(404, "run not found")
        return path

    def selected(body):
        path = location(body.run)
        c = Config.model_validate_json((path / "config.json").read_text()).model
        if inspection(c)["parameters"] > 60_000_000 or c.context > 1024 or c.heads > 64:
            raise HTTPException(
                422, "local inference limited to 60M parameters, context 1024 and 64 heads"
            )
        try:
            checkpoint = resolve(path / body.checkpoint)
        except FileNotFoundError as exc:
            raise HTTPException(404, "checkpoint unavailable") from exc
        if checkpoint.is_symlink() or (checkpoint / "model.safetensors").is_symlink():
            raise HTTPException(404, "checkpoint unavailable")
        return checkpoint, c

    @app.get("/api/health")
    def health():
        return {"status": "ok"}

    @app.get("/api/overview")
    def overview():
        presets = {
            name: inspection(load_config(f"configs/{name}.yaml").model)
            for name in ("smoke", "micro", "small", "base")
        }
        study = Path("artifacts/ablation.json")
        archived = not study.is_file()
        if archived:
            study = Path("reports/raw/ablation.json")
        return dict(
            hardware=hardware(device),
            presets=presets,
            runs=[summary(p, p.parent != roots[0]) for p in catalog().values()],
            ablations=read(study, []),
            archived_ablations=archived,
        )

    @app.get("/api/runs/{name}")
    def detail(name: Name):
        path = location(name)
        return dict(
            metrics=records(path / "metrics.jsonl"),
            samples=records(path / "samples.jsonl"),
            dataset=read(path / "dataset.json"),
            system=read(path / "system.json"),
        )

    @app.get("/api/runs/{name}/status")
    def status(name: Name):
        path = location(name)
        return summary(path, path.parent != roots[0])

    @app.post("/api/inspect")
    def inspect(config: ModelConfig):
        return inspection(config)

    @app.post("/api/tokenize")
    def tokenize(body: TokenRequest):
        if body.run:
            tok = load_tokenizer(location(body.run) / "tokenizer.json")
        else:
            cfg = Config()
            tok = prepare(cfg.data, cfg.model.vocab_size, cfg.seed).tokenizer
        result = tok.inspect(body.text)
        ids = set(result["ids"])
        for step in result["steps"]:
            ids.update(step[k] for k in ("left", "right", "id"))
        return {**result, "vocabulary": {i: tok.display(i) for i in sorted(ids)}}

    @app.post("/api/attention")
    def attention(body: AttentionRequest):
        checkpoint, c = selected(body)
        if body.layer >= c.layers or body.head >= c.heads:
            raise HTTPException(422, "layer or head outside model")
        tok = load_tokenizer(checkpoint.parent / "tokenizer.json")
        ids = [tok.bos_id, *tok.encode(body.prompt)]
        if len(ids) > min(128, c.context):
            raise HTTPException(
                422, f"attention limited to {min(128, c.context)} tokens including BOS"
            )
        with lock, torch.inference_mode():
            model, _ = load_checkpoint(checkpoint, device)
            _, weights = model(torch.tensor([ids], device=device), capture_layer=body.layer)
            return dict(
                tokens=[tok.display(i) for i in ids],
                matrix=weights[0, body.head].tolist(),
                backend="reference",
            )

    @app.post("/api/generate")
    def generate(body: GenerationRequest):
        checkpoint, c = selected(body)
        if any(i < 0 or i >= c.vocab_size for i in body.stop_tokens):
            raise HTTPException(422, "stop ID outside vocabulary")
        opts = body.model_dump(exclude={"run", "checkpoint", "stream"})

        def events():
            with lock:
                model, tok = load_checkpoint(checkpoint, device)
                yield from stream(model, tok, **opts)

        if body.stream:

            def lines():
                for event in events():
                    yield json.dumps(event) + "\n"

            return StreamingResponse(
                lines(), media_type="application/x-ndjson", headers={"X-Accel-Buffering": "no"}
            )
        tokens = list(events())
        return {"text": "".join(row["text"] for row in tokens), "tokens": tokens}

    if studio and Path(studio, "index.html").exists():
        app.mount("/", StaticFiles(directory=studio, html=True), name="studio")
    return app
