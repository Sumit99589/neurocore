"""Closed configuration schema shared by the CLI, API and run manifests."""

from pathlib import Path
from typing import Literal, Self

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator


class Schema(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False, frozen=True)


class DataConfig(Schema):
    split_seed: int | None = 42
    source: str = "fixture"
    revision: str = "main"
    limit: int = Field(500, ge=3)
    exclude_prefix: int = Field(0, ge=0)
    tokenizer_docs: int = Field(300, ge=1)
    backend: Literal["reference", "hf"] = "reference"
    cache_dir: str = "cache"
    license: str = "unspecified"
    approximate: bool = False

    @model_validator(mode="after")
    def prefix(self) -> Self:
        if self.exclude_prefix and (
            self.source != "tinystories" or self.exclude_prefix >= self.limit
        ):
            raise ValueError("exclude_prefix requires TinyStories and must be smaller than limit")
        return self


class ModelConfig(Schema):
    vocab_size: int = Field(384, ge=259, le=65536)
    dim: int = Field(64, gt=0)
    layers: int = Field(2, gt=0)
    heads: int = Field(4, gt=0)
    kv_heads: int = Field(4, gt=0)
    context: int = Field(64, ge=2)
    hidden: int = Field(192, gt=0)
    dropout: float = Field(0.1, ge=0, lt=1)
    position: Literal["learned", "rope"] = "learned"
    norm: Literal["layer", "rms"] = "layer"
    activation: Literal["gelu", "swiglu"] = "gelu"
    backend: Literal["reference", "sdpa"] = "reference"
    tie: bool = True
    init_std: float = Field(0.02, gt=0)
    rope_base: float = Field(10000, gt=1)
    eps: float = Field(1e-5, gt=0)

    @model_validator(mode="after")
    def dimensions(self) -> Self:
        if self.dim % self.heads or self.heads % self.kv_heads:
            raise ValueError("dim must divide evenly by heads and heads by kv_heads")
        if self.position == "rope" and (self.dim // self.heads) % 2:
            raise ValueError("RoPE requires even head width")
        return self


class TrainConfig(Schema):
    run: str = Field("smoke", pattern=r"^[a-zA-Z0-9][a-zA-Z0-9_.-]{0,63}$")
    steps: int = Field(100, gt=0)
    sampling: Literal["replacement", "single_pass", "aligned_draws", "offset_draws"] = "replacement"
    batch_size: int = Field(8, gt=0)
    accumulation: int = Field(1, gt=0)
    lr: float = Field(0.003, gt=0)
    warmup: int = Field(5, ge=0)
    weight_decay: float = Field(0.01, ge=0)
    clip: float = Field(1.0, gt=0)
    validate_every: int = Field(20, gt=0)
    validation_tokens: int = Field(4096, gt=0)
    save_every: int = Field(20, gt=0)
    keep: int = Field(2, ge=1)
    patience: int = Field(0, ge=0)
    sample_every: int = Field(50, ge=0)
    precision: Literal["fp32", "bf16", "fp16"] = "fp32"
    device: Literal["auto", "cpu", "cuda", "mps"] = "auto"
    threads: int = Field(2, gt=0)
    activation_checkpoint: bool = False
    compile: bool = False
    tensorboard: bool = False
    wandb: bool = False


class Config(Schema):
    seed: int = Field(42, ge=0, lt=2**32)
    model: ModelConfig = ModelConfig()
    data: DataConfig = DataConfig()
    train: TrainConfig = TrainConfig()


def configure(raw: dict, overrides: list[str] | None = None) -> Config:
    """Apply overrides to a fully expanded copy, rejecting misspelled fields."""
    values = Config.model_validate(raw).model_dump()
    for arg in overrides or ():
        key, sep, value = arg.partition("=")
        fields = key.split(".")
        section = values
        for part in fields[:-1]:
            if not isinstance(section, dict) or part not in section:
                raise ValueError(f"unknown setting {key}")
            section = section[part]
        if not sep or not isinstance(section, dict) or fields[-1] not in section:
            raise ValueError(f"expected section.option=value, got {arg}")
        section[fields[-1]] = yaml.safe_load(value)
    return Config.model_validate(values)


def load_config(path: str | Path, overrides: list[str] | None = None) -> Config:
    return configure(yaml.safe_load(Path(path).read_text()) or {}, overrides)
