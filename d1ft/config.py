from __future__ import annotations

from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Optional, Sequence

import torch
import yaml


@dataclass
class PathsConfig:
    output_dir: str = "outputs"
    cache_dir: str = ".cache"


@dataclass
class DataConfig:
    train_path: str = "data/train.jsonl"
    val_path: Optional[str] = None
    test_path: Optional[str] = None
    test_fraction: float = 0.1
    val_fraction: float = 0.1
    split_seed: int = 42
    adapter: str = "identity"
    adapter_module: Optional[str] = None
    question_key: Optional[str] = None
    max_length: int = 512


@dataclass
class ModelConfig:
    path: str = "models/d1-omni-600M"
    question_type: str = "choice"
    trust_remote_code: bool = True
    local_files_only: bool = True


@dataclass
class LoraSettings:
    r: int = 16
    alpha: int = 32
    dropout: float = 0.05


@dataclass
class TrainConfig:
    epochs: int = 3
    batch_size: int = 4
    grad_accum: int = 4
    lr_lora: float = 2e-4
    lr_head: float = 1e-4
    weight_decay: float = 0.01
    warmup_frac: float = 0.05
    max_grad_norm: float = 1.0
    precision: str = "auto"
    val_eval_max: int = 6000
    seed: int = 42
    smoke: bool = False


@dataclass
class RuntimeConfig:
    run_id: str = "run_v1"
    save_steps: int = 500
    keep_checkpoints: int = 2
    eval_batch_size: int = 16
    logging_steps: int = 100
    num_workers: int = 0
    device: str = "cuda"


@dataclass
class Config:
    paths: PathsConfig = field(default_factory=PathsConfig)
    data: DataConfig = field(default_factory=DataConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    lora: LoraSettings = field(default_factory=LoraSettings)
    train: TrainConfig = field(default_factory=TrainConfig)
    runtime: RuntimeConfig = field(default_factory=RuntimeConfig)

    @property
    def run_dir(self) -> Path:
        return Path(self.paths.output_dir) / self.runtime.run_id

    def enable_smoke(self) -> None:
        self.train.smoke = True
        self.train.epochs = 1
        if not self.runtime.run_id.endswith("_smoke"):
            self.runtime.run_id += "_smoke"

    def manifest_view(self) -> dict:
        """Settings that must not change between a run and its resume.
        File paths and runtime-only knobs (save_steps, logging, ...) are excluded."""
        d = asdict(self)
        return {
            "data": {k: v for k, v in d["data"].items()
                     if k not in ("train_path", "val_path", "test_path")},            "model": {k: v for k, v in d["model"].items() if k != "path"},
            "lora": d["lora"],
            "train": d["train"],
        }


def _build(cls, raw):
    raw = raw or {}
    unknown = set(raw) - {f.name for f in fields(cls)}
    if unknown:
        raise KeyError(f"Unknown keys for {cls.__name__}: {sorted(unknown)}")
    return cls(**raw)


def load_config(path: Optional[str] = None, overrides: Sequence[str] = ()) -> Config:
    raw = (yaml.safe_load(Path(path).read_text(encoding="utf-8")) if path else {}) or {}
    for item in overrides:
        key, sep, val = item.partition("=")
        section, dot, name = key.partition(".")
        if not sep or not dot:
            raise ValueError(f"Override must look like section.key=value, got: {item}")
        raw.setdefault(section, {})[name] = yaml.safe_load(val)
    sections = {"paths", "data", "model", "lora", "train", "runtime"}
    if set(raw) - sections:
        raise KeyError(f"Unknown config sections: {sorted(set(raw) - sections)}")
    return Config(
        paths=_build(PathsConfig, raw.get("paths")),
        data=_build(DataConfig, raw.get("data")),
        model=_build(ModelConfig, raw.get("model")),
        lora=_build(LoraSettings, raw.get("lora")),
        train=_build(TrainConfig, raw.get("train")),
        runtime=_build(RuntimeConfig, raw.get("runtime")),
    )


def resolve_precision(precision: str) -> str:
    if precision != "auto":
        if precision not in ("bf16", "fp16", "fp32"):
            raise ValueError(f"Unknown precision: {precision}")
        return precision
    if torch.cuda.is_available() and torch.cuda.get_device_capability()[0] >= 8:
        return "bf16"
    return "fp16"