from __future__ import annotations

from dataclasses import dataclass, field, fields, is_dataclass
from pathlib import Path
from typing import Any

import yaml


@dataclass
class ModelConfig:
    vocab_size: int = 32000
    seq_len: int = 1024
    d_model: int = 768
    n_layers: int = 12
    n_heads: int = 12
    d_ff: int = 2560
    dropout: float = 0.0
    dtype: str = "float32"
    param_dtype: str = "float32"
    use_sharding_constraints: bool = True


@dataclass
class DataConfig:
    dataset_name: str = "wikimedia/wikipedia"
    dataset_config: str = "20231101.en"
    split: str = "train"
    data_dir: str = "data/wiki_20231101_en"
    synthetic: bool = False
    tokenizer_prefix: str = "tok32k"
    tokenizer_sample_docs: int = 20000
    max_articles: int | None = None
    shard_chunks: int = 8192
    val_fraction: float = 0.01


@dataclass
class ParallelConfig:
    dp: int = 1
    tp: int = 1
    pp: int = 1
    require_homogeneous: bool = True


@dataclass
class OptimConfig:
    learning_rate: float = 3e-4
    min_learning_rate: float = 3e-5
    weight_decay: float = 0.1
    warmup_steps: int = 100
    grad_clip_norm: float = 1.0


@dataclass
class TrainingConfig:
    seed: int = 0
    batch_size: int = 8
    steps: int = 1000
    log_every: int = 10
    save_every: int = 0
    save_every_seconds: int = 0
    overwrite_checkpoint: bool = False
    checkpoint_dir: str = "checkpoints"


@dataclass
class Config:
    run_name: str = "jax_3d"
    model: ModelConfig = field(default_factory=ModelConfig)
    data: DataConfig = field(default_factory=DataConfig)
    parallel: ParallelConfig = field(default_factory=ParallelConfig)
    optim: OptimConfig = field(default_factory=OptimConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "Config":
        return _fill_dataclass(cls, raw)


def _fill_dataclass(cls: type[Any], raw: dict[str, Any]) -> Any:
    defaults = cls()
    values: dict[str, Any] = {}
    for field in fields(cls):
        value = raw.get(field.name, None)
        default = getattr(defaults, field.name)
        if value is None:
            values[field.name] = default
        elif is_dataclass(default):
            values[field.name] = _fill_dataclass(type(default), value)
        else:
            values[field.name] = value
    return cls(**values)


def load_config(path: str | Path) -> Config:
    with open(path, "r", encoding="utf-8") as f:
        raw = yaml.safe_load(f) or {}
    return Config.from_dict(raw)


def dtype_by_name(name: str):
    import jax.numpy as jnp

    table = {
        "float32": jnp.float32,
        "float16": jnp.float16,
        "bfloat16": jnp.bfloat16,
    }
    if name not in table:
        raise ValueError(f"unknown dtype {name!r}; choose one of {sorted(table)}")
    return table[name]
