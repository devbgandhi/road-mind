"""Load YAML experiment configs into typed dataclasses.

Why dataclasses instead of raw dicts? A typo like ``cfg["trian"]["lr"]`` fails late and
confusingly; ``cfg.trian.lr`` fails immediately with a clear AttributeError, and editors can
autocomplete fields.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import yaml


@dataclass
class ModelConfig:
    name: str
    params: dict[str, Any] = field(default_factory=dict)


@dataclass
class DataConfig:
    raw_dir: str = "data/raw"
    processed_dir: str = "data/processed"
    seq_len: int = 12
    horizon: int = 12
    train_ratio: float = 0.7
    val_ratio: float = 0.1


@dataclass
class TrainConfig:
    batch_size: int = 64
    epochs: int = 100
    lr: float = 1e-3
    weight_decay: float = 0.0
    grad_clip: float = 5.0
    patience: int = 10
    seed: int = 42
    device: str = "auto"


@dataclass
class EvalConfig:
    horizons: list[int] = field(default_factory=lambda: [3, 6, 12])


@dataclass
class MlflowConfig:
    tracking_uri: str = "sqlite:///mlflow.db"
    experiment: str = "metr-la"
    registered_model_name: str = "traffic-forecaster"


@dataclass
class OutputConfig:
    models_dir: str = "models"
    results_dir: str = "results"


@dataclass
class Config:
    model: ModelConfig
    data: DataConfig = field(default_factory=DataConfig)
    train: TrainConfig = field(default_factory=TrainConfig)
    eval: EvalConfig = field(default_factory=EvalConfig)
    mlflow: MlflowConfig = field(default_factory=MlflowConfig)
    output: OutputConfig = field(default_factory=OutputConfig)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def load_config(path: str | Path) -> Config:
    """Read a YAML file and build a :class:`Config`. Unknown keys raise a TypeError."""
    with open(path) as f:
        raw = yaml.safe_load(f) or {}
    return Config(
        model=ModelConfig(**raw["model"]),
        data=DataConfig(**raw.get("data", {})),
        train=TrainConfig(**raw.get("train", {})),
        eval=EvalConfig(**raw.get("eval", {})),
        mlflow=MlflowConfig(**raw.get("mlflow", {})),
        output=OutputConfig(**raw.get("output", {})),
    )
