"""Model registry: build any model by name with the same signature.

All models share one contract so training, evaluation, and serving code never needs
model-specific branches:

    input  ``[batch, 12, num_nodes, 3]``  (z-scored speed, time-of-day, day-of-week)
    output ``[batch, 12, num_nodes]``     (speed in mph)
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
from torch import nn

from traffic.models.baseline import HistoricalAverage
from traffic.models.graph_wavenet import GraphWaveNet
from traffic.models.lstm import LSTMForecaster

MODEL_REGISTRY: dict[str, type[nn.Module]] = {
    "baseline": HistoricalAverage,
    "lstm": LSTMForecaster,
    "graph_wavenet": GraphWaveNet,
}

DISPLAY_NAMES = {"baseline": "Historical Avg", "lstm": "LSTM", "graph_wavenet": "Graph WaveNet"}


def build_model(name: str, num_nodes: int, supports: torch.Tensor | None = None, **params: Any) -> nn.Module:
    """Instantiate a model from the registry."""
    if name not in MODEL_REGISTRY:
        raise ValueError(f"Unknown model {name!r}; choose from {sorted(MODEL_REGISTRY)}")
    if name == "graph_wavenet":
        return GraphWaveNet(num_nodes=num_nodes, supports=supports, **params)
    return MODEL_REGISTRY[name](num_nodes=num_nodes, **params)


def save_checkpoint(model: nn.Module, path: str | Path, name: str, num_nodes: int, params: dict[str, Any]) -> None:
    """Save weights plus everything needed to rebuild the model (no pickled classes)."""
    torch.save({"name": name, "num_nodes": num_nodes, "params": params, "state_dict": model.state_dict()}, path)


def load_checkpoint(path: str | Path, map_location: str = "cpu") -> tuple[nn.Module, dict[str, Any]]:
    """Rebuild a model from :func:`save_checkpoint` output. Safe: uses ``weights_only=True``."""
    ckpt = torch.load(path, map_location=map_location, weights_only=True)
    model = build_model(ckpt["name"], ckpt["num_nodes"], **ckpt["params"])
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model, ckpt
