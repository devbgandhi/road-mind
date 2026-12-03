"""Every model must follow the shared interface: [B, 12, N, 3] -> [B, 12, N]."""

import numpy as np
import pandas as pd
import pytest
import torch

from traffic.data.preprocess import time_features
from traffic.models import MODEL_REGISTRY, build_model, load_checkpoint, save_checkpoint

N = 5


def _build(name: str) -> torch.nn.Module:
    torch.manual_seed(0)
    # Fully connected toy road graph: every sensor neighbours every other one.
    supports = torch.full((2, N, N), 1 / N) if name == "graph_wavenet" else None
    return build_model(name, N, supports=supports).eval()


@pytest.mark.parametrize("name", sorted(MODEL_REGISTRY))
def test_output_shape(name: str) -> None:
    assert _build(name)(torch.rand(2, 12, N, 3)).shape == (2, 12, N)


@pytest.mark.parametrize("name", sorted(MODEL_REGISTRY))
def test_checkpoint_round_trip(name: str, tmp_path) -> None:
    model, x = _build(name), torch.rand(2, 12, N, 3)
    save_checkpoint(model, tmp_path / "m.pt", name, N, {"horizon": 12})
    loaded, _ = load_checkpoint(tmp_path / "m.pt")
    torch.testing.assert_close(loaded(x), model(x))


def test_lstm_is_blind_to_neighbours_but_graph_model_is_not() -> None:
    """The core difference between the two models, stated as a test."""
    x = torch.rand(1, 12, N, 3)
    jam = x.clone()
    jam[:, :, 1, 0] -= 3.0  # sudden slowdown at sensor 1 only
    for name, reacts in (("lstm", False), ("graph_wavenet", True)):
        model = _build(name)
        change = (model(jam) - model(x))[0, :, 0].abs().max().item()  # effect on sensor 0
        assert (change > 1e-4) is reacts, name


def test_baseline_predicts_time_of_week_average() -> None:
    """Two identical weeks at 40 and 60 mph -> the forecast is 50 mph everywhere."""
    steps = 7 * 288
    speeds = np.concatenate([np.full((steps, N), 40.0), np.full((steps, N), 60.0)]).astype(np.float32)
    data = time_features(speeds, pd.date_range("2012-03-05", periods=2 * steps, freq="5min"))
    model = _build("baseline").fit(data)
    out = model(torch.from_numpy(data[None, :12]))
    torch.testing.assert_close(out, torch.full((1, 12, N), 50.0))
