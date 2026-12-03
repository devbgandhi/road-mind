"""Preprocessing tests: window shapes, no time leakage, scaler uses the train split only."""

import numpy as np
import pandas as pd

from traffic.data.dataset import TrafficWindowDataset, make_windows, num_windows
from traffic.data.graph import row_normalize
from traffic.data.preprocess import Scaler, chronological_split, fit_scaler, time_features


def _series(t: int = 40, n: int = 3) -> np.ndarray:
    """Speed at time i is i+1, so a value tells us exactly which timestep it came from."""
    speeds = np.repeat(np.arange(1, t + 1, dtype=np.float32)[:, None], n, axis=1)
    return time_features(speeds, pd.date_range("2012-03-01", periods=t, freq="5min"))


def test_window_shapes() -> None:
    x, y = make_windows(_series(), seq_len=12, horizon=12)
    assert x.shape == (17, 12, 3, 3)
    assert y.shape == (17, 12, 3)
    assert num_windows(10, 12, 12) == 0


def test_target_starts_right_after_input() -> None:
    x, y = make_windows(_series(), seq_len=12, horizon=12)
    assert (y[:, 0, 0] == x[:, -1, 0, 0] + 1).all()


def test_dataset_matches_eager_windows() -> None:
    data = _series()
    ds = TrafficWindowDataset(data, np.arange(len(data)), Scaler(10.0, 2.0), 12, 12)
    x, y = make_windows(data, 12, 12)
    assert len(ds) == len(x)
    np.testing.assert_allclose(ds[5][0][..., 0].numpy(), (x[5][..., 0] - 10.0) / 2.0)
    np.testing.assert_allclose(ds[5][1].numpy(), y[5])  # targets stay in mph


def test_split_is_chronological_and_complete() -> None:
    train, val, test = chronological_split(1000, 0.7, 0.1)
    assert (train.start, train.stop, val.stop, test.stop) == (0, 700, 800, 1000)
    assert train.stop == val.start and val.stop == test.start


def test_scaler_ignores_future_and_missing_values() -> None:
    speeds = np.array([[50.0], [0.0], [70.0], [5.0], [5.0]], dtype=np.float32)
    scaler = fit_scaler(speeds[:3])  # the 5 mph readings are "the future"
    assert scaler.mean == 60.0  # 0 = offline sensor, so it must not drag the mean down
    assert scaler.std == 10.0


def test_time_features() -> None:
    feats = time_features(np.ones((1, 2), np.float32), pd.DatetimeIndex(["2012-03-06 08:00"]))  # Tuesday
    np.testing.assert_allclose(feats[0, 0], [1.0, 8 / 24, 1 / 7], rtol=1e-6)


def test_row_normalize_handles_isolated_sensor() -> None:
    p = row_normalize(np.array([[0.9, 0.3], [0.0, 0.0]], np.float32))
    np.testing.assert_allclose(p, [[0.75, 0.25], [0.0, 0.0]], rtol=1e-6)
