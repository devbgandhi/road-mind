"""PyTorch Dataset that cuts a time series into sliding (input, target) windows.

Example with ``seq_len=12, horizon=12`` and 5-minute steps: sample 0 uses readings
08:00-08:55 as input and 09:00-09:55 as target; sample 1 shifts by one step (08:05-09:00 ->
09:05-10:00); and so on. A split with T timesteps gives ``T - 12 - 12 + 1`` samples.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from traffic.data.preprocess import Scaler


def num_windows(num_steps: int, seq_len: int, horizon: int) -> int:
    """How many full (input, target) windows fit in a series of ``num_steps``."""
    return max(0, num_steps - seq_len - horizon + 1)


def make_windows(data: np.ndarray, seq_len: int, horizon: int) -> tuple[np.ndarray, np.ndarray]:
    """Eagerly build all windows (handy for tests and small arrays).

    Args:
        data: ``[T, N, F]`` with channel 0 = speed.
    Returns:
        x ``[S, seq_len, N, F]`` and y ``[S, horizon, N]`` (speed only).
    """
    s = num_windows(len(data), seq_len, horizon)
    x = np.stack([data[i : i + seq_len] for i in range(s)])
    y = np.stack([data[i + seq_len : i + seq_len + horizon, :, 0] for i in range(s)])
    return x, y


class TrafficWindowDataset(Dataset):
    """Lazily windowed dataset over one split.

    Inputs are returned with the speed channel z-scored; targets stay in raw mph so losses and
    metrics are directly interpretable ("off by 3.1 mph on average").
    """

    def __init__(self, data: np.ndarray, timestamps: np.ndarray, scaler: Scaler, seq_len: int, horizon: int):
        self.seq_len = seq_len
        self.horizon = horizon
        self.timestamps = timestamps
        self.targets = torch.from_numpy(np.ascontiguousarray(data[..., 0]))  # [T, N] mph
        inputs = data.copy()
        inputs[..., 0] = scaler.transform(inputs[..., 0])
        self.inputs = torch.from_numpy(inputs)  # [T, N, F]

    def __len__(self) -> int:
        return num_windows(len(self.inputs), self.seq_len, self.horizon)

    def __getitem__(self, i: int) -> tuple[torch.Tensor, torch.Tensor]:
        x = self.inputs[i : i + self.seq_len]
        y = self.targets[i + self.seq_len : i + self.seq_len + self.horizon]
        return x, y


def load_split(processed_dir: str | Path, split: str) -> tuple[np.ndarray, np.ndarray]:
    """Load ``{split}.npz`` -> (data ``[T, N, F]``, timestamps as int64 ns)."""
    with np.load(Path(processed_dir) / f"{split}.npz") as z:
        return z["data"], z["timestamps"]


def make_loaders(
    processed_dir: str | Path, seq_len: int, horizon: int, batch_size: int
) -> tuple[dict[str, DataLoader], Scaler]:
    """Build train/val/test DataLoaders. Only the train loader shuffles.

    Shuffling *windows within the training split* is fine (and helps SGD): each window is
    still past -> future internally, and none of them touch val/test time.
    """
    scaler = Scaler.from_json(Path(processed_dir) / "scaler.json")
    loaders = {}
    for split in ("train", "val", "test"):
        data, ts = load_split(processed_dir, split)
        ds = TrafficWindowDataset(data, ts, scaler, seq_len, horizon)
        loaders[split] = DataLoader(ds, batch_size=batch_size, shuffle=(split == "train"), drop_last=False)
    return loaders, scaler
