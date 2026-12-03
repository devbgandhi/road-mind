"""Turn raw METR-LA files into model-ready arrays in ``data/processed/``.

Pipeline (each step is a small function so it can be unit-tested):

1. ``load_speeds``      read ``metr-la.h5`` -> speeds ``[T, N]`` (mph) + timestamps ``[T]``.
2. align sensor order   reorder speed columns to match the adjacency matrix's node order.
3. ``time_features``    add time-of-day and day-of-week channels -> ``[T, N, 3]``.
4. ``chronological_split``  70% / 10% / 20% by time. Never shuffled (see below).
5. ``fit_scaler``       z-score statistics from the *train split only*.
6. save                 ``train.npz / val.npz / test.npz``, ``scaler.json``, ``adj.npy``,
                        ``sensors.csv``.

Windowing (cutting the series into [12 in -> 12 out] samples) happens lazily in
``dataset.py`` so we store ~20 MB per split instead of ~700 MB of overlapping copies.

Why split *before* windowing? If we windowed first and then split windows, the last training
window's *targets* (the next hour) would be the first validation window's *inputs*. Splitting
the timeline first means no test-period reading is ever seen during training.

Usage::

    python -m traffic.data.preprocess --config configs/graph_wavenet.yaml
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import h5py
import numpy as np
import pandas as pd

from traffic.config import DataConfig, load_config
from traffic.data.graph import load_adjacency

STEPS_PER_DAY = 288  # 24 h * 60 min / 5 min


@dataclass
class Scaler:
    """Z-score scaler: ``z = (x - mean) / std``.

    Why normalise? Neural nets train best when inputs are roughly mean 0, std 1. Raw speeds
    are ~0-70 mph; after scaling, 65 mph might be +0.6 and 20 mph might be -2.3.
    """

    mean: float
    std: float

    def transform(self, x: np.ndarray) -> np.ndarray:
        return (x - self.mean) / self.std

    def inverse_transform(self, z: np.ndarray) -> np.ndarray:
        return z * self.std + self.mean

    def to_json(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps({"mean": self.mean, "std": self.std}, indent=2))

    @classmethod
    def from_json(cls, path: str | Path) -> Scaler:
        d = json.loads(Path(path).read_text())
        return cls(mean=float(d["mean"]), std=float(d["std"]))


def load_speeds(h5_path: str | Path) -> tuple[np.ndarray, pd.DatetimeIndex, list[str]]:
    """Read the DCRNN ``metr-la.h5`` file.

    The file is a pandas ``HDFStore`` written by an old (Python 2) pandas, which recent pandas
    can't parse. Its internal layout is simple though, so we read it with ``h5py`` directly:
    ``df/block0_values`` = speeds, ``df/axis1`` = timestamps (ns), ``df/axis0`` = sensor IDs.

    Returns:
        speeds ``[T, N]`` float32 (0 = missing), timestamps, sensor IDs (str).
    """
    with h5py.File(h5_path, "r") as f:
        speeds = f["df/block0_values"][:].astype(np.float32)
        timestamps = pd.DatetimeIndex(pd.to_datetime(f["df/axis1"][:], unit="ns"))
        sensor_ids = [s.decode() for s in f["df/axis0"][:]]
    return speeds, timestamps, sensor_ids


def time_features(speeds: np.ndarray, timestamps: pd.DatetimeIndex) -> np.ndarray:
    """Stack speed with time-of-day and day-of-week features.

    - time-of-day: fraction of the day in [0, 1). 08:00 -> 0.333, 17:30 -> 0.729.
      Lets the model learn "rush hour is slow" without having to infer the clock from speeds.
    - day-of-week: Monday=0 ... Sunday=6, divided by 7 -> [0, 1). Weekends have no rush hour.

    Returns:
        ``[T, N, 3]`` float32: channel 0 = speed (mph), 1 = time-of-day, 2 = day-of-week.
    """
    t, n = speeds.shape
    tod = ((timestamps - timestamps.normalize()) / pd.Timedelta(days=1)).to_numpy(np.float32)
    dow = (timestamps.day_of_week.to_numpy() / 7.0).astype(np.float32)
    return np.stack(
        [speeds, np.broadcast_to(tod[:, None], (t, n)), np.broadcast_to(dow[:, None], (t, n))],
        axis=-1,
    ).astype(np.float32)


def chronological_split(num_steps: int, train_ratio: float, val_ratio: float) -> tuple[slice, slice, slice]:
    """Split ``[0, num_steps)`` into consecutive train / val / test time ranges.

    We *never* shuffle before splitting: a shuffled split would let the model train on
    Tuesday 5:05pm and be "tested" on Tuesday 5:00pm, which is cheating because nearby
    timesteps are almost identical. Real forecasting always predicts the future from the past.
    """
    n_train = int(round(num_steps * train_ratio))
    n_val = int(round(num_steps * val_ratio))
    return slice(0, n_train), slice(n_train, n_train + n_val), slice(n_train + n_val, num_steps)


def fit_scaler(train_speeds: np.ndarray) -> Scaler:
    """Compute mean/std from **observed** training speeds only.

    - Train only: using val/test statistics would leak information about the future.
    - Observed only: zeros mean "sensor offline", not "traffic stopped". Including ~8% fake
      zeros would drag the mean down and inflate the std.
    """
    observed = train_speeds[train_speeds > 0]
    return Scaler(mean=float(observed.mean()), std=float(observed.std()))


def preprocess(cfg: DataConfig) -> None:
    """Run the full preprocessing pipeline and write outputs to ``cfg.processed_dir``."""
    raw = Path(cfg.raw_dir)
    out = Path(cfg.processed_dir)
    out.mkdir(parents=True, exist_ok=True)

    speeds, timestamps, h5_ids = load_speeds(raw / "metr-la.h5")
    adj_ids, adj = load_adjacency(raw / "adj_mx.pkl")

    # Node i in the adjacency matrix must be column i in the speed array, otherwise the graph
    # convolution would mix up which road is next to which.
    col = {sid: i for i, sid in enumerate(h5_ids)}
    order = [col[sid] for sid in adj_ids]
    speeds = speeds[:, order]

    data = time_features(speeds, timestamps)
    splits = chronological_split(len(timestamps), cfg.train_ratio, cfg.val_ratio)
    scaler = fit_scaler(data[splits[0], :, 0])

    for name, sl in zip(("train", "val", "test"), splits, strict=True):
        np.savez_compressed(out / f"{name}.npz", data=data[sl], timestamps=timestamps[sl].asi8)
        print(f"{name:5s}: {data[sl].shape}  {timestamps[sl][0]} -> {timestamps[sl][-1]}")

    scaler.to_json(out / "scaler.json")
    np.save(out / "adj.npy", adj)

    locs = pd.read_csv(raw / "graph_sensor_locations.csv", dtype={"sensor_id": str})
    locs = locs.set_index("sensor_id").loc[adj_ids, ["latitude", "longitude"]].reset_index()
    locs.insert(0, "node_index", range(len(adj_ids)))
    locs.to_csv(out / "sensors.csv", index=False)

    print(f"scaler: mean={scaler.mean:.2f} std={scaler.std:.2f}  missing={np.mean(speeds == 0):.1%}")
    print(f"wrote {out}/")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/graph_wavenet.yaml")
    args = parser.parse_args()
    preprocess(load_config(args.config).data)


if __name__ == "__main__":
    main()
