"""Inference for the API and dashboard: load the exported model once, forecast on demand.

The METR-LA test split plays the role of a live feed. Asking for a forecast "at 17:00" means:
pretend it is 17:00, show the model only 16:05-17:00, and predict 17:05-18:00. Because the data
is historical we also know what really happened, so we return it next to the forecast.
"""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch

from traffic.data.dataset import load_split
from traffic.data.preprocess import Scaler
from traffic.models import DISPLAY_NAMES, load_checkpoint

SEQ_LEN = 12
STEP = pd.Timedelta(minutes=5)


def _speeds(values: np.ndarray) -> list[float | None]:
    """Round for JSON; a reading of 0 means "sensor offline", so report it as null."""
    return [round(float(v), 1) if v > 0 else None for v in values]


class Forecaster:
    """Holds the model, scaler and test data in memory so each request only runs the model."""

    def __init__(self, model_path: str | Path, processed_dir: str | Path):
        self.model, ckpt = load_checkpoint(model_path)
        self.model_name = DISPLAY_NAMES[ckpt["name"]]
        self.scaler = Scaler.from_json(Path(processed_dir) / "scaler.json")
        self.data, ts = load_split(processed_dir, "test")
        self.timestamps = pd.DatetimeIndex(pd.to_datetime(ts, unit="ns"))
        self.sensors = pd.read_csv(Path(processed_dir) / "sensors.csv", dtype={"sensor_id": str})
        self.node_of = {sid: i for i, sid in enumerate(self.sensors["sensor_id"])}
        # Cache per instance: moving between sensors at the same time reuses one model run.
        self._forecast = lru_cache(maxsize=256)(self._run_model)

    @classmethod
    def from_env(cls) -> Forecaster:
        """Paths come from environment variables so Docker can mount them anywhere."""
        return cls(
            os.getenv("TRAFFIC_MODEL_PATH", "models/best.pt"),
            os.getenv("TRAFFIC_DATA_DIR", "data/processed"),
        )

    @property
    def start(self) -> pd.Timestamp:
        """First time with a full hour of history behind it."""
        return self.timestamps[SEQ_LEN - 1]

    @property
    def end(self) -> pd.Timestamp:
        """Last time whose full next hour is also in the test data."""
        return self.timestamps[-1 - SEQ_LEN]

    def time_index(self, when: pd.Timestamp | None) -> int:
        """Row of the latest reading at or before ``when``. Raises ValueError if out of range."""
        when = self.end if when is None else pd.Timestamp(when)
        if when.tzinfo is not None:
            raise ValueError("timestamp must be local Los Angeles time without a timezone offset")
        if not self.start <= when <= self.end:
            raise ValueError(f"timestamp must be between {self.start} and {self.end}")
        return int(self.timestamps.searchsorted(when, side="right")) - 1

    @torch.no_grad()
    def _run_model(self, i: int) -> np.ndarray:
        """Forecast from the hour ending at row ``i`` -> ``[12, N]`` mph."""
        x = self.data[i - SEQ_LEN + 1 : i + 1].copy()
        x[..., 0] = self.scaler.transform(x[..., 0])
        return self.model(torch.from_numpy(x)[None])[0].numpy()

    def predict(self, sensor_ids: list[str], when: pd.Timestamp | None = None) -> dict[str, Any]:
        """Forecast the next hour for some sensors. Raises KeyError for an unknown sensor."""
        nodes = [self.node_of[s] for s in sensor_ids]
        i = self.time_index(when)
        pred = np.clip(self._forecast(i), 0.1, None)  # a speed can't be negative
        history = self.data[i - SEQ_LEN + 1 : i + 1, :, 0]
        actual = self.data[i + 1 : i + 1 + SEQ_LEN, :, 0]
        return {
            "timestamp": self.timestamps[i].isoformat(),
            "model": self.model_name,
            "forecasts": [
                {
                    "sensor_id": sid,
                    "history": _speeds(history[:, n]),
                    "predicted": _speeds(pred[:, n]),
                    "actual": _speeds(actual[:, n]),
                }
                for sid, n in zip(sensor_ids, nodes, strict=True)
            ],
        }
