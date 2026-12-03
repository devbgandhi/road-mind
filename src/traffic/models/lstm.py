"""LSTM forecaster: time-only, no road graph.

Each sensor's last hour is fed through the *same* LSTM (shared weights), one sensor at a time.
Sharing weights means the model learns general rules like "if speed has been falling for 20
minutes, it usually keeps falling" that apply to every road, and it trains on 207x more
sequences than a per-sensor model would.

What it *cannot* do: notice that the sensor 1 km downstream just jammed. Each sensor is blind
to its neighbours - that's exactly the gap the graph model fills.
"""

from __future__ import annotations

import torch
from torch import nn


class LSTMForecaster(nn.Module):
    """Direct multi-step LSTM: encode 12 input steps, emit all 12 future steps at once.

    Direct (vs. autoregressive one-step-at-a-time) output avoids compounding errors, where a
    bad 5-minute prediction gets fed back in and makes the 10-minute one worse.
    """

    def __init__(
        self,
        num_nodes: int,
        in_features: int = 3,
        horizon: int = 12,
        hidden_size: int = 64,
        num_layers: int = 2,
        dropout: float = 0.1,
        scaler_mean: float = 0.0,
        scaler_std: float = 1.0,
        **_: object,
    ):
        super().__init__()
        self.horizon = horizon
        self.lstm = nn.LSTM(
            in_features, hidden_size, num_layers=num_layers, batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.head = nn.Linear(hidden_size, horizon)
        # Scaler stored as buffers so a saved checkpoint is self-contained.
        self.register_buffer("mean", torch.tensor(float(scaler_mean)))
        self.register_buffer("std", torch.tensor(float(scaler_std)))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: ``[B, T, N, F]`` (speed z-scored) -> ``[B, horizon, N]`` mph."""
        b, t, n, f = x.shape
        seq = x.permute(0, 2, 1, 3).reshape(b * n, t, f)  # every sensor is its own sequence
        _, (h, _) = self.lstm(seq)
        out = self.head(h[-1])  # [B*N, horizon] in z-score units
        out = out.reshape(b, n, self.horizon).permute(0, 2, 1)
        return out * self.std + self.mean
