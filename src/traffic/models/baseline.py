"""Historical-average baseline.

Idea: "Traffic at sensor 42 next Tuesday at 08:15 will look like the *average* of every
Tuesday 08:15 we saw in training." It knows weekly rhythms (rush hour, quiet Sundays) but
nothing about *today* - it ignores the last hour completely, so it can't react to a crash.

Any learned model must beat this, otherwise it's not learning anything beyond the calendar.
"""

from __future__ import annotations

import numpy as np
import torch
from torch import nn

from traffic.data.preprocess import STEPS_PER_DAY

SLOTS_PER_WEEK = 7 * STEPS_PER_DAY  # 2016 five-minute slots in a week


class HistoricalAverage(nn.Module):
    """Lookup table ``[2016 time-of-week slots, N sensors]`` of mean observed speed.

    Follows the shared model interface: input ``[B, T_in, N, F]`` (channel 1 = time-of-day,
    channel 2 = day-of-week) -> output ``[B, horizon, N]`` in mph. Only the time channels of
    the *last* input step are used, to work out which future slots to look up.
    """

    def __init__(self, num_nodes: int, horizon: int = 12, **_: object):
        super().__init__()
        self.horizon = horizon
        self.register_buffer("table", torch.zeros(SLOTS_PER_WEEK, num_nodes))

    @staticmethod
    def slot_of(tod: torch.Tensor, dow: torch.Tensor) -> torch.Tensor:
        """Convert (time-of-day fraction, day-of-week/7) features into a slot index 0..2015."""
        return (torch.round(dow * 7).long() * STEPS_PER_DAY + torch.round(tod * STEPS_PER_DAY).long()) % SLOTS_PER_WEEK

    def fit(self, data: np.ndarray) -> HistoricalAverage:
        """Fill the table from training data ``[T, N, 3]`` (raw mph in channel 0)."""
        speed = data[..., 0]
        slots = self.slot_of(torch.from_numpy(data[:, 0, 1]), torch.from_numpy(data[:, 0, 2])).numpy()
        sums = np.zeros((SLOTS_PER_WEEK, speed.shape[1]))
        counts = np.zeros_like(sums)
        observed = speed > 0  # ignore missing (zero) readings
        np.add.at(sums, slots, np.where(observed, speed, 0.0))
        np.add.at(counts, slots, observed)
        # If a sensor never reported in some slot, fall back to its overall average speed.
        overall = sums.sum(0) / np.maximum(counts.sum(0), 1)
        table = np.where(counts > 0, sums / np.maximum(counts, 1), overall[None, :])
        self.table.copy_(torch.from_numpy(table).float())
        return self

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        last_slot = self.slot_of(x[:, -1, 0, 1], x[:, -1, 0, 2])  # [B]
        steps = torch.arange(1, self.horizon + 1, device=x.device)  # [H]
        future = (last_slot[:, None] + steps[None, :]) % SLOTS_PER_WEEK  # [B, H]
        return self.table[future]  # [B, H, N]
