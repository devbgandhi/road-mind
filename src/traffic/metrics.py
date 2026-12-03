"""Masked error metrics.

In METR-LA a reading of 0 mph means "sensor offline", not "traffic jam". If we scored the
model against those zeros, a perfect model predicting 62 mph would be punished for a 62 mph
"error". So every metric ignores positions where the *ground truth* is 0.

Example: truth = [60, 0, 30], pred = [58, 50, 33] -> only positions 0 and 2 count:
MAE = (|58-60| + |33-30|) / 2 = 2.5.
"""

from __future__ import annotations

import torch


def _mask(target: torch.Tensor, null_val: float = 0.0) -> torch.Tensor:
    return (target != null_val).float()


def masked_mae(pred: torch.Tensor, target: torch.Tensor, null_val: float = 0.0) -> torch.Tensor:
    """Mean absolute error over non-missing targets. Also used as the training loss."""
    m = _mask(target, null_val)
    return (torch.abs(pred - target) * m).sum() / m.sum().clamp_min(1.0)


def masked_rmse(pred: torch.Tensor, target: torch.Tensor, null_val: float = 0.0) -> torch.Tensor:
    """Root mean squared error over non-missing targets (punishes big misses more than MAE)."""
    m = _mask(target, null_val)
    return torch.sqrt(((pred - target) ** 2 * m).sum() / m.sum().clamp_min(1.0))


def masked_mape(pred: torch.Tensor, target: torch.Tensor, null_val: float = 0.0) -> torch.Tensor:
    """Mean absolute percentage error (as a fraction; multiply by 100 for %)."""
    m = _mask(target, null_val)
    safe = torch.where(m > 0, target, torch.ones_like(target))
    return (torch.abs(pred - target) / torch.abs(safe) * m).sum() / m.sum().clamp_min(1.0)


class HorizonMetrics:
    """Accumulate masked MAE/RMSE/MAPE per forecast step across many batches.

    We accumulate *sums and counts* rather than averaging per-batch averages, so the result
    equals computing the metric over the whole test set at once (batches with more missing
    data don't get over-weighted).
    """

    def __init__(self, horizon: int):
        self.abs = torch.zeros(horizon, dtype=torch.float64)
        self.sq = torch.zeros(horizon, dtype=torch.float64)
        self.pct = torch.zeros(horizon, dtype=torch.float64)
        self.n = torch.zeros(horizon, dtype=torch.float64)

    @torch.no_grad()
    def update(self, pred: torch.Tensor, target: torch.Tensor) -> None:
        """pred/target: ``[batch, horizon, nodes]`` in mph."""
        # Move to CPU *before* converting to float64: Apple GPUs (MPS) don't support float64.
        pred, target = pred.detach().cpu().double(), target.detach().cpu().double()
        m = (target != 0).double()
        err = (pred - target) * m
        safe = torch.where(m > 0, target, torch.ones_like(target))
        self.abs += err.abs().sum(dim=(0, 2))
        self.sq += (err**2).sum(dim=(0, 2))
        self.pct += (err.abs() / safe.abs()).sum(dim=(0, 2))
        self.n += m.sum(dim=(0, 2))

    def compute(self) -> dict[str, list[float]]:
        """Return per-step lists: ``{"mae": [...], "rmse": [...], "mape": [... in %]}``."""
        n = self.n.clamp_min(1.0)
        return {
            "mae": (self.abs / n).tolist(),
            "rmse": torch.sqrt(self.sq / n).tolist(),
            "mape": (100 * self.pct / n).tolist(),
        }

    def at_horizons(self, horizons: list[int]) -> dict[str, float]:
        """Flat dict like ``{"mae_15min": 2.7, "rmse_15min": 5.1, ...}`` for chosen steps."""
        full = self.compute()
        out: dict[str, float] = {}
        for h in horizons:
            minutes = h * 5
            for k, v in full.items():
                out[f"{k}_{minutes}min"] = v[h - 1]
        return out
