"""Metric tests: missing readings (zeros in the ground truth) must never affect the score."""

import pytest
import torch

from traffic.metrics import HorizonMetrics, masked_mae, masked_mape, masked_rmse

TRUTH = torch.tensor([60.0, 0.0, 30.0])
PRED = torch.tensor([58.0, 50.0, 33.0])


def test_masked_metrics_ignore_zeros() -> None:
    assert masked_mae(PRED, TRUTH).item() == pytest.approx(2.5)
    assert masked_rmse(PRED, TRUTH).item() == pytest.approx(6.5**0.5)
    assert masked_mape(PRED, TRUTH).item() == pytest.approx((2 / 60 + 3 / 30) / 2)


def test_all_missing_gives_zero_not_nan() -> None:
    assert masked_mae(PRED, torch.zeros(3)).item() == 0.0


def test_horizon_metrics_match_single_pass_across_batches() -> None:
    torch.manual_seed(0)
    pred, truth = torch.rand(10, 12, 4) * 70, torch.rand(10, 12, 4) * 70
    truth[:3, :, :2] = 0  # uneven missing data between the two batches
    hm = HorizonMetrics(12)
    hm.update(pred[:4], truth[:4])
    hm.update(pred[4:], truth[4:])
    out = hm.at_horizons([3, 12])
    assert out["mae_15min"] == pytest.approx(masked_mae(pred[:, 2], truth[:, 2]).item(), rel=1e-5)
    assert out["rmse_60min"] == pytest.approx(masked_rmse(pred[:, 11], truth[:, 11]).item(), rel=1e-5)


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="needs an Apple GPU")
def test_horizon_metrics_accept_mps_tensors() -> None:
    """Regression test: MPS has no float64, which used to crash evaluation."""
    HorizonMetrics(12).update(torch.ones(1, 12, 2, device="mps"), torch.ones(1, 12, 2))
