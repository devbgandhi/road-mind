"""API smoke tests. They use a tiny fake dataset and model, so no download or training is needed."""

import json

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from traffic.data.preprocess import time_features
from traffic.models import build_model, save_checkpoint


@pytest.fixture
def client(tmp_path, monkeypatch):
    times = pd.date_range("2012-06-04", periods=48, freq="5min")
    speeds = np.full((48, 2), 60.0, np.float32)
    speeds[26, 0] = 0.0  # sensor 100 is offline 15 minutes after 01:55
    data = time_features(speeds, times)
    np.savez(tmp_path / "test.npz", data=data, timestamps=times.as_unit("ns").asi8)
    (tmp_path / "scaler.json").write_text(json.dumps({"mean": 60.0, "std": 10.0}))
    pd.DataFrame({"sensor_id": ["100", "200"], "latitude": [34.1, 34.2], "longitude": [-118.1, -118.2]}).to_csv(
        tmp_path / "sensors.csv", index=False
    )
    save_checkpoint(build_model("baseline", 2).fit(data), tmp_path / "m.pt", "baseline", 2, {"horizon": 12})
    monkeypatch.setenv("TRAFFIC_MODEL_PATH", str(tmp_path / "m.pt"))
    monkeypatch.setenv("TRAFFIC_DATA_DIR", str(tmp_path))
    from api.main import app

    with TestClient(app) as c:
        yield c


def test_health_and_sensors(client) -> None:
    assert client.get("/health").json()["status"] == "ok"
    assert [s["sensor_id"] for s in client.get("/sensors").json()] == ["100", "200"]


def test_predict(client) -> None:
    r = client.post("/predict", json={"sensor_ids": ["200", "100"], "timestamp": "2012-06-04T01:55:00"})
    assert r.status_code == 200
    first, second = r.json()["forecasts"]
    assert first["sensor_id"] == "200"
    assert [h["minutes_ahead"] for h in first["horizons"]] == [15, 30, 60]
    assert first["horizons"][0] == {"minutes_ahead": 15, "predicted_mph": 60.0, "actual_mph": 60.0}
    assert second["horizons"][0]["actual_mph"] is None  # offline, not 0 mph


@pytest.mark.parametrize(
    ("body", "status"),
    [
        ({"sensor_ids": ["nope"]}, 404),
        ({"sensor_ids": []}, 422),
        ({"sensor_ids": ["100"], "timestamp": "2020-01-01T00:00:00"}, 422),
        ({"sensor_ids": ["100"], "timestamp": "2012-06-04T01:55:00Z"}, 422),
    ],
)
def test_bad_requests(client, body, status) -> None:
    assert client.post("/predict", json=body).status_code == status
