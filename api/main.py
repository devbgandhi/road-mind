"""Traffic forecast API.

Run with ``make api``, then open http://localhost:8000/docs to try it in the browser.
"""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Request

from api.schemas import (
    Health,
    HorizonForecast,
    PredictRequest,
    PredictResponse,
    Sensor,
    SensorForecast,
)
from traffic.predict import Forecaster

HORIZON_STEPS = (3, 6, 12)  # 15, 30 and 60 minutes


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Load the model once at startup; loading it per request would add seconds to each call."""
    app.state.forecaster = Forecaster.from_env()
    yield


app = FastAPI(title="Traffic Forecast API", lifespan=lifespan)


@app.get("/health")
def health(request: Request) -> Health:
    f: Forecaster = request.app.state.forecaster
    return Health(status="ok", model=f.model_name, start=f.start, end=f.end)


@app.get("/sensors")
def sensors(request: Request) -> list[Sensor]:
    f: Forecaster = request.app.state.forecaster
    return [Sensor(**row) for row in f.sensors[["sensor_id", "latitude", "longitude"]].to_dict("records")]


# Plain `def`, not `async def`: FastAPI then runs it in a worker thread, so a slow model call
# doesn't block other requests such as /health.
@app.post("/predict")
def predict(body: PredictRequest, request: Request) -> PredictResponse:
    f: Forecaster = request.app.state.forecaster
    try:
        out = f.predict(body.sensor_ids, body.timestamp)
    except KeyError as e:
        raise HTTPException(404, f"Unknown sensor {e.args[0]}") from e
    except ValueError as e:
        raise HTTPException(422, str(e)) from e
    forecasts = [
        SensorForecast(
            **fc,
            horizons=[
                HorizonForecast(minutes_ahead=s * 5, predicted_mph=fc["predicted"][s - 1], actual_mph=fc["actual"][s - 1])
                for s in HORIZON_STEPS
            ],
        )
        for fc in out["forecasts"]
    ]
    return PredictResponse(timestamp=out["timestamp"], model=out["model"], forecasts=forecasts)
