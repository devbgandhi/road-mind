"""Request and response shapes. FastAPI uses these to validate input and generate /docs."""

from __future__ import annotations

from datetime import datetime

from pydantic import BaseModel, Field


class Health(BaseModel):
    status: str
    model: str
    start: datetime = Field(description="Earliest timestamp you can forecast from")
    end: datetime = Field(description="Latest timestamp you can forecast from")


class Sensor(BaseModel):
    sensor_id: str
    latitude: float
    longitude: float


class PredictRequest(BaseModel):
    sensor_ids: list[str] = Field(min_length=1, max_length=207, examples=[["773869"]])
    timestamp: datetime | None = Field(
        default=None, description="'Now' for the forecast, in the test period. Default: latest available.",
        examples=["2012-06-13T17:00:00"],
    )


class HorizonForecast(BaseModel):
    minutes_ahead: int
    predicted_mph: float
    actual_mph: float | None = Field(description="What really happened; null if the sensor was offline")


class SensorForecast(BaseModel):
    sensor_id: str
    horizons: list[HorizonForecast] = Field(description="The 15, 30 and 60 minute forecasts")
    history: list[float | None] = Field(description="Last hour of readings, every 5 minutes")
    predicted: list[float] = Field(description="Next hour, every 5 minutes")
    actual: list[float | None] = Field(description="What really happened in the next hour")


class PredictResponse(BaseModel):
    timestamp: datetime
    model: str
    forecasts: list[SensorForecast]
