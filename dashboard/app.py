"""Streamlit dashboard: a map of predicted speeds and a forecast chart for one sensor.

Run with ``make dashboard``. It calls the API at ``TRAFFIC_API_URL``; if the API isn't running it
loads the model directly, so the dashboard also works on its own.
"""

from __future__ import annotations

import os
from typing import Any

import altair as alt
import pandas as pd
import pydeck as pdk
import requests
import streamlit as st

API_URL = os.getenv("TRAFFIC_API_URL", "http://localhost:8000")
# (minimum mph, label, colour). Red = slow, green = fast; the steps also differ in lightness,
# and the legend and tooltips give the numbers, so colour is never the only clue.
SPEED_BINS = [
    (55, "55+ mph", "#0aac23"),
    (40, "40-55 mph", "#fbb315"),
    (25, "25-40 mph", "#f18a59"),
    (0, "under 25 mph", "#b3262a"),
]


@st.cache_resource
def local_forecaster() -> Any:
    from traffic.predict import Forecaster

    return Forecaster.from_env()


@st.cache_data(ttl=60)
def api_health() -> dict[str, Any] | None:
    try:
        r = requests.get(f"{API_URL}/health", timeout=2)
        r.raise_for_status()
        return r.json()
    except requests.RequestException:
        return None


@st.cache_data
def load_sensors(use_api: bool) -> pd.DataFrame:
    if use_api:
        r = requests.get(f"{API_URL}/sensors", timeout=10)
        r.raise_for_status()
        return pd.DataFrame(r.json())
    return local_forecaster().sensors[["sensor_id", "latitude", "longitude"]]


@st.cache_data(max_entries=200)
def load_forecasts(use_api: bool, sensor_ids: list[str], when: pd.Timestamp) -> dict[str, dict[str, Any]]:
    """Next-hour forecast for every sensor, keyed by sensor ID."""
    if use_api:
        body = {"sensor_ids": sensor_ids, "timestamp": when.isoformat()}
        r = requests.post(f"{API_URL}/predict", json=body, timeout=60)
        r.raise_for_status()
        out = r.json()
    else:
        out = local_forecaster().predict(sensor_ids, when)
    return {f["sensor_id"]: f for f in out["forecasts"]}


def rgb(speed: float) -> list[int]:
    color = next(c for low, _, c in SPEED_BINS if speed >= low)
    return [int(color[i : i + 2], 16) for i in (1, 3, 5)]


def speed_map(df: pd.DataFrame) -> pdk.Deck:
    layer = pdk.Layer(
        "ScatterplotLayer", df, id="sensors", get_position=["longitude", "latitude"], get_fill_color="color",
        get_radius=130, radius_min_pixels=5, stroked=True, get_line_color=[255, 255, 255],
        line_width_min_pixels=1, pickable=True,
    )
    view = pdk.ViewState(latitude=df["latitude"].mean(), longitude=df["longitude"].mean(), zoom=10.3)
    tip = {"text": "Sensor {sensor_id}\nPredicted: {predicted} mph\nActual: {actual}"}
    return pdk.Deck(layers=[layer], initial_view_state=view, tooltip=tip, map_style=None)


def forecast_chart(fc: dict[str, Any], when: pd.Timestamp) -> alt.LayerChart:
    past = pd.date_range(end=when, periods=12, freq="5min")
    future = pd.date_range(start=when + pd.Timedelta(minutes=5), periods=12, freq="5min")
    df = pd.concat([
        pd.DataFrame({"time": past.append(future), "mph": fc["history"] + fc["actual"], "series": "Actual"}),
        pd.DataFrame({"time": future, "mph": fc["predicted"], "series": "Predicted"}),
    ])
    lines = alt.Chart(df).mark_line(strokeWidth=2, point=alt.OverlayMarkDef(size=40)).encode(
        x=alt.X("time:T", title=None, axis=alt.Axis(format="%H:%M", grid=False)),
        y=alt.Y("mph:Q", title="Speed (mph)", scale=alt.Scale(domain=[0, 75])),
        color=alt.Color("series:N", title=None, legend=alt.Legend(orient="top"),
                        scale=alt.Scale(domain=["Actual", "Predicted"], range=["#257de0", "#f47230"])),
        tooltip=[alt.Tooltip("time:T", format="%H:%M"), "series:N", alt.Tooltip("mph:Q", format=".1f")],
    )
    now = alt.Chart(pd.DataFrame({"time": [when]})).mark_rule(color="#9c9c9c").encode(x="time:T")
    return now + lines


def main() -> None:
    st.set_page_config(page_title="LA traffic forecast", layout="wide")
    health = api_health()
    use_api = health is not None
    if health:
        model, start, end = health["model"], pd.Timestamp(health["start"]), pd.Timestamp(health["end"])
    else:
        f = local_forecaster()
        model, start, end = f.model_name, f.start, f.end

    st.title("LA freeway speed forecast")
    st.caption(f"Model: {model} · Data: METR-LA test period, replayed as if live")

    c1, c2, c3 = st.columns([1, 1, 2])
    minutes = c1.segmented_control("Minutes ahead", [15, 30, 60], default=30) or 30
    default_day = min(max(pd.Timestamp("2012-06-13"), start.normalize()), end.normalize())
    day = c2.date_input("Day", default_day, min_value=start.date(), max_value=end.date())
    clock = c3.slider("Current time", value=pd.Timestamp("17:00").time(), step=pd.Timedelta(minutes=5).to_pytimedelta(),
                      format="HH:mm")
    when = min(max(pd.Timestamp.combine(day, clock), start), end)

    sensors = load_sensors(use_api)
    ids = sensors["sensor_id"].tolist()
    forecasts = load_forecasts(use_api, ids, when)
    step = minutes // 5 - 1
    df = sensors.assign(predicted=[forecasts[s]["predicted"][step] for s in ids])
    df["actual"] = [f"{a} mph" if (a := forecasts[s]["actual"][step]) else "sensor offline" for s in ids]
    df["color"] = df["predicted"].map(rgb)

    left, right = st.columns([3, 2])
    with left:
        target = when + pd.Timedelta(minutes=minutes)
        st.subheader(f"Predicted speed at {target:%H:%M}")
        event = st.pydeck_chart(speed_map(df), on_select="rerun", selection_mode="single-object", height=520, key="map")
        st.markdown(" &nbsp; ".join(f"<span style='color:{c}'>●</span> {label}" for _, label, c in SPEED_BINS),
                    unsafe_allow_html=True)
    with right:
        st.subheader("One sensor, next hour")
        clicked = event.selection.get("objects", {}).get("sensors", [])
        if clicked and clicked[0]["sensor_id"] != st.session_state.get("last_click"):
            st.session_state["last_click"] = st.session_state["sensor"] = clicked[0]["sensor_id"]
        if "sensor" not in st.session_state:
            st.session_state["sensor"] = df.loc[df["predicted"].idxmin(), "sensor_id"]
        sid = st.selectbox("Sensor (or click one on the map)", ids, key="sensor")
        st.altair_chart(forecast_chart(forecasts[sid], when), width="stretch")
        st.caption("The grey line marks the current time. The model only sees readings to its left.")


main()
